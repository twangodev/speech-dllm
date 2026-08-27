from fractions import Fraction

import torch

from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CleanTokenDistribution,
    CodebookRole,
    CodebookSpec,
    DenoisingState,
    SpeechTokenLayout,
    TokenPositionMask,
)
from speech_dllm.sampling import PositionContrastiveConfidence, ProposedTokens


def test_position_contrastive_confidence_ignores_padded_frames() -> None:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 2, mask_token_id=2),),
        frame_rate_hz=Fraction(25, 1),
    )
    clean = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[0], [1], [0]]]),
        valid_positions=torch.tensor([[True, True, False]]),
        layout=layout,
    )
    state = DenoisingState(
        clean.corrupt(TokenPositionMask(torch.tensor([[[True], [True], [False]]]))),
        torch.ones(1),
    )
    proposal = ProposedTokens(
        token_ids=torch.tensor([[[0], [1], [0]]]),
        token_probabilities=torch.tensor([[[0.9], [0.6], [1.0]]]),
    )
    logits = torch.log(torch.tensor([[[0.9, 0.1], [0.4, 0.6], [1e-6, 1 - 1e-6]]]))

    confidence = PositionContrastiveConfidence().score(
        CleanTokenDistribution((logits,), layout),
        proposal,
        state,
    )

    assert confidence.shape == proposal.token_ids.shape
    assert torch.allclose(confidence[0, :2, 0], torch.tensor([0.5806, 0.6316]), atol=1e-4)


def test_position_contrastive_confidence_downranks_utterance_wide_attractors() -> None:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 2, mask_token_id=2),),
        frame_rate_hz=Fraction(25, 1),
    )
    clean = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[0], [1]]]),
        valid_positions=torch.ones(1, 2, dtype=torch.bool),
        layout=layout,
    )
    state = DenoisingState(
        clean.corrupt(TokenPositionMask(torch.ones_like(clean.tokens, dtype=torch.bool))),
        torch.ones(1),
    )
    proposal = ProposedTokens(
        token_ids=torch.tensor([[[0], [1]]]),
        token_probabilities=torch.tensor([[[0.8], [0.7]]]),
    )
    logits = torch.log(torch.tensor([[[0.8, 0.2], [0.3, 0.7]]]))

    confidence = PositionContrastiveConfidence().score(
        CleanTokenDistribution((logits,), layout),
        proposal,
        state,
    )

    assert confidence[0, 1, 0] > confidence[0, 0, 0]
