from fractions import Fraction

import pytest
import torch

from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CleanTokenDistribution,
    CodebookRole,
    CodebookSpec,
    DenoisingProblem,
    SpeechTokenLayout,
    TokenPositionMask,
)


def semantic_layout(codebook_count: int = 1) -> SpeechTokenLayout:
    codebooks = tuple(
        CodebookSpec(
            name=f"codebook_{index}",
            role=CodebookRole.SEMANTIC if index == 0 else CodebookRole.RESIDUAL,
            vocabulary_size=8 + index,
            mask_token_id=100 + index,
        )
        for index in range(codebook_count)
    )
    return SpeechTokenLayout(codebooks=codebooks, frame_rate_hz=Fraction(25, 1))


def test_layout_represents_cosyvoice_and_qwen_codebook_axes() -> None:
    assert semantic_layout(1).codebook_count == 1
    assert semantic_layout(16).codebook_count == 16
    assert semantic_layout(16).semantic_codebook_indices == (0,)


def test_mask_token_cannot_collide_with_clean_vocabulary() -> None:
    with pytest.raises(ValueError, match="outside"):
        CodebookSpec(
            name="semantic",
            role=CodebookRole.SEMANTIC,
            vocabulary_size=8,
            mask_token_id=7,
        )


def test_clean_lattice_validates_only_unpadded_token_ids() -> None:
    layout = semantic_layout()
    lattice = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[1], [2], [-999]]]),
        valid_positions=torch.tensor([[True, True, False]]),
        layout=layout,
    )

    assert lattice.maximum_frame_count == 3

    with pytest.raises(ValueError, match="outside"):
        CleanSpeechTokenLattice(
            tokens=torch.tensor([[[1], [99], [0]]]),
            valid_positions=torch.tensor([[True, True, False]]),
            layout=layout,
        )


def test_corrupted_lattice_commits_only_unknown_positions() -> None:
    layout = semantic_layout()
    clean = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[1], [2], [3]]]),
        valid_positions=torch.ones(1, 3, dtype=torch.bool),
        layout=layout,
    )
    unknown = TokenPositionMask(torch.tensor([[[False], [True], [True]]]))
    corrupted = clean.corrupt(unknown)

    assert corrupted.tokens.tolist() == [[[1], [100], [100]]]
    next_lattice = corrupted.commit(
        proposed_tokens=torch.tensor([[[7], [4], [5]]]),
        positions_to_commit=TokenPositionMask(torch.tensor([[[False], [True], [False]]])),
    )

    assert next_lattice.tokens.tolist() == [[[1], [4], [100]]]
    assert next_lattice.unknown_positions.tolist() == [[[False], [False], [True]]]
    with pytest.raises(ValueError, match="currently unknown"):
        next_lattice.commit(
            torch.tensor([[[7], [4], [5]]]),
            TokenPositionMask(torch.tensor([[[True], [False], [False]]])),
        )


def test_denoising_problem_requires_an_exact_position_partition() -> None:
    layout = semantic_layout()
    clean = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[1], [2], [0]]]),
        valid_positions=torch.tensor([[True, True, False]]),
        layout=layout,
    )
    corruptible = TokenPositionMask(torch.tensor([[[False], [True], [False]]]))
    fixed = TokenPositionMask(torch.tensor([[[True], [False], [False]]]))

    problem = DenoisingProblem(clean, "conditioning", corruptible, fixed)
    assert problem.conditioning == "conditioning"

    with pytest.raises(ValueError, match="exactly partition"):
        DenoisingProblem(
            clean,
            "conditioning",
            corruptible,
            TokenPositionMask(torch.zeros_like(fixed.values)),
        )


def test_clean_distribution_supports_heterogeneous_vocabularies() -> None:
    layout = semantic_layout(16)
    distribution = CleanTokenDistribution(
        logits=tuple(torch.zeros(2, 3, codebook.vocabulary_size) for codebook in layout.codebooks),
        layout=layout,
    )

    assert distribution.batch_size == 2
    assert len(distribution.logits) == 16
