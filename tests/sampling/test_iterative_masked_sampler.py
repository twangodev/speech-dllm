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
from speech_dllm.sampling import (
    IterativeMaskedSampler,
    LinearRevealSchedule,
    NucleusTokenProposal,
    TimeShiftedRevealSchedule,
)


class TargetKnowingDenoiser:
    def __init__(self, target: CleanSpeechTokenLattice) -> None:
        self.target = target
        self.unknown_counts: list[int] = []

    def predict_clean_tokens(
        self,
        state: DenoisingState,
        conditioning: object,
    ) -> CleanTokenDistribution:
        self.unknown_counts.append(int(state.noisy_tokens.unknown_positions.sum().item()))
        logits = torch.full(
            (*self.target.tokens.shape[:2], self.target.layout.codebooks[0].vocabulary_size),
            -100.0,
        )
        logits.scatter_(-1, self.target.tokens, 100.0)
        return CleanTokenDistribution((logits,), self.target.layout)


def make_fully_masked_state() -> tuple[CleanSpeechTokenLattice, DenoisingState]:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 8, mask_token_id=9),),
        frame_rate_hz=Fraction(25, 1),
    )
    target = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[1], [2], [3], [4]]]),
        valid_positions=torch.ones(1, 4, dtype=torch.bool),
        layout=layout,
    )
    noisy = target.corrupt(TokenPositionMask(torch.ones_like(target.tokens, dtype=torch.bool)))
    return target, DenoisingState(noisy, torch.ones(1))


def test_time_shifted_schedule_defers_decisions_and_finishes_at_one() -> None:
    shifted = TimeShiftedRevealSchedule()
    linear = LinearRevealSchedule()

    assert shifted.shift == 0.3
    assert shifted.revealed_fraction(1, 4) < linear.revealed_fraction(1, 4)
    assert shifted.revealed_fraction(4, 4) == 1.0


def test_nucleus_proposal_respects_the_top_k_candidate_cap() -> None:
    _, state = make_fully_masked_state()
    logits = torch.zeros(1, 4, 8)
    logits[..., 0] = 1.0
    prediction = CleanTokenDistribution((logits,), state.noisy_tokens.layout)

    proposal = NucleusTokenProposal(top_p=1.0, top_k=1).propose(
        prediction,
        state,
        generator=torch.Generator().manual_seed(4),
    )

    assert torch.all(proposal.token_ids == 0)


def test_time_shifted_sampler_uses_paper_floor_counts() -> None:
    target, initial_state = make_fully_masked_state()
    denoiser = TargetKnowingDenoiser(target)

    result = IterativeMaskedSampler[object](
        maximum_steps=4,
        reveal_schedule=TimeShiftedRevealSchedule(),
    ).sample(
        denoiser,
        initial_state,
        conditioning=None,
        generator=torch.Generator().manual_seed(4),
        record_trace=True,
    )

    assert denoiser.unknown_counts == [4, 4, 4, 3]
    assert result.trace is not None
    assert [step.unknown_after.item() for step in result.trace.steps] == [4, 4, 3, 0]


def test_sampler_monotonically_commits_and_records_complete_trace() -> None:
    target, initial_state = make_fully_masked_state()
    denoiser = TargetKnowingDenoiser(target)
    sampler = IterativeMaskedSampler[object](maximum_steps=4)

    result = sampler.sample(
        denoiser,
        initial_state,
        conditioning=None,
        generator=torch.Generator().manual_seed(4),
        record_trace=True,
    )

    assert torch.equal(result.tokens.tokens, target.tokens)
    assert denoiser.unknown_counts == [4, 3, 2, 1]
    assert result.trace is not None
    assert [step.unknown_after.item() for step in result.trace.steps] == [3, 2, 1, 0]
    assert sum(int(step.committed_positions.sum().item()) for step in result.trace.steps) == 4


def test_sampler_returns_an_already_complete_lattice_without_model_calls() -> None:
    target, _ = make_fully_masked_state()
    state = DenoisingState(
        target.corrupt(TokenPositionMask(torch.zeros_like(target.tokens, dtype=torch.bool))),
        torch.zeros(1),
    )
    denoiser = TargetKnowingDenoiser(target)

    result = IterativeMaskedSampler[object](maximum_steps=4).sample(
        denoiser,
        state,
        conditioning=None,
        record_trace=True,
    )

    assert torch.equal(result.tokens.tokens, target.tokens)
    assert denoiser.unknown_counts == []
    assert result.trace is not None and result.trace.steps == ()
