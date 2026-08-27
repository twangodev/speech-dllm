"""Composable iterative masked-token sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, TypeVar

import torch
from torch import Generator

from speech_dllm.contracts.speech_denoiser import SpeechDenoiser
from speech_dllm.domain.denoising import DenoisingState
from speech_dllm.domain.sampling_trace import (
    SamplingResult,
    SamplingStepTrace,
    SamplingTrace,
)
from speech_dllm.sampling.denoising_transition import (
    DenoisingTransition,
    HighestConfidenceTokenTransition,
)
from speech_dllm.sampling.reveal_schedule import LinearRevealSchedule, RevealSchedule
from speech_dllm.sampling.termination import (
    AllTokensKnownOrMaximumSteps,
    SamplingTermination,
)
from speech_dllm.sampling.token_confidence import (
    SampledTokenProbabilityConfidence,
    TokenConfidence,
)
from speech_dllm.sampling.token_proposal import CategoricalTokenProposal, TokenProposal

ConditioningT = TypeVar("ConditioningT")


@dataclass(frozen=True, slots=True)
class IterativeMaskedSampler(Generic[ConditioningT]):
    """Denoise unknown positions through independently replaceable policies."""

    maximum_steps: int
    proposal: TokenProposal = field(default_factory=CategoricalTokenProposal)
    confidence: TokenConfidence = field(default_factory=SampledTokenProbabilityConfidence)
    reveal_schedule: RevealSchedule = field(default_factory=LinearRevealSchedule)
    transition: DenoisingTransition = field(default_factory=HighestConfidenceTokenTransition)
    termination: SamplingTermination = field(default_factory=AllTokensKnownOrMaximumSteps)

    def __post_init__(self) -> None:
        if self.maximum_steps <= 0:
            raise ValueError("maximum_steps must be positive")

    @torch.inference_mode()
    def sample(
        self,
        denoiser: SpeechDenoiser[ConditioningT],
        initial_state: DenoisingState,
        conditioning: ConditioningT,
        *,
        generator: Generator | None = None,
        record_trace: bool = False,
    ) -> SamplingResult:
        state = initial_state
        initial_unknown_counts = state.noisy_tokens.unknown_positions.flatten(start_dim=1).sum(
            dim=1
        )
        trace_steps: list[SamplingStepTrace] = []

        if state.noisy_tokens.is_complete:
            return SamplingResult(
                tokens=state.noisy_tokens.require_complete(),
                trace=SamplingTrace(()) if record_trace else None,
            )

        for completed_steps in range(1, self.maximum_steps + 1):
            unknown_before = state.noisy_tokens.unknown_positions.flatten(start_dim=1).sum(dim=1)
            prediction = denoiser.predict_clean_tokens(state, conditioning)
            proposal = self.proposal.propose(prediction, state, generator=generator)
            confidence = self.confidence.score(prediction, proposal, state)
            revealed_fraction = self.reveal_schedule.revealed_fraction(
                completed_steps,
                self.maximum_steps,
            )
            transition = self.transition.apply(
                state,
                proposal,
                confidence,
                initial_unknown_counts,
                revealed_fraction,
            )
            state = transition.state

            if record_trace:
                trace_steps.append(
                    SamplingStepTrace(
                        iteration=state.iteration,
                        unknown_before=unknown_before.detach().cpu(),
                        unknown_after=state.noisy_tokens.unknown_positions.flatten(start_dim=1)
                        .sum(dim=1)
                        .detach()
                        .cpu(),
                        committed_positions=transition.committed_positions.values.detach().cpu(),
                        confidence=confidence.detach().cpu(),
                        tokens_after=state.noisy_tokens.tokens.detach().cpu(),
                        noise_levels_after=state.noise_levels.detach().cpu(),
                    )
                )

            if self.termination.should_stop(state, completed_steps, self.maximum_steps):
                break

        if not state.noisy_tokens.is_complete:
            remaining = int(state.noisy_tokens.unknown_positions.sum().item())
            raise RuntimeError(
                f"Sampling stopped with {remaining} unknown positions after "
                f"{self.maximum_steps} steps"
            )

        return SamplingResult(
            tokens=state.noisy_tokens.require_complete(),
            trace=SamplingTrace(tuple(trace_steps)) if record_trace else None,
        )
