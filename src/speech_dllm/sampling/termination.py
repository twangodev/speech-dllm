"""Termination policies for iterative token denoising."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from speech_dllm.domain.denoising import DenoisingState


class SamplingTermination(Protocol):
    def should_stop(
        self,
        state: DenoisingState,
        completed_steps: int,
        maximum_steps: int,
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class AllTokensKnownOrMaximumSteps:
    """Stop on completion, with the step budget as a hard safety bound."""

    def should_stop(
        self,
        state: DenoisingState,
        completed_steps: int,
        maximum_steps: int,
    ) -> bool:
        return state.noisy_tokens.is_complete or completed_steps >= maximum_steps
