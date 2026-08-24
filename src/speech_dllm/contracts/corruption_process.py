"""Training-time forward-process contract."""

from __future__ import annotations

from typing import Protocol, TypeVar

from torch import Generator, Tensor

from speech_dllm.domain.denoising import DenoisingProblem, DenoisingState

ConditioningT = TypeVar("ConditioningT")


class CorruptionProcess(Protocol[ConditioningT]):
    """Sample a noisy denoising state from a clean training problem."""

    def corrupt(
        self,
        problem: DenoisingProblem[ConditioningT],
        noise_levels: Tensor,
        *,
        generator: Generator | None = None,
    ) -> DenoisingState: ...
