"""Absorbing-mask corruption over eligible speech-token positions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeVar

import torch
from torch import Generator, Tensor

from speech_dllm.contracts.corruption_masking import CorruptionMasking
from speech_dllm.diffusion.corruption_masking import IndependentTokenMasking
from speech_dllm.domain.denoising import DenoisingProblem, DenoisingState

ConditioningT = TypeVar("ConditioningT")


@dataclass(frozen=True, slots=True)
class AbsorbingMaskCorruption:
    """Replace positions selected by a configurable mask geometry."""

    masking: CorruptionMasking = field(default_factory=IndependentTokenMasking)

    def corrupt(
        self,
        problem: DenoisingProblem[ConditioningT],
        noise_levels: Tensor,
        *,
        generator: Generator | None = None,
    ) -> DenoisingState:
        clean = problem.clean_tokens
        if not noise_levels.is_floating_point() or noise_levels.ndim != 1:
            raise ValueError("noise_levels must be floating point with shape [batch]")
        if noise_levels.shape[0] != clean.batch_size:
            raise ValueError("noise_levels must contain one value per batch item")
        if noise_levels.device != clean.tokens.device:
            raise ValueError("noise_levels and clean tokens must share a device")
        if bool(torch.any(~torch.isfinite(noise_levels)).item()):
            raise ValueError("noise_levels must be finite")
        if bool(torch.any((noise_levels < 0) | (noise_levels > 1)).item()):
            raise ValueError("noise_levels must lie in [0, 1]")

        selection = self.masking.select(
            problem.corruptible_positions,
            noise_levels,
            generator=generator,
        )

        return DenoisingState(
            noisy_tokens=clean.corrupt(selection.positions),
            noise_levels=noise_levels,
            iteration=0,
            corruption_group_indices=selection.group_indices,
            corruption_group_names=selection.group_names,
        )
