"""Independent absorbing-mask corruption over eligible speech-token positions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

import torch
from torch import Generator, Tensor

from speech_dllm.domain.denoising import DenoisingProblem, DenoisingState
from speech_dllm.domain.token_position_mask import TokenPositionMask

ConditioningT = TypeVar("ConditioningT")


@dataclass(frozen=True, slots=True)
class AbsorbingMaskCorruption:
    """Mask each corruptible token independently with probability ``t``."""

    ensure_mask_per_nonempty_example: bool = True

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

        random_values = torch.rand(
            problem.corruptible_positions.shape,
            device=clean.tokens.device,
            dtype=noise_levels.dtype,
            generator=generator,
        )
        mask_probabilities = noise_levels[:, None, None]
        unknown = problem.corruptible_positions.values & (random_values < mask_probabilities)

        if self.ensure_mask_per_nonempty_example:
            unknown = self._ensure_masked_position(
                unknown,
                problem.corruptible_positions.values,
                noise_levels,
                generator,
            )

        return DenoisingState(
            noisy_tokens=clean.corrupt(TokenPositionMask(unknown)),
            noise_levels=noise_levels,
            iteration=0,
        )

    @staticmethod
    def _ensure_masked_position(
        unknown: Tensor,
        eligible: Tensor,
        noise_levels: Tensor,
        generator: Generator | None,
    ) -> Tensor:
        unknown = unknown.clone()
        for batch_index in range(unknown.shape[0]):
            if noise_levels[batch_index].item() == 0 or bool(unknown[batch_index].any().item()):
                continue
            candidates = torch.nonzero(
                eligible[batch_index].flatten(),
                as_tuple=False,
            ).flatten()
            if candidates.numel() == 0:
                continue
            selected_offset = torch.randint(
                candidates.numel(),
                size=(),
                device=candidates.device,
                generator=generator,
            )
            unknown[batch_index].view(-1)[candidates[selected_offset]] = True
        return unknown
