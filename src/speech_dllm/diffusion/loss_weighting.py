"""Independent weighting choices for masked denoising losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor


class NoiseLevelLossWeighting(Protocol):
    """Map normalized noise levels to non-negative per-example weights."""

    def weights(self, noise_levels: Tensor) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class UniformLossWeighting:
    """Assign the same weight to every noise level."""

    def weights(self, noise_levels: Tensor) -> Tensor:
        _validate_noise_levels(noise_levels)
        return torch.ones_like(noise_levels)


@dataclass(frozen=True, slots=True)
class InverseNoiseLevelWeighting:
    """Implement the ``1/t`` weighting used by DELTA-TTS and LLaDA-TTS."""

    minimum_noise_level: float = 1.0e-5

    def __post_init__(self) -> None:
        if not 0 < self.minimum_noise_level <= 1:
            raise ValueError("minimum_noise_level must lie in (0, 1]")

    def weights(self, noise_levels: Tensor) -> Tensor:
        _validate_noise_levels(noise_levels)
        return noise_levels.clamp_min(self.minimum_noise_level).reciprocal()


def _validate_noise_levels(noise_levels: Tensor) -> None:
    if not noise_levels.is_floating_point() or noise_levels.ndim != 1:
        raise ValueError("noise_levels must be floating point with shape [batch]")
    if bool(torch.any(~torch.isfinite(noise_levels)).item()):
        raise ValueError("noise_levels must be finite")
    if bool(torch.any((noise_levels < 0) | (noise_levels > 1)).item()):
        raise ValueError("noise_levels must lie in [0, 1]")
