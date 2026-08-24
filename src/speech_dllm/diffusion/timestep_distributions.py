"""Noise-level distributions for discrete absorbing-mask diffusion."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Generator, Tensor, device


@dataclass(frozen=True, slots=True)
class UniformNoiseLevelDistribution:
    """Sample noise levels uniformly from a configurable half-open interval."""

    minimum: float = 1.0e-5
    maximum: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.minimum < self.maximum <= 1:
            raise ValueError("Noise-level bounds must satisfy 0 <= minimum < maximum <= 1")

    def sample(
        self,
        batch_size: int,
        *,
        device: device | str,
        generator: Generator | None = None,
    ) -> Tensor:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        unit_samples = torch.rand(
            batch_size,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        return self.minimum + unit_samples * (self.maximum - self.minimum)
