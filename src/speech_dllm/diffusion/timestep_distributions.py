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


@dataclass(frozen=True, slots=True)
class StratifiedUniformNoiseLevelDistribution:
    """Cover every equal-width noise interval once while preserving uniform marginals."""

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
        strata = torch.randperm(batch_size, device=device, generator=generator)
        within_stratum = torch.rand(
            batch_size,
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        unit_samples = (strata.to(dtype=torch.float32) + within_stratum) / batch_size
        return self.minimum + unit_samples * (self.maximum - self.minimum)
