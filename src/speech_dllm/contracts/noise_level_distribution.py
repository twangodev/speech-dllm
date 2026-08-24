"""Contract for sampling continuous diffusion noise levels."""

from __future__ import annotations

from typing import Protocol

from torch import Generator, Tensor, device


class NoiseLevelDistribution(Protocol):
    """Sample one normalized noise level for each batch item."""

    def sample(
        self,
        batch_size: int,
        *,
        device: device | str,
        generator: Generator | None = None,
    ) -> Tensor: ...
