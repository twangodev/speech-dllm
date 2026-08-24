"""Shape-safe position selections over a speech-token lattice."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from speech_dllm.domain.tensor_types import FramePositionTensor, TokenPositionTensor


@dataclass(frozen=True, slots=True)
class TokenPositionMask:
    """A boolean selection shaped ``[batch, time, codebook]``."""

    values: TokenPositionTensor

    def __post_init__(self) -> None:
        if self.values.dtype is not torch.bool:
            raise TypeError("TokenPositionMask.values must have dtype torch.bool")
        if self.values.ndim != 3:
            raise ValueError("TokenPositionMask.values must have shape [batch, time, codebook]")

    @classmethod
    def from_time_mask(
        cls,
        time_mask: FramePositionTensor,
        codebook_count: int,
    ) -> TokenPositionMask:
        """Broadcast a ``[batch, time]`` selection across all codebooks."""

        if time_mask.dtype is not torch.bool or time_mask.ndim != 2:
            raise ValueError("time_mask must be a boolean tensor shaped [batch, time]")
        if codebook_count <= 0:
            raise ValueError("codebook_count must be positive")
        return cls(time_mask.unsqueeze(-1).expand(*time_mask.shape, codebook_count))

    @property
    def shape(self) -> torch.Size:
        return self.values.shape

    def count(self) -> torch.Tensor:
        """Count selected positions independently for each batch item."""

        return self.values.flatten(start_dim=1).sum(dim=1)

    def is_disjoint_from(self, other: TokenPositionMask) -> bool:
        self._require_compatible(other)
        return not bool(torch.any(self.values & other.values).item())

    def union(self, other: TokenPositionMask) -> TokenPositionMask:
        self._require_compatible(other)
        return TokenPositionMask(self.values | other.values)

    def intersection(self, other: TokenPositionMask) -> TokenPositionMask:
        self._require_compatible(other)
        return TokenPositionMask(self.values & other.values)

    def _require_compatible(self, other: TokenPositionMask) -> None:
        if self.shape != other.shape:
            raise ValueError(f"Position-mask shapes differ: {self.shape} != {other.shape}")
        if self.values.device != other.values.device:
            raise ValueError("Position masks must be on the same device")
