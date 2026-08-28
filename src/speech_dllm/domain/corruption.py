"""Corruption selections with per-example geometry provenance."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from speech_dllm.domain.token_position_mask import TokenPositionMask


@dataclass(frozen=True, slots=True)
class CorruptionMaskSelection:
    """Selected token positions and the geometry used for each batch item."""

    positions: TokenPositionMask
    group_indices: Tensor
    group_names: tuple[str, ...]

    def __post_init__(self) -> None:
        batch_size = self.positions.shape[0]
        if self.group_indices.dtype is not torch.int64:
            raise TypeError("corruption group indices must use torch.int64")
        if self.group_indices.shape != (batch_size,):
            raise ValueError("corruption group indices must contain one value per example")
        if self.group_indices.device != self.positions.values.device:
            raise ValueError("corruption group indices and positions must share a device")
        if not self.group_names or any(not name for name in self.group_names):
            raise ValueError("corruption group names must be non-empty")
        if len(self.group_names) != len(set(self.group_names)):
            raise ValueError("corruption group names must be unique")
        if bool(
            torch.any(
                (self.group_indices < 0) | (self.group_indices >= len(self.group_names))
            ).item()
        ):
            raise ValueError("corruption group indices reference an unknown group")

    @classmethod
    def single_group(
        cls,
        positions: TokenPositionMask,
        group_name: str,
    ) -> CorruptionMaskSelection:
        return cls(
            positions=positions,
            group_indices=torch.zeros(
                positions.shape[0],
                dtype=torch.int64,
                device=positions.values.device,
            ),
            group_names=(group_name,),
        )
