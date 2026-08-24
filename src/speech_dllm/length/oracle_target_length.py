from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class OracleTargetLength:
    """Uses reference codec lengths to isolate denoising from duration estimation."""

    def estimate(self, reference_lengths: Tensor) -> Tensor:
        if reference_lengths.ndim != 1:
            raise ValueError("reference_lengths must be rank-one")
        if reference_lengths.dtype not in (torch.int32, torch.int64):
            raise TypeError("reference_lengths must use an integer dtype")
        if torch.any(reference_lengths < 1):
            raise ValueError("every target must contain at least one codec frame")
        return reference_lengths.clone()
