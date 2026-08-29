"""Per-process CUDA allocator limits shared by training and inference."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import torch


@dataclass(frozen=True, slots=True)
class CudaProcessMemoryLimit:
    """Reserve VRAM headroom by bounding one process's caching allocator."""

    DEFAULT_MAXIMUM_FRACTION: ClassVar[float] = 0.85

    maximum_fraction: float = DEFAULT_MAXIMUM_FRACTION

    def __post_init__(self) -> None:
        if not math.isfinite(self.maximum_fraction) or not 0 < self.maximum_fraction <= 1:
            raise ValueError("maximum CUDA memory fraction must be finite and in (0, 1]")

    @classmethod
    def from_optimization_parameters(
        cls,
        parameters: Mapping[str, object],
    ) -> CudaProcessMemoryLimit:
        value = parameters.get("maximum_vram_fraction", cls.DEFAULT_MAXIMUM_FRACTION)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError("maximum_vram_fraction must be numeric")
        return cls(maximum_fraction=float(value))

    def apply(self, device: torch.device) -> None:
        """Apply the limit to a CUDA device; CPU execution needs no allocator guard."""

        if device.type != "cuda":
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA memory limit requires torch.cuda.is_available()")
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(self.maximum_fraction, device_index)
