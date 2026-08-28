"""Mask-geometry contract for discrete diffusion forward processes."""

from __future__ import annotations

from typing import Protocol

from torch import Generator, Tensor

from speech_dllm.domain.corruption import CorruptionMaskSelection
from speech_dllm.domain.token_position_mask import TokenPositionMask


class CorruptionMasking(Protocol):
    """Select unknown tokens from the positions eligible for corruption."""

    def select(
        self,
        corruptible_positions: TokenPositionMask,
        noise_levels: Tensor,
        *,
        generator: Generator | None = None,
    ) -> CorruptionMaskSelection: ...
