"""Optimization-objective contract."""

from __future__ import annotations

from typing import Protocol

from torch import Tensor

from speech_dllm.domain.denoising import CleanTokenDistribution, DenoisingLoss
from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice
from speech_dllm.domain.token_position_mask import TokenPositionMask


class DenoisingObjective(Protocol):
    """Turn clean-token predictions into one optimization loss."""

    def compute_loss(
        self,
        prediction: CleanTokenDistribution,
        target: CleanSpeechTokenLattice,
        prediction_positions: TokenPositionMask,
        noise_levels: Tensor,
    ) -> DenoisingLoss: ...
