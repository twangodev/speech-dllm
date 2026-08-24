"""Masked clean-token prediction objectives for discrete diffusion."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import torch
import torch.nn.functional as functional
from torch import Tensor

from speech_dllm.diffusion.loss_weighting import (
    InverseNoiseLevelWeighting,
    NoiseLevelLossWeighting,
)
from speech_dllm.domain.denoising import CleanTokenDistribution, DenoisingLoss
from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice
from speech_dllm.domain.token_position_mask import TokenPositionMask


class MaskedTokenReduction(str, Enum):
    """How selected token losses are normalized."""

    MEAN_OVER_SELECTED_TOKENS = "mean_over_selected_tokens"
    MEAN_OF_PER_EXAMPLE_SUMS = "mean_of_per_example_sums"


@dataclass(frozen=True, slots=True)
class MaskedCleanTokenCrossEntropy:
    """Cross entropy evaluated only at positions selected by corruption."""

    weighting: NoiseLevelLossWeighting = field(default_factory=InverseNoiseLevelWeighting)
    reduction: MaskedTokenReduction = MaskedTokenReduction.MEAN_OF_PER_EXAMPLE_SUMS

    def compute_loss(
        self,
        prediction: CleanTokenDistribution,
        target: CleanSpeechTokenLattice,
        prediction_positions: TokenPositionMask,
        noise_levels: Tensor,
    ) -> DenoisingLoss:
        self._validate_inputs(prediction, target, prediction_positions, noise_levels)
        selected_token_count = int(prediction_positions.values.sum().item())
        if selected_token_count == 0:
            raise ValueError("Denoising loss requires at least one selected token")

        example_weights = self.weighting.weights(noise_levels)
        per_codebook_losses: list[Tensor] = []
        codebook_numerators: list[Tensor] = []

        for codebook_index, logits in enumerate(prediction.logits):
            safe_targets = torch.where(
                target.valid_positions,
                target.tokens[..., codebook_index],
                0,
            ).long()
            token_losses = functional.cross_entropy(
                logits.transpose(1, 2),
                safe_targets,
                reduction="none",
            )
            selected = prediction_positions.values[..., codebook_index]
            weighted = token_losses * example_weights[:, None]
            per_codebook_losses.append(self._reduce(weighted, selected))
            codebook_numerators.append(weighted.masked_select(selected).sum())

        if self.reduction is MaskedTokenReduction.MEAN_OVER_SELECTED_TOKENS:
            total = torch.stack(codebook_numerators).sum() / selected_token_count
        else:
            example_sums = torch.zeros_like(noise_levels)
            for codebook_index, logits in enumerate(prediction.logits):
                safe_targets = torch.where(
                    target.valid_positions,
                    target.tokens[..., codebook_index],
                    0,
                ).long()
                token_losses = functional.cross_entropy(
                    logits.transpose(1, 2),
                    safe_targets,
                    reduction="none",
                )
                selected = prediction_positions.values[..., codebook_index]
                example_sums = example_sums + (
                    token_losses * selected * example_weights[:, None]
                ).sum(dim=1)
            total = example_sums.mean()

        return DenoisingLoss(
            loss=total,
            selected_token_count=selected_token_count,
            per_codebook_loss=tuple(per_codebook_losses),
        )

    def _reduce(self, weighted_losses: Tensor, selected: Tensor) -> Tensor:
        selected_count = int(selected.sum().item())
        if selected_count == 0:
            return weighted_losses.sum() * 0
        if self.reduction is MaskedTokenReduction.MEAN_OVER_SELECTED_TOKENS:
            return weighted_losses.masked_select(selected).mean()
        return (weighted_losses * selected).sum(dim=1).mean()

    @staticmethod
    def _validate_inputs(
        prediction: CleanTokenDistribution,
        target: CleanSpeechTokenLattice,
        prediction_positions: TokenPositionMask,
        noise_levels: Tensor,
    ) -> None:
        if prediction.layout != target.layout:
            raise ValueError("Prediction and target token layouts differ")
        if prediction.batch_size != target.batch_size:
            raise ValueError("Prediction and target batch sizes differ")
        if prediction.maximum_frame_count != target.maximum_frame_count:
            raise ValueError("Prediction and target time axes differ")
        if prediction_positions.shape != target.tokens.shape:
            raise ValueError("prediction_positions must match target tokens")
        if prediction_positions.values.device != target.tokens.device:
            raise ValueError("prediction_positions and target tokens must share a device")
        if noise_levels.shape != (target.batch_size,):
            raise ValueError("noise_levels must contain one value per batch item")
        if noise_levels.device != target.tokens.device:
            raise ValueError("noise_levels and target tokens must share a device")
        if any(logits.device != target.tokens.device for logits in prediction.logits):
            raise ValueError("Prediction and target tensors must share a device")
        if bool(
            torch.any(prediction_positions.values & ~target.valid_token_positions.values).item()
        ):
            raise ValueError("Padded positions cannot contribute to denoising loss")
