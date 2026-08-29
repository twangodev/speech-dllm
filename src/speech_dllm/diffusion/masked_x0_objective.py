"""Masked clean-token prediction objectives for discrete diffusion."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import torch
import torch.nn.functional as functional
from torch import Tensor

from speech_dllm.diffusion.loss_weighting import (
    InverseNoiseLevelWeighting,
    NoiseLevelLossWeighting,
)
from speech_dllm.diffusion.predicted_token_runs import select_wrong_predicted_token_runs
from speech_dllm.diffusion.transition_loss_weighting import (
    SemanticTransitionLossWeighting,
    semantic_transition_partition,
)
from speech_dllm.domain.denoising import (
    CleanTokenDistribution,
    DenoisingLoss,
    DenoisingLossDiagnostic,
)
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
        return _compute_masked_cross_entropy(
            prediction,
            target,
            prediction_positions,
            noise_levels,
            weighting=self.weighting,
            reduction=self.reduction,
        )


@dataclass(frozen=True, slots=True)
class SemanticTransitionWeightedMaskedCleanTokenCrossEntropy:
    """Masked clean-token CE rebalanced toward true semantic boundaries."""

    transition_weighting: SemanticTransitionLossWeighting
    weighting: NoiseLevelLossWeighting = field(default_factory=InverseNoiseLevelWeighting)
    reduction: MaskedTokenReduction = MaskedTokenReduction.MEAN_OF_PER_EXAMPLE_SUMS

    def compute_loss(
        self,
        prediction: CleanTokenDistribution,
        target: CleanSpeechTokenLattice,
        prediction_positions: TokenPositionMask,
        noise_levels: Tensor,
    ) -> DenoisingLoss:
        transition_weights = self.transition_weighting.weights(
            target,
            prediction_positions,
            dtype=noise_levels.dtype,
        )
        transition_count = int(transition_weights.transition_positions.values.sum().item())
        steady_count = int(transition_weights.steady_positions.values.sum().item())
        semantic_selected_count = transition_count + steady_count
        selected_fraction = (
            transition_count / semantic_selected_count if semantic_selected_count else 0
        )
        return _compute_masked_cross_entropy(
            prediction,
            target,
            prediction_positions,
            noise_levels,
            weighting=self.weighting,
            reduction=self.reduction,
            token_loss_multipliers=transition_weights.multipliers,
            diagnostic_position_groups=(
                (
                    "semantic_transition/mean_cross_entropy",
                    transition_weights.transition_positions,
                ),
                (
                    "semantic_steady/mean_cross_entropy",
                    transition_weights.steady_positions,
                ),
            ),
            diagnostics=(
                DenoisingLossDiagnostic(
                    name="semantic_transition/selected_fraction",
                    value=noise_levels.new_tensor(selected_fraction),
                ),
            ),
        )


@dataclass(frozen=True, slots=True)
class SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy:
    """Full masked-token CE plus a margin against repeating the prior clean token."""

    auxiliary_weight: float
    margin: float
    weighting: NoiseLevelLossWeighting = field(default_factory=InverseNoiseLevelWeighting)
    reduction: MaskedTokenReduction = MaskedTokenReduction.MEAN_OF_PER_EXAMPLE_SUMS

    def __post_init__(self) -> None:
        if not math.isfinite(self.auxiliary_weight) or self.auxiliary_weight <= 0:
            raise ValueError("auxiliary_weight must be finite and positive")
        if not math.isfinite(self.margin) or self.margin <= 0:
            raise ValueError("margin must be finite and positive")

    def compute_loss(
        self,
        prediction: CleanTokenDistribution,
        target: CleanSpeechTokenLattice,
        prediction_positions: TokenPositionMask,
        noise_levels: Tensor,
    ) -> DenoisingLoss:
        base = _compute_masked_cross_entropy(
            prediction,
            target,
            prediction_positions,
            noise_levels,
            weighting=self.weighting,
            reduction=self.reduction,
        )
        contrastive = _compute_semantic_transition_contrastive_loss(
            prediction,
            target,
            prediction_positions,
            noise_levels,
            weighting=self.weighting,
            reduction=self.reduction,
            margin=self.margin,
        )
        return _combine_base_and_contrastive_loss(
            base,
            contrastive,
            auxiliary_weight=self.auxiliary_weight,
            weighted_auxiliary_diagnostic=(
                "semantic_transition_contrastive/weighted_auxiliary_loss"
            ),
        )


@dataclass(frozen=True, slots=True)
class PredictedRunContrastiveMaskedCleanTokenCrossEntropy:
    """Full masked-token CE plus sparse hard negatives from wrong predicted runs."""

    auxiliary_weight: float
    margin: float
    minimum_run_length: int
    weighting: NoiseLevelLossWeighting = field(default_factory=InverseNoiseLevelWeighting)
    reduction: MaskedTokenReduction = MaskedTokenReduction.MEAN_OF_PER_EXAMPLE_SUMS

    def __post_init__(self) -> None:
        if not math.isfinite(self.auxiliary_weight) or self.auxiliary_weight <= 0:
            raise ValueError("auxiliary_weight must be finite and positive")
        if not math.isfinite(self.margin) or self.margin <= 0:
            raise ValueError("margin must be finite and positive")
        if (
            isinstance(self.minimum_run_length, bool)
            or not isinstance(self.minimum_run_length, int)
            or self.minimum_run_length < 2
        ):
            raise ValueError("minimum_run_length must be an integer of at least two")

    def compute_loss(
        self,
        prediction: CleanTokenDistribution,
        target: CleanSpeechTokenLattice,
        prediction_positions: TokenPositionMask,
        noise_levels: Tensor,
    ) -> DenoisingLoss:
        base = _compute_masked_cross_entropy(
            prediction,
            target,
            prediction_positions,
            noise_levels,
            weighting=self.weighting,
            reduction=self.reduction,
        )
        selection = select_wrong_predicted_token_runs(
            prediction,
            target,
            prediction_positions,
            minimum_run_length=self.minimum_run_length,
        )
        selected_run_count = int(selection.positions.values.sum().item())
        semantic_selected_count = int(
            prediction_positions.values[..., target.layout.semantic_codebook_indices].sum().item()
        )
        contrastive = _compute_contrastive_margin_loss(
            prediction,
            target,
            prediction_positions,
            noise_levels,
            contrastive_positions=selection.positions,
            negative_token_ids=selection.negative_token_ids,
            weighting=self.weighting,
            reduction=self.reduction,
            margin=self.margin,
            diagnostic_prefix="predicted_run_contrastive",
            negative_label="repeated",
            additional_diagnostics=(
                DenoisingLossDiagnostic(
                    name="predicted_run/selected_fraction",
                    value=noise_levels.new_tensor(
                        selected_run_count / semantic_selected_count
                        if semantic_selected_count
                        else 0
                    ),
                ),
            ),
        )
        return _combine_base_and_contrastive_loss(
            base,
            contrastive,
            auxiliary_weight=self.auxiliary_weight,
            weighted_auxiliary_diagnostic="predicted_run_contrastive/weighted_auxiliary_loss",
        )


@dataclass(frozen=True, slots=True)
class _ContrastiveMarginLoss:
    loss: Tensor
    per_codebook_loss: tuple[Tensor, ...]
    weighted_loss_per_example: Tensor
    loss_per_target_token_per_example: Tensor
    diagnostics: tuple[DenoisingLossDiagnostic, ...]


def _compute_semantic_transition_contrastive_loss(
    prediction: CleanTokenDistribution,
    target: CleanSpeechTokenLattice,
    prediction_positions: TokenPositionMask,
    noise_levels: Tensor,
    *,
    weighting: NoiseLevelLossWeighting,
    reduction: MaskedTokenReduction,
    margin: float,
) -> _ContrastiveMarginLoss:
    partition = semantic_transition_partition(target, prediction_positions)
    transition_count = int(partition.transition_positions.values.sum().item())
    steady_count = int(partition.steady_positions.values.sum().item())
    semantic_selected_count = transition_count + steady_count
    negative_token_ids = target.tokens.clone().long()
    for codebook_index in target.layout.semantic_codebook_indices:
        negative_token_ids[:, 1:, codebook_index] = target.tokens[:, :-1, codebook_index]
    return _compute_contrastive_margin_loss(
        prediction,
        target,
        prediction_positions,
        noise_levels,
        contrastive_positions=partition.transition_positions,
        negative_token_ids=negative_token_ids,
        weighting=weighting,
        reduction=reduction,
        margin=margin,
        diagnostic_prefix="semantic_transition_contrastive",
        negative_label="previous",
        additional_diagnostics=(
            DenoisingLossDiagnostic(
                name="semantic_transition/selected_fraction",
                value=noise_levels.new_tensor(
                    transition_count / semantic_selected_count if semantic_selected_count else 0
                ),
            ),
        ),
    )


def _compute_contrastive_margin_loss(
    prediction: CleanTokenDistribution,
    target: CleanSpeechTokenLattice,
    prediction_positions: TokenPositionMask,
    noise_levels: Tensor,
    *,
    contrastive_positions: TokenPositionMask,
    negative_token_ids: Tensor,
    weighting: NoiseLevelLossWeighting,
    reduction: MaskedTokenReduction,
    margin: float,
    diagnostic_prefix: str,
    negative_label: str,
    additional_diagnostics: tuple[DenoisingLossDiagnostic, ...] = (),
) -> _ContrastiveMarginLoss:
    _validate_inputs(prediction, target, prediction_positions, noise_levels)
    if contrastive_positions.shape != prediction_positions.shape:
        raise ValueError("contrastive positions must match prediction positions")
    if contrastive_positions.values.device != target.tokens.device:
        raise ValueError("contrastive positions and targets must share a device")
    if negative_token_ids.shape != target.tokens.shape:
        raise ValueError("negative token IDs must match target tokens")
    if negative_token_ids.device != target.tokens.device:
        raise ValueError("negative token IDs and targets must share a device")

    contrastive_count = int(contrastive_positions.values.sum().item())
    example_weights = weighting.weights(noise_levels)
    weighted_losses_per_example = torch.zeros_like(noise_levels)
    per_codebook_losses: list[Tensor] = []
    codebook_numerators: list[Tensor] = []
    margin_violation_sum = noise_levels.sum() * 0
    active_violation_count = 0
    negative_not_below_target_count = 0

    for codebook_index, logits in enumerate(prediction.logits):
        selected = prediction_positions.values[..., codebook_index]
        selected_contrastive = contrastive_positions.values[..., codebook_index]
        safe_targets = torch.where(
            target.valid_positions,
            target.tokens[..., codebook_index],
            0,
        ).long()
        safe_negative_ids = torch.where(
            target.valid_positions,
            negative_token_ids[..., codebook_index],
            0,
        ).long()
        target_logits = logits.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
        negative_logits = logits.gather(-1, safe_negative_ids.unsqueeze(-1)).squeeze(-1)
        margin_violations = functional.relu(
            logits.new_tensor(margin) + negative_logits - target_logits
        )
        margin_violation_sum = (
            margin_violation_sum + margin_violations.masked_select(selected_contrastive).sum()
        )
        active_violation_count += int(((margin_violations > 0) & selected_contrastive).sum().item())
        negative_not_below_target_count += int(
            ((negative_logits >= target_logits) & selected_contrastive).sum().item()
        )
        weighted = margin_violations * selected_contrastive * example_weights[:, None]
        per_codebook_losses.append(_reduce(weighted, selected, reduction))
        codebook_numerators.append(weighted.masked_select(selected).sum())
        weighted_losses_per_example = weighted_losses_per_example + weighted.sum(dim=1)

    selected_token_count = int(prediction_positions.values.sum().item())
    if reduction is MaskedTokenReduction.MEAN_OVER_SELECTED_TOKENS:
        numerator = torch.stack(codebook_numerators).sum()
        total = numerator / selected_token_count if selected_token_count else numerator
    else:
        total = weighted_losses_per_example.mean()
    target_token_counts = target.valid_token_positions.values.flatten(start_dim=1).sum(dim=1)
    loss_per_target_token_per_example = torch.where(
        target_token_counts > 0,
        weighted_losses_per_example / target_token_counts.clamp_min(1),
        torch.zeros_like(weighted_losses_per_example),
    )
    diagnostic_denominator = max(contrastive_count, 1)
    return _ContrastiveMarginLoss(
        loss=total,
        per_codebook_loss=tuple(per_codebook_losses),
        weighted_loss_per_example=weighted_losses_per_example,
        loss_per_target_token_per_example=loss_per_target_token_per_example,
        diagnostics=(
            *additional_diagnostics,
            DenoisingLossDiagnostic(
                name=f"{diagnostic_prefix}/mean_margin_violation",
                value=margin_violation_sum / diagnostic_denominator,
            ),
            DenoisingLossDiagnostic(
                name=f"{diagnostic_prefix}/active_fraction",
                value=noise_levels.new_tensor(active_violation_count / diagnostic_denominator),
            ),
            DenoisingLossDiagnostic(
                name=f"{diagnostic_prefix}/{negative_label}_not_below_target_fraction",
                value=noise_levels.new_tensor(
                    negative_not_below_target_count / diagnostic_denominator
                ),
            ),
        ),
    )


def _combine_base_and_contrastive_loss(
    base: DenoisingLoss,
    contrastive: _ContrastiveMarginLoss,
    *,
    auxiliary_weight: float,
    weighted_auxiliary_diagnostic: str,
) -> DenoisingLoss:
    auxiliary_scale = base.loss.new_tensor(auxiliary_weight)
    combined_loss_per_target_token = (
        base.loss_per_target_token_per_example
        + contrastive.loss_per_target_token_per_example * auxiliary_scale
    )
    return DenoisingLoss(
        loss=base.loss + contrastive.loss * auxiliary_scale,
        mean_loss_per_target_token=combined_loss_per_target_token.mean(),
        selected_token_count=base.selected_token_count,
        per_codebook_loss=tuple(
            base_loss + contrastive_loss * auxiliary_scale
            for base_loss, contrastive_loss in zip(
                base.per_codebook_loss,
                contrastive.per_codebook_loss,
                strict=True,
            )
        ),
        weighted_loss_per_example=(
            base.weighted_loss_per_example + contrastive.weighted_loss_per_example * auxiliary_scale
        ),
        loss_per_target_token_per_example=combined_loss_per_target_token,
        diagnostics=(
            *base.diagnostics,
            *contrastive.diagnostics,
            DenoisingLossDiagnostic(
                name=weighted_auxiliary_diagnostic,
                value=contrastive.loss * auxiliary_scale,
            ),
        ),
    )


def _compute_masked_cross_entropy(
    prediction: CleanTokenDistribution,
    target: CleanSpeechTokenLattice,
    prediction_positions: TokenPositionMask,
    noise_levels: Tensor,
    *,
    weighting: NoiseLevelLossWeighting,
    reduction: MaskedTokenReduction,
    token_loss_multipliers: Tensor | None = None,
    diagnostic_position_groups: tuple[tuple[str, TokenPositionMask], ...] = (),
    diagnostics: tuple[DenoisingLossDiagnostic, ...] = (),
) -> DenoisingLoss:
    _validate_inputs(prediction, target, prediction_positions, noise_levels)
    if token_loss_multipliers is not None:
        if token_loss_multipliers.shape != prediction_positions.shape:
            raise ValueError("token loss multipliers must match prediction positions")
        if token_loss_multipliers.device != target.tokens.device:
            raise ValueError("token loss multipliers and targets must share a device")
    for _, positions in diagnostic_position_groups:
        if positions.shape != prediction_positions.shape:
            raise ValueError("diagnostic positions must match prediction positions")
        if positions.values.device != target.tokens.device:
            raise ValueError("diagnostic positions and targets must share a device")
    selected_token_count = int(prediction_positions.values.sum().item())

    example_weights = weighting.weights(noise_levels)
    per_codebook_losses: list[Tensor] = []
    codebook_numerators: list[Tensor] = []
    weighted_losses_per_example = torch.zeros_like(noise_levels)
    diagnostic_numerators = {name: noise_levels.sum() * 0 for name, _ in diagnostic_position_groups}
    diagnostic_counts = {
        name: int(positions.values.sum().item()) for name, positions in diagnostic_position_groups
    }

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
        if token_loss_multipliers is not None:
            weighted = weighted * token_loss_multipliers[..., codebook_index]
        per_codebook_losses.append(_reduce(weighted, selected, reduction))
        codebook_numerators.append(weighted.masked_select(selected).sum())
        weighted_losses_per_example = weighted_losses_per_example + (weighted * selected).sum(dim=1)
        for name, positions in diagnostic_position_groups:
            diagnostic_numerators[name] = (
                diagnostic_numerators[name]
                + token_losses.masked_select(positions.values[..., codebook_index]).sum()
            )

    if reduction is MaskedTokenReduction.MEAN_OVER_SELECTED_TOKENS:
        numerator = torch.stack(codebook_numerators).sum()
        total = numerator / selected_token_count if selected_token_count else numerator
    else:
        total = weighted_losses_per_example.mean()

    target_token_counts = target.valid_token_positions.values.flatten(start_dim=1).sum(dim=1)
    loss_per_target_token_per_example = torch.where(
        target_token_counts > 0,
        weighted_losses_per_example / target_token_counts.clamp_min(1),
        torch.zeros_like(weighted_losses_per_example),
    )

    group_diagnostics = tuple(
        DenoisingLossDiagnostic(
            name=name,
            value=(
                diagnostic_numerators[name] / diagnostic_counts[name]
                if diagnostic_counts[name]
                else diagnostic_numerators[name]
            ),
        )
        for name, _ in diagnostic_position_groups
    )
    return DenoisingLoss(
        loss=total,
        mean_loss_per_target_token=loss_per_target_token_per_example.mean(),
        selected_token_count=selected_token_count,
        per_codebook_loss=tuple(per_codebook_losses),
        weighted_loss_per_example=weighted_losses_per_example,
        loss_per_target_token_per_example=loss_per_target_token_per_example,
        diagnostics=(*diagnostics, *group_diagnostics),
    )


def _reduce(
    weighted_losses: Tensor,
    selected: Tensor,
    reduction: MaskedTokenReduction,
) -> Tensor:
    selected_count = int(selected.sum().item())
    if selected_count == 0:
        return weighted_losses.sum() * 0
    if reduction is MaskedTokenReduction.MEAN_OVER_SELECTED_TOKENS:
        return weighted_losses.masked_select(selected).mean()
    return (weighted_losses * selected).sum(dim=1).mean()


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
    if bool(torch.any(prediction_positions.values & ~target.valid_token_positions.values).item()):
        raise ValueError("Padded positions cannot contribute to denoising loss")
