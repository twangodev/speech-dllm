"""Loss weighting for semantic-token transitions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice
from speech_dllm.domain.token_position_mask import TokenPositionMask


@dataclass(frozen=True, slots=True)
class SemanticTransitionLossWeights:
    """Normalized multipliers and the selected semantic position partition."""

    multipliers: Tensor
    transition_positions: TokenPositionMask
    steady_positions: TokenPositionMask

    def __post_init__(self) -> None:
        expected_shape = self.transition_positions.shape
        if self.multipliers.shape != expected_shape:
            raise ValueError("loss multipliers must match semantic transition positions")
        if self.steady_positions.shape != expected_shape:
            raise ValueError("steady positions must match semantic transition positions")
        if self.multipliers.device != self.transition_positions.values.device:
            raise ValueError("loss multipliers and transition positions must share a device")
        if not self.transition_positions.is_disjoint_from(self.steady_positions):
            raise ValueError("semantic transition and steady positions must be disjoint")


@dataclass(frozen=True, slots=True)
class SemanticTransitionPartition:
    """Selected semantic positions partitioned by adjacent clean-token change."""

    transition_positions: TokenPositionMask
    steady_positions: TokenPositionMask

    def __post_init__(self) -> None:
        if self.transition_positions.shape != self.steady_positions.shape:
            raise ValueError("semantic transition and steady positions must share a shape")
        if not self.transition_positions.is_disjoint_from(self.steady_positions):
            raise ValueError("semantic transition and steady positions must be disjoint")


@dataclass(frozen=True, slots=True)
class SemanticTransitionLossWeighting:
    """Emphasize true semantic boundaries without changing per-example loss mass."""

    transition_multiplier: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.transition_multiplier) or self.transition_multiplier <= 1:
            raise ValueError("transition_multiplier must be finite and greater than one")

    def weights(
        self,
        target: CleanSpeechTokenLattice,
        selected_positions: TokenPositionMask,
        *,
        dtype: torch.dtype,
    ) -> SemanticTransitionLossWeights:
        if selected_positions.shape != target.tokens.shape:
            raise ValueError("selected positions must match target tokens")
        if selected_positions.values.device != target.tokens.device:
            raise ValueError("selected positions and target tokens must share a device")
        partition = semantic_transition_partition(target, selected_positions)
        selected_transitions = partition.transition_positions.values
        selected_steady = partition.steady_positions.values

        raw_multipliers = torch.ones(
            selected_positions.shape,
            device=target.tokens.device,
            dtype=dtype,
        )
        raw_multipliers = torch.where(
            selected_transitions,
            torch.as_tensor(
                self.transition_multiplier,
                device=target.tokens.device,
                dtype=dtype,
            ),
            raw_multipliers,
        )
        selected_counts = selected_positions.values.sum(dim=1)
        selected_weight_sums = (raw_multipliers * selected_positions.values).sum(dim=1)
        normalization = torch.where(
            selected_weight_sums > 0,
            selected_counts.to(dtype) / selected_weight_sums.clamp_min(1),
            torch.ones_like(selected_weight_sums),
        )
        normalized_multipliers = torch.where(
            selected_positions.values,
            raw_multipliers * normalization[:, None, :],
            torch.ones_like(raw_multipliers),
        )
        return SemanticTransitionLossWeights(
            multipliers=normalized_multipliers,
            transition_positions=TokenPositionMask(selected_transitions),
            steady_positions=TokenPositionMask(selected_steady),
        )


def semantic_transition_partition(
    target: CleanSpeechTokenLattice,
    selected_positions: TokenPositionMask,
) -> SemanticTransitionPartition:
    """Identify selected semantic tokens that do or do not change from the prior frame."""

    if selected_positions.shape != target.tokens.shape:
        raise ValueError("selected positions must match target tokens")
    if selected_positions.values.device != target.tokens.device:
        raise ValueError("selected positions and target tokens must share a device")
    semantic_indices = target.layout.semantic_codebook_indices
    if not semantic_indices:
        raise ValueError("semantic transition objectives require a semantic codebook")

    transitions = torch.zeros_like(selected_positions.values)
    adjacent_valid = target.valid_positions[:, 1:] & target.valid_positions[:, :-1]
    for codebook_index in semantic_indices:
        transitions[:, 1:, codebook_index] = adjacent_valid & (
            target.tokens[:, 1:, codebook_index] != target.tokens[:, :-1, codebook_index]
        )

    semantic_selected = torch.zeros_like(selected_positions.values)
    semantic_selected[..., semantic_indices] = selected_positions.values[..., semantic_indices]
    return SemanticTransitionPartition(
        transition_positions=TokenPositionMask(semantic_selected & transitions),
        steady_positions=TokenPositionMask(semantic_selected & ~transitions),
    )
