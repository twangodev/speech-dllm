from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PrefixBidirectionalAttention:
    """Conditioning is causal; shifted target prediction sees the complete target span."""

    preserve_autoregressive_label_shift: bool = True

    def visibility(
        self,
        prefix_lengths: Tensor,
        target_lengths: Tensor,
        *,
        maximum_sequence_length: int | None = None,
    ) -> Tensor:
        if prefix_lengths.ndim != 1 or target_lengths.ndim != 1:
            raise ValueError("prefix_lengths and target_lengths must be rank-one")
        if prefix_lengths.shape != target_lengths.shape:
            raise ValueError("prefix_lengths and target_lengths must have equal batch size")
        if torch.any(prefix_lengths < 1):
            raise ValueError("each sequence needs at least one conditioning position")
        if torch.any(target_lengths < 1):
            raise ValueError("each sequence needs at least one target position")

        total_lengths = prefix_lengths + target_lengths
        sequence_length = int(total_lengths.max().item())
        if maximum_sequence_length is not None:
            if maximum_sequence_length < sequence_length:
                raise ValueError("maximum_sequence_length is shorter than a valid sequence")
            sequence_length = maximum_sequence_length

        positions = torch.arange(sequence_length, device=prefix_lengths.device)
        query_positions = positions.view(1, sequence_length, 1)
        key_positions = positions.view(1, 1, sequence_length)
        valid_keys = key_positions < total_lengths.view(-1, 1, 1)
        valid_queries = query_positions < total_lengths.view(-1, 1, 1)
        causal_visibility = key_positions <= query_positions

        prediction_offset = 1 if self.preserve_autoregressive_label_shift else 0
        first_target_query = prefix_lengths.view(-1, 1, 1) - prediction_offset
        target_prediction_query = query_positions >= first_target_query
        visible = torch.where(target_prediction_query, valid_keys, causal_visibility & valid_keys)
        return (visible & valid_queries).unsqueeze(1)

    def additive_mask(
        self,
        prefix_lengths: Tensor,
        target_lengths: Tensor,
        *,
        dtype: torch.dtype,
        maximum_sequence_length: int | None = None,
    ) -> Tensor:
        visibility = self.visibility(
            prefix_lengths,
            target_lengths,
            maximum_sequence_length=maximum_sequence_length,
        )
        zero = torch.zeros((), dtype=dtype, device=visibility.device)
        blocked = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=visibility.device)
        return torch.where(visibility, zero, blocked)
