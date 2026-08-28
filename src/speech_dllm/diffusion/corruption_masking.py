"""Composable token-mask geometries for absorbing diffusion."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Generator, Tensor

from speech_dllm.domain.token_position_mask import TokenPositionMask


@dataclass(frozen=True, slots=True)
class IndependentTokenMasking:
    """Select each eligible token independently with probability ``t``."""

    def select(
        self,
        corruptible_positions: TokenPositionMask,
        noise_levels: Tensor,
        *,
        generator: Generator | None = None,
    ) -> TokenPositionMask:
        random_values = torch.rand(
            corruptible_positions.shape,
            device=corruptible_positions.values.device,
            dtype=noise_levels.dtype,
            generator=generator,
        )
        return TokenPositionMask(
            corruptible_positions.values & (random_values < noise_levels[:, None, None])
        )


@dataclass(frozen=True, slots=True)
class ContiguousSpanMasking:
    """Select one random span containing approximately ``t`` of eligible frames."""

    def select(
        self,
        corruptible_positions: TokenPositionMask,
        noise_levels: Tensor,
        *,
        generator: Generator | None = None,
    ) -> TokenPositionMask:
        eligible_frames = corruptible_positions.values.any(dim=-1)
        eligible_frame_counts = eligible_frames.sum(dim=-1)
        exact_span_lengths = noise_levels * eligible_frame_counts.to(noise_levels.dtype)
        span_lengths = torch.floor(exact_span_lengths).to(torch.int64)
        fractional_lengths = exact_span_lengths - span_lengths.to(noise_levels.dtype)
        span_lengths += (
            torch.rand(
                noise_levels.shape,
                device=noise_levels.device,
                dtype=noise_levels.dtype,
                generator=generator,
            )
            < fractional_lengths
        )

        maximum_start_indices = eligible_frame_counts - span_lengths
        start_indices = torch.floor(
            torch.rand(
                noise_levels.shape,
                device=noise_levels.device,
                dtype=noise_levels.dtype,
                generator=generator,
            )
            * (maximum_start_indices + 1).to(noise_levels.dtype)
        ).to(torch.int64)
        eligible_frame_indices = eligible_frames.cumsum(dim=-1) - 1
        selected_frames = (
            eligible_frames
            & (eligible_frame_indices >= start_indices[:, None])
            & (eligible_frame_indices < (start_indices + span_lengths)[:, None])
        )
        return TokenPositionMask(
            corruptible_positions.values & selected_frames.unsqueeze(-1)
        )


@dataclass(frozen=True, slots=True)
class MixedIndependentContiguousSpanMasking:
    """Choose independent or contiguous-span masking independently per example."""

    span_probability: float

    def __post_init__(self) -> None:
        if not 0 < self.span_probability <= 1:
            raise ValueError("span_probability must lie in (0, 1]")

    def select(
        self,
        corruptible_positions: TokenPositionMask,
        noise_levels: Tensor,
        *,
        generator: Generator | None = None,
    ) -> TokenPositionMask:
        independent = IndependentTokenMasking().select(
            corruptible_positions,
            noise_levels,
            generator=generator,
        )
        contiguous = ContiguousSpanMasking().select(
            corruptible_positions,
            noise_levels,
            generator=generator,
        )
        use_contiguous_span = (
            torch.rand(
                noise_levels.shape,
                device=noise_levels.device,
                dtype=noise_levels.dtype,
                generator=generator,
            )
            < self.span_probability
        )
        return TokenPositionMask(
            torch.where(
                use_contiguous_span[:, None, None],
                contiguous.values,
                independent.values,
            )
        )
