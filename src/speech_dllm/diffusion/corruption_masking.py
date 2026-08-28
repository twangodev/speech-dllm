"""Composable token-mask geometries for absorbing diffusion."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Generator, Tensor

from speech_dllm.domain.corruption import CorruptionMaskSelection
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
    ) -> CorruptionMaskSelection:
        return CorruptionMaskSelection.single_group(
            _independent_token_positions(
                corruptible_positions,
                noise_levels,
                generator=generator,
            ),
            "independent_token",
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
    ) -> CorruptionMaskSelection:
        return CorruptionMaskSelection.single_group(
            _contiguous_span_positions(
                corruptible_positions,
                noise_levels,
                generator=generator,
            ),
            "contiguous_span",
        )


@dataclass(frozen=True, slots=True)
class BoundedSpanEnrichedMasking:
    """Force one bounded span while preserving the expected mask rate outside it."""

    maximum_span_frames: int

    def __post_init__(self) -> None:
        if self.maximum_span_frames <= 0:
            raise ValueError("maximum_span_frames must be positive")

    def select(
        self,
        corruptible_positions: TokenPositionMask,
        noise_levels: Tensor,
        *,
        generator: Generator | None = None,
    ) -> CorruptionMaskSelection:
        return CorruptionMaskSelection.single_group(
            _bounded_span_enriched_positions(
                corruptible_positions,
                noise_levels,
                maximum_span_frames=self.maximum_span_frames,
                generator=generator,
            ),
            "bounded_span_enriched",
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
    ) -> CorruptionMaskSelection:
        independent = _independent_token_positions(
            corruptible_positions,
            noise_levels,
            generator=generator,
        )
        contiguous = _contiguous_span_positions(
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
        return CorruptionMaskSelection(
            positions=TokenPositionMask(
                torch.where(
                    use_contiguous_span[:, None, None],
                    contiguous.values,
                    independent.values,
                )
            ),
            group_indices=use_contiguous_span.to(torch.int64),
            group_names=("independent_token", "contiguous_span"),
        )


@dataclass(frozen=True, slots=True)
class MixedIndependentBoundedSpanMasking:
    """Use bounded span enrichment for a configured fraction of examples."""

    span_probability: float
    maximum_span_frames: int

    def __post_init__(self) -> None:
        if not 0 < self.span_probability <= 1:
            raise ValueError("span_probability must lie in (0, 1]")
        if self.maximum_span_frames <= 0:
            raise ValueError("maximum_span_frames must be positive")

    def select(
        self,
        corruptible_positions: TokenPositionMask,
        noise_levels: Tensor,
        *,
        generator: Generator | None = None,
    ) -> CorruptionMaskSelection:
        independent = _independent_token_positions(
            corruptible_positions,
            noise_levels,
            generator=generator,
        )
        bounded_span = _bounded_span_enriched_positions(
            corruptible_positions,
            noise_levels,
            maximum_span_frames=self.maximum_span_frames,
            generator=generator,
        )
        use_bounded_span = (
            torch.rand(
                noise_levels.shape,
                device=noise_levels.device,
                dtype=noise_levels.dtype,
                generator=generator,
            )
            < self.span_probability
        )
        return CorruptionMaskSelection(
            positions=TokenPositionMask(
                torch.where(
                    use_bounded_span[:, None, None],
                    bounded_span.values,
                    independent.values,
                )
            ),
            group_indices=use_bounded_span.to(torch.int64),
            group_names=("independent_token", "bounded_span_enriched"),
        )


def _independent_token_positions(
    corruptible_positions: TokenPositionMask,
    noise_levels: Tensor,
    *,
    generator: Generator | None,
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


def _contiguous_span_positions(
    corruptible_positions: TokenPositionMask,
    noise_levels: Tensor,
    *,
    generator: Generator | None,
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
    selected_frames = _random_spans(
        eligible_frames,
        span_lengths,
        noise_levels=noise_levels,
        generator=generator,
    )
    return TokenPositionMask(corruptible_positions.values & selected_frames.unsqueeze(-1))


def _bounded_span_enriched_positions(
    corruptible_positions: TokenPositionMask,
    noise_levels: Tensor,
    *,
    maximum_span_frames: int,
    generator: Generator | None,
) -> TokenPositionMask:
    eligible_frames = corruptible_positions.values.any(dim=-1)
    eligible_frame_counts = eligible_frames.sum(dim=-1)
    requested_frame_counts = noise_levels * eligible_frame_counts.to(noise_levels.dtype)
    span_lengths = torch.minimum(
        torch.floor(requested_frame_counts).to(torch.int64),
        torch.full_like(eligible_frame_counts, maximum_span_frames),
    )
    forced_span_frames = _random_spans(
        eligible_frames,
        span_lengths,
        noise_levels=noise_levels,
        generator=generator,
    )
    forced_span_positions = corruptible_positions.values & forced_span_frames.unsqueeze(-1)

    eligible_token_counts = corruptible_positions.values.flatten(start_dim=1).sum(dim=-1)
    forced_token_counts = forced_span_positions.flatten(start_dim=1).sum(dim=-1)
    requested_token_counts = noise_levels * eligible_token_counts.to(noise_levels.dtype)
    outside_token_counts = eligible_token_counts - forced_token_counts
    outside_mask_probabilities = torch.where(
        outside_token_counts > 0,
        (requested_token_counts - forced_token_counts.to(noise_levels.dtype))
        / outside_token_counts.clamp_min(1).to(noise_levels.dtype),
        torch.zeros_like(noise_levels),
    ).clamp(0, 1)
    outside_random_values = torch.rand(
        corruptible_positions.shape,
        device=corruptible_positions.values.device,
        dtype=noise_levels.dtype,
        generator=generator,
    )
    independently_selected_outside = (
        corruptible_positions.values
        & ~forced_span_frames.unsqueeze(-1)
        & (outside_random_values < outside_mask_probabilities[:, None, None])
    )
    return TokenPositionMask(forced_span_positions | independently_selected_outside)


def _random_spans(
    eligible_frames: Tensor,
    span_lengths: Tensor,
    *,
    noise_levels: Tensor,
    generator: Generator | None,
) -> Tensor:
    eligible_frame_counts = eligible_frames.sum(dim=-1)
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
    return (
        eligible_frames
        & (eligible_frame_indices >= start_indices[:, None])
        & (eligible_frame_indices < (start_indices + span_lengths)[:, None])
    )
