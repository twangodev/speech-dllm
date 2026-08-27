"""Monotonic confidence-ranked state transitions."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor
from typing import Protocol

import torch
from torch import Tensor

from speech_dllm.domain.denoising import DenoisingState
from speech_dllm.domain.token_position_mask import TokenPositionMask
from speech_dllm.sampling.token_proposal import ProposedTokens


@dataclass(frozen=True, slots=True)
class TransitionResult:
    state: DenoisingState
    committed_positions: TokenPositionMask


@dataclass(frozen=True, slots=True)
class SamplingProgressBasis:
    """Fixed token counts that define reveal progress and global diffusion time."""

    initial_unknown_counts: Tensor
    valid_token_counts: Tensor

    def __post_init__(self) -> None:
        if self.initial_unknown_counts.ndim != 1:
            raise ValueError("initial_unknown_counts must have shape [batch]")
        if self.valid_token_counts.shape != self.initial_unknown_counts.shape:
            raise ValueError("valid_token_counts must have shape [batch]")
        if self.initial_unknown_counts.device != self.valid_token_counts.device:
            raise ValueError("sampling progress counts must share a device")
        if self.initial_unknown_counts.dtype not in (torch.int32, torch.int64):
            raise TypeError("initial_unknown_counts must use an integer dtype")
        if self.valid_token_counts.dtype not in (torch.int32, torch.int64):
            raise TypeError("valid_token_counts must use an integer dtype")
        if bool(torch.any(self.initial_unknown_counts < 0).item()):
            raise ValueError("initial_unknown_counts cannot be negative")
        if bool(torch.any(self.valid_token_counts < self.initial_unknown_counts).item()):
            raise ValueError("valid_token_counts cannot be smaller than unknown counts")

    @classmethod
    def from_initial_state(cls, state: DenoisingState) -> SamplingProgressBasis:
        unknown_counts = state.noisy_tokens.unknown_positions.flatten(start_dim=1).sum(dim=1)
        valid_counts = state.noisy_tokens.valid_positions.sum(dim=1) * (
            state.noisy_tokens.layout.codebook_count
        )
        basis = cls(
            initial_unknown_counts=unknown_counts,
            valid_token_counts=valid_counts,
        )
        expected_noise_levels = basis.noise_levels_for(unknown_counts).to(
            dtype=state.noise_levels.dtype
        )
        if not torch.allclose(state.noise_levels, expected_noise_levels):
            raise ValueError(
                "initial noise_levels must equal unknown tokens divided by all valid tokens"
            )
        return basis

    def noise_levels_for(self, unknown_counts: Tensor) -> Tensor:
        if unknown_counts.shape != self.valid_token_counts.shape:
            raise ValueError("unknown_counts must have shape [batch]")
        if unknown_counts.device != self.valid_token_counts.device:
            raise ValueError("unknown_counts and sampling progress must share a device")
        return torch.where(
            self.valid_token_counts > 0,
            unknown_counts / self.valid_token_counts.clamp_min(1),
            torch.zeros_like(unknown_counts, dtype=torch.float32),
        )


class DenoisingTransition(Protocol):
    """Commit proposed tokens according to cumulative reveal progress."""

    def apply(
        self,
        state: DenoisingState,
        proposal: ProposedTokens,
        confidence: Tensor,
        progress: SamplingProgressBasis,
        revealed_fraction: float,
    ) -> TransitionResult: ...


@dataclass(frozen=True, slots=True)
class HighestConfidenceTokenTransition:
    """Permanently commit the most confident currently unknown positions."""

    def apply(
        self,
        state: DenoisingState,
        proposal: ProposedTokens,
        confidence: Tensor,
        progress: SamplingProgressBasis,
        revealed_fraction: float,
    ) -> TransitionResult:
        unknown = state.noisy_tokens.unknown_positions
        if confidence.shape != unknown.shape or confidence.device != unknown.device:
            raise ValueError("confidence must match unknown positions and their device")
        if proposal.token_ids.shape != unknown.shape:
            raise ValueError("proposal must match unknown positions")
        initial_unknown_counts = progress.initial_unknown_counts
        if initial_unknown_counts.shape != (unknown.shape[0],):
            raise ValueError("sampling progress must contain one count per batch item")
        if not 0 <= revealed_fraction <= 1:
            raise ValueError("revealed_fraction must lie in [0, 1]")
        if bool(torch.any(~torch.isfinite(confidence[unknown])).item()):
            raise ValueError("Confidence at unknown positions must be finite")

        positions_to_commit = torch.zeros_like(unknown)
        current_unknown_counts = unknown.flatten(start_dim=1).sum(dim=1)
        already_committed = initial_unknown_counts - current_unknown_counts

        for batch_index in range(unknown.shape[0]):
            original_count = int(initial_unknown_counts[batch_index].item())
            target_committed = floor(original_count * revealed_fraction)
            required = target_committed - int(already_committed[batch_index].item())
            required = min(max(required, 0), int(current_unknown_counts[batch_index].item()))
            if required == 0:
                continue

            eligible_flat = unknown[batch_index].flatten()
            eligible_indices = torch.nonzero(eligible_flat, as_tuple=False).flatten()
            eligible_confidence = confidence[batch_index].flatten()[eligible_indices]
            selected_offsets = torch.argsort(
                eligible_confidence,
                descending=True,
                stable=True,
            )[:required]
            positions_to_commit[batch_index].view(-1)[eligible_indices[selected_offsets]] = True

        committed_mask = TokenPositionMask(positions_to_commit)
        next_lattice = state.noisy_tokens.commit(proposal.token_ids, committed_mask)
        remaining_counts = next_lattice.unknown_positions.flatten(start_dim=1).sum(dim=1)
        next_noise_levels = progress.noise_levels_for(remaining_counts).to(
            dtype=state.noise_levels.dtype
        )

        return TransitionResult(
            state=DenoisingState(
                noisy_tokens=next_lattice,
                noise_levels=next_noise_levels,
                iteration=state.iteration + 1,
            ),
            committed_positions=committed_mask,
        )
