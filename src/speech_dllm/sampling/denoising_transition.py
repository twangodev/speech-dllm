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


class DenoisingTransition(Protocol):
    """Commit proposed tokens according to cumulative reveal progress."""

    def apply(
        self,
        state: DenoisingState,
        proposal: ProposedTokens,
        confidence: Tensor,
        initial_unknown_counts: Tensor,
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
        initial_unknown_counts: Tensor,
        revealed_fraction: float,
    ) -> TransitionResult:
        unknown = state.noisy_tokens.unknown_positions
        if confidence.shape != unknown.shape or confidence.device != unknown.device:
            raise ValueError("confidence must match unknown positions and their device")
        if proposal.token_ids.shape != unknown.shape:
            raise ValueError("proposal must match unknown positions")
        if initial_unknown_counts.shape != (unknown.shape[0],):
            raise ValueError("initial_unknown_counts must contain one count per batch item")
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
        next_noise_levels = torch.where(
            initial_unknown_counts > 0,
            remaining_counts / initial_unknown_counts.clamp_min(1),
            torch.zeros_like(remaining_counts, dtype=torch.float32),
        ).to(dtype=state.noise_levels.dtype)

        return TransitionResult(
            state=DenoisingState(
                noisy_tokens=next_lattice,
                noise_levels=next_noise_levels,
                iteration=state.iteration + 1,
            ),
            committed_positions=committed_mask,
        )
