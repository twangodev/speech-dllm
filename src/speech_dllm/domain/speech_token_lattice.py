"""Validated clean and corrupted speech-token lattice values."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from speech_dllm.domain.speech_token_layout import SpeechTokenLayout
from speech_dllm.domain.tensor_types import (
    FramePositionTensor,
    SpeechTokenTensor,
    TokenPositionTensor,
)
from speech_dllm.domain.token_position_mask import TokenPositionMask


def _validate_lattice_axes(
    tokens: Tensor,
    valid_positions: Tensor,
    layout: SpeechTokenLayout,
) -> None:
    if tokens.dtype not in (torch.int32, torch.int64):
        raise TypeError("Speech token IDs must have dtype torch.int32 or torch.int64")
    if tokens.ndim != 3:
        raise ValueError("Speech tokens must have shape [batch, time, codebook]")
    if tokens.shape[2] != layout.codebook_count:
        raise ValueError(f"Expected {layout.codebook_count} codebooks, received {tokens.shape[2]}")
    if valid_positions.dtype is not torch.bool or valid_positions.ndim != 2:
        raise ValueError("valid_positions must be boolean with shape [batch, time]")
    if tokens.shape[:2] != valid_positions.shape:
        raise ValueError("valid_positions must match the token batch and time axes")
    if tokens.device != valid_positions.device:
        raise ValueError("tokens and valid_positions must be on the same device")


def _validate_clean_ids(
    tokens: Tensor,
    valid_positions: Tensor,
    layout: SpeechTokenLayout,
) -> None:
    for codebook_index, codebook in enumerate(layout.codebooks):
        clean_ids = tokens[..., codebook_index][valid_positions]
        if clean_ids.numel() == 0:
            continue
        if bool(torch.any(clean_ids < 0).item()) or bool(
            torch.any(clean_ids >= codebook.vocabulary_size).item()
        ):
            raise ValueError(
                f"Valid positions in codebook {codebook.name!r} contain IDs outside "
                f"[0, {codebook.vocabulary_size})"
            )


@dataclass(frozen=True, slots=True)
class CleanSpeechTokenLattice:
    """Codec tokens that contain no absorbing-mask symbols."""

    tokens: SpeechTokenTensor
    valid_positions: FramePositionTensor
    layout: SpeechTokenLayout

    def __post_init__(self) -> None:
        _validate_lattice_axes(self.tokens, self.valid_positions, self.layout)
        _validate_clean_ids(self.tokens, self.valid_positions, self.layout)

    @property
    def batch_size(self) -> int:
        return self.tokens.shape[0]

    @property
    def maximum_frame_count(self) -> int:
        return self.tokens.shape[1]

    @property
    def valid_token_positions(self) -> TokenPositionMask:
        return TokenPositionMask.from_time_mask(
            self.valid_positions,
            self.layout.codebook_count,
        )

    def corrupt(self, unknown_positions: TokenPositionMask) -> CorruptedSpeechTokenLattice:
        """Replace selected valid tokens with each codebook's absorbing mask."""

        if unknown_positions.shape != self.tokens.shape:
            raise ValueError("unknown_positions must match the clean token shape")
        if unknown_positions.values.device != self.tokens.device:
            raise ValueError("unknown_positions and tokens must be on the same device")
        if bool(torch.any(unknown_positions.values & ~self.valid_token_positions.values).item()):
            raise ValueError("Invalid or padded positions cannot be corrupted")

        corrupted = self.tokens.clone()
        for index, codebook in enumerate(self.layout.codebooks):
            selected = unknown_positions.values[..., index]
            corrupted[..., index] = torch.where(
                selected,
                torch.as_tensor(codebook.mask_token_id, device=corrupted.device),
                corrupted[..., index],
            )
        return CorruptedSpeechTokenLattice(
            tokens=corrupted,
            valid_positions=self.valid_positions,
            unknown_positions=unknown_positions.values,
            layout=self.layout,
        )


@dataclass(frozen=True, slots=True)
class CorruptedSpeechTokenLattice:
    """Speech tokens in which unknown positions contain absorbing-mask IDs."""

    tokens: SpeechTokenTensor
    valid_positions: FramePositionTensor
    unknown_positions: TokenPositionTensor
    layout: SpeechTokenLayout

    def __post_init__(self) -> None:
        _validate_lattice_axes(self.tokens, self.valid_positions, self.layout)
        if self.unknown_positions.dtype is not torch.bool or self.unknown_positions.ndim != 3:
            raise ValueError("unknown_positions must be boolean with shape [batch, time, codebook]")
        if self.unknown_positions.shape != self.tokens.shape:
            raise ValueError("unknown_positions must match the token shape")
        if self.unknown_positions.device != self.tokens.device:
            raise ValueError("unknown_positions and tokens must be on the same device")

        valid_tokens = self.valid_positions.unsqueeze(-1).expand_as(self.unknown_positions)
        if bool(torch.any(self.unknown_positions & ~valid_tokens).item()):
            raise ValueError("Invalid or padded positions cannot be unknown")

        for index, codebook in enumerate(self.layout.codebooks):
            codebook_tokens = self.tokens[..., index]
            unknown = self.unknown_positions[..., index]
            if bool(torch.any(codebook_tokens[unknown] != codebook.mask_token_id).item()):
                raise ValueError(
                    f"Unknown positions in {codebook.name!r} must contain its mask token"
                )
            known_valid = self.valid_positions & ~unknown
            known_ids = codebook_tokens[known_valid]
            if known_ids.numel() and (
                bool(torch.any(known_ids < 0).item())
                or bool(torch.any(known_ids >= codebook.vocabulary_size).item())
            ):
                raise ValueError(
                    f"Known positions in {codebook.name!r} contain non-clean token IDs"
                )

    @property
    def batch_size(self) -> int:
        return self.tokens.shape[0]

    @property
    def unknown_position_mask(self) -> TokenPositionMask:
        return TokenPositionMask(self.unknown_positions)

    @property
    def is_complete(self) -> bool:
        return not bool(torch.any(self.unknown_positions).item())

    def commit(
        self,
        proposed_tokens: SpeechTokenTensor,
        positions_to_commit: TokenPositionMask,
    ) -> CorruptedSpeechTokenLattice:
        """Return a lattice with a subset of unknown positions made permanent."""

        if proposed_tokens.shape != self.tokens.shape:
            raise ValueError("proposed_tokens must match the lattice token shape")
        if proposed_tokens.dtype not in (torch.int32, torch.int64):
            raise TypeError("proposed_tokens must contain integer token IDs")
        if proposed_tokens.device != self.tokens.device:
            raise ValueError("proposed_tokens and lattice tokens must share a device")
        if positions_to_commit.shape != self.tokens.shape:
            raise ValueError("positions_to_commit must match the lattice token shape")
        if positions_to_commit.values.device != self.tokens.device:
            raise ValueError("positions_to_commit and lattice tokens must share a device")
        if bool(torch.any(positions_to_commit.values & ~self.unknown_positions).item()):
            raise ValueError("Only currently unknown positions can be committed")

        committed_tokens = self.tokens.clone()
        for index, codebook in enumerate(self.layout.codebooks):
            selected = positions_to_commit.values[..., index]
            selected_ids = proposed_tokens[..., index][selected]
            if selected_ids.numel() and (
                bool(torch.any(selected_ids < 0).item())
                or bool(torch.any(selected_ids >= codebook.vocabulary_size).item())
            ):
                raise ValueError(f"Proposals for {codebook.name!r} contain non-clean token IDs")
            committed_tokens[..., index] = torch.where(
                selected,
                proposed_tokens[..., index],
                committed_tokens[..., index],
            )

        return CorruptedSpeechTokenLattice(
            tokens=committed_tokens,
            valid_positions=self.valid_positions,
            unknown_positions=self.unknown_positions & ~positions_to_commit.values,
            layout=self.layout,
        )

    def require_complete(self) -> CleanSpeechTokenLattice:
        """Narrow this lattice to a clean lattice or reject unfinished sampling."""

        if not self.is_complete:
            raise ValueError("Cannot create a clean lattice while unknown positions remain")
        return CleanSpeechTokenLattice(
            tokens=self.tokens,
            valid_positions=self.valid_positions,
            layout=self.layout,
        )
