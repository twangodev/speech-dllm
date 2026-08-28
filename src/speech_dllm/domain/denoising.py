"""Core problem, state, prediction, and loss values for speech denoising."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

import torch
from torch import Tensor

from speech_dllm.domain.speech_token_lattice import (
    CleanSpeechTokenLattice,
    CorruptedSpeechTokenLattice,
)
from speech_dllm.domain.speech_token_layout import SpeechTokenLayout
from speech_dllm.domain.tensor_types import CodebookLogitTensor, NoiseLevelTensor
from speech_dllm.domain.token_position_mask import TokenPositionMask

ConditioningT = TypeVar("ConditioningT")


@dataclass(frozen=True, slots=True)
class DenoisingProblem(Generic[ConditioningT]):
    """A clean lattice partitioned into immutable and corruptible positions."""

    clean_tokens: CleanSpeechTokenLattice
    conditioning: ConditioningT
    corruptible_positions: TokenPositionMask
    fixed_positions: TokenPositionMask

    def __post_init__(self) -> None:
        expected_shape = self.clean_tokens.tokens.shape
        if self.corruptible_positions.shape != expected_shape:
            raise ValueError("corruptible_positions must match clean_tokens")
        if self.fixed_positions.shape != expected_shape:
            raise ValueError("fixed_positions must match clean_tokens")
        if not self.corruptible_positions.is_disjoint_from(self.fixed_positions):
            raise ValueError("Fixed and corruptible positions must be disjoint")

        classified = self.corruptible_positions.union(self.fixed_positions).values
        valid = self.clean_tokens.valid_token_positions.values
        if not torch.equal(classified, valid):
            raise ValueError("Fixed and corruptible positions must exactly partition valid tokens")


@dataclass(frozen=True, slots=True)
class DenoisingState:
    """The model input at one noise level or sampling iteration."""

    noisy_tokens: CorruptedSpeechTokenLattice
    noise_levels: NoiseLevelTensor
    iteration: int = 0
    corruption_group_indices: Tensor | None = None
    corruption_group_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.noise_levels.is_floating_point() or self.noise_levels.ndim != 1:
            raise ValueError("noise_levels must be floating point with shape [batch]")
        if self.noise_levels.shape[0] != self.noisy_tokens.batch_size:
            raise ValueError("noise_levels must contain one value per batch item")
        if self.noise_levels.device != self.noisy_tokens.tokens.device:
            raise ValueError("noise_levels and noisy tokens must share a device")
        if bool(torch.any(~torch.isfinite(self.noise_levels)).item()):
            raise ValueError("noise_levels must be finite")
        if bool(torch.any((self.noise_levels < 0) | (self.noise_levels > 1)).item()):
            raise ValueError("noise_levels must lie in [0, 1]")
        if self.iteration < 0:
            raise ValueError("iteration cannot be negative")
        if self.corruption_group_indices is None:
            if self.corruption_group_names:
                raise ValueError("corruption group names require group indices")
            return
        if self.corruption_group_indices.dtype is not torch.int64:
            raise TypeError("corruption group indices must use torch.int64")
        if self.corruption_group_indices.shape != (self.noisy_tokens.batch_size,):
            raise ValueError("corruption group indices must contain one value per example")
        if self.corruption_group_indices.device != self.noisy_tokens.tokens.device:
            raise ValueError("corruption group indices and noisy tokens must share a device")
        if not self.corruption_group_names:
            raise ValueError("corruption group indices require named groups")
        if any(not name for name in self.corruption_group_names):
            raise ValueError("corruption group names must be non-empty")
        if len(self.corruption_group_names) != len(set(self.corruption_group_names)):
            raise ValueError("corruption group names must be unique")
        if bool(
            torch.any(
                (self.corruption_group_indices < 0)
                | (self.corruption_group_indices >= len(self.corruption_group_names))
            ).item()
        ):
            raise ValueError("corruption group indices reference an unknown group")


@dataclass(frozen=True, slots=True)
class CleanTokenDistribution:
    """Per-codebook distributions over clean token IDs.

    ``logits[q]`` has shape ``[batch, time, vocabulary_q]``. Keeping codebook
    vocabularies separate avoids padding heterogeneous vocabularies.
    """

    logits: tuple[CodebookLogitTensor, ...]
    layout: SpeechTokenLayout

    def __post_init__(self) -> None:
        if len(self.logits) != self.layout.codebook_count:
            raise ValueError("CleanTokenDistribution requires one logits tensor per codebook")
        batch_time: torch.Size | None = None
        for codebook, codebook_logits in zip(self.layout.codebooks, self.logits, strict=True):
            if not codebook_logits.is_floating_point() or codebook_logits.ndim != 3:
                raise ValueError(
                    "Each logits tensor must be floating point [batch, time, vocabulary]"
                )
            if codebook_logits.shape[-1] != codebook.vocabulary_size:
                raise ValueError(
                    f"Logits for {codebook.name!r} must have vocabulary size "
                    f"{codebook.vocabulary_size}"
                )
            if batch_time is None:
                batch_time = codebook_logits.shape[:2]
            elif codebook_logits.shape[:2] != batch_time:
                raise ValueError("All codebook logits must share batch and time axes")

    @property
    def batch_size(self) -> int:
        return self.logits[0].shape[0]

    @property
    def maximum_frame_count(self) -> int:
        return self.logits[0].shape[1]


@dataclass(frozen=True, slots=True)
class DenoisingLossDiagnostic:
    """One named scalar emitted by a denoising objective."""

    name: str
    value: Tensor

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Denoising loss diagnostic names must not be empty")
        if self.value.ndim != 0:
            raise ValueError("Denoising loss diagnostics must be scalar")


@dataclass(frozen=True, slots=True)
class DenoisingLoss:
    """Scalar optimization loss plus independently reportable diagnostics."""

    loss: Tensor
    mean_loss_per_target_token: Tensor
    selected_token_count: int
    per_codebook_loss: tuple[Tensor, ...]
    weighted_loss_per_example: Tensor
    loss_per_target_token_per_example: Tensor
    diagnostics: tuple[DenoisingLossDiagnostic, ...] = ()

    def __post_init__(self) -> None:
        if self.loss.ndim != 0:
            raise ValueError("DenoisingLoss.loss must be scalar")
        if self.mean_loss_per_target_token.ndim != 0:
            raise ValueError("DenoisingLoss.mean_loss_per_target_token must be scalar")
        if self.selected_token_count < 0:
            raise ValueError("selected_token_count cannot be negative")
        if any(loss.ndim != 0 for loss in self.per_codebook_loss):
            raise ValueError("Every per-codebook loss must be scalar")
        if self.weighted_loss_per_example.ndim != 1:
            raise ValueError("weighted_loss_per_example must have shape [batch]")
        if self.loss_per_target_token_per_example.shape != self.weighted_loss_per_example.shape:
            raise ValueError("per-example loss diagnostics must share shape [batch]")
        diagnostic_names = tuple(diagnostic.name for diagnostic in self.diagnostics)
        if len(diagnostic_names) != len(set(diagnostic_names)):
            raise ValueError("Denoising loss diagnostic names must be unique")
