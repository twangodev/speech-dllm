from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor
from typing_extensions import Self


def _validate_token_batch(tokens: Tensor, lengths: Tensor, name: str) -> None:
    if tokens.dtype not in (torch.int32, torch.int64) or tokens.ndim != 2:
        raise ValueError(f"{name} must contain integer IDs shaped [batch, time]")
    if lengths.dtype not in (torch.int32, torch.int64) or lengths.ndim != 1:
        raise ValueError(f"{name}_lengths must contain integers shaped [batch]")
    if tokens.shape[0] != lengths.shape[0]:
        raise ValueError(f"{name} and its lengths must have equal batch size")
    if bool(torch.any((lengths < 0) | (lengths > tokens.shape[1])).item()):
        raise ValueError(f"{name}_lengths must lie within the padded token axis")


@dataclass(frozen=True, slots=True)
class CosyVoice3Conditioning:
    instruction_tokens: Tensor
    instruction_lengths: Tensor
    text_tokens: Tensor
    text_lengths: Tensor
    prompt_speech_tokens: Tensor
    prompt_speech_lengths: Tensor

    def __post_init__(self) -> None:
        _validate_token_batch(
            self.instruction_tokens,
            self.instruction_lengths,
            "instruction_tokens",
        )
        _validate_token_batch(self.text_tokens, self.text_lengths, "text_tokens")
        _validate_token_batch(
            self.prompt_speech_tokens,
            self.prompt_speech_lengths,
            "prompt_speech_tokens",
        )
        if any(value.shape[0] != self.batch_size for value in self._tensors()):
            raise ValueError("all CosyVoice conditioning tensors need equal batch size")

    @property
    def batch_size(self) -> int:
        return self.text_tokens.shape[0]

    def to(self, device: torch.device | str) -> Self:
        return type(self)(*(value.to(device) for value in self._tensors()))

    def select(self, indices: Tensor) -> Self:
        return type(self)(*(value.index_select(0, indices) for value in self._tensors()))

    def _tensors(self) -> tuple[Tensor, ...]:
        return tuple(getattr(self, item.name) for item in fields(self))


@dataclass(frozen=True, slots=True)
class CosyVoice3RenderConditioning:
    prompt_speech_tokens: Tensor
    prompt_speech_lengths: Tensor
    prompt_features: Tensor
    prompt_feature_lengths: Tensor
    speaker_embeddings: Tensor

    def __post_init__(self) -> None:
        _validate_token_batch(
            self.prompt_speech_tokens,
            self.prompt_speech_lengths,
            "prompt_speech_tokens",
        )
        if self.prompt_features.ndim != 3 or self.prompt_feature_lengths.ndim != 1:
            raise ValueError("prompt features must be [batch, time, mel] with [batch] lengths")
        if self.speaker_embeddings.ndim != 2:
            raise ValueError("speaker_embeddings must have shape [batch, embedding]")
        if (
            not self.prompt_features.is_floating_point()
            or not self.speaker_embeddings.is_floating_point()
        ):
            raise TypeError("prompt features and speaker embeddings must be floating point")
        if any(
            value.shape[0] != self.prompt_speech_tokens.shape[0]
            for value in (
                self.prompt_speech_lengths,
                self.prompt_features,
                self.prompt_feature_lengths,
                self.speaker_embeddings,
            )
        ):
            raise ValueError("all renderer conditioning tensors need equal batch size")
