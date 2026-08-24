"""Deterministic conditional token grammar used to qualify the full stack."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    DenoisingProblem,
    SpeechTokenLayout,
    TokenPositionMask,
)


@dataclass(frozen=True, slots=True)
class SyntheticGrammarConditioning:
    """A discrete grammar identity supplied as denoiser conditioning."""

    grammar_ids: Tensor

    def __post_init__(self) -> None:
        if self.grammar_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("grammar_ids must contain integer IDs")
        if self.grammar_ids.ndim != 1:
            raise ValueError("grammar_ids must have shape [batch]")


@dataclass(frozen=True, slots=True)
class SyntheticGrammarDataset:
    """Re-iterable batches from a small, exactly specified token language."""

    layout: SpeechTokenLayout
    example_count: int
    sequence_length: int
    batch_size: int
    device: torch.device

    def __post_init__(self) -> None:
        if self.layout.codebook_count != 1:
            raise ValueError("SyntheticGrammarDataset requires exactly one codebook")
        for name, value in (
            ("example_count", self.example_count),
            ("sequence_length", self.sequence_length),
            ("batch_size", self.batch_size),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")

    def __iter__(self) -> Iterator[DenoisingProblem[SyntheticGrammarConditioning]]:
        for offset in range(0, self.example_count, self.batch_size):
            example_ids = torch.arange(
                offset,
                min(offset + self.batch_size, self.example_count),
                device=self.device,
                dtype=torch.int64,
            )
            yield self.problem_for(example_ids)

    def problem_for(
        self,
        example_ids: Tensor,
    ) -> DenoisingProblem[SyntheticGrammarConditioning]:
        vocabulary_size = self.layout.codebooks[0].vocabulary_size
        grammar_ids = example_ids.remainder(vocabulary_size)
        positions = torch.arange(self.sequence_length, device=self.device)
        strides = grammar_ids.remainder(3).add(1)
        clean_ids = (grammar_ids[:, None] + positions[None, :] * strides[:, None]).remainder(
            vocabulary_size
        )
        valid_positions = torch.ones_like(clean_ids, dtype=torch.bool)
        clean_tokens = CleanSpeechTokenLattice(
            tokens=clean_ids.unsqueeze(-1),
            valid_positions=valid_positions,
            layout=self.layout,
        )
        corruptible = clean_tokens.valid_token_positions
        return DenoisingProblem(
            clean_tokens=clean_tokens,
            conditioning=SyntheticGrammarConditioning(grammar_ids=grammar_ids),
            corruptible_positions=corruptible,
            fixed_positions=TokenPositionMask(torch.zeros_like(corruptible.values)),
        )

    @property
    def digest(self) -> str:
        description = {
            "schema_version": 1,
            "name": "synthetic-token-grammar",
            "examples": self.example_count,
            "sequence_length": self.sequence_length,
            "batch_size": self.batch_size,
            "vocabulary_size": self.layout.codebooks[0].vocabulary_size,
            "frame_rate_hz": str(self.layout.frame_rate_hz),
            "grammar": "token[t]=(grammar_id+t*(grammar_id%3+1))%vocabulary_size",
        }
        canonical = json.dumps(description, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
