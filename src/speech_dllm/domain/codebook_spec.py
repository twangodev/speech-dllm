"""Vocabulary-level invariants for one speech-token codebook."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CodebookRole(str, Enum):
    """The semantic meaning carried by a codebook."""

    SEMANTIC = "semantic"
    RESIDUAL = "residual"
    ACOUSTIC = "acoustic"


@dataclass(frozen=True, slots=True)
class CodebookSpec:
    """Defines valid model outputs and special tokens for one codebook.

    Clean model outputs occupy ``[0, vocabulary_size)``. The absorbing mask is
    deliberately outside that range so it cannot be decoded as clean speech.
    """

    name: str
    role: CodebookRole
    vocabulary_size: int
    mask_token_id: int
    eos_token_id: int | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("CodebookSpec.name must not be empty")
        if self.vocabulary_size <= 1:
            raise ValueError("CodebookSpec.vocabulary_size must be greater than one")
        if self.mask_token_id < 0:
            raise ValueError("mask_token_id must be non-negative")
        if 0 <= self.mask_token_id < self.vocabulary_size:
            raise ValueError("mask_token_id must be outside the clean-token vocabulary")
        if self.eos_token_id is not None and not self.is_clean_token_id(self.eos_token_id):
            raise ValueError("eos_token_id must be a clean-token vocabulary ID")

    def is_clean_token_id(self, token_id: int) -> bool:
        """Return whether ``token_id`` can be emitted by the clean-token head."""

        return 0 <= token_id < self.vocabulary_size
