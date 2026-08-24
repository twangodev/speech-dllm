"""Description of the ordered token lattice produced by a speech codec."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from speech_dllm.domain.codebook_spec import CodebookRole, CodebookSpec


@dataclass(frozen=True, slots=True)
class SpeechTokenLayout:
    """The codebook axes and exact temporal rate of a speech-token lattice."""

    codebooks: tuple[CodebookSpec, ...]
    frame_rate_hz: Fraction
    renderer_requires_complete_lattice: bool = True

    def __post_init__(self) -> None:
        if not self.codebooks:
            raise ValueError("SpeechTokenLayout requires at least one codebook")
        if self.frame_rate_hz <= 0:
            raise ValueError("SpeechTokenLayout.frame_rate_hz must be positive")

        names = tuple(codebook.name for codebook in self.codebooks)
        if len(set(names)) != len(names):
            raise ValueError("SpeechTokenLayout codebook names must be unique")

    @property
    def codebook_count(self) -> int:
        return len(self.codebooks)

    @property
    def semantic_codebook_indices(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, codebook in enumerate(self.codebooks)
            if codebook.role is CodebookRole.SEMANTIC
        )

    def codebook_index(self, name: str) -> int:
        for index, codebook in enumerate(self.codebooks):
            if codebook.name == name:
                return index
        raise KeyError(f"Unknown codebook: {name!r}")
