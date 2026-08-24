"""Stage-specific wrappers for generated and codec-complete token lattices."""

from __future__ import annotations

from dataclasses import dataclass

from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice
from speech_dllm.domain.speech_token_layout import SpeechTokenLayout


@dataclass(frozen=True, slots=True)
class GeneratedSpeechTokenLattice:
    """Clean output of diffusion, which may contain only generated codebooks."""

    lattice: CleanSpeechTokenLattice

    @property
    def layout(self) -> SpeechTokenLayout:
        return self.lattice.layout


@dataclass(frozen=True, slots=True)
class CodecCompleteSpeechTokenLattice:
    """Clean codec input after every renderer-required codebook is present."""

    lattice: CleanSpeechTokenLattice

    @property
    def layout(self) -> SpeechTokenLayout:
        return self.lattice.layout
