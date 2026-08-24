"""Contract for converting completed token lattices into waveform batches."""

from __future__ import annotations

from typing import Protocol, TypeVar

from torch import Tensor

from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice

ConditioningT = TypeVar("ConditioningT", contravariant=True)


class WaveformRenderer(Protocol[ConditioningT]):
    """Render only codec-complete lattices into audio."""

    def render(
        self,
        tokens: CleanSpeechTokenLattice,
        conditioning: ConditioningT,
    ) -> tuple[Tensor, Tensor]:
        """Return padded waveforms and their unpadded sample counts."""

        ...
