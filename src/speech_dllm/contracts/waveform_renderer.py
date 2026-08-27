"""Contract for converting completed token lattices into waveform batches."""

from __future__ import annotations

from typing import Protocol, TypeVar

from torch import Tensor

from speech_dllm.domain.token_generation_stages import CodecCompleteSpeechTokenLattice

ConditioningT = TypeVar("ConditioningT", contravariant=True)


class WaveformRenderer(Protocol[ConditioningT]):
    """Render only codec-complete lattices into audio."""

    def render(
        self,
        tokens: CodecCompleteSpeechTokenLattice,
        conditioning: ConditioningT,
        *,
        seed: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return padded waveforms and their unpadded sample counts."""

        ...
