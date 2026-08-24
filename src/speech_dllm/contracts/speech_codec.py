"""Contract for deterministic waveform-to-token encoding."""

from __future__ import annotations

from typing import Protocol

from torch import Tensor

from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice


class SpeechCodec(Protocol):
    """Encode a padded waveform batch into a validated token lattice."""

    def encode(
        self,
        waveforms: Tensor,
        waveform_lengths: Tensor,
        sample_rate_hz: int,
    ) -> CleanSpeechTokenLattice: ...
