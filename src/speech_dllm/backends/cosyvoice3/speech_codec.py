from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from speech_dllm.backends.cosyvoice3.token_layout import COSYVOICE3_LAYOUT
from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice

NativeSpeechEncoder = Callable[[Tensor, Tensor, int], tuple[Tensor, Tensor]]


@dataclass(frozen=True, slots=True)
class CosyVoice3SpeechCodec:
    """Normalizes a pinned CosyVoice speech-token encoder into the codec contract."""

    native_encoder: NativeSpeechEncoder

    def encode(
        self,
        waveforms: Tensor,
        waveform_lengths: Tensor,
        sample_rate_hz: int,
    ) -> CleanSpeechTokenLattice:
        tokens, lengths = self.native_encoder(waveforms, waveform_lengths, sample_rate_hz)
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(-1)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        valid_positions = positions.unsqueeze(0) < lengths.to(tokens.device).unsqueeze(1)
        return CleanSpeechTokenLattice(
            tokens=tokens.to(torch.int64),
            valid_positions=valid_positions,
            layout=COSYVOICE3_LAYOUT,
        )
