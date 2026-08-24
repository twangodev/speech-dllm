"""Audio feature extraction shared by offline and online CosyVoice tokenization."""

from __future__ import annotations

from functools import lru_cache

import torch


def whisper_log_mel_spectrogram(audio: torch.Tensor, *, n_mels: int = 128) -> torch.Tensor:
    """Return Whisper-compatible Slaney log-mel features for 16 kHz audio."""

    if audio.ndim != 2:
        raise ValueError("audio must preserve a [batch, samples] axis")
    window, mel_filters = _analysis_tensors(audio.device, audio.dtype, n_mels)
    stft = torch.stft(
        audio,
        n_fft=400,
        hop_length=160,
        window=window,
        return_complex=True,
    )
    magnitudes = stft[..., :-1].abs().square()

    mel_spectrogram = mel_filters @ magnitudes
    log_spectrogram = torch.clamp(mel_spectrogram, min=1e-10).log10()
    log_spectrogram = torch.maximum(
        log_spectrogram,
        log_spectrogram.amax(dim=(-2, -1), keepdim=True) - 8.0,
    )
    return (log_spectrogram + 4.0) / 4.0


@lru_cache(maxsize=16)
def _analysis_tensors(
    device: torch.device,
    dtype: torch.dtype,
    n_mels: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    import torchaudio

    window = torch.hann_window(400, device=device, dtype=dtype)
    mel_filters = torchaudio.functional.melscale_fbanks(
        n_freqs=201,
        f_min=0,
        f_max=8_000,
        n_mels=n_mels,
        sample_rate=16_000,
        norm="slaney",
        mel_scale="slaney",
    ).T.to(device=device, dtype=dtype)
    return window, mel_filters
