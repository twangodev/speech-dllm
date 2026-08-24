from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from speech_dllm.backends.cosyvoice3.backend import CosyVoice3Backend
from speech_dllm.backends.cosyvoice3.conditioning_encoder import (
    CosyVoice3ConditioningEncoder,
)
from speech_dllm.backends.cosyvoice3.flow_renderer import CosyVoice3FlowRenderer
from speech_dllm.backends.cosyvoice3.lattice_completer import IdentityLatticeCompleter
from speech_dllm.backends.cosyvoice3.source_checkout import CosyVoiceSourceCheckout
from speech_dllm.backends.cosyvoice3.speech_codec import CosyVoice3SpeechCodec
from speech_dllm.backends.cosyvoice3.speech_denoiser import CosyVoice3Denoiser
from speech_dllm.backends.cosyvoice3.target_projector import IdentityTargetProjector
from speech_dllm.backends.cosyvoice3.token_layout import (
    COSYVOICE3_CAPABILITIES,
    COSYVOICE3_LAYOUT,
)
from speech_dllm.modeling.local_convolution import attach_local_convolution_adapters
from speech_dllm.modeling.mask_embedding import initialize_mask_embedding_from_token_mean
from speech_dllm.modeling.parameter_adaptation import LoraAdaptation, freeze_parameters


@dataclass(frozen=True, slots=True)
class DeltaAdaptationPlan:
    lora: LoraAdaptation
    local_convolution_kernel_size: int = 31
    local_convolution_dropout: float = 0.1


@dataclass(frozen=True, slots=True)
class LoadedCosyVoice3Backend:
    backend: CosyVoice3Backend
    native_runtime: Any


def load_cosyvoice3_delta_backend(
    *,
    source: CosyVoiceSourceCheckout,
    model_directory: Path,
    adaptation: DeltaAdaptationPlan,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> LoadedCosyVoice3Backend:
    """Load a local pinned checkpoint; this function never downloads mutable model state."""

    source.import_package()
    if not model_directory.is_dir():
        raise FileNotFoundError(
            f"CosyVoice model directory is missing: {model_directory}; download a pinned "
            "checkpoint before composing the backend"
        )

    from cosyvoice.cli.cosyvoice import CosyVoice3

    runtime = CosyVoice3(str(model_directory), load_trt=False, load_vllm=False, fp16=False)
    language_model = runtime.model.llm
    freeze_parameters(language_model)
    initialize_mask_embedding_from_token_mean(
        language_model.speech_embedding,
        vocabulary_size=language_model.speech_token_size,
        mask_token_id=language_model.speech_token_size + 4,
    )

    qwen_causal_lm = language_model.llm.model
    language_model.llm.model = _apply_delta_adaptation(
        qwen_causal_lm,
        qwen_causal_lm.model.layers,
        hidden_size=language_model.llm_output_size,
        adaptation=adaptation,
    )
    language_model.to(device=device, dtype=dtype)

    def tokenize_text(text: str) -> list[int]:
        return list(
            runtime.frontend.tokenizer.encode(
                text,
                allowed_special=runtime.frontend.allowed_special,
            )
        )

    def encode_waveforms(
        waveforms: torch.Tensor,
        waveform_lengths: torch.Tensor,
        sample_rate_hz: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _encode_waveforms_with_frontend(
            runtime.frontend,
            waveforms,
            waveform_lengths,
            sample_rate_hz,
        )

    backend = CosyVoice3Backend(
        conditioning_encoder=CosyVoice3ConditioningEncoder(tokenize_text),
        speech_codec=CosyVoice3SpeechCodec(encode_waveforms),
        target_projector=IdentityTargetProjector(
            codec_layout=COSYVOICE3_LAYOUT,
            generated_layout=COSYVOICE3_LAYOUT,
        ),
        denoiser=CosyVoice3Denoiser(language_model),
        lattice_completer=IdentityLatticeCompleter(
            generated_layout=COSYVOICE3_LAYOUT,
            codec_layout=COSYVOICE3_LAYOUT,
        ),
        waveform_renderer=CosyVoice3FlowRenderer(runtime.model),
        generated_layout=COSYVOICE3_LAYOUT,
        codec_layout=COSYVOICE3_LAYOUT,
        capabilities=COSYVOICE3_CAPABILITIES,
    )
    return LoadedCosyVoice3Backend(backend=backend, native_runtime=runtime)


def _apply_delta_adaptation(
    qwen_causal_lm: torch.nn.Module,
    qwen_layers: torch.nn.ModuleList,
    *,
    hidden_size: int,
    adaptation: DeltaAdaptationPlan,
) -> torch.nn.Module:
    """Apply PEFT first so newly attached convolution parameters remain trainable."""

    adapted_qwen_causal_lm = adaptation.lora.apply(qwen_causal_lm)
    attach_local_convolution_adapters(
        qwen_layers,
        hidden_size=hidden_size,
        kernel_size=adaptation.local_convolution_kernel_size,
        dropout=adaptation.local_convolution_dropout,
    )
    return adapted_qwen_causal_lm


def _encode_waveforms_with_frontend(
    frontend: Any,
    waveforms: torch.Tensor,
    waveform_lengths: torch.Tensor,
    sample_rate_hz: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    import numpy as np
    import torchaudio

    encoded: list[torch.Tensor] = []
    for waveform, length in zip(waveforms, waveform_lengths.tolist(), strict=True):
        unpadded = waveform[:length].detach().cpu().unsqueeze(0)
        if sample_rate_hz != 16_000:
            unpadded = torchaudio.functional.resample(unpadded, sample_rate_hz, 16_000)
        features = _log_mel_spectrogram(unpadded, n_mels=128)
        session = frontend.speech_tokenizer_session
        result = session.run(
            None,
            {
                session.get_inputs()[0].name: features.detach().cpu().numpy(),
                session.get_inputs()[1].name: np.array([features.shape[2]], dtype=np.int32),
            },
        )[0]
        encoded.append(torch.as_tensor(result.flatten(), dtype=torch.int64))

    lengths = torch.tensor([tokens.numel() for tokens in encoded], dtype=torch.int64)
    return torch.nn.utils.rnn.pad_sequence(encoded, batch_first=True), lengths


def _log_mel_spectrogram(audio: torch.Tensor, *, n_mels: int) -> torch.Tensor:
    """Whisper-compatible 16 kHz log-mel features without its obsolete Triton pin."""

    import torchaudio

    if audio.ndim != 2:
        raise ValueError("audio must preserve a [batch, samples] axis")
    window = torch.hann_window(400, device=audio.device)
    stft = torch.stft(
        audio,
        n_fft=400,
        hop_length=160,
        window=window,
        return_complex=True,
    )
    magnitudes = stft[..., :-1].abs().square()
    mel_filters = torchaudio.functional.melscale_fbanks(
        n_freqs=201,
        f_min=0,
        f_max=8_000,
        n_mels=n_mels,
        sample_rate=16_000,
        norm="slaney",
        mel_scale="slaney",
    ).T.to(device=audio.device, dtype=magnitudes.dtype)
    mel_spectrogram = mel_filters @ magnitudes
    log_spectrogram = torch.clamp(mel_spectrogram, min=1e-10).log10()
    log_spectrogram = torch.maximum(
        log_spectrogram,
        log_spectrogram.amax(dim=(-2, -1), keepdim=True) - 8.0,
    )
    return (log_spectrogram + 4.0) / 4.0
