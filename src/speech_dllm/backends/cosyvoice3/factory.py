from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from speech_dllm.backends.cosyvoice3.audio_features import (
    whisper_log_mel_spectrogram as _log_mel_spectrogram,
)
from speech_dllm.backends.cosyvoice3.backend import CosyVoice3Backend
from speech_dllm.backends.cosyvoice3.conditioning_encoder import (
    CosyVoice3ConditioningEncoder,
)
from speech_dllm.backends.cosyvoice3.flow_renderer import CosyVoice3FlowRenderer
from speech_dllm.backends.cosyvoice3.inference_frontend import CosyVoice3InferenceFrontend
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
from speech_dllm.modeling.mask_embedding import TrainableMaskEmbedding
from speech_dllm.modeling.parameter_adaptation import LoraAdaptation, freeze_parameters


@dataclass(frozen=True, slots=True)
class DeltaAdaptationPlan:
    lora: LoraAdaptation
    local_convolution_kernel_size: int = 31
    local_convolution_dropout: float = 0.1
    local_convolution_initialize_as_identity: bool = False


@dataclass(frozen=True, slots=True)
class LoadedCosyVoice3Backend:
    backend: CosyVoice3Backend
    native_runtime: Any


@dataclass(frozen=True, slots=True)
class LoadedCosyVoice3InferenceBackend:
    backend: CosyVoice3Backend
    inference_frontend: CosyVoice3InferenceFrontend
    native_runtime: Any


@dataclass(frozen=True, slots=True)
class CosyVoice3TrainingFrontend:
    """The narrow frontend surface used by DELTA training and token inspection."""

    tokenizer: Any
    allowed_special: str
    speech_tokenizer_session: Any


@dataclass(frozen=True, slots=True)
class CosyVoice3TrainingRuntime:
    """Pinned upstream model state without inference-only text normalization."""

    model: Any
    frontend: CosyVoice3TrainingFrontend


def load_cosyvoice3_delta_backend(
    *,
    source: CosyVoiceSourceCheckout,
    model_directory: Path,
    adaptation: DeltaAdaptationPlan,
    device: torch.device,
    parameter_dtype: torch.dtype = torch.float32,
) -> LoadedCosyVoice3Backend:
    """Load a local pinned checkpoint; this function never downloads mutable model state."""

    source.import_package()
    if not model_directory.is_dir():
        raise FileNotFoundError(
            f"CosyVoice model directory is missing: {model_directory}; download a pinned "
            "checkpoint before composing the backend"
        )

    runtime = _load_training_runtime(model_directory, device)
    language_model = runtime.model.llm
    freeze_parameters(language_model)
    language_model.speech_embedding = TrainableMaskEmbedding(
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
    language_model.to(device=device, dtype=parameter_dtype)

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


def load_cosyvoice3_delta_inference_backend(
    *,
    source: CosyVoiceSourceCheckout,
    model_directory: Path,
    adaptation: DeltaAdaptationPlan,
    device: torch.device,
    parameter_dtype: torch.dtype = torch.bfloat16,
) -> LoadedCosyVoice3InferenceBackend:
    """Compose DELTA inference with prompt features but no mutable text normalization."""

    loaded = load_cosyvoice3_delta_backend(
        source=source,
        model_directory=model_directory,
        adaptation=adaptation,
        device=device,
        parameter_dtype=parameter_dtype,
    )
    configuration = _load_configuration(model_directory)
    speaker_embedding_session = _load_speaker_embedding_session(model_directory)
    prompt_feature_extractor = configuration["feat_extractor"]

    def extract_prompt_features(waveform: torch.Tensor, sample_rate_hz: int) -> torch.Tensor:
        import torchaudio

        speech = waveform.detach().cpu().unsqueeze(0)
        if sample_rate_hz != 24_000:
            speech = torchaudio.functional.resample(speech, sample_rate_hz, 24_000)
        return prompt_feature_extractor(speech).squeeze(0).transpose(0, 1)

    def extract_speaker_embedding(waveform: torch.Tensor, sample_rate_hz: int) -> torch.Tensor:
        import torchaudio
        from torchaudio.compliance import kaldi

        speech = waveform.detach().cpu().unsqueeze(0)
        if sample_rate_hz != 16_000:
            speech = torchaudio.functional.resample(speech, sample_rate_hz, 16_000)
        features = kaldi.fbank(
            speech,
            num_mel_bins=80,
            dither=0,
            sample_frequency=16_000,
        )
        features = features - features.mean(dim=0, keepdim=True)
        result = speaker_embedding_session.run(
            None,
            {speaker_embedding_session.get_inputs()[0].name: features.unsqueeze(0).numpy()},
        )[0]
        return torch.as_tensor(result.flatten(), dtype=torch.float32)

    return LoadedCosyVoice3InferenceBackend(
        backend=loaded.backend,
        inference_frontend=CosyVoice3InferenceFrontend(
            conditioning_encoder=loaded.backend.conditioning_encoder,
            speech_codec=loaded.backend.speech_codec,
            prompt_feature_extractor=extract_prompt_features,
            speaker_embedding_extractor=extract_speaker_embedding,
            device=device,
        ),
        native_runtime=loaded.native_runtime,
    )


def _load_training_runtime(
    model_directory: Path,
    device: torch.device,
) -> CosyVoice3TrainingRuntime:
    """Load only model/tokenizer state, excluding mutable text-normalizer downloads."""

    import onnxruntime
    from cosyvoice.cli.model import CosyVoice3Model

    configuration = _load_configuration(model_directory)

    model = CosyVoice3Model(
        configuration["llm"],
        configuration["flow"],
        configuration["hift"],
        fp16=False,
    )
    model.load(
        model_directory / "llm.pt",
        model_directory / "flow.pt",
        model_directory / "hift.pt",
    )

    session_options = onnxruntime.SessionOptions()
    session_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.intra_op_num_threads = 1
    provider = (
        ("CUDAExecutionProvider", {"device_id": device.index or 0})
        if device.type == "cuda"
        else "CPUExecutionProvider"
    )
    speech_tokenizer_session = onnxruntime.InferenceSession(
        str(model_directory / "speech_tokenizer_v3.onnx"),
        sess_options=session_options,
        providers=[provider],
    )
    return CosyVoice3TrainingRuntime(
        model=model,
        frontend=CosyVoice3TrainingFrontend(
            tokenizer=configuration["get_tokenizer"](),
            allowed_special=configuration["allowed_special"],
            speech_tokenizer_session=speech_tokenizer_session,
        ),
    )


def _load_configuration(model_directory: Path) -> dict[str, Any]:
    from hyperpyyaml import load_hyperpyyaml

    configuration_path = model_directory / "cosyvoice3.yaml"
    with configuration_path.open(encoding="utf-8") as configuration_file:
        return dict(
            load_hyperpyyaml(
                configuration_file,
                overrides={
                    "qwen_pretrain_path": str(model_directory / "CosyVoice-BlankEN"),
                },
            )
        )


def _load_speaker_embedding_session(model_directory: Path) -> Any:
    import onnxruntime

    session_options = onnxruntime.SessionOptions()
    session_options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    session_options.intra_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(model_directory / "campplus.onnx"),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )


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
        initialize_as_identity=adaptation.local_convolution_initialize_as_identity,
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
