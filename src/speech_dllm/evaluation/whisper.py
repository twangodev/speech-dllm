"""Pinned local Whisper transcription for paper-compatible TTS evaluation."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from speech_dllm.evaluation.speech_scoring import SpeechEvaluationScoringProfile

_WHISPER_SNAPSHOT_FILES = (
    "added_tokens.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "normalizer.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


class WhisperLargeV3Transcriber:
    """Keep one local Whisper model resident and transcribe ordered audio batches."""

    def __init__(
        self,
        model_directory: str | Path,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.model_directory = Path(model_directory).expanduser().resolve()
        if not self.model_directory.is_dir():
            raise FileNotFoundError(f"Whisper model directory is missing: {self.model_directory}")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        self.dtype = dtype
        self._model_digest: str | None = None
        self.processor: Any = WhisperProcessor.from_pretrained(
            self.model_directory,
            local_files_only=True,
        )
        model: Any = _load_whisper_model(
            WhisperForConditionalGeneration,
            self.model_directory,
            dtype,
        )
        self.model: Any = model.to(self.device)
        self.model.eval()

    def scoring_profile(
        self,
        *,
        batch_size: int,
        verification_pass_count: int = 1,
    ) -> SpeechEvaluationScoringProfile:
        if self.dtype not in (torch.float16, torch.float32):
            raise ValueError(f"unsupported Whisper scoring dtype: {self.dtype}")
        if self._model_digest is None:
            self._model_digest = whisper_snapshot_digest(self.model_directory)
        return SpeechEvaluationScoringProfile(
            transcriber_name="whisper-large-v3",
            transcriber_implementation_identity="speech-dllm-whisper-attention-mask-v1",
            transcriber_model_directory=self.model_directory,
            transcriber_model_digest=self._model_digest,
            transcription_dtype="float16" if self.dtype is torch.float16 else "float32",
            transcription_batch_size=batch_size,
            verification_pass_count=verification_pass_count,
            language="english",
            task="transcribe",
            word_error_metric_identity="seed-tts-english-wer-v1",
        )

    @torch.inference_mode()
    def transcribe(
        self,
        audio_paths: Sequence[str | Path],
        *,
        batch_size: int = 8,
    ) -> tuple[str, ...]:
        if not audio_paths:
            return ()
        if batch_size <= 0:
            raise ValueError("Whisper batch_size must be positive")
        resolved_paths = tuple(Path(path).expanduser().resolve() for path in audio_paths)
        missing = tuple(path for path in resolved_paths if not path.is_file())
        if missing:
            raise FileNotFoundError(f"audio paths are missing: {[str(path) for path in missing]}")

        forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language="english",
            task="transcribe",
        )
        transcripts: list[str] = []
        for offset in range(0, len(resolved_paths), batch_size):
            batch_paths = resolved_paths[offset : offset + batch_size]
            waveforms = [_load_16khz_audio(path) for path in batch_paths]
            processed = self.processor(
                waveforms,
                sampling_rate=16_000,
                return_tensors="pt",
                return_attention_mask=True,
            )
            features = processed.input_features.to(device=self.device, dtype=self.dtype)
            attention_mask = processed.attention_mask.to(device=self.device)
            predicted_ids = self.model.generate(
                features,
                attention_mask=attention_mask,
                forced_decoder_ids=forced_decoder_ids,
            )
            transcripts.extend(self.processor.batch_decode(predicted_ids, skip_special_tokens=True))
        return tuple(transcripts)


def _load_16khz_audio(path: Path) -> Any:
    import soundfile
    from scipy import signal

    audio, sample_rate_hz = soundfile.read(path, always_2d=True, dtype="float32")
    waveform = audio.mean(axis=1)
    if sample_rate_hz != 16_000:
        waveform = signal.resample(waveform, int(len(waveform) * 16_000 / sample_rate_hz))
    return waveform


def _load_whisper_model(model_class: Any, model_directory: Path, dtype: torch.dtype) -> Any:
    loading_options = {
        "low_cpu_mem_usage": True,
        "use_safetensors": True,
        "local_files_only": True,
    }
    try:
        return model_class.from_pretrained(
            model_directory,
            dtype=dtype,
            **loading_options,
        )
    except TypeError as error:
        if "unexpected keyword argument 'dtype'" not in str(error):
            raise
        return model_class.from_pretrained(
            model_directory,
            torch_dtype=dtype,
            **loading_options,
        )


def whisper_snapshot_digest(model_directory: str | Path) -> str:
    """Hash the exact local files that define a Whisper snapshot."""

    resolved_directory = Path(model_directory).expanduser().resolve()
    if not resolved_directory.is_dir():
        raise FileNotFoundError(f"Whisper model directory is missing: {resolved_directory}")
    digest = hashlib.sha256()
    for relative_name in _WHISPER_SNAPSHOT_FILES:
        path = resolved_directory / relative_name
        if not path.is_file():
            raise FileNotFoundError(f"Whisper snapshot file is missing: {path}")
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
