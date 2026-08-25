"""Pinned adapter for the official Seed-TTS WavLM speaker-similarity metric."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch.nn import functional

SEED_TTS_EVALUATOR_REVISION = "752f4297f090c46bb1a55a1f7439e5944ddefe8d"
S3PRL_WAVLM_LOADER_REVISION = "ec8064b5889f81ca460fbe2c094ce576a6f120b7"
S3PRL_WAVLM_CHECKPOINT_SHA256 = (
    "6fb4b3c3e6aa567f0a997b30855859cb81528ee8078802af439f7b2da0bf100f"
)
WAVLM_LARGE_SV_CHECKPOINT_SHA256 = (
    "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"
)
_TRAINING_ONLY_CHECKPOINT_KEYS = frozenset({"loss_calculator.projection.weight"})


@dataclass(slots=True)
class SeedTtsWavLmSpeakerSimilarity:
    """Score full-utterance cosine similarity with the official WavLM-ECAPA model."""

    model: Any
    model_digest: str
    device: torch.device = field(default_factory=lambda: torch.device("cuda"))
    _embedding_cache: dict[Path, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        *,
        checkpoint_path: str | Path,
        s3prl_checkpoint_path: str | Path,
        evaluator_source_directory: str | Path,
        s3prl_source_directory: str | Path,
        device: str = "cuda",
    ) -> SeedTtsWavLmSpeakerSimilarity:
        selected_device = torch.device(device)
        if selected_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        evaluator_source = _qualify_git_checkout(
            evaluator_source_directory,
            expected_revision=SEED_TTS_EVALUATOR_REVISION,
        )
        s3prl_source = _qualify_git_checkout(
            s3prl_source_directory,
            expected_revision=S3PRL_WAVLM_LOADER_REVISION,
        )
        checkpoint = Path(checkpoint_path).expanduser().resolve()
        checkpoint_digest = _sha256_file(checkpoint)
        if checkpoint_digest != WAVLM_LARGE_SV_CHECKPOINT_SHA256:
            raise ValueError(
                "Seed-TTS WavLM checkpoint digest mismatch: "
                f"expected {WAVLM_LARGE_SV_CHECKPOINT_SHA256}, received {checkpoint_digest}"
            )
        s3prl_checkpoint = Path(s3prl_checkpoint_path).expanduser().resolve()
        s3prl_checkpoint_digest = _sha256_file(s3prl_checkpoint)
        if s3prl_checkpoint_digest != S3PRL_WAVLM_CHECKPOINT_SHA256:
            raise ValueError(
                "s3prl WavLM checkpoint digest mismatch: "
                f"expected {S3PRL_WAVLM_CHECKPOINT_SHA256}, "
                f"received {s3prl_checkpoint_digest}"
            )

        ecapa_module = _load_ecapa_module(evaluator_source)
        with _local_s3prl_torch_hub(s3prl_source, s3prl_checkpoint):
            model = ecapa_module.ECAPA_TDNN_SMALL(
                feat_dim=1024,
                feat_type="wavlm_large",
                config_path=None,
            )
        checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        incompatible = model.load_state_dict(checkpoint_state["model"], strict=False)
        _validate_checkpoint_coverage(
            missing_keys=incompatible.missing_keys,
            unexpected_keys=incompatible.unexpected_keys,
        )
        model.to(selected_device).eval()
        identity = {
            "checkpoint_sha256": checkpoint_digest,
            "evaluator_revision": SEED_TTS_EVALUATOR_REVISION,
            "metric": "full_utterance_cosine_similarity",
            "model": "wavlm_large_ecapa_tdnn",
            "sample_rate_hz": 16_000,
            "s3prl_checkpoint_sha256": s3prl_checkpoint_digest,
            "s3prl_revision": S3PRL_WAVLM_LOADER_REVISION,
        }
        return cls(
            model=model,
            model_digest=_canonical_digest(identity),
            device=selected_device,
        )

    def score(
        self,
        reference_audio_path: str | Path,
        synthesized_audio_path: str | Path,
    ) -> float:
        reference_embedding = self._embedding(reference_audio_path)
        synthesized_embedding = self._embedding(synthesized_audio_path)
        return float(
            functional.cosine_similarity(reference_embedding, synthesized_embedding).item()
        )

    def _embedding(self, audio_path: str | Path) -> torch.Tensor:
        path = Path(audio_path).expanduser().resolve()
        cached = self._embedding_cache.get(path)
        if cached is not None:
            return cached
        waveform = _load_mono_audio(path, device=self.device)
        with torch.inference_mode():
            embedding = self.model(waveform).detach()
        self._embedding_cache[path] = embedding
        return embedding


def _load_mono_audio(path: Path, *, device: torch.device) -> torch.Tensor:
    import soundfile
    import torchaudio

    audio, sample_rate_hz = soundfile.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio[:, 0]
    waveform = torch.from_numpy(audio).unsqueeze(0).to(torch.float32)
    if sample_rate_hz != 16_000:
        waveform = torchaudio.transforms.Resample(
            orig_freq=sample_rate_hz,
            new_freq=16_000,
        )(waveform)
    return waveform.to(device)


def _qualify_git_checkout(path: str | Path, *, expected_revision: str) -> Path:
    source = Path(path).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"pinned source checkout is missing: {source}")
    completed = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    actual_revision = completed.stdout.strip()
    if actual_revision != expected_revision:
        raise ValueError(
            f"source checkout revision mismatch for {source}: "
            f"expected {expected_revision}, received {actual_revision}"
        )
    return source


def _load_ecapa_module(evaluator_source: Path) -> ModuleType:
    source_path = (
        evaluator_source
        / "thirdparty"
        / "UniSpeech"
        / "downstreams"
        / "speaker_verification"
        / "models"
        / "ecapa_tdnn.py"
    )
    module_name = "_speech_dllm_seed_tts_ecapa_tdnn"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import official Seed-TTS ECAPA model from {source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _local_s3prl_torch_hub(
    source_directory: Path,
    checkpoint_path: Path,
) -> Generator[None, None, None]:
    original_load: Any = torch.hub.load

    def load(repo_or_dir: str, model: str, *args: Any, **kwargs: Any) -> Any:
        if repo_or_dir != "s3prl/s3prl":
            return original_load(repo_or_dir, model, *args, **kwargs)
        if model != "wavlm_large" or args or kwargs:
            raise ValueError("official Seed-TTS evaluator requested an unexpected s3prl model")
        sys.path.insert(0, str(source_directory))
        wavlm_hub = importlib.import_module("s3prl.upstream.wavlm.hubconf")
        s3prl_file = getattr(sys.modules["s3prl"], "__file__", None)
        if s3prl_file is None:
            raise ImportError("imported s3prl package has no filesystem location")
        loaded_source = Path(s3prl_file).resolve().parents[1]
        if loaded_source != source_directory:
            raise ImportError(
                f"s3prl was imported from {loaded_source}, expected {source_directory}"
            )
        return wavlm_hub.wavlm_local(
            str(checkpoint_path),
        )

    torch.hub.load = load
    try:
        yield
    finally:
        torch.hub.load = original_load
        if sys.path[0] == str(source_directory):
            sys.path.pop(0)


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"model checkpoint is missing: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_checkpoint_coverage(
    *,
    missing_keys: Sequence[str],
    unexpected_keys: Sequence[str],
) -> None:
    inference_unexpected_keys = sorted(
        set(unexpected_keys).difference(_TRAINING_ONLY_CHECKPOINT_KEYS)
    )
    if missing_keys or inference_unexpected_keys:
        raise ValueError(
            "official WavLM checkpoint does not exactly cover the pinned inference model: "
            f"missing={list(missing_keys)}, unexpected={inference_unexpected_keys}"
        )


def _canonical_digest(payload: Mapping[str, str | int]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
