"""Native CosyVoice3 autoregressive baseline behind the evaluation contract."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from speech_dllm.backends.cosyvoice3.model_snapshot import (
    CosyVoice3ModelSnapshot,
    parse_hugging_face_checkpoint,
)
from speech_dllm.backends.cosyvoice3.source_checkout import CosyVoiceSourceCheckout
from speech_dllm.evaluation.artifacts import (
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
)
from speech_dllm.evaluation.speech_manifest import SpeechEvaluationCase
from speech_dllm.experiments import ResolvedRecipe


@dataclass(frozen=True, slots=True)
class CosyVoice3AutoregressiveGenerator:
    """Generate with the frozen upstream AR model for a matched baseline."""

    runtime: Any
    recipe_digest: str
    checkpoint_digest: str
    checkpoint_step: int | None = None

    @classmethod
    def load(
        cls,
        resolved_recipe: ResolvedRecipe,
        *,
        source_directory: str | Path,
        model_directory: str | Path,
        device: str = "cuda",
    ) -> CosyVoice3AutoregressiveGenerator:
        recipe = resolved_recipe.recipe
        if recipe.backend.name != "cosyvoice3":
            raise ValueError("CosyVoice AR evaluation requires backend.name='cosyvoice3'")
        selected_device = torch.device(device)
        if selected_device.type != "cuda" or selected_device.index not in {None, 0}:
            raise ValueError("native CosyVoice AR evaluation currently supports cuda:0 only")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

        upstream_revision = recipe.backend.upstream_revision
        checkpoint_reference = recipe.backend.checkpoint
        if upstream_revision is None or checkpoint_reference is None:
            raise ValueError("CosyVoice recipe must pin source and model revisions")
        source = CosyVoiceSourceCheckout(
            Path(source_directory).expanduser().resolve(),
            upstream_revision,
        )
        source.import_package()
        model_path = Path(model_directory).expanduser().resolve()
        _, model_revision = parse_hugging_face_checkpoint(checkpoint_reference)
        snapshot = CosyVoice3ModelSnapshot(model_path, model_revision)
        snapshot.qualify()

        from cosyvoice.cli.cosyvoice import CosyVoice3

        runtime = CosyVoice3(
            str(model_path),
            load_trt=False,
            load_vllm=False,
            fp16=True,
        )
        identity = {
            "backend": "cosyvoice3",
            "checkpoint": checkpoint_reference,
            "generation": "native_autoregressive",
            "precision": "fp16",
            "speed": 1.0,
            "stream": False,
            "text_frontend": True,
            "upstream_revision": upstream_revision,
        }
        return cls(
            runtime=runtime,
            recipe_digest=_canonical_digest(identity),
            checkpoint_digest=_snapshot_identity(model_path),
        )

    def generate(
        self,
        case: SpeechEvaluationCase,
        *,
        seed: int,
        output_audio_path: Path,
    ) -> GenerationArtifact:
        output_path = output_audio_path.expanduser().resolve()
        artifact_path = output_path.with_name(f"{output_path.stem}.artifact.json")
        existing = tuple(path for path in (output_path, artifact_path) if path.exists())
        if existing:
            raise FileExistsError(
                f"AR sample outputs already exist: {[str(path) for path in existing]}"
            )

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        prompt_waveform = _load_prompt_audio(case.prompt_audio_path, self.runtime.sample_rate)
        started = perf_counter()
        fragments = tuple(
            self.runtime.inference_zero_shot(
                case.target_text,
                case.prompt_text,
                prompt_waveform,
                stream=False,
                speed=1.0,
                text_frontend=True,
            )
        )
        if not fragments:
            raise RuntimeError(f"native CosyVoice produced no audio for {case.case_id!r}")
        waveform = torch.cat(tuple(fragment["tts_speech"] for fragment in fragments), dim=1)
        if waveform.ndim != 2 or waveform.shape[0] != 1 or waveform.shape[1] == 0:
            raise ValueError(
                f"native CosyVoice returned an invalid waveform shape {waveform.shape}"
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end_to_end_seconds = perf_counter() - started
        output_path.parent.mkdir(parents=True, exist_ok=True)
        _write_audio(output_path, waveform[0], self.runtime.sample_rate)
        audio_duration_seconds = waveform.shape[1] / self.runtime.sample_rate
        artifact = GenerationArtifact(
            case=EvaluationCase(
                case_id=case.case_id,
                target_utterance_id=case.target_utterance_id or case.case_id,
                prompt_utterance_id=case.prompt_utterance_id,
                text=case.target_text,
            ),
            status=ArtifactStatus.SUCCEEDED,
            recipe_digest=self.recipe_digest,
            checkpoint_digest=self.checkpoint_digest,
            audio_path=output_path,
            metrics={
                "audio_duration_seconds": audio_duration_seconds,
                "end_to_end_rtf": end_to_end_seconds / audio_duration_seconds,
                "end_to_end_seconds": end_to_end_seconds,
            },
        )
        artifact.write(artifact_path)
        return artifact


def _load_prompt_audio(path: Path, sample_rate_hz: int) -> torch.Tensor:
    import soundfile
    from scipy import signal

    audio, source_sample_rate_hz = soundfile.read(path, always_2d=True, dtype="float32")
    waveform = audio.mean(axis=1)
    if source_sample_rate_hz != sample_rate_hz:
        waveform = signal.resample(
            waveform,
            int(len(waveform) * sample_rate_hz / source_sample_rate_hz),
        )
    return torch.from_numpy(waveform).unsqueeze(0)


def _write_audio(path: Path, waveform: torch.Tensor, sample_rate_hz: int) -> None:
    import soundfile

    soundfile.write(path, waveform.detach().to(torch.float32).cpu().numpy(), sample_rate_hz)


def _snapshot_identity(model_directory: Path) -> str:
    metadata_root = model_directory / ".cache" / "huggingface" / "download"
    identity: dict[str, str] = {}
    for relative_name in ("llm.pt", "flow.pt", "hift.pt"):
        metadata_path = metadata_root / f"{relative_name}.metadata"
        lines = metadata_path.read_text(encoding="utf-8").splitlines()
        if len(lines) < 2 or not lines[1]:
            raise ValueError(
                f"CosyVoice snapshot metadata has no artifact identity: {metadata_path}"
            )
        identity[relative_name] = lines[1]
    return _canonical_digest(identity)


def _canonical_digest(payload: Mapping[str, str | float | bool]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
