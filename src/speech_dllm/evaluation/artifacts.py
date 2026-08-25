"""Immutable records connecting evaluation inputs to generated evidence."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from pydantic import TypeAdapter


class ArtifactStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    case_id: str
    target_utterance_id: str
    prompt_utterance_id: str | None = None
    text: str | None = None
    language: str | None = None

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("case_id cannot be empty")
        if not self.target_utterance_id.strip():
            raise ValueError("target_utterance_id cannot be empty")


@dataclass(frozen=True, slots=True)
class GenerationTimings:
    denoising_seconds: float
    rendering_seconds: float
    end_to_end_seconds: float
    audio_duration_seconds: float
    denoiser_calls: int

    def __post_init__(self) -> None:
        values = (
            self.denoising_seconds,
            self.rendering_seconds,
            self.end_to_end_seconds,
            self.audio_duration_seconds,
        )
        if any(value < 0 for value in values):
            raise ValueError("generation timings cannot be negative")
        if self.denoiser_calls < 0:
            raise ValueError("denoiser_calls cannot be negative")


@dataclass(frozen=True, slots=True)
class GenerationArtifact:
    case: EvaluationCase
    status: ArtifactStatus
    recipe_digest: str
    checkpoint_digest: str
    requested_length_frames: int | None = None
    predicted_length_frames: int | None = None
    token_path: Path | None = None
    audio_path: Path | None = None
    trace_path: Path | None = None
    timings: GenerationTimings | None = None
    failure: str | None = None
    metrics: Mapping[str, float] = field(default_factory=dict[str, float])

    def __post_init__(self) -> None:
        for name, value in (
            ("requested_length_frames", self.requested_length_frames),
            ("predicted_length_frames", self.predicted_length_frames),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.status == ArtifactStatus.SUCCEEDED and self.failure is not None:
            raise ValueError("a succeeded artifact cannot contain a failure")
        if self.status == ArtifactStatus.FAILED and not self.failure:
            raise ValueError("a failed artifact must describe its failure")
        if not self.recipe_digest or not self.checkpoint_digest:
            raise ValueError("recipe and checkpoint digests are required")

    def to_json_dict(self) -> dict[str, object]:
        payload = asdict(self)
        for key in ("token_path", "audio_path", "trace_path"):
            value = payload[key]
            payload[key] = str(value) if value is not None else None
        payload["status"] = self.status.value
        return payload

    def write(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(self.to_json_dict(), sort_keys=True, indent=2) + "\n"
        _atomic_write_text(destination, encoded)

    @classmethod
    def read(cls, path: str | Path) -> GenerationArtifact:
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        return TypeAdapter(cls).validate_python(payload)


def _atomic_write_text(destination: Path, content: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
