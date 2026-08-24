"""Validation that requires opening the audio assets referenced by a manifest."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated
from urllib.parse import unquote, urlparse

from pydantic import BaseModel, ConfigDict, Field

from speech_dllm.data.speech_manifest import (
    CorpusManifest,
    ManifestValidationError,
    ValidationIssue,
)


class AudioValidationOptions(BaseModel):
    """Bounds for expensive, local audio checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verify_sha256: bool = True
    duration_tolerance_seconds: Annotated[float, Field(ge=0)] = 0.02
    block_size_frames: Annotated[int, Field(gt=0)] = 1_048_576


DEFAULT_AUDIO_VALIDATION_OPTIONS = AudioValidationOptions()


def validate_audio_assets(
    manifest: CorpusManifest,
    options: AudioValidationOptions = DEFAULT_AUDIO_VALIDATION_OPTIONS,
) -> None:
    """Verify decodability, finiteness, sample rate, duration, and content hashes."""

    try:
        import numpy as np
        import soundfile as sf
    except ImportError as error:  # pragma: no cover - dependency error is environment-specific
        raise RuntimeError(
            "Audio validation requires the 'numpy' and 'soundfile' project dependencies"
        ) from error

    issues: list[ValidationIssue] = []
    for record in manifest:
        path = _local_audio_path(record.audio_uri)
        if path is None:
            issues.append(
                ValidationIssue(
                    code="unsupported_audio_uri",
                    utterance_id=record.utterance_id,
                    message=(
                        f"only local paths and file:// URIs can be validated: {record.audio_uri}"
                    ),
                )
            )
            continue
        if not path.is_file():
            issues.append(
                ValidationIssue(
                    code="audio_missing",
                    utterance_id=record.utterance_id,
                    message=f"audio asset does not exist: {path}",
                )
            )
            continue

        try:
            with sf.SoundFile(path) as audio:
                actual_sample_rate = audio.samplerate
                frame_count = len(audio)
                contains_non_finite = False
                while True:
                    frames = audio.read(
                        frames=options.block_size_frames,
                        dtype="float32",
                        always_2d=True,
                    )
                    if frames.size == 0:
                        break
                    if not np.isfinite(frames).all():
                        contains_non_finite = True
                        break
        except (OSError, RuntimeError) as error:
            issues.append(
                ValidationIssue(
                    code="audio_decode_failure",
                    utterance_id=record.utterance_id,
                    message=str(error),
                )
            )
            continue

        if contains_non_finite:
            issues.append(
                ValidationIssue(
                    code="audio_non_finite",
                    utterance_id=record.utterance_id,
                    message="decoded audio contains NaN or infinity",
                )
            )
        if actual_sample_rate != record.sample_rate:
            issues.append(
                ValidationIssue(
                    code="sample_rate_mismatch",
                    utterance_id=record.utterance_id,
                    message=f"manifest={record.sample_rate}, decoded={actual_sample_rate}",
                )
            )
        actual_duration = frame_count / actual_sample_rate
        if abs(actual_duration - record.duration_seconds) > options.duration_tolerance_seconds:
            issues.append(
                ValidationIssue(
                    code="duration_mismatch",
                    utterance_id=record.utterance_id,
                    message=f"manifest={record.duration_seconds}, decoded={actual_duration}",
                )
            )
        if options.verify_sha256:
            actual_digest = _sha256_file(path)
            if actual_digest != record.audio_sha256:
                issues.append(
                    ValidationIssue(
                        code="audio_hash_mismatch",
                        utterance_id=record.utterance_id,
                        message=f"manifest={record.audio_sha256}, actual={actual_digest}",
                    )
                )

    if issues:
        raise ManifestValidationError(issues)


def _local_audio_path(audio_uri: str) -> Path | None:
    parsed = urlparse(audio_uri)
    if parsed.scheme == "":
        return Path(audio_uri)
    if parsed.scheme == "file" and parsed.netloc in {"", "localhost"}:
        return Path(unquote(parsed.path))
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
