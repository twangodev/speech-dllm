"""Strict, content-addressed manifests for prompt-conditioned TTS evaluation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class SpeechEvaluationCase(BaseModel):
    """One backend-neutral prompt, target, and optional reference waveform."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: NonEmptyText
    prompt_audio_path: Path
    prompt_text: NonEmptyText
    target_text: NonEmptyText
    prompt_utterance_id: NonEmptyText | None = None
    target_utterance_id: NonEmptyText | None = None
    language: NonEmptyText | None = None
    reference_audio_path: Path | None = None
    target_frames: int | None = Field(default=None, gt=0)
    instruction: NonEmptyText | None = None

    @field_validator("case_id")
    @classmethod
    def require_filename_safe_case_id(cls, value: str) -> str:
        if value in {".", ".."} or Path(value).name != value:
            raise ValueError("case_id must be a single filename-safe component")
        if any(character not in _CASE_ID_CHARACTERS for character in value):
            raise ValueError("case_id may contain only letters, digits, '.', '_', and '-'")
        return value


@dataclass(frozen=True, slots=True)
class SpeechEvaluationManifest:
    source_path: Path
    digest: str
    cases: tuple[SpeechEvaluationCase, ...]

    @classmethod
    def from_jsonl(cls, path: str | Path) -> SpeechEvaluationManifest:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"evaluation manifest is missing: {source}")
        content = source.read_bytes()
        cases: list[SpeechEvaluationCase] = []
        seen_case_ids: set[str] = set()
        for line_number, encoded_line in enumerate(content.splitlines(), start=1):
            if not encoded_line.strip():
                continue
            try:
                parsed = SpeechEvaluationCase.model_validate_json(encoded_line)
            except ValueError as error:
                raise ValueError(f"invalid evaluation case at {source}:{line_number}") from error
            if parsed.case_id in seen_case_ids:
                raise ValueError(f"duplicate evaluation case_id {parsed.case_id!r}")
            seen_case_ids.add(parsed.case_id)
            cases.append(_resolve_case_paths(parsed, source.parent))
        if not cases:
            raise ValueError(f"evaluation manifest contains no cases: {source}")
        return cls(
            source_path=source,
            digest=hashlib.sha256(content).hexdigest(),
            cases=tuple(cases),
        )


_CASE_ID_CHARACTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def _resolve_case_paths(case: SpeechEvaluationCase, parent: Path) -> SpeechEvaluationCase:
    prompt_path = _resolve_path(case.prompt_audio_path, parent)
    if not prompt_path.is_file():
        raise FileNotFoundError(f"prompt audio is missing for {case.case_id!r}: {prompt_path}")
    reference_path = (
        _resolve_path(case.reference_audio_path, parent)
        if case.reference_audio_path is not None
        else None
    )
    if reference_path is not None and not reference_path.is_file():
        raise FileNotFoundError(
            f"reference audio is missing for {case.case_id!r}: {reference_path}"
        )
    return case.model_copy(
        update={
            "prompt_audio_path": prompt_path,
            "reference_audio_path": reference_path,
        }
    )


def _resolve_path(path: Path, parent: Path) -> Path:
    expanded = path.expanduser()
    return (expanded if expanded.is_absolute() else parent / expanded).resolve()
