"""Canonical provenance and append-only records for reproducible runs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
)

from speech_dllm.experiments.recipe_loading import ResolvedRecipe

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class StrictProvenanceModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ArtifactIdentity(StrictProvenanceModel):
    name: NonEmptyString
    uri: NonEmptyString
    sha256: Sha256


class GitState(StrictProvenanceModel):
    repository_root: NonEmptyString
    commit: NonEmptyString
    dirty: bool


class UpstreamState(StrictProvenanceModel):
    name: NonEmptyString
    repository_url: NonEmptyString
    revision: NonEmptyString
    dirty: bool = False


class ProvenanceRecord(StrictProvenanceModel):
    """Inputs required to identify or reconstruct an experiment run."""

    schema_version: Literal[1] = 1
    run_id: NonEmptyString
    created_at: datetime
    recipe_sha256: Sha256
    framework_git: GitState
    upstreams: tuple[UpstreamState, ...] = ()
    checkpoints: tuple[ArtifactIdentity, ...] = ()
    dataset_manifest_sha256: Sha256
    token_cache_sha256: Sha256 | None = None
    package_lock_sha256: Sha256
    hardware: dict[str, JsonValue]
    precision: Literal["bf16", "fp32"]
    seeds: dict[str, int]
    deterministic_algorithms: bool

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include a timezone")
        return value.astimezone(timezone.utc)


class RunRecord(StrictProvenanceModel):
    """One append-only event in a run's machine-readable history."""

    schema_version: Literal[1] = 1
    sequence: int = Field(ge=0)
    timestamp: datetime
    event: Literal["status", "metric", "sample", "checkpoint", "failure"]
    step: int | None = Field(default=None, ge=0)
    payload: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must include a timezone")
        return value.astimezone(timezone.utc)


def capture_git_state(repository_root: str | Path) -> GitState:
    """Capture the exact current checkout without modifying it."""

    root = Path(repository_root).resolve()
    commit = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=normal")
    return GitState(repository_root=str(root), commit=commit, dirty=bool(status))


def write_provenance(record: ProvenanceRecord, path: str | Path) -> Path:
    return _write_json_atomically(
        Path(path),
        record.model_dump(mode="json"),
        refuse_overwrite=True,
    )


class RunRecordWriter:
    """Append canonical JSON records while serializing cooperating local processes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: RunRecord) -> None:
        import fcntl

        encoded = (
            json.dumps(
                record.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
        descriptor = os.open(
            self.path,
            os.O_APPEND | os.O_CREAT | os.O_RDWR,
            0o644,
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            os.lseek(descriptor, 0, os.SEEK_SET)
            existing_payload = os.read(descriptor, os.fstat(descriptor).st_size).decode("utf-8")
            existing_records = tuple(
                RunRecord.model_validate_json(line)
                for line in existing_payload.splitlines()
                if line.strip()
            )
            expected_sequence = len(existing_records)
            if record.sequence != expected_sequence:
                raise ValueError(
                    f"Expected run-record sequence {expected_sequence}, got {record.sequence}"
                )
            remaining = memoryview(encoded)
            while remaining:
                written = os.write(descriptor, remaining)
                remaining = remaining[written:]
            os.fsync(descriptor)
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def read_all(self) -> tuple[RunRecord, ...]:
        if not self.path.exists():
            return ()
        records = tuple(
            RunRecord.model_validate_json(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        sequences = tuple(record.sequence for record in records)
        if sequences != tuple(range(len(records))):
            raise ValueError(f"Run-record sequence is not contiguous in {self.path}: {sequences}")
        return records


class RunDirectory:
    """The single composition point for immutable run identity and mutable events."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @property
    def records(self) -> RunRecordWriter:
        return RunRecordWriter(self.path / "metrics" / "events.jsonl")

    def initialize(
        self,
        resolved_recipe: ResolvedRecipe,
        provenance: ProvenanceRecord,
    ) -> None:
        if provenance.recipe_sha256 != resolved_recipe.digest:
            raise ValueError("Provenance recipe hash does not match resolved recipe")
        if self.path.exists():
            raise FileExistsError(f"Run directory already exists: {self.path}")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = Path(tempfile.mkdtemp(prefix=f".{self.path.name}.", dir=self.path.parent))
        try:
            for child in ("checkpoints", "samples", "metrics"):
                (temporary_path / child).mkdir()
            _write_json_atomically(
                temporary_path / "config.resolved.json",
                json.loads(resolved_recipe.canonical_json),
                refuse_overwrite=True,
            )
            write_provenance(provenance, temporary_path / "provenance.json")
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path.exists():
                import shutil

                shutil.rmtree(temporary_path)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomically(
    path: Path,
    payload: dict[str, Any],
    *,
    refuse_overwrite: bool,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if refuse_overwrite and path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable record: {path}")
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if refuse_overwrite and path.exists():
            raise FileExistsError(f"Refusing to overwrite immutable record: {path}")
        os.replace(temporary_name, path)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
    return path


def _git(root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ("git", "-C", str(root), *arguments),
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()
