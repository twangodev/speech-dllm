"""The canonical, versioned description of a speech corpus."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Annotated, Any, overload

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from typing_extensions import Self

MANIFEST_SCHEMA_VERSION = 1
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_LANGUAGE_PATTERN = re.compile(r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{1,8})*$")
NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class ValidationIssue(BaseModel):
    """One actionable problem, located at a manifest record or corpus invariant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: NonEmptyString
    message: NonEmptyString
    utterance_id: str | None = None


class ManifestValidationError(ValueError):
    """Raised after collecting every detectable manifest problem."""

    def __init__(self, issues: Sequence[ValidationIssue]) -> None:
        self.issues = tuple(issues)
        details = "\n".join(
            f"- {issue.code}"
            f"{f' [{issue.utterance_id}]' if issue.utterance_id else ''}: "
            f"{issue.message}"
            for issue in self.issues
        )
        super().__init__(f"Manifest validation failed:\n{details}")


class ManifestRecord(BaseModel):
    """A stable training utterance independent of local storage layout."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    utterance_id: NonEmptyString
    audio_uri: NonEmptyString
    audio_sha256: str
    raw_text: NonEmptyString
    normalized_text: NonEmptyString
    language: NonEmptyString
    speaker_id: NonEmptyString
    dataset: NonEmptyString
    split: NonEmptyString
    sample_rate: int = Field(gt=0)
    duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    num_samples: int | None = Field(default=None, gt=0)

    @field_validator("audio_sha256")
    @classmethod
    def validate_sha256(cls, digest: str) -> str:
        normalized = digest.lower()
        if not _SHA256_PATTERN.fullmatch(normalized):
            raise ValueError("audio_sha256 must contain exactly 64 hexadecimal digits")
        return normalized

    @field_validator("language")
    @classmethod
    def validate_language(cls, language: str) -> str:
        if not _LANGUAGE_PATTERN.fullmatch(language):
            raise ValueError("language must be a BCP-47-style language tag")
        return language

    def canonical_payload(self) -> dict[str, object]:
        """Return the stable wire representation used for corpus identity."""

        return self.model_dump(mode="json", exclude_none=True)


class CorpusManifest(Sequence[ManifestRecord]):
    """An immutable, validated collection with content-derived identity."""

    def __init__(self, records: Iterable[ManifestRecord]) -> None:
        self._records = tuple(records)
        self._validate_corpus_invariants()

    def __len__(self) -> int:
        return len(self._records)

    @overload
    def __getitem__(self, index: int) -> ManifestRecord: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[ManifestRecord, ...]: ...

    def __getitem__(
        self,
        index: int | slice,
    ) -> ManifestRecord | tuple[ManifestRecord, ...]:
        return self._records[index]

    def __iter__(self) -> Iterator[ManifestRecord]:
        return iter(self._records)

    @property
    def digest(self) -> str:
        """Hash records by stable ID so Parquet row ordering is immaterial."""

        canonical_records = [
            record.canonical_payload()
            for record in sorted(self._records, key=lambda item: item.utterance_id)
        ]
        payload = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "records": canonical_records,
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def by_utterance_id(self) -> dict[str, ManifestRecord]:
        return {record.utterance_id: record for record in self._records}

    @classmethod
    def from_parquet(cls, path: str | Path) -> Self:
        return cls(read_manifest_parquet(path))

    def _validate_corpus_invariants(self) -> None:
        issues: list[ValidationIssue] = []
        records_by_id: dict[str, list[ManifestRecord]] = defaultdict(list)
        records_by_audio: dict[str, list[ManifestRecord]] = defaultdict(list)

        for record in self._records:
            records_by_id[record.utterance_id].append(record)
            records_by_audio[record.audio_sha256].append(record)
            if record.num_samples is not None:
                described_duration = record.num_samples / record.sample_rate
                tolerance = max(1.0 / record.sample_rate, 1e-6)
                if abs(described_duration - record.duration_seconds) > tolerance:
                    issues.append(
                        ValidationIssue(
                            code="duration_sample_mismatch",
                            utterance_id=record.utterance_id,
                            message=(
                                f"duration_seconds={record.duration_seconds} disagrees with "
                                f"num_samples/sample_rate={described_duration}"
                            ),
                        )
                    )

        for utterance_id, duplicates in records_by_id.items():
            if len(duplicates) > 1:
                issues.append(
                    ValidationIssue(
                        code="duplicate_utterance_id",
                        utterance_id=utterance_id,
                        message=f"appears {len(duplicates)} times",
                    )
                )

        for digest, duplicates in records_by_audio.items():
            splits = sorted({record.split for record in duplicates})
            if len(splits) > 1:
                utterance_ids = ", ".join(record.utterance_id for record in duplicates)
                issues.append(
                    ValidationIssue(
                        code="audio_split_leakage",
                        message=(f"audio {digest} occurs in splits {splits} as {utterance_ids}"),
                    )
                )

        if issues:
            raise ManifestValidationError(issues)


def write_manifest_parquet(
    manifest: CorpusManifest,
    path: str | Path,
) -> Path:
    """Write a validated manifest atomically with its schema identity embedded."""

    pa, parquet = _import_pyarrow()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = [record.canonical_payload() for record in manifest]
    schema = _manifest_arrow_schema(pa).with_metadata(
        {
            b"speech_dllm.schema": b"speech_manifest",
            b"speech_dllm.schema_version": str(MANIFEST_SCHEMA_VERSION).encode("ascii"),
            b"speech_dllm.manifest_sha256": manifest.digest.encode("ascii"),
        }
    )
    table = pa.Table.from_pylist(rows, schema=schema)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        parquet.write_table(table, temporary_path, compression="zstd")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination


def read_manifest_parquet(path: str | Path) -> tuple[ManifestRecord, ...]:
    """Read and validate the exact supported manifest schema."""

    _, parquet = _import_pyarrow()
    source = Path(path)
    table = parquet.read_table(source)
    metadata = table.schema.metadata or {}
    schema_name = metadata.get(b"speech_dllm.schema")
    version = metadata.get(b"speech_dllm.schema_version")
    if schema_name != b"speech_manifest" or version != str(MANIFEST_SCHEMA_VERSION).encode("ascii"):
        raise ValueError(
            f"{source} is not speech manifest schema version {MANIFEST_SCHEMA_VERSION}"
        )

    records = tuple(ManifestRecord.model_validate(row) for row in table.to_pylist())
    manifest = CorpusManifest(records)
    expected_digest = metadata.get(b"speech_dllm.manifest_sha256", b"").decode("ascii")
    if manifest.digest != expected_digest:
        raise ValueError(
            f"Manifest digest mismatch: expected {expected_digest}, got {manifest.digest}"
        )
    return records


def _manifest_arrow_schema(pa: Any) -> Any:
    return pa.schema(
        [
            ("utterance_id", pa.string(), False),
            ("audio_uri", pa.string(), False),
            ("audio_sha256", pa.string(), False),
            ("raw_text", pa.string(), False),
            ("normalized_text", pa.string(), False),
            ("language", pa.string(), False),
            ("speaker_id", pa.string(), False),
            ("dataset", pa.string(), False),
            ("split", pa.string(), False),
            ("sample_rate", pa.int32(), False),
            ("duration_seconds", pa.float64(), False),
            ("num_samples", pa.int64(), True),
        ]
    )


def _import_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as parquet
    except ImportError as error:  # pragma: no cover - dependency error is environment-specific
        raise RuntimeError("Parquet manifests require the 'pyarrow' project dependency") from error
    return pa, parquet
