"""Pinned Seed-TTS objective-test-set import and qualification."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from speech_dllm.evaluation.speech_manifest import (
    SpeechEvaluationCase,
    SpeechEvaluationManifest,
)

SEED_TTS_EVAL_REPOSITORY = "zhaochenyang20/seed-tts-eval"
SEED_TTS_EVAL_REVISION = "8f5e1aa2a35d42f42e940074c1983358b9491f89"
SEED_TTS_ENGLISH_CASE_COUNT = 1_088


@dataclass(frozen=True, slots=True)
class SeedTtsManifestMaterialization:
    manifest: SpeechEvaluationManifest
    provenance_path: Path
    dataset_digest: str
    source_meta_digest: str
    prompt_audio_count: int
    reference_audio_count: int


@dataclass(frozen=True, slots=True)
class SeedTtsEvaluationSet:
    """Convert one official-style pipe-delimited split into the framework contract."""

    root: Path
    language: str = "en"
    meta_filename: str = "meta.lst"
    expected_case_count: int = SEED_TTS_ENGLISH_CASE_COUNT
    source_repository: str = SEED_TTS_EVAL_REPOSITORY
    source_revision: str = SEED_TTS_EVAL_REVISION

    def __post_init__(self) -> None:
        if not self.language.strip() or Path(self.language).name != self.language:
            raise ValueError("Seed-TTS language must be a directory name")
        if Path(self.meta_filename).name != self.meta_filename:
            raise ValueError("Seed-TTS meta_filename must be a filename")
        if self.expected_case_count <= 0:
            raise ValueError("Seed-TTS expected_case_count must be positive")
        if not self.source_repository.strip() or not self.source_revision.strip():
            raise ValueError("Seed-TTS source repository and revision are required")

    @property
    def meta_path(self) -> Path:
        return self.root.expanduser().resolve() / self.language / self.meta_filename

    def cases(self) -> tuple[SpeechEvaluationCase, ...]:
        meta_path = self.meta_path
        if not meta_path.is_file():
            raise FileNotFoundError(f"Seed-TTS metadata is missing: {meta_path}")
        cases = tuple(
            self._parse_line(line, line_number=line_number)
            for line_number, line in enumerate(
                meta_path.read_text(encoding="utf-8").splitlines(),
                start=1,
            )
            if line.strip()
        )
        if len(cases) != self.expected_case_count:
            raise ValueError(
                f"Seed-TTS {self.language}/{self.meta_filename} contains {len(cases)} cases; "
                f"expected {self.expected_case_count}"
            )
        case_ids = tuple(case.case_id for case in cases)
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("Seed-TTS metadata contains duplicate utterance IDs")
        missing_paths = tuple(
            sorted(
                {
                    path
                    for case in cases
                    for path in (case.prompt_audio_path, case.reference_audio_path)
                    if path is not None and not path.is_file()
                }
            )
        )
        if missing_paths:
            preview = [str(path) for path in missing_paths[:5]]
            raise FileNotFoundError(
                f"Seed-TTS audio coverage is incomplete: {len(missing_paths)} missing; "
                f"first paths: {preview}"
            )
        return cases

    def materialize(self, destination: str | Path) -> SeedTtsManifestMaterialization:
        cases = self.cases()
        manifest_path = Path(destination).expanduser().resolve()
        encoded_lines = tuple(
            json.dumps(
                _portable_case_payload(case, manifest_path.parent),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            for case in cases
        )
        _write_if_absent_or_identical(manifest_path, "\n".join(encoded_lines) + "\n")
        manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)

        audio_paths = tuple(
            sorted(
                {
                    path
                    for case in cases
                    for path in (case.prompt_audio_path, case.reference_audio_path)
                    if path is not None
                }
            )
        )
        dataset_digest = _dataset_digest(self.meta_path, audio_paths, self.root)
        source_meta_digest = _sha256_file(self.meta_path)
        prompt_audio_count = len({case.prompt_audio_path for case in cases})
        reference_audio_count = len(
            {case.reference_audio_path for case in cases if case.reference_audio_path is not None}
        )
        provenance_path = manifest_path.with_name(f"{manifest_path.stem}.provenance.json")
        provenance = {
            "case_count": len(cases),
            "dataset_sha256": dataset_digest,
            "language": self.language,
            "manifest_sha256": manifest.digest,
            "prompt_audio_count": prompt_audio_count,
            "reference_audio_count": reference_audio_count,
            "source_meta": str(self.meta_path.relative_to(self.root.expanduser().resolve())),
            "source_meta_sha256": source_meta_digest,
            "source_repository": self.source_repository,
            "source_revision": self.source_revision,
        }
        _write_if_absent_or_identical(
            provenance_path,
            json.dumps(provenance, sort_keys=True, indent=2) + "\n",
        )
        return SeedTtsManifestMaterialization(
            manifest=manifest,
            provenance_path=provenance_path,
            dataset_digest=dataset_digest,
            source_meta_digest=source_meta_digest,
            prompt_audio_count=prompt_audio_count,
            reference_audio_count=reference_audio_count,
        )

    def _parse_line(self, line: str, *, line_number: int) -> SpeechEvaluationCase:
        columns = tuple(column.strip() for column in line.split("|"))
        if len(columns) not in {4, 5} or any(not column for column in columns):
            raise ValueError(
                f"invalid Seed-TTS metadata at {self.meta_path}:{line_number}; "
                "expected four or five non-empty pipe-delimited columns"
            )
        utterance_id, prompt_text, prompt_reference, target_text = columns[:4]
        prompt_audio_path = (self.meta_path.parent / prompt_reference).resolve()
        reference_audio_path = (
            (self.meta_path.parent / columns[4]).resolve() if len(columns) == 5 else None
        )
        return SpeechEvaluationCase(
            case_id=utterance_id,
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            target_text=target_text,
            prompt_utterance_id=Path(prompt_reference).stem,
            target_utterance_id=utterance_id,
            reference_audio_path=reference_audio_path,
        )


def _portable_case_payload(case: SpeechEvaluationCase, manifest_parent: Path) -> dict[str, object]:
    payload = case.model_dump(mode="json")
    payload["prompt_audio_path"] = os.path.relpath(case.prompt_audio_path, manifest_parent)
    if case.reference_audio_path is not None:
        payload["reference_audio_path"] = os.path.relpath(
            case.reference_audio_path,
            manifest_parent,
        )
    return payload


def _dataset_digest(meta_path: Path, audio_paths: tuple[Path, ...], root: Path) -> str:
    canonical_root = root.expanduser().resolve()
    digest = hashlib.sha256()
    for path in (meta_path, *audio_paths):
        relative = path.relative_to(canonical_root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_if_absent_or_identical(path: Path, content: str) -> None:
    if path.is_file():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"refusing to replace different immutable evidence: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
