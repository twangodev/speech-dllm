"""Import CV3-Eval and ZTTS1-Eval keyed benchmark directories."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from speech_dllm.evaluation.speech_manifest import (
    SpeechEvaluationCase,
    SpeechEvaluationManifest,
)


class KeyedSpeechBenchmark(str, Enum):
    CV3_EVAL = "cv3-eval"
    ZTTS1_EVAL = "ztts1-eval"

    @property
    def repository(self) -> str:
        return {
            self.CV3_EVAL: "QwenAudio/CV3-Eval",
            self.ZTTS1_EVAL: "Zyphra/ZTTS1-Eval",
        }[self]

    @property
    def revision(self) -> str:
        return {
            self.CV3_EVAL: "68b7682a410d048308d1a12f2fbc266770cd23d5",
            self.ZTTS1_EVAL: "93660731c7b8d5e70935975fe7a6c7ed48451a7b",
        }[self]


@dataclass(frozen=True, slots=True)
class KeyedBenchmarkManifestMaterialization:
    manifest: SpeechEvaluationManifest
    provenance_path: Path
    dataset_digest: str
    prompt_audio_count: int
    reference_audio_count: int


@dataclass(frozen=True, slots=True)
class KeyedSpeechEvaluationSet:
    """Strict join over the keyed files shared by CV3-Eval and ZTTS1-Eval."""

    data_directory: Path
    benchmark: KeyedSpeechBenchmark
    path_root: Path | None = None
    language: str | None = None
    case_id_prefix: str | None = None
    expected_case_count: int | None = None

    def __post_init__(self) -> None:
        if self.language is not None and not self.language.strip():
            raise ValueError("language cannot be blank")
        if self.case_id_prefix is not None and not self.case_id_prefix:
            raise ValueError("case_id_prefix cannot be empty")
        if self.expected_case_count is not None and self.expected_case_count <= 0:
            raise ValueError("expected_case_count must be positive")

    @property
    def source_directory(self) -> Path:
        return self.data_directory.expanduser().resolve()

    def cases(self) -> tuple[SpeechEvaluationCase, ...]:
        source = self.source_directory
        target_texts = _read_keyed_file(source / "text")
        prompt_texts = _read_keyed_file(source / "prompt_text")
        prompt_paths = _read_keyed_file(source / "prompt_wav.scp")
        reference_path = source / "gt_wav.scp"
        reference_paths = _read_keyed_file(reference_path) if reference_path.is_file() else None
        _require_matching_keys(
            target_texts,
            prompt_texts=prompt_texts,
            prompt_paths=prompt_paths,
            reference_paths=reference_paths,
        )
        selected_target_texts = {
            case_id: target_text
            for case_id, target_text in target_texts.items()
            if self.case_id_prefix is None or case_id.startswith(self.case_id_prefix)
        }
        if not selected_target_texts:
            raise ValueError(
                f"keyed benchmark has no cases matching prefix {self.case_id_prefix!r}"
            )
        cases = tuple(
            SpeechEvaluationCase(
                case_id=case_id,
                prompt_audio_path=self._resolve_audio_path(prompt_paths[case_id]),
                prompt_text=prompt_texts[case_id],
                target_text=target_text,
                prompt_utterance_id=case_id,
                target_utterance_id=case_id,
                reference_audio_path=(
                    self._resolve_audio_path(reference_paths[case_id])
                    if reference_paths is not None
                    else None
                ),
                language=self.language,
            )
            for case_id, target_text in selected_target_texts.items()
        )
        if self.expected_case_count is not None and len(cases) != self.expected_case_count:
            raise ValueError(
                f"keyed benchmark contains {len(cases)} cases; expected {self.expected_case_count}"
            )
        return cases

    def materialize(self, destination: str | Path) -> KeyedBenchmarkManifestMaterialization:
        cases = self.cases()
        manifest_path = Path(destination).expanduser().resolve()
        encoded_cases = (
            json.dumps(
                _portable_case(case, manifest_path.parent),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            for case in cases
        )
        content = "".join(f"{encoded}\n" for encoded in encoded_cases)
        _write_if_absent_or_identical(manifest_path, content)
        manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)
        metadata_paths = tuple(
            path
            for path in (
                self.source_directory / "text",
                self.source_directory / "prompt_text",
                self.source_directory / "prompt_wav.scp",
                self.source_directory / "gt_wav.scp",
            )
            if path.is_file()
        )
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
        dataset_digest = _digest_files((*metadata_paths, *audio_paths))
        provenance_path = manifest_path.with_name(f"{manifest_path.stem}.provenance.json")
        prompt_audio_count = len({case.prompt_audio_path for case in cases})
        reference_audio_count = len(
            {case.reference_audio_path for case in cases if case.reference_audio_path is not None}
        )
        provenance = {
            "benchmark": self.benchmark.value,
            "case_id_prefix": self.case_id_prefix,
            "case_count": len(cases),
            "dataset_sha256": dataset_digest,
            "language": self.language,
            "manifest_sha256": manifest.digest,
            "prompt_audio_count": prompt_audio_count,
            "reference_audio_count": reference_audio_count,
            "source_directory": str(self.source_directory),
            "source_repository": self.benchmark.repository,
            "source_revision": self.benchmark.revision,
        }
        _write_if_absent_or_identical(
            provenance_path,
            json.dumps(provenance, sort_keys=True, indent=2) + "\n",
        )
        return KeyedBenchmarkManifestMaterialization(
            manifest=manifest,
            provenance_path=provenance_path,
            dataset_digest=dataset_digest,
            prompt_audio_count=prompt_audio_count,
            reference_audio_count=reference_audio_count,
        )

    def _resolve_audio_path(self, value: str) -> Path:
        unresolved = Path(value).expanduser()
        if unresolved.is_absolute():
            candidates = (unresolved,)
        elif self.path_root is not None:
            candidates = (self.path_root.expanduser().resolve() / unresolved,)
        else:
            candidates = tuple(
                parent / unresolved
                for parent in (self.source_directory, *self.source_directory.parents)
            )
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved.is_file():
                return resolved
        raise FileNotFoundError(
            f"benchmark audio is missing for {value!r}; checked "
            f"{[str(candidate) for candidate in candidates]}"
        )


def _read_keyed_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"keyed benchmark file is missing: {path}")
    records: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        columns = line.split(maxsplit=1)
        if len(columns) != 2 or not columns[1].strip():
            raise ValueError(f"invalid keyed record at {path}:{line_number}")
        case_id, value = columns
        if case_id in records:
            raise ValueError(f"duplicate key {case_id!r} at {path}:{line_number}")
        records[case_id] = value.strip()
    if not records:
        raise ValueError(f"keyed benchmark file is empty: {path}")
    return records


def _require_matching_keys(
    target_texts: dict[str, str],
    **named_records: dict[str, str] | None,
) -> None:
    target_keys = target_texts.keys()
    for name, records in named_records.items():
        if records is not None and records.keys() != target_keys:
            missing = sorted(target_keys - records.keys())
            unexpected = sorted(records.keys() - target_keys)
            raise ValueError(
                f"{name} keys do not match text: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )


def _portable_case(case: SpeechEvaluationCase, manifest_parent: Path) -> dict[str, object]:
    payload = case.model_dump(mode="json")
    payload["prompt_audio_path"] = os.path.relpath(case.prompt_audio_path, manifest_parent)
    if case.reference_audio_path is not None:
        payload["reference_audio_path"] = os.path.relpath(
            case.reference_audio_path,
            manifest_parent,
        )
    return payload


def _digest_files(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    common_root = Path(os.path.commonpath(paths))
    if common_root.is_file():
        common_root = common_root.parent
    for path in sorted(paths):
        digest.update(path.relative_to(common_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        digest.update(b"\0")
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
