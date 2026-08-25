from __future__ import annotations

import json
from pathlib import Path

import pytest

from speech_dllm.evaluation import SpeechEvaluationManifest


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")


def test_evaluation_manifest_resolves_relative_audio_and_hashes_source(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio" / "prompt.wav"
    audio_path.parent.mkdir()
    audio_path.write_bytes(b"waveform")
    manifest_path = tmp_path / "cases.jsonl"
    _write_manifest(
        manifest_path,
        [
            {
                "case_id": "case-1",
                "prompt_audio_path": "audio/prompt.wav",
                "prompt_text": "Prompt transcript.",
                "target_text": "Target sentence.",
            }
        ],
    )

    manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)

    assert manifest.cases[0].prompt_audio_path == audio_path.resolve()
    assert manifest.cases[0].target_text == "Target sentence."
    assert len(manifest.digest) == 64


def test_evaluation_manifest_rejects_duplicate_or_unsafe_case_ids(tmp_path: Path) -> None:
    audio_path = tmp_path / "prompt.wav"
    audio_path.write_bytes(b"waveform")
    manifest_path = tmp_path / "cases.jsonl"
    common = {
        "prompt_audio_path": "prompt.wav",
        "prompt_text": "Prompt.",
        "target_text": "Target.",
    }
    _write_manifest(
        manifest_path,
        [{"case_id": "duplicate", **common}, {"case_id": "duplicate", **common}],
    )
    with pytest.raises(ValueError, match="duplicate"):
        SpeechEvaluationManifest.from_jsonl(manifest_path)

    _write_manifest(manifest_path, [{"case_id": "../escape", **common}])
    with pytest.raises(ValueError, match="invalid evaluation case"):
        SpeechEvaluationManifest.from_jsonl(manifest_path)
