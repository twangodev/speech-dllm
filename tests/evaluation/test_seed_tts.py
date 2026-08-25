from __future__ import annotations

import json
from pathlib import Path

import pytest

from speech_dllm.evaluation import SeedTtsEvaluationSet


def _fixture_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "seed-tts-eval"
    english = root / "en"
    (english / "prompt-wavs").mkdir(parents=True)
    (english / "wavs").mkdir()
    (english / "prompt-wavs" / "prompt-a.wav").write_bytes(b"prompt-a")
    (english / "prompt-wavs" / "prompt-b.wav").write_bytes(b"prompt-b")
    (english / "wavs" / "target-b.wav").write_bytes(b"target-b")
    (english / "meta.lst").write_text(
        "case-a|Prompt A.|prompt-wavs/prompt-a.wav|Target A.\n"
        "case-b|Prompt B.|prompt-wavs/prompt-b.wav|Target B.|wavs/target-b.wav\n",
        encoding="utf-8",
    )
    return root


def test_seed_tts_materialization_qualifies_audio_and_writes_provenance(
    tmp_path: Path,
) -> None:
    root = _fixture_dataset(tmp_path)
    destination = tmp_path / "manifests" / "seed-tts-en.jsonl"
    evaluation_set = SeedTtsEvaluationSet(
        root,
        expected_case_count=2,
        source_revision="fixture-revision",
    )

    result = evaluation_set.materialize(destination)

    assert len(result.manifest.cases) == 2
    assert result.manifest.cases[0].reference_audio_path is None
    assert result.manifest.cases[1].reference_audio_path == root / "en/wavs/target-b.wav"
    assert result.prompt_audio_count == 2
    assert result.reference_audio_count == 1
    assert len(result.dataset_digest) == 64
    provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert provenance["source_revision"] == "fixture-revision"
    assert provenance["manifest_sha256"] == result.manifest.digest
    assert "seed-tts-eval/en/prompt-wavs" in destination.read_text(encoding="utf-8")

    assert evaluation_set.materialize(destination) == result


def test_seed_tts_qualification_reports_exact_missing_coverage(tmp_path: Path) -> None:
    root = _fixture_dataset(tmp_path)
    (root / "en/wavs/target-b.wav").unlink()

    with pytest.raises(FileNotFoundError, match="1 missing"):
        SeedTtsEvaluationSet(root, expected_case_count=2).cases()


def test_seed_tts_qualification_rejects_unexpected_case_count(tmp_path: Path) -> None:
    root = _fixture_dataset(tmp_path)

    with pytest.raises(ValueError, match="contains 2 cases; expected 3"):
        SeedTtsEvaluationSet(root, expected_case_count=3).cases()
