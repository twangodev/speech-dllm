from __future__ import annotations

from pathlib import Path

import pytest

from speech_dllm.evaluation import SpeechEvaluationRecord, SpeechEvaluationRun


def _record(case_id: str, seed: int, root: Path) -> SpeechEvaluationRecord:
    audio_path = root / f"{case_id}-{seed}.wav"
    artifact_path = root / f"{case_id}-{seed}.artifact.json"
    audio_path.write_bytes(b"waveform")
    artifact_path.write_text("{}", encoding="utf-8")
    return SpeechEvaluationRecord(
        sample_id=f"{case_id}--seed-{seed}",
        case_id=case_id,
        seed=seed,
        manifest_digest="manifest",
        recipe_digest="recipe",
        checkpoint_digest="checkpoint",
        target_text="Target.",
        hypothesis="Target.",
        audio_path=audio_path,
        artifact_path=artifact_path,
        substitutions=0,
        deletions=0,
        insertions=0,
        reference_word_count=1,
        word_error_rate=0,
        end_to_end_rtf=0.1,
    )


def test_evaluation_run_selects_one_generation_seed(tmp_path: Path) -> None:
    records_directory = tmp_path / "records"
    records_directory.mkdir()
    for case_id in ("case-a", "case-b"):
        for seed in (7, 11):
            record = _record(case_id, seed, tmp_path)
            record.write(records_directory / f"{record.sample_id}.json")

    run = SpeechEvaluationRun.load(tmp_path)

    assert run.seeds == (7, 11)
    assert [record.case_id for record in run.records_for_seed(11)] == ["case-a", "case-b"]
    with pytest.raises(ValueError, match="select one explicitly"):
        run.records_for_seed()
