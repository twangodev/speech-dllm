from __future__ import annotations

from pathlib import Path

import pytest

from speech_dllm.evaluation import (
    SpeechEvaluationRecord,
    bootstrap_paired_speech_evaluations,
)


def _write_run(
    root: Path,
    *,
    errors_by_case_and_seed: dict[tuple[str, int], int],
    similarity_by_case: dict[str, float],
) -> None:
    records_directory = root / "records"
    samples_directory = root / "samples"
    records_directory.mkdir(parents=True)
    samples_directory.mkdir()
    for (case_id, seed), error_count in sorted(errors_by_case_and_seed.items()):
        sample_id = f"{case_id}--seed-{seed}"
        audio_path = samples_directory / f"{sample_id}.wav"
        artifact_path = samples_directory / f"{sample_id}.artifact.json"
        audio_path.write_bytes(sample_id.encode())
        artifact_path.write_text("{}", encoding="utf-8")
        SpeechEvaluationRecord(
            sample_id=sample_id,
            case_id=case_id,
            seed=seed,
            manifest_digest="manifest",
            recipe_digest="recipe",
            checkpoint_digest="checkpoint",
            target_text="ten reference words are represented by this fixture sentence today",
            hypothesis="fixture hypothesis",
            audio_path=audio_path,
            artifact_path=artifact_path,
            substitutions=error_count,
            deletions=0,
            insertions=0,
            reference_word_count=10,
            word_error_rate=error_count / 10,
            audio_duration_seconds=1,
            target_words_per_second=10,
            target_characters_per_second=50,
            end_to_end_rtf=0.2,
            speaker_similarity=similarity_by_case[case_id],
            speaker_similarity_model_digest="speaker-model",
            scoring_profile_digest="1" * 64,
        ).write(records_directory / f"{sample_id}.json")


def test_bootstrap_resamples_cases_with_all_seeds_as_one_cluster(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    baseline_errors = {
        ("case-a", 7): 1,
        ("case-a", 11): 1,
        ("case-b", 7): 1,
        ("case-b", 11): 1,
    }
    candidate_errors = {
        ("case-a", 7): 2,
        ("case-a", 11): 2,
        ("case-b", 7): 0,
        ("case-b", 11): 0,
    }
    _write_run(
        candidate,
        errors_by_case_and_seed=candidate_errors,
        similarity_by_case={"case-a": 0.7, "case-b": 0.6},
    )
    _write_run(
        baseline,
        errors_by_case_and_seed=baseline_errors,
        similarity_by_case={"case-a": 0.6, "case-b": 0.6},
    )

    report = bootstrap_paired_speech_evaluations(
        candidate,
        baseline,
        bootstrap_replicates=20_000,
        bootstrap_seed=42,
    )

    assert report.resampling_unit == "case_with_all_seeds"
    assert report.case_count == 2
    assert report.sample_count == 4
    assert report.seeds == (7, 11)
    assert report.word_error_rate_delta == 0
    assert report.word_error_rate_delta_95_percent_ci == pytest.approx((-0.1, 0.1))
    assert report.probability_word_error_rate_improved == pytest.approx(0.25, abs=0.015)
    assert report.mean_speaker_similarity_delta == pytest.approx(0.05)
    assert report.improved_sample_count == 2
    assert report.tied_sample_count == 0
    assert report.worsened_sample_count == 2
    assert report.worst_case_id == "case-a"
    assert report.worst_case_word_error_delta == 2
