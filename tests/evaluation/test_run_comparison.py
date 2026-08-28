from __future__ import annotations

import json
from pathlib import Path

import pytest

from speech_dllm.evaluation import (
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    SpeechEvaluationAcceptancePolicy,
    SpeechEvaluationRecord,
    compare_speech_evaluation_runs,
)


def _write_run(
    root: Path,
    *,
    durations: tuple[float, ...],
    errors: tuple[int, ...],
    similarities: tuple[float, ...],
) -> None:
    records_directory = root / "records"
    samples_directory = root / "samples"
    records_directory.mkdir(parents=True)
    samples_directory.mkdir()
    for index, (duration, error_count, similarity) in enumerate(
        zip(durations, errors, similarities, strict=True)
    ):
        case_id = f"case-{index}"
        sample_id = f"{case_id}--seed-7"
        audio_path = samples_directory / f"{sample_id}.wav"
        artifact_path = samples_directory / f"{sample_id}.artifact.json"
        audio_path.write_bytes(b"waveform")
        GenerationArtifact(
            case=EvaluationCase(case_id=case_id, target_utterance_id=case_id, text="one two"),
            status=ArtifactStatus.SUCCEEDED,
            recipe_digest="recipe",
            checkpoint_digest="checkpoint",
            audio_path=audio_path,
            metrics={
                "audio_duration_seconds": duration,
                "end_to_end_rtf": 0.2,
            },
        ).write(artifact_path)
        SpeechEvaluationRecord(
            sample_id=sample_id,
            case_id=case_id,
            seed=7,
            manifest_digest="manifest",
            recipe_digest="recipe",
            checkpoint_digest="checkpoint",
            target_text="one two",
            hypothesis="one two",
            audio_path=audio_path,
            artifact_path=artifact_path,
            substitutions=error_count,
            deletions=0,
            insertions=0,
            reference_word_count=10,
            word_error_rate=error_count / 10,
            end_to_end_rtf=0.2,
            speaker_similarity=similarity,
            speaker_similarity_model_digest="speaker-model",
            scoring_profile_digest="1" * 64,
        ).write(records_directory / f"{sample_id}.json")


def test_paired_run_comparison_accepts_balanced_candidate(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    _write_run(
        candidate,
        durations=(0.9, 1.05),
        errors=(1, 0),
        similarities=(0.70, 0.72),
    )
    _write_run(
        baseline,
        durations=(1.0, 1.0),
        errors=(1, 0),
        similarities=(0.71, 0.71),
    )

    verdict = compare_speech_evaluation_runs(candidate, baseline)

    assert verdict.passed
    assert verdict.comparison.sample_count == 2
    assert verdict.comparison.mean_duration_ratio == pytest.approx(0.975)
    assert verdict.comparison.p50_duration_ratio == pytest.approx(0.9)
    assert verdict.comparison.candidate_slower_sample_fraction == 0.5
    assert verdict.comparison.speaker_similarity_delta == 0


def test_paired_run_comparison_rejects_slow_candidate(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    _write_run(
        candidate,
        durations=(1.2, 1.4),
        errors=(0, 0),
        similarities=(0.72, 0.72),
    )
    _write_run(
        baseline,
        durations=(1.0, 1.0),
        errors=(1, 1),
        similarities=(0.71, 0.71),
    )

    verdict = compare_speech_evaluation_runs(candidate, baseline)

    assert not verdict.passed
    assert any(
        check.metric == "p50_duration_ratio" and not check.passed for check in verdict.checks
    )


def test_paired_run_comparison_requires_matching_samples(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    _write_run(candidate, durations=(1.0,), errors=(0,), similarities=(0.7,))
    _write_run(
        baseline,
        durations=(1.0, 1.0),
        errors=(0, 0),
        similarities=(0.7, 0.7),
    )

    with pytest.raises(ValueError, match="identical case-and-seed pairs"):
        compare_speech_evaluation_runs(candidate, baseline)


def test_acceptance_policy_rejects_inverted_duration_bounds() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        SpeechEvaluationAcceptancePolicy(
            minimum_median_duration_ratio=1.1,
            maximum_median_duration_ratio=1.0,
        )


def test_paired_run_comparison_requires_explicit_legacy_scoring_attestation(
    tmp_path: Path,
) -> None:
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    _write_run(candidate, durations=(1.0,), errors=(0,), similarities=(0.7,))
    _write_run(baseline, durations=(1.0,), errors=(0,), similarities=(0.7,))
    for path in (*candidate.glob("records/*.json"), *baseline.glob("records/*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        del payload["scoring_profile_digest"]
        path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="explicitly attest"):
        compare_speech_evaluation_runs(candidate, baseline)

    verdict = compare_speech_evaluation_runs(
        candidate,
        baseline,
        attest_legacy_scoring_match=True,
    )
    assert verdict.passed


def test_paired_run_comparison_rejects_different_scoring_profiles(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    _write_run(candidate, durations=(1.0,), errors=(0,), similarities=(0.7,))
    _write_run(baseline, durations=(1.0,), errors=(0,), similarities=(0.7,))
    baseline_record_path = next(baseline.glob("records/*.json"))
    payload = json.loads(baseline_record_path.read_text(encoding="utf-8"))
    payload["scoring_profile_digest"] = "2" * 64
    baseline_record_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="different scoring profiles"):
        compare_speech_evaluation_runs(candidate, baseline)
