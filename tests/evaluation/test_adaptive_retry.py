from __future__ import annotations

from pathlib import Path

import pytest

from speech_dllm.evaluation import (
    AdaptiveRetryAnalysisReport,
    SamplingTraceAnalysisReport,
    SamplingTraceRecord,
    SamplingTraceSummary,
    SpeechEvaluationRecord,
    analyze_adaptive_retry,
)

INITIAL_SEED = 7
RETRY_SEED = 11


def test_adaptive_retry_cross_validates_thresholds_selects_lower_risk_and_charges_compute(
    tmp_path: Path,
) -> None:
    run_directory, trace_report = _completed_two_seed_run(tmp_path)

    report = analyze_adaptive_retry(
        run_directory,
        trace_report,
        initial_seed=INITIAL_SEED,
        retry_seed=RETRY_SEED,
        retry_fractions=(0, 0.5),
        fold_count=2,
    )

    assert report.risk_metric == "adjacent_frame_repeat_rate"
    assert report.fold_assignment == "sha256-case-id-order-round-robin-v1"
    assert report.case_count == 4

    never_retry, half_budget = report.policies
    assert never_retry.actual_retry_rate == 0
    assert never_retry.corpus_word_error_rate == pytest.approx(7 / 40)
    assert never_retry.mean_speaker_similarity == pytest.approx(0.65)
    assert never_retry.effective_token_rtf == pytest.approx(0.5)
    assert never_retry.effective_end_to_end_rtf == pytest.approx(0.6)
    assert never_retry.deployment_risk_threshold is None
    assert all(fold.calibrated_risk_threshold is None for fold in never_retry.folds)

    assert half_budget.deployment_risk_threshold == 0.8
    assert half_budget.deployment_calibration_retry_count == 2
    assert half_budget.deployment_calibration_retry_rate == 0.5
    assert [fold.calibrated_risk_threshold for fold in half_budget.folds] == [0.8, 0.9]
    assert half_budget.actual_retry_count == 1
    assert half_budget.actual_retry_rate == pytest.approx(0.25)
    assert half_budget.selected_retry_candidate_count == 1
    assert half_budget.corpus_word_error_rate == pytest.approx(3 / 40)
    assert half_budget.mean_speaker_similarity == pytest.approx(0.75)
    assert half_budget.effective_token_rtf == pytest.approx(0.6)
    assert half_budget.effective_end_to_end_rtf == pytest.approx(0.725)

    case_a = next(
        selection for selection in half_budget.selections if selection.case_id == "case-a"
    )
    assert case_a.retry_requested
    assert case_a.selection_reason == "retry_lower_risk"
    assert case_a.initial_adjacent_frame_repeat_rate == 0.9
    assert case_a.retry_adjacent_frame_repeat_rate == 0.1
    assert case_a.selected_seed == RETRY_SEED
    assert case_a.effective_token_rtf == pytest.approx(0.9)
    assert case_a.effective_end_to_end_rtf == pytest.approx(1.1)

    output_path = run_directory / "adaptive-retry-analysis.json"
    assert AdaptiveRetryAnalysisReport.read(output_path) == report


def test_adaptive_retry_can_read_trace_report_and_omit_incomplete_backend_metrics(
    tmp_path: Path,
) -> None:
    run_directory, trace_report = _completed_two_seed_run(
        tmp_path,
        include_token_rtf=False,
        include_speaker_similarity=False,
    )
    trace_path = tmp_path / "trace-report.json"
    trace_report.write(trace_path)
    output_path = tmp_path / "analysis" / "report.json"

    report = analyze_adaptive_retry(
        run_directory,
        trace_path,
        initial_seed=INITIAL_SEED,
        retry_seed=RETRY_SEED,
        retry_fractions=(1,),
        fold_count=2,
        output_path=output_path,
    )

    policy = report.policies[0]
    assert policy.actual_retry_rate == 1
    assert policy.effective_token_rtf is None
    assert policy.mean_speaker_similarity is None
    assert policy.speaker_similarity_model_digest is None
    assert all(selection.effective_token_rtf is None for selection in policy.selections)
    assert output_path.is_file()


def test_adaptive_retry_keeps_initial_on_equal_risk_but_charges_retry(
    tmp_path: Path,
) -> None:
    run_directory, trace_report = _completed_two_seed_run(tmp_path)
    records = list(trace_report.records)
    case_a_retry_index = next(
        index
        for index, record in enumerate(records)
        if (record.case_id, record.seed) == ("case-a", RETRY_SEED)
    )
    records[case_a_retry_index] = records[case_a_retry_index].model_copy(
        update={"adjacent_frame_repeat_rate": 0.9}
    )
    tied_report = trace_report.model_copy(update={"records": tuple(records)})

    report = analyze_adaptive_retry(
        run_directory,
        tied_report,
        initial_seed=INITIAL_SEED,
        retry_seed=RETRY_SEED,
        retry_fractions=(0.5,),
        fold_count=2,
    )

    selection = next(item for item in report.policies[0].selections if item.case_id == "case-a")
    assert selection.retry_requested
    assert selection.selection_reason == "initial_lower_or_equal_risk"
    assert selection.selected_seed == INITIAL_SEED
    assert selection.effective_token_rtf == pytest.approx(0.9)


@pytest.mark.parametrize("fractions", [(), (-0.1,), (1.1,), (float("nan"),), (0.5, 0.5)])
def test_adaptive_retry_rejects_invalid_retry_fractions(
    tmp_path: Path,
    fractions: tuple[float, ...],
) -> None:
    run_directory, trace_report = _completed_two_seed_run(tmp_path)

    with pytest.raises(ValueError, match="retry fraction"):
        analyze_adaptive_retry(
            run_directory,
            trace_report,
            initial_seed=INITIAL_SEED,
            retry_seed=RETRY_SEED,
            retry_fractions=fractions,
            fold_count=2,
        )


def test_adaptive_retry_requires_exact_trace_coverage(tmp_path: Path) -> None:
    run_directory, trace_report = _completed_two_seed_run(tmp_path)
    incomplete_report = trace_report.model_copy(update={"records": trace_report.records[:-1]})

    with pytest.raises(ValueError, match="exactly cover"):
        analyze_adaptive_retry(
            run_directory,
            incomplete_report,
            initial_seed=INITIAL_SEED,
            retry_seed=RETRY_SEED,
            retry_fractions=(0.5,),
            fold_count=2,
        )


def test_adaptive_retry_rejects_partial_optional_metrics(tmp_path: Path) -> None:
    run_directory, trace_report = _completed_two_seed_run(tmp_path)
    record_path = run_directory / "records" / f"case-a--seed-{INITIAL_SEED}.json"
    record = SpeechEvaluationRecord.read(record_path)
    record.model_copy(update={"token_rtf": None}).write(record_path)

    with pytest.raises(ValueError, match="token RTF must be present"):
        analyze_adaptive_retry(
            run_directory,
            trace_report,
            initial_seed=INITIAL_SEED,
            retry_seed=RETRY_SEED,
            retry_fractions=(0.5,),
            fold_count=2,
        )


def _completed_two_seed_run(
    tmp_path: Path,
    *,
    include_token_rtf: bool = True,
    include_speaker_similarity: bool = True,
) -> tuple[Path, SamplingTraceAnalysisReport]:
    run_directory = (tmp_path / "evaluation").resolve()
    records_directory = run_directory / "records"
    records_directory.mkdir(parents=True)
    risks = {
        ("case-a", INITIAL_SEED): 0.9,
        ("case-a", RETRY_SEED): 0.1,
        ("case-b", INITIAL_SEED): 0.8,
        ("case-b", RETRY_SEED): 0.85,
        ("case-c", INITIAL_SEED): 0.2,
        ("case-c", RETRY_SEED): 0.1,
        ("case-d", INITIAL_SEED): 0.1,
        ("case-d", RETRY_SEED): 0.15,
    }
    errors = {
        ("case-a", INITIAL_SEED): 4,
        ("case-a", RETRY_SEED): 0,
        ("case-b", INITIAL_SEED): 2,
        ("case-b", RETRY_SEED): 3,
        ("case-c", INITIAL_SEED): 0,
        ("case-c", RETRY_SEED): 0,
        ("case-d", INITIAL_SEED): 1,
        ("case-d", RETRY_SEED): 2,
    }
    similarities = {
        ("case-a", INITIAL_SEED): 0.5,
        ("case-a", RETRY_SEED): 0.9,
        ("case-b", INITIAL_SEED): 0.6,
        ("case-b", RETRY_SEED): 0.4,
        ("case-c", INITIAL_SEED): 0.7,
        ("case-c", RETRY_SEED): 0.8,
        ("case-d", INITIAL_SEED): 0.8,
        ("case-d", RETRY_SEED): 0.7,
    }
    traces: list[SamplingTraceRecord] = []
    for case_id in ("case-a", "case-b", "case-c", "case-d"):
        for seed in (INITIAL_SEED, RETRY_SEED):
            sample_id = f"{case_id}--seed-{seed}"
            error_count = errors[(case_id, seed)]
            record = SpeechEvaluationRecord(
                sample_id=sample_id,
                case_id=case_id,
                seed=seed,
                manifest_digest="manifest",
                recipe_digest="recipe",
                checkpoint_digest="checkpoint",
                checkpoint_step=1_000,
                target_text=f"Ten reference words for {case_id} in this test case now",
                hypothesis="hypothesis",
                audio_path=run_directory / "samples" / f"{sample_id}.wav",
                artifact_path=run_directory / "samples" / f"{sample_id}.artifact.json",
                substitutions=error_count,
                deletions=0,
                insertions=0,
                reference_word_count=10,
                word_error_rate=error_count / 10,
                audio_duration_seconds=2,
                token_rtf=((0.5 if seed == INITIAL_SEED else 0.4) if include_token_rtf else None),
                end_to_end_rtf=0.6 if seed == INITIAL_SEED else 0.5,
                speaker_similarity=(
                    similarities[(case_id, seed)] if include_speaker_similarity else None
                ),
                speaker_similarity_model_digest=(
                    "speaker-model" if include_speaker_similarity else None
                ),
            )
            record.write(records_directory / f"{sample_id}.json")
            traces.append(
                SamplingTraceRecord(
                    sample_id=sample_id,
                    case_id=case_id,
                    seed=seed,
                    word_error_rate=error_count / 10,
                    step_count=1,
                    committed_token_count=1,
                    mean_committed_confidence=0.5,
                    p50_committed_confidence=0.5,
                    early_half_mean_committed_confidence=0.5,
                    late_half_mean_committed_confidence=0.5,
                    unique_frame_ratio=1,
                    adjacent_frame_repeat_rate=risks[(case_id, seed)],
                    longest_identical_frame_run=1,
                    steps=(),
                )
            )

    trace_report = SamplingTraceAnalysisReport(
        records=tuple(traces),
        summary=SamplingTraceSummary(
            evaluation_directory=run_directory,
            checkpoint_digest="checkpoint",
            checkpoint_step=1_000,
            sample_count=len(traces),
            seeds=(INITIAL_SEED, RETRY_SEED),
            word_error_rate=sum(errors.values()) / 80,
            p50_sample_word_error_rate=0.1,
            p95_sample_word_error_rate=0.4,
            mean_committed_confidence=0.5,
            p50_sample_committed_confidence=0.5,
            mean_adjacent_frame_repeat_rate=sum(risks.values()) / len(risks),
            mean_unique_frame_ratio=1,
            word_error_confidence_correlation=None,
            word_error_repeat_rate_correlation=None,
        ),
    )
    return run_directory, trace_report
