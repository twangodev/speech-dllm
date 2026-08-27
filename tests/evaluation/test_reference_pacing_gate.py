from __future__ import annotations

from pathlib import Path

import pytest

from speech_dllm.evaluation import (
    ReferencePacingAcceptancePolicy,
    ReferencePacingSummary,
    assess_reference_pacing,
)


def _summary(**overrides: object) -> ReferencePacingSummary:
    payload: dict[str, object] = {
        "evaluation_directory": Path("evaluation"),
        "manifest_digest": "manifest",
        "generation_seed": 7,
        "sample_count": 10,
        "reference_sample_count": 10,
        "mean_generated_characters_per_second": 9.5,
        "mean_prompt_characters_per_second": 9.0,
        "mean_reference_characters_per_second": 9.5,
        "prompt_generation_rate_correlation": 0.6,
        "prompt_reference_rate_correlation": 0.6,
        "reference_generation_rate_correlation": 0.9,
        "mean_absolute_relative_duration_error": 0.1,
        "mean_generated_to_reference_duration_ratio": 1.0,
        "p05_generated_to_reference_duration_ratio": 0.8,
        "p50_generated_to_reference_duration_ratio": 1.0,
        "p95_generated_to_reference_duration_ratio": 1.2,
    }
    payload.update(overrides)
    return ReferencePacingSummary.model_validate(payload)


def test_reference_pacing_gate_accepts_reference_matched_speech() -> None:
    verdict = assess_reference_pacing(_summary())

    assert verdict.passed
    assert all(check.passed for check in verdict.checks)


def test_reference_pacing_gate_rejects_rushed_and_slow_tails() -> None:
    verdict = assess_reference_pacing(
        _summary(
            p05_generated_to_reference_duration_ratio=0.3,
            p95_generated_to_reference_duration_ratio=2.0,
            mean_absolute_relative_duration_error=0.4,
        )
    )

    assert not verdict.passed
    failed_metrics = {check.metric for check in verdict.checks if not check.passed}
    assert "p05_generated_to_reference_duration_ratio" in failed_metrics
    assert "p95_generated_to_reference_duration_ratio" in failed_metrics
    assert "mean_absolute_relative_duration_error" in failed_metrics


def test_reference_pacing_gate_reports_missing_control_audio_as_skipped() -> None:
    verdict = assess_reference_pacing(
        _summary(
            reference_sample_count=0,
            mean_reference_characters_per_second=None,
            prompt_reference_rate_correlation=None,
            reference_generation_rate_correlation=None,
            mean_absolute_relative_duration_error=None,
            mean_generated_to_reference_duration_ratio=None,
            p05_generated_to_reference_duration_ratio=None,
            p50_generated_to_reference_duration_ratio=None,
            p95_generated_to_reference_duration_ratio=None,
        )
    )

    assert not verdict.passed
    assert all(check.skipped for check in verdict.checks)
    assert all(check.observed is None for check in verdict.checks)
    assert all(not check.passed for check in verdict.checks)


def test_reference_pacing_policy_rejects_inverted_quantile_bounds() -> None:
    with pytest.raises(ValueError, match="p05"):
        ReferencePacingAcceptancePolicy(
            minimum_p05_duration_ratio=0.9,
            minimum_median_duration_ratio=0.8,
        )
