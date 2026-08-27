"""Acceptance policy for pacing measured against controlled reference audio."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from speech_dllm.evaluation.reference_pacing import ReferencePacingSummary
from speech_dllm.evaluation.run_comparison import SpeechEvaluationAcceptanceCheck


class ReferencePacingAcceptancePolicy(BaseModel):
    """Configurable bounds that reject both rushed and artificially slow speech."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    minimum_p05_duration_ratio: float = Field(default=0.50, gt=0)
    minimum_median_duration_ratio: float = Field(default=0.80, gt=0)
    maximum_median_duration_ratio: float = Field(default=1.20, gt=0)
    maximum_p95_duration_ratio: float = Field(default=1.50, gt=0)
    maximum_mean_absolute_relative_duration_error: float = Field(default=0.30, ge=0)
    minimum_reference_rate_correlation: float = Field(default=0.50, ge=-1, le=1)

    @model_validator(mode="after")
    def validate_duration_bounds(self) -> ReferencePacingAcceptancePolicy:
        if self.minimum_p05_duration_ratio > self.minimum_median_duration_ratio:
            raise ValueError("minimum p05 duration ratio cannot exceed minimum median ratio")
        if self.minimum_median_duration_ratio > self.maximum_median_duration_ratio:
            raise ValueError("minimum median duration ratio cannot exceed maximum median ratio")
        if self.maximum_median_duration_ratio > self.maximum_p95_duration_ratio:
            raise ValueError("maximum median duration ratio cannot exceed maximum p95 ratio")
        return self


class ReferencePacingVerdict(BaseModel):
    """Reference measurements, policy, and CI-friendly acceptance decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: ReferencePacingSummary
    policy: ReferencePacingAcceptancePolicy
    checks: tuple[SpeechEvaluationAcceptanceCheck, ...]
    passed: bool


def assess_reference_pacing(
    summary: ReferencePacingSummary,
    *,
    policy: ReferencePacingAcceptancePolicy | None = None,
) -> ReferencePacingVerdict:
    """Gate pacing against matched real speech rather than a potentially rushed baseline."""

    resolved_policy = policy or ReferencePacingAcceptancePolicy()
    if summary.reference_sample_count == 0:
        checks = _missing_reference_checks(resolved_policy)
        return ReferencePacingVerdict(
            summary=summary,
            policy=resolved_policy,
            checks=checks,
            passed=False,
        )
    p05_ratio = _required_metric(summary.p05_generated_to_reference_duration_ratio, "p05")
    p50_ratio = _required_metric(summary.p50_generated_to_reference_duration_ratio, "p50")
    p95_ratio = _required_metric(summary.p95_generated_to_reference_duration_ratio, "p95")
    duration_error = _required_metric(
        summary.mean_absolute_relative_duration_error,
        "mean absolute relative duration error",
    )
    rate_correlation = _required_metric(
        summary.reference_generation_rate_correlation,
        "reference rate correlation",
    )
    checks = (
        _check(
            "p05_generated_to_reference_duration_ratio",
            p05_ratio,
            ">=",
            resolved_policy.minimum_p05_duration_ratio,
        ),
        _check(
            "p50_generated_to_reference_duration_ratio",
            p50_ratio,
            ">=",
            resolved_policy.minimum_median_duration_ratio,
        ),
        _check(
            "p50_generated_to_reference_duration_ratio",
            p50_ratio,
            "<=",
            resolved_policy.maximum_median_duration_ratio,
        ),
        _check(
            "p95_generated_to_reference_duration_ratio",
            p95_ratio,
            "<=",
            resolved_policy.maximum_p95_duration_ratio,
        ),
        _check(
            "mean_absolute_relative_duration_error",
            duration_error,
            "<=",
            resolved_policy.maximum_mean_absolute_relative_duration_error,
        ),
        _check(
            "reference_generation_rate_correlation",
            rate_correlation,
            ">=",
            resolved_policy.minimum_reference_rate_correlation,
        ),
    )
    return ReferencePacingVerdict(
        summary=summary,
        policy=resolved_policy,
        checks=checks,
        passed=all(check.passed for check in checks),
    )


def _missing_reference_checks(
    policy: ReferencePacingAcceptancePolicy,
) -> tuple[SpeechEvaluationAcceptanceCheck, ...]:
    return tuple(
        SpeechEvaluationAcceptanceCheck(
            metric=metric,
            observed=None,
            relation=relation,
            threshold=threshold,
            passed=False,
            skipped=True,
        )
        for metric, relation, threshold in (
            (
                "p05_generated_to_reference_duration_ratio",
                ">=",
                policy.minimum_p05_duration_ratio,
            ),
            (
                "p50_generated_to_reference_duration_ratio",
                ">=",
                policy.minimum_median_duration_ratio,
            ),
            (
                "p50_generated_to_reference_duration_ratio",
                "<=",
                policy.maximum_median_duration_ratio,
            ),
            (
                "p95_generated_to_reference_duration_ratio",
                "<=",
                policy.maximum_p95_duration_ratio,
            ),
            (
                "mean_absolute_relative_duration_error",
                "<=",
                policy.maximum_mean_absolute_relative_duration_error,
            ),
            (
                "reference_generation_rate_correlation",
                ">=",
                policy.minimum_reference_rate_correlation,
            ),
        )
    )


def _required_metric(value: float | None, name: str) -> float:
    if value is None:
        raise ValueError(f"reference pacing report has no {name}")
    return value


def _check(
    metric: str,
    observed: float,
    relation: str,
    threshold: float,
) -> SpeechEvaluationAcceptanceCheck:
    passed = observed >= threshold if relation == ">=" else observed <= threshold
    return SpeechEvaluationAcceptanceCheck(
        metric=metric,
        observed=observed,
        relation=relation,
        threshold=threshold,
        passed=passed,
    )
