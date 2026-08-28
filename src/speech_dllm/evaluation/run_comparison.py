"""Paired speed-quality comparisons between speech evaluation runs."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from speech_dllm.evaluation.artifacts import GenerationArtifact
from speech_dllm.evaluation.evaluation_run import SpeechEvaluationRun
from speech_dllm.evaluation.speech_comparison import SpeechEvaluationRecord


class SpeechEvaluationAcceptancePolicy(BaseModel):
    """Visible thresholds for accepting a candidate against a matched baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    maximum_word_error_rate_regression: float = Field(default=0.005, ge=0)
    minimum_speaker_similarity_delta: float = Field(default=-0.02, ge=-2, le=2)
    minimum_median_duration_ratio: float = Field(default=0.80, gt=0)
    maximum_median_duration_ratio: float = Field(default=1.10, gt=0)
    maximum_p95_duration_ratio: float = Field(default=1.35, gt=0)

    @model_validator(mode="after")
    def validate_duration_bounds(self) -> SpeechEvaluationAcceptancePolicy:
        if self.minimum_median_duration_ratio > self.maximum_median_duration_ratio:
            raise ValueError("minimum median duration ratio cannot exceed maximum")
        if self.maximum_p95_duration_ratio < self.maximum_median_duration_ratio:
            raise ValueError("maximum p95 duration ratio cannot be below maximum median ratio")
        return self


class SpeechEvaluationComparison(BaseModel):
    """Paired measurements with candidate values expressed against the baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_directory: Path
    baseline_directory: Path
    manifest_digest: str = Field(min_length=1)
    sample_count: int = Field(gt=0)
    candidate_word_error_rate: float = Field(ge=0)
    baseline_word_error_rate: float = Field(ge=0)
    word_error_rate_delta: float
    candidate_mean_speaker_similarity: float | None = Field(default=None, ge=-1, le=1)
    baseline_mean_speaker_similarity: float | None = Field(default=None, ge=-1, le=1)
    speaker_similarity_delta: float | None = Field(default=None, ge=-2, le=2)
    mean_duration_ratio: float = Field(gt=0)
    p05_duration_ratio: float = Field(gt=0)
    p50_duration_ratio: float = Field(gt=0)
    p95_duration_ratio: float = Field(gt=0)
    mean_speaking_rate_ratio: float = Field(gt=0)
    candidate_slower_sample_fraction: float = Field(ge=0, le=1)
    candidate_mean_end_to_end_rtf: float = Field(ge=0)
    baseline_mean_end_to_end_rtf: float = Field(ge=0)
    end_to_end_rtf_ratio: float = Field(ge=0)


class SpeechEvaluationAcceptanceCheck(BaseModel):
    """One machine-readable reason that a candidate passed or failed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str = Field(min_length=1)
    observed: float | None = None
    relation: str = Field(min_length=1)
    threshold: float
    passed: bool
    skipped: bool = False


class SpeechEvaluationVerdict(BaseModel):
    """Comparison, policy, and CI-friendly acceptance decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comparison: SpeechEvaluationComparison
    policy: SpeechEvaluationAcceptancePolicy
    checks: tuple[SpeechEvaluationAcceptanceCheck, ...]
    passed: bool


def compare_speech_evaluation_runs(
    candidate_directory: str | Path,
    baseline_directory: str | Path,
    *,
    policy: SpeechEvaluationAcceptancePolicy | None = None,
    attest_legacy_scoring_match: bool = False,
) -> SpeechEvaluationVerdict:
    """Compare exactly matched case-and-seed records and evaluate explicit gates."""

    candidate_run = SpeechEvaluationRun.load(candidate_directory)
    baseline_run = SpeechEvaluationRun.load(baseline_directory)
    _require_matching_scoring_profiles(
        candidate_run,
        baseline_run,
        attest_legacy_scoring_match=attest_legacy_scoring_match,
    )
    candidate_path = candidate_run.directory
    baseline_path = baseline_run.directory
    candidate_records = {(record.case_id, record.seed): record for record in candidate_run.records}
    baseline_records = {(record.case_id, record.seed): record for record in baseline_run.records}
    _require_matched_runs(candidate_records, baseline_records)

    ordered_keys = sorted(candidate_records)
    candidate = tuple(candidate_records[key] for key in ordered_keys)
    baseline = tuple(baseline_records[key] for key in ordered_keys)
    duration_ratios = tuple(
        _audio_duration_seconds(candidate_record) / _audio_duration_seconds(baseline_record)
        for candidate_record, baseline_record in zip(candidate, baseline, strict=True)
    )
    speaking_rate_ratios = tuple(1 / ratio for ratio in duration_ratios)
    candidate_similarity = _mean_optional_metric(candidate, "speaker_similarity")
    baseline_similarity = _mean_optional_metric(baseline, "speaker_similarity")
    similarity_delta = (
        candidate_similarity - baseline_similarity
        if candidate_similarity is not None and baseline_similarity is not None
        else None
    )
    candidate_rtf = statistics.fmean(record.end_to_end_rtf for record in candidate)
    baseline_rtf = statistics.fmean(record.end_to_end_rtf for record in baseline)
    comparison = SpeechEvaluationComparison(
        candidate_directory=candidate_path,
        baseline_directory=baseline_path,
        manifest_digest=candidate[0].manifest_digest,
        sample_count=len(candidate),
        candidate_word_error_rate=_corpus_word_error_rate(candidate),
        baseline_word_error_rate=_corpus_word_error_rate(baseline),
        word_error_rate_delta=(
            _corpus_word_error_rate(candidate) - _corpus_word_error_rate(baseline)
        ),
        candidate_mean_speaker_similarity=candidate_similarity,
        baseline_mean_speaker_similarity=baseline_similarity,
        speaker_similarity_delta=similarity_delta,
        mean_duration_ratio=statistics.fmean(duration_ratios),
        p05_duration_ratio=_nearest_rank_percentile(duration_ratios, 0.05),
        p50_duration_ratio=_nearest_rank_percentile(duration_ratios, 0.50),
        p95_duration_ratio=_nearest_rank_percentile(duration_ratios, 0.95),
        mean_speaking_rate_ratio=statistics.fmean(speaking_rate_ratios),
        candidate_slower_sample_fraction=(
            sum(ratio > 1 for ratio in duration_ratios) / len(duration_ratios)
        ),
        candidate_mean_end_to_end_rtf=candidate_rtf,
        baseline_mean_end_to_end_rtf=baseline_rtf,
        end_to_end_rtf_ratio=candidate_rtf / baseline_rtf,
    )
    resolved_policy = policy or SpeechEvaluationAcceptancePolicy()
    checks = _evaluate_policy(comparison, resolved_policy)
    return SpeechEvaluationVerdict(
        comparison=comparison,
        policy=resolved_policy,
        checks=checks,
        passed=all(check.passed for check in checks),
    )


def _require_matching_scoring_profiles(
    candidate: SpeechEvaluationRun,
    baseline: SpeechEvaluationRun,
    *,
    attest_legacy_scoring_match: bool,
) -> None:
    candidate_digest = candidate.scoring_profile_digest
    baseline_digest = baseline.scoring_profile_digest
    if candidate_digest is None or baseline_digest is None:
        if candidate_digest != baseline_digest:
            raise ValueError("candidate and baseline scoring provenance availability differs")
        if not attest_legacy_scoring_match:
            raise ValueError(
                "legacy evaluations have no scoring provenance; explicitly attest that their "
                "ASR model, precision, batch size, language, task, and WER metric match"
            )
        return
    if candidate_digest != baseline_digest:
        raise ValueError("candidate and baseline were produced by different scoring profiles")


def _require_matched_runs(
    candidate: Mapping[tuple[str, int], SpeechEvaluationRecord],
    baseline: Mapping[tuple[str, int], SpeechEvaluationRecord],
) -> None:
    if candidate.keys() != baseline.keys():
        missing_from_candidate = sorted(baseline.keys() - candidate.keys())
        missing_from_baseline = sorted(candidate.keys() - baseline.keys())
        raise ValueError(
            "candidate and baseline must contain identical case-and-seed pairs: "
            f"missing_from_candidate={missing_from_candidate[:5]}, "
            f"missing_from_baseline={missing_from_baseline[:5]}"
        )
    candidate_manifests = {record.manifest_digest for record in candidate.values()}
    baseline_manifests = {record.manifest_digest for record in baseline.values()}
    if len(candidate_manifests) != 1 or candidate_manifests != baseline_manifests:
        raise ValueError("candidate and baseline records must share one manifest digest")


def _audio_duration_seconds(record: SpeechEvaluationRecord) -> float:
    if record.audio_duration_seconds is not None:
        return record.audio_duration_seconds
    artifact = GenerationArtifact.read(record.artifact_path)
    duration = (
        artifact.timings.audio_duration_seconds
        if artifact.timings is not None
        else artifact.metrics.get("audio_duration_seconds")
    )
    if duration is None or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"record has no positive audio duration: {record.sample_id}")
    return duration


def _corpus_word_error_rate(records: Sequence[SpeechEvaluationRecord]) -> float:
    word_errors = sum(
        record.substitutions + record.deletions + record.insertions for record in records
    )
    reference_words = sum(record.reference_word_count for record in records)
    return word_errors / reference_words


def _mean_optional_metric(
    records: Sequence[SpeechEvaluationRecord],
    name: str,
) -> float | None:
    values = tuple(getattr(record, name) for record in records)
    available = tuple(value for value in values if value is not None)
    if available and len(available) != len(values):
        raise ValueError(f"{name} must be present for every record or omitted for every record")
    return statistics.fmean(available) if available else None


def _nearest_rank_percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]


def _evaluate_policy(
    comparison: SpeechEvaluationComparison,
    policy: SpeechEvaluationAcceptancePolicy,
) -> tuple[SpeechEvaluationAcceptanceCheck, ...]:
    similarity_delta = comparison.speaker_similarity_delta
    return (
        SpeechEvaluationAcceptanceCheck(
            metric="word_error_rate_delta",
            observed=comparison.word_error_rate_delta,
            relation="<=",
            threshold=policy.maximum_word_error_rate_regression,
            passed=(comparison.word_error_rate_delta <= policy.maximum_word_error_rate_regression),
        ),
        SpeechEvaluationAcceptanceCheck(
            metric="speaker_similarity_delta",
            observed=similarity_delta,
            relation=">=",
            threshold=policy.minimum_speaker_similarity_delta,
            passed=(
                similarity_delta is None
                or similarity_delta >= policy.minimum_speaker_similarity_delta
            ),
            skipped=similarity_delta is None,
        ),
        SpeechEvaluationAcceptanceCheck(
            metric="p50_duration_ratio",
            observed=comparison.p50_duration_ratio,
            relation=">=",
            threshold=policy.minimum_median_duration_ratio,
            passed=comparison.p50_duration_ratio >= policy.minimum_median_duration_ratio,
        ),
        SpeechEvaluationAcceptanceCheck(
            metric="p50_duration_ratio",
            observed=comparison.p50_duration_ratio,
            relation="<=",
            threshold=policy.maximum_median_duration_ratio,
            passed=comparison.p50_duration_ratio <= policy.maximum_median_duration_ratio,
        ),
        SpeechEvaluationAcceptanceCheck(
            metric="p95_duration_ratio",
            observed=comparison.p95_duration_ratio,
            relation="<=",
            threshold=policy.maximum_p95_duration_ratio,
            passed=comparison.p95_duration_ratio <= policy.maximum_p95_duration_ratio,
        ),
    )
