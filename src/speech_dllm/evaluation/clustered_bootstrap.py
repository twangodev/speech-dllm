"""Case-clustered uncertainty estimates for paired multi-seed speech runs."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from speech_dllm.evaluation.evaluation_run import SpeechEvaluationRun
from speech_dllm.evaluation.run_comparison import compare_speech_evaluation_runs
from speech_dllm.evaluation.speech_comparison import SpeechEvaluationRecord


class ClusteredSpeechBootstrapReport(BaseModel):
    """Paired bootstrap that keeps every seed of a resampled case together."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_directory: Path
    baseline_directory: Path
    resampling_unit: Literal["case_with_all_seeds"] = "case_with_all_seeds"
    case_count: int = Field(gt=0)
    sample_count: int = Field(gt=0)
    seeds: tuple[int, ...]
    bootstrap_replicates: int = Field(gt=0)
    bootstrap_seed: int = Field(ge=0)
    word_error_rate_delta: float
    word_error_rate_delta_95_percent_ci: tuple[float, float]
    probability_word_error_rate_improved: float = Field(ge=0, le=1)
    mean_speaker_similarity_delta: float | None = Field(default=None, ge=-2, le=2)
    mean_speaker_similarity_delta_95_percent_ci: tuple[float, float] | None = None
    improved_sample_count: int = Field(ge=0)
    tied_sample_count: int = Field(ge=0)
    worsened_sample_count: int = Field(ge=0)
    worst_case_id: str = Field(min_length=1)
    worst_case_word_error_delta: int


class _CaseCluster(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str
    reference_word_count: int = Field(gt=0)
    word_error_delta: int
    speaker_similarity_delta_sum: float | None = None
    speaker_similarity_count: int = Field(ge=0)


def bootstrap_paired_speech_evaluations(
    candidate_directory: str | Path,
    baseline_directory: str | Path,
    *,
    bootstrap_replicates: int = 50_000,
    bootstrap_seed: int = 42,
    attest_legacy_scoring_match: bool = False,
) -> ClusteredSpeechBootstrapReport:
    """Resample cases while preserving paired candidates, baselines, and all seeds."""

    if bootstrap_replicates <= 0:
        raise ValueError("bootstrap_replicates must be positive")
    if bootstrap_seed < 0:
        raise ValueError("bootstrap_seed cannot be negative")
    compare_speech_evaluation_runs(
        candidate_directory,
        baseline_directory,
        attest_legacy_scoring_match=attest_legacy_scoring_match,
    )
    candidate_run = SpeechEvaluationRun.load(candidate_directory)
    baseline_run = SpeechEvaluationRun.load(baseline_directory)
    candidate_by_key = {
        (record.case_id, record.seed): record for record in candidate_run.records
    }
    baseline_by_key = {(record.case_id, record.seed): record for record in baseline_run.records}
    clusters = _build_case_clusters(candidate_by_key, baseline_by_key)

    rng = random.Random(bootstrap_seed)
    word_error_rate_deltas: list[float] = []
    speaker_similarity_deltas: list[float] = []
    for _ in range(bootstrap_replicates):
        sampled = rng.choices(clusters, k=len(clusters))
        word_error_rate_deltas.append(
            sum(cluster.word_error_delta for cluster in sampled)
            / sum(cluster.reference_word_count for cluster in sampled)
        )
        if clusters[0].speaker_similarity_delta_sum is not None:
            speaker_similarity_deltas.append(
                sum(_required_similarity_sum(cluster) for cluster in sampled)
                / sum(cluster.speaker_similarity_count for cluster in sampled)
            )

    ordered_candidate = tuple(candidate_by_key[key] for key in sorted(candidate_by_key))
    ordered_baseline = tuple(baseline_by_key[key] for key in sorted(baseline_by_key))
    sample_word_error_deltas = tuple(
        _word_error_count(candidate) - _word_error_count(baseline)
        for candidate, baseline in zip(ordered_candidate, ordered_baseline, strict=True)
    )
    reference_word_count = sum(cluster.reference_word_count for cluster in clusters)
    worst_cluster = max(clusters, key=lambda cluster: cluster.word_error_delta)
    return ClusteredSpeechBootstrapReport(
        candidate_directory=candidate_run.directory,
        baseline_directory=baseline_run.directory,
        case_count=len(clusters),
        sample_count=len(candidate_by_key),
        seeds=candidate_run.seeds,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
        word_error_rate_delta=(
            sum(cluster.word_error_delta for cluster in clusters) / reference_word_count
        ),
        word_error_rate_delta_95_percent_ci=_percentile_interval(word_error_rate_deltas),
        probability_word_error_rate_improved=(
            sum(delta < 0 for delta in word_error_rate_deltas) / bootstrap_replicates
        ),
        mean_speaker_similarity_delta=(
            sum(_required_similarity_sum(cluster) for cluster in clusters)
            / sum(cluster.speaker_similarity_count for cluster in clusters)
            if speaker_similarity_deltas
            else None
        ),
        mean_speaker_similarity_delta_95_percent_ci=(
            _percentile_interval(speaker_similarity_deltas)
            if speaker_similarity_deltas
            else None
        ),
        improved_sample_count=sum(delta < 0 for delta in sample_word_error_deltas),
        tied_sample_count=sum(delta == 0 for delta in sample_word_error_deltas),
        worsened_sample_count=sum(delta > 0 for delta in sample_word_error_deltas),
        worst_case_id=worst_cluster.case_id,
        worst_case_word_error_delta=worst_cluster.word_error_delta,
    )


def _build_case_clusters(
    candidate_by_key: dict[tuple[str, int], SpeechEvaluationRecord],
    baseline_by_key: dict[tuple[str, int], SpeechEvaluationRecord],
) -> tuple[_CaseCluster, ...]:
    candidate_by_case: dict[str, list[SpeechEvaluationRecord]] = defaultdict(list)
    baseline_by_case: dict[str, list[SpeechEvaluationRecord]] = defaultdict(list)
    for (case_id, _), record in candidate_by_key.items():
        candidate_by_case[case_id].append(record)
    for (case_id, _), record in baseline_by_key.items():
        baseline_by_case[case_id].append(record)

    clusters: list[_CaseCluster] = []
    for case_id in sorted(candidate_by_case):
        candidates = sorted(candidate_by_case[case_id], key=lambda record: record.seed)
        baselines = sorted(baseline_by_case[case_id], key=lambda record: record.seed)
        reference_words = tuple(record.reference_word_count for record in candidates)
        if reference_words != tuple(record.reference_word_count for record in baselines):
            raise ValueError(f"paired reference word counts differ for case {case_id!r}")
        similarity_deltas = _speaker_similarity_deltas(candidates, baselines)
        clusters.append(
            _CaseCluster(
                case_id=case_id,
                reference_word_count=sum(reference_words),
                word_error_delta=(
                    sum(_word_error_count(record) for record in candidates)
                    - sum(_word_error_count(record) for record in baselines)
                ),
                speaker_similarity_delta_sum=(
                    sum(similarity_deltas) if similarity_deltas is not None else None
                ),
                speaker_similarity_count=(
                    len(similarity_deltas) if similarity_deltas is not None else 0
                ),
            )
        )
    return tuple(clusters)


def _speaker_similarity_deltas(
    candidates: list[SpeechEvaluationRecord],
    baselines: list[SpeechEvaluationRecord],
) -> tuple[float, ...] | None:
    candidate_scores = tuple(record.speaker_similarity for record in candidates)
    baseline_scores = tuple(record.speaker_similarity for record in baselines)
    available_count = sum(score is not None for score in (*candidate_scores, *baseline_scores))
    if available_count == 0:
        return None
    if available_count != len(candidate_scores) + len(baseline_scores):
        raise ValueError("speaker similarity must be present for every paired sample or omitted")
    return tuple(
        _required_similarity(candidate) - _required_similarity(baseline)
        for candidate, baseline in zip(candidate_scores, baseline_scores, strict=True)
    )


def _required_similarity(score: float | None) -> float:
    if score is None:
        raise ValueError("speaker similarity is missing")
    return score


def _required_similarity_sum(cluster: _CaseCluster) -> float:
    if cluster.speaker_similarity_delta_sum is None:
        raise ValueError("speaker similarity delta is missing")
    return cluster.speaker_similarity_delta_sum


def _word_error_count(record: SpeechEvaluationRecord) -> int:
    return record.substitutions + record.deletions + record.insertions


def _percentile_interval(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    return (_linear_quantile(ordered, 0.025), _linear_quantile(ordered, 0.975))


def _linear_quantile(ordered: list[float], quantile: float) -> float:
    position = (len(ordered) - 1) * quantile
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    fraction = position - lower_index
    return ordered[lower_index] + fraction * (ordered[upper_index] - ordered[lower_index])
