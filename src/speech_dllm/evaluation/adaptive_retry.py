"""Cross-validated offline analysis of repeat-rate-triggered generation retries."""

from __future__ import annotations

import hashlib
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from speech_dllm.evaluation.artifacts import GenerationArtifact
from speech_dllm.evaluation.evaluation_run import SpeechEvaluationRun
from speech_dllm.evaluation.json_io import write_json_atomically
from speech_dllm.evaluation.sampling_trace_analysis import (
    SamplingTraceAnalysisReport,
    SamplingTraceRecord,
)
from speech_dllm.evaluation.speech_comparison import SpeechEvaluationRecord

RISK_METRIC = "adjacent_frame_repeat_rate"
FOLD_ASSIGNMENT = "sha256-case-id-order-round-robin-v1"


class AdaptiveRetrySelection(BaseModel):
    """Auditable retry and candidate-selection decision for one held-out case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1)
    fold_index: int = Field(ge=0)
    risk_threshold: float | None = Field(default=None, ge=0, le=1)
    retry_requested: bool
    selection_reason: Literal[
        "initial_below_threshold",
        "retry_lower_risk",
        "initial_lower_or_equal_risk",
    ]
    initial_sample_id: str = Field(min_length=1)
    initial_seed: int = Field(ge=0)
    initial_adjacent_frame_repeat_rate: float = Field(ge=0, le=1)
    retry_sample_id: str = Field(min_length=1)
    retry_seed: int = Field(ge=0)
    retry_adjacent_frame_repeat_rate: float = Field(ge=0, le=1)
    selected_sample_id: str = Field(min_length=1)
    selected_seed: int = Field(ge=0)
    selected_adjacent_frame_repeat_rate: float = Field(ge=0, le=1)
    selected_word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    selected_word_error_count: int = Field(ge=0)
    selected_reference_word_count: int = Field(gt=0)
    selected_speaker_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )
    selected_audio_duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    effective_token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    effective_end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_selection(self) -> AdaptiveRetrySelection:
        if self.initial_seed == self.retry_seed:
            raise ValueError("initial and retry seeds must differ")
        if self.initial_sample_id == self.retry_sample_id:
            raise ValueError("initial and retry samples must differ")
        if self.risk_threshold is None and self.retry_requested:
            raise ValueError("a retry cannot be requested without a risk threshold")
        if self.retry_requested and self.risk_threshold is not None:
            if self.initial_adjacent_frame_repeat_rate < self.risk_threshold:
                raise ValueError("initial risk does not reach the retry threshold")
        elif (
            self.risk_threshold is not None
            and self.initial_adjacent_frame_repeat_rate >= self.risk_threshold
        ):
            raise ValueError("initial risk reaches the retry threshold without a retry")
        if not self.retry_requested:
            expected = (
                self.initial_sample_id,
                self.initial_seed,
                self.initial_adjacent_frame_repeat_rate,
                "initial_below_threshold",
            )
        elif self.retry_adjacent_frame_repeat_rate < self.initial_adjacent_frame_repeat_rate:
            expected = (
                self.retry_sample_id,
                self.retry_seed,
                self.retry_adjacent_frame_repeat_rate,
                "retry_lower_risk",
            )
        else:
            expected = (
                self.initial_sample_id,
                self.initial_seed,
                self.initial_adjacent_frame_repeat_rate,
                "initial_lower_or_equal_risk",
            )
        observed = (
            self.selected_sample_id,
            self.selected_seed,
            self.selected_adjacent_frame_repeat_rate,
            self.selection_reason,
        )
        if observed != expected:
            raise ValueError("selected candidate does not follow the lower-repeat-risk policy")
        if not math.isclose(
            self.selected_word_error_rate,
            self.selected_word_error_count / self.selected_reference_word_count,
            abs_tol=1e-12,
        ):
            raise ValueError("selected sample WER does not match its error counts")
        return self


class AdaptiveRetryFoldResult(BaseModel):
    """Threshold calibration and held-out retry rate for one stable hash fold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    fold_index: int = Field(ge=0)
    requested_retry_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    calibration_case_count: int = Field(gt=0)
    calibration_retry_count: int = Field(ge=0)
    calibration_retry_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    calibrated_risk_threshold: float | None = Field(default=None, ge=0, le=1)
    held_out_case_count: int = Field(gt=0)
    held_out_retry_count: int = Field(ge=0)
    held_out_retry_rate: float = Field(ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_counts(self) -> AdaptiveRetryFoldResult:
        if self.calibration_retry_count > self.calibration_case_count:
            raise ValueError("calibration retry count exceeds calibration case count")
        if self.held_out_retry_count > self.held_out_case_count:
            raise ValueError("held-out retry count exceeds held-out case count")
        if not math.isclose(
            self.calibration_retry_rate,
            self.calibration_retry_count / self.calibration_case_count,
        ):
            raise ValueError("calibration retry rate does not match its counts")
        if not math.isclose(
            self.held_out_retry_rate,
            self.held_out_retry_count / self.held_out_case_count,
        ):
            raise ValueError("held-out retry rate does not match its counts")
        if (self.requested_retry_fraction == 0) != (self.calibrated_risk_threshold is None):
            raise ValueError("only a zero-retry policy may omit its risk threshold")
        return self


class AdaptiveRetryPolicyResult(BaseModel):
    """Corpus quality, cost, and evidence for one requested retry budget."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    requested_retry_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    deployment_risk_threshold: float | None = Field(default=None, ge=0, le=1)
    deployment_calibration_retry_count: int = Field(ge=0)
    deployment_calibration_retry_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    case_count: int = Field(gt=0)
    actual_retry_count: int = Field(ge=0)
    actual_retry_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    selected_retry_candidate_count: int = Field(ge=0)
    reference_word_count: int = Field(gt=0)
    word_error_count: int = Field(ge=0)
    corpus_word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    speaker_similarity_model_digest: str | None = Field(default=None, min_length=1)
    mean_speaker_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )
    effective_token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    effective_end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)
    folds: tuple[AdaptiveRetryFoldResult, ...]
    selections: tuple[AdaptiveRetrySelection, ...]

    @model_validator(mode="after")
    def validate_aggregates(self) -> AdaptiveRetryPolicyResult:
        if self.deployment_calibration_retry_count > self.case_count:
            raise ValueError("deployment calibration retry count exceeds case count")
        if not math.isclose(
            self.deployment_calibration_retry_rate,
            self.deployment_calibration_retry_count / self.case_count,
        ):
            raise ValueError("deployment calibration retry rate does not match its count")
        if (self.requested_retry_fraction == 0) != (
            self.deployment_risk_threshold is None
        ):
            raise ValueError("only a zero-retry policy may omit its deployment threshold")
        if len(self.selections) != self.case_count:
            raise ValueError("policy selection count does not match its case count")
        if len({selection.case_id for selection in self.selections}) != self.case_count:
            raise ValueError("policy selections must contain unique case IDs")
        retry_count = sum(selection.retry_requested for selection in self.selections)
        if self.actual_retry_count != retry_count:
            raise ValueError("actual retry count does not match selection evidence")
        if not math.isclose(self.actual_retry_rate, retry_count / self.case_count):
            raise ValueError("actual retry rate does not match selection evidence")
        selected_retry_count = sum(
            selection.selected_seed == selection.retry_seed for selection in self.selections
        )
        if self.selected_retry_candidate_count != selected_retry_count:
            raise ValueError("selected retry count does not match selection evidence")
        if self.reference_word_count != sum(
            selection.selected_reference_word_count for selection in self.selections
        ):
            raise ValueError("reference word count does not match selection evidence")
        if self.word_error_count != sum(
            selection.selected_word_error_count for selection in self.selections
        ):
            raise ValueError("word error count does not match selection evidence")
        if not math.isclose(
            self.corpus_word_error_rate,
            self.word_error_count / self.reference_word_count,
        ):
            raise ValueError("corpus WER does not match its counts")
        similarities = tuple(selection.selected_speaker_similarity for selection in self.selections)
        available_similarities = tuple(value for value in similarities if value is not None)
        if available_similarities and len(available_similarities) != self.case_count:
            raise ValueError("speaker similarity must be complete or omitted")
        if bool(available_similarities) != bool(self.speaker_similarity_model_digest):
            raise ValueError("speaker similarity and its model digest must appear together")
        if self.mean_speaker_similarity is None and available_similarities:
            raise ValueError("mean speaker similarity is missing")
        if self.mean_speaker_similarity is not None and (
            not available_similarities
            or not math.isclose(
                self.mean_speaker_similarity,
                statistics.fmean(available_similarities),
            )
        ):
            raise ValueError("mean speaker similarity does not match selection evidence")
        if {fold.requested_retry_fraction for fold in self.folds} != {
            self.requested_retry_fraction
        }:
            raise ValueError("folds do not match the requested retry fraction")
        if sum(fold.held_out_case_count for fold in self.folds) != self.case_count:
            raise ValueError("held-out fold counts do not cover the policy cases")
        if sum(fold.held_out_retry_count for fold in self.folds) != self.actual_retry_count:
            raise ValueError("held-out fold retry counts do not match the policy")
        for fold in self.folds:
            fold_selections = tuple(
                selection
                for selection in self.selections
                if selection.fold_index == fold.fold_index
            )
            if len(fold_selections) != fold.held_out_case_count:
                raise ValueError("fold evidence count does not match its held-out count")
            if sum(selection.retry_requested for selection in fold_selections) != (
                fold.held_out_retry_count
            ):
                raise ValueError("fold evidence retries do not match its held-out retry count")
            if {selection.risk_threshold for selection in fold_selections} != {
                fold.calibrated_risk_threshold
            }:
                raise ValueError("fold evidence does not use its calibrated threshold")
        selected_audio_seconds = sum(
            selection.selected_audio_duration_seconds for selection in self.selections
        )
        expected_end_to_end_rtf = (
            sum(
                selection.effective_end_to_end_rtf * selection.selected_audio_duration_seconds
                for selection in self.selections
            )
            / selected_audio_seconds
        )
        if not math.isclose(self.effective_end_to_end_rtf, expected_end_to_end_rtf):
            raise ValueError("effective end-to-end RTF does not match selection evidence")
        token_rtfs = tuple(selection.effective_token_rtf for selection in self.selections)
        available_token_rtfs = tuple(value for value in token_rtfs if value is not None)
        if available_token_rtfs and len(available_token_rtfs) != self.case_count:
            raise ValueError("effective token RTF must be complete or omitted")
        expected_token_rtf = (
            sum(
                value * selection.selected_audio_duration_seconds
                for value, selection in zip(
                    available_token_rtfs,
                    self.selections,
                    strict=True,
                )
            )
            / selected_audio_seconds
            if available_token_rtfs
            else None
        )
        if self.effective_token_rtf is None and expected_token_rtf is not None:
            raise ValueError("effective token RTF is missing")
        if self.effective_token_rtf is not None and (
            expected_token_rtf is None
            or not math.isclose(self.effective_token_rtf, expected_token_rtf)
        ):
            raise ValueError("effective token RTF does not match selection evidence")
        return self


class AdaptiveRetryAnalysisReport(BaseModel):
    """Cross-validated retry policies and the evidence behind every decision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluation_directory: Path
    manifest_digest: str = Field(min_length=1)
    recipe_digest: str = Field(min_length=1)
    checkpoint_digest: str = Field(min_length=1)
    checkpoint_step: int | None = Field(default=None, ge=0)
    initial_seed: int = Field(ge=0)
    retry_seed: int = Field(ge=0)
    case_count: int = Field(gt=0)
    fold_count: int = Field(ge=2)
    risk_metric: Literal["adjacent_frame_repeat_rate"] = RISK_METRIC
    fold_assignment: Literal["sha256-case-id-order-round-robin-v1"] = FOLD_ASSIGNMENT
    policies: tuple[AdaptiveRetryPolicyResult, ...]

    @model_validator(mode="after")
    def validate_report(self) -> AdaptiveRetryAnalysisReport:
        if self.initial_seed == self.retry_seed:
            raise ValueError("initial and retry seeds must differ")
        if self.fold_count > self.case_count:
            raise ValueError("fold count cannot exceed case count")
        if not self.policies:
            raise ValueError("at least one retry policy is required")
        fractions = tuple(policy.requested_retry_fraction for policy in self.policies)
        if len(set(fractions)) != len(fractions):
            raise ValueError("retry policy fractions must be unique")
        for policy in self.policies:
            if policy.case_count != self.case_count:
                raise ValueError("policy case count does not match report case count")
            if len(policy.folds) != self.fold_count:
                raise ValueError("policy does not contain every fold")
            if {fold.fold_index for fold in policy.folds} != set(range(self.fold_count)):
                raise ValueError("policy fold indices are incomplete")
            if {
                (selection.initial_seed, selection.retry_seed) for selection in policy.selections
            } != {(self.initial_seed, self.retry_seed)}:
                raise ValueError("selection seeds do not match report seeds")
        return self

    @classmethod
    def read(cls, path: str | Path) -> AdaptiveRetryAnalysisReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def write(self, path: str | Path) -> None:
        write_json_atomically(path, self.model_dump(mode="json"))


def analyze_adaptive_retry(
    evaluation_directory: str | Path,
    sampling_trace_report: SamplingTraceAnalysisReport | str | Path,
    *,
    initial_seed: int,
    retry_seed: int,
    retry_fractions: Sequence[float],
    fold_count: int = 5,
    output_path: str | Path | None = None,
) -> AdaptiveRetryAnalysisReport:
    """Evaluate repeat-risk retry budgets without generating additional samples."""

    run = SpeechEvaluationRun.load(evaluation_directory)
    trace_report = _resolve_trace_report(sampling_trace_report)
    fractions = _validate_retry_fractions(retry_fractions)
    paired_records = _qualify_inputs(
        run,
        trace_report,
        initial_seed=initial_seed,
        retry_seed=retry_seed,
    )
    resolved_fold_count = _validate_fold_count(fold_count)
    if resolved_fold_count > len(paired_records):
        raise ValueError("fold_count cannot exceed the number of paired cases")

    case_ids = tuple(sorted(paired_records))
    folds_by_case = _assign_stable_hash_folds(case_ids, resolved_fold_count)
    token_rtf_available, similarity_model_digest = _qualify_optional_metrics(run.records)
    policies = tuple(
        _evaluate_retry_policy(
            paired_records,
            folds_by_case=folds_by_case,
            fold_count=resolved_fold_count,
            requested_retry_fraction=fraction,
            token_rtf_available=token_rtf_available,
            similarity_model_digest=similarity_model_digest,
        )
        for fraction in fractions
    )
    first_initial_record = paired_records[case_ids[0]].initial.record
    report = AdaptiveRetryAnalysisReport(
        evaluation_directory=run.directory,
        manifest_digest=run.manifest_digest,
        recipe_digest=first_initial_record.recipe_digest,
        checkpoint_digest=first_initial_record.checkpoint_digest,
        checkpoint_step=first_initial_record.checkpoint_step,
        initial_seed=initial_seed,
        retry_seed=retry_seed,
        case_count=len(paired_records),
        fold_count=resolved_fold_count,
        policies=policies,
    )
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else run.directory / "adaptive-retry-analysis.json"
    )
    report.write(destination)
    return report


class _Candidate(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    record: SpeechEvaluationRecord
    trace: SamplingTraceRecord
    audio_duration_seconds: float = Field(gt=0, allow_inf_nan=False)


class _PairedCandidates(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    initial: _Candidate
    retry: _Candidate


def _resolve_trace_report(
    report: SamplingTraceAnalysisReport | str | Path,
) -> SamplingTraceAnalysisReport:
    return (
        report
        if isinstance(report, SamplingTraceAnalysisReport)
        else SamplingTraceAnalysisReport.read(report)
    )


def _validate_retry_fractions(fractions: Sequence[float]) -> tuple[float, ...]:
    resolved: list[float] = []
    for fraction in fractions:
        if isinstance(fraction, bool):
            raise ValueError("retry fractions must be real numbers, not booleans")
        value = float(fraction)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("retry fractions must be finite and within [0, 1]")
        resolved.append(value)
    if not resolved:
        raise ValueError("at least one retry fraction is required")
    if len(set(resolved)) != len(resolved):
        raise ValueError("retry fractions must be unique")
    return tuple(resolved)


def _validate_fold_count(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 2:
        raise ValueError("fold_count must be an integer of at least two")
    return value


def _qualify_inputs(
    run: SpeechEvaluationRun,
    trace_report: SamplingTraceAnalysisReport,
    *,
    initial_seed: int,
    retry_seed: int,
) -> dict[str, _PairedCandidates]:
    if initial_seed == retry_seed:
        raise ValueError("initial_seed and retry_seed must differ")
    if set(run.seeds) != {initial_seed, retry_seed} or len(run.seeds) != 2:
        raise ValueError(
            "adaptive retry requires exactly the selected initial and retry seeds; "
            f"available seeds: {run.seeds}"
        )

    records_by_key = {(record.case_id, record.seed): record for record in run.records}
    initial_cases = {record.case_id for record in run.records if record.seed == initial_seed}
    retry_cases = {record.case_id for record in run.records if record.seed == retry_seed}
    if initial_cases != retry_cases:
        raise ValueError("initial and retry seeds must contain identical case coverage")

    trace_records_by_key: dict[tuple[str, int], SamplingTraceRecord] = {}
    for trace in trace_report.records:
        key = (trace.case_id, trace.seed)
        if key in trace_records_by_key:
            raise ValueError(f"sampling trace report contains duplicate record {key}")
        trace_records_by_key[key] = trace
    if trace_records_by_key.keys() != records_by_key.keys():
        missing_traces = sorted(records_by_key.keys() - trace_records_by_key.keys())
        extra_traces = sorted(trace_records_by_key.keys() - records_by_key.keys())
        raise ValueError(
            "sampling traces must exactly cover evaluation records: "
            f"missing={missing_traces[:5]}, extra={extra_traces[:5]}"
        )
    if trace_report.summary.sample_count != len(trace_report.records):
        raise ValueError("sampling trace summary sample count does not match its records")
    if set(trace_report.summary.seeds) != {initial_seed, retry_seed}:
        raise ValueError("sampling trace summary does not contain the selected seeds")
    if trace_report.summary.evaluation_directory.expanduser().resolve() != run.directory:
        raise ValueError("sampling trace report belongs to a different evaluation directory")

    _qualify_shared_run_identity(run.records, trace_report)
    paired: dict[str, _PairedCandidates] = {}
    for case_id in sorted(initial_cases):
        initial = _qualified_candidate(
            records_by_key[(case_id, initial_seed)],
            trace_records_by_key[(case_id, initial_seed)],
        )
        retry = _qualified_candidate(
            records_by_key[(case_id, retry_seed)],
            trace_records_by_key[(case_id, retry_seed)],
        )
        _qualify_case_pair(initial.record, retry.record)
        paired[case_id] = _PairedCandidates(initial=initial, retry=retry)
    return paired


def _qualify_shared_run_identity(
    records: Sequence[SpeechEvaluationRecord],
    trace_report: SamplingTraceAnalysisReport,
) -> None:
    recipe_digests = {record.recipe_digest for record in records}
    checkpoint_digests = {record.checkpoint_digest for record in records}
    checkpoint_steps = {record.checkpoint_step for record in records}
    if len(recipe_digests) != 1:
        raise ValueError("evaluation records do not share one recipe")
    if len(checkpoint_digests) != 1 or len(checkpoint_steps) != 1:
        raise ValueError("evaluation records do not share one checkpoint")
    if checkpoint_digests != {trace_report.summary.checkpoint_digest}:
        raise ValueError("sampling traces and evaluation records use different checkpoints")
    if checkpoint_steps != {trace_report.summary.checkpoint_step}:
        raise ValueError("sampling traces and evaluation records use different checkpoint steps")


def _qualified_candidate(
    record: SpeechEvaluationRecord,
    trace: SamplingTraceRecord,
) -> _Candidate:
    if trace.sample_id != record.sample_id:
        raise ValueError(f"trace sample ID does not match evaluation record: {record.sample_id}")
    if not math.isclose(trace.word_error_rate, record.word_error_rate, abs_tol=1e-12):
        raise ValueError(f"trace WER does not match evaluation record: {record.sample_id}")
    return _Candidate(
        record=record,
        trace=trace,
        audio_duration_seconds=_audio_duration_seconds(record),
    )


def _qualify_case_pair(
    initial: SpeechEvaluationRecord,
    retry: SpeechEvaluationRecord,
) -> None:
    comparable_fields = (
        "case_id",
        "manifest_digest",
        "recipe_digest",
        "checkpoint_digest",
        "checkpoint_step",
        "target_text",
        "reference_word_count",
    )
    mismatches = {
        name: (getattr(initial, name), getattr(retry, name))
        for name in comparable_fields
        if getattr(initial, name) != getattr(retry, name)
    }
    if mismatches:
        raise ValueError(f"initial and retry records are not comparable: {mismatches}")


def _qualify_optional_metrics(
    records: Sequence[SpeechEvaluationRecord],
) -> tuple[bool, str | None]:
    token_rtf_count = sum(record.token_rtf is not None for record in records)
    if token_rtf_count not in (0, len(records)):
        raise ValueError("token RTF must be present for every candidate or omitted for all")

    similarity_count = sum(record.speaker_similarity is not None for record in records)
    digest_count = sum(record.speaker_similarity_model_digest is not None for record in records)
    if similarity_count not in (0, len(records)):
        raise ValueError(
            "speaker similarity must be present for every candidate or omitted for all"
        )
    if similarity_count != digest_count:
        raise ValueError("speaker similarity and model digest must appear together")
    model_digests = {
        record.speaker_similarity_model_digest
        for record in records
        if record.speaker_similarity_model_digest is not None
    }
    if len(model_digests) > 1:
        raise ValueError("speaker similarity candidates were scored by different models")
    return token_rtf_count == len(records), next(iter(model_digests), None)


def _assign_stable_hash_folds(
    case_ids: Sequence[str],
    fold_count: int,
) -> dict[str, int]:
    hash_order = sorted(
        case_ids,
        key=lambda case_id: (hashlib.sha256(case_id.encode("utf-8")).digest(), case_id),
    )
    return {case_id: index % fold_count for index, case_id in enumerate(hash_order)}


def _evaluate_retry_policy(
    paired_records: Mapping[str, _PairedCandidates],
    *,
    folds_by_case: Mapping[str, int],
    fold_count: int,
    requested_retry_fraction: float,
    token_rtf_available: bool,
    similarity_model_digest: str | None,
) -> AdaptiveRetryPolicyResult:
    deployment_risks = tuple(
        candidates.initial.trace.adjacent_frame_repeat_rate
        for candidates in paired_records.values()
    )
    deployment_threshold = _calibrate_risk_threshold(
        deployment_risks,
        requested_retry_fraction,
    )
    deployment_retry_count = sum(
        _risk_triggers_retry(risk, deployment_threshold) for risk in deployment_risks
    )
    folds: list[AdaptiveRetryFoldResult] = []
    selections: list[AdaptiveRetrySelection] = []
    for fold_index in range(fold_count):
        calibration_cases = tuple(
            paired_records[case_id]
            for case_id in sorted(paired_records)
            if folds_by_case[case_id] != fold_index
        )
        held_out_case_ids = tuple(
            case_id for case_id in sorted(paired_records) if folds_by_case[case_id] == fold_index
        )
        threshold = _calibrate_risk_threshold(
            tuple(
                candidates.initial.trace.adjacent_frame_repeat_rate
                for candidates in calibration_cases
            ),
            requested_retry_fraction,
        )
        calibration_retry_count = sum(
            _risk_triggers_retry(
                candidates.initial.trace.adjacent_frame_repeat_rate,
                threshold,
            )
            for candidates in calibration_cases
        )
        held_out_selections = tuple(
            _select_candidate(
                paired_records[case_id],
                fold_index=fold_index,
                threshold=threshold,
                token_rtf_available=token_rtf_available,
            )
            for case_id in held_out_case_ids
        )
        held_out_retry_count = sum(selection.retry_requested for selection in held_out_selections)
        selections.extend(held_out_selections)
        folds.append(
            AdaptiveRetryFoldResult(
                fold_index=fold_index,
                requested_retry_fraction=requested_retry_fraction,
                calibration_case_count=len(calibration_cases),
                calibration_retry_count=calibration_retry_count,
                calibration_retry_rate=calibration_retry_count / len(calibration_cases),
                calibrated_risk_threshold=threshold,
                held_out_case_count=len(held_out_selections),
                held_out_retry_count=held_out_retry_count,
                held_out_retry_rate=held_out_retry_count / len(held_out_selections),
            )
        )

    ordered_selections = tuple(sorted(selections, key=lambda selection: selection.case_id))
    word_error_count = sum(selection.selected_word_error_count for selection in ordered_selections)
    reference_word_count = sum(
        selection.selected_reference_word_count for selection in ordered_selections
    )
    selected_audio_seconds = sum(
        selection.selected_audio_duration_seconds for selection in ordered_selections
    )
    effective_end_to_end_seconds = sum(
        selection.effective_end_to_end_rtf * selection.selected_audio_duration_seconds
        for selection in ordered_selections
    )
    effective_token_seconds = (
        sum(
            _required_optional(selection.effective_token_rtf)
            * selection.selected_audio_duration_seconds
            for selection in ordered_selections
        )
        if token_rtf_available
        else None
    )
    similarities = tuple(
        _required_optional(selection.selected_speaker_similarity)
        for selection in ordered_selections
        if similarity_model_digest is not None
    )
    actual_retry_count = sum(selection.retry_requested for selection in ordered_selections)
    return AdaptiveRetryPolicyResult(
        requested_retry_fraction=requested_retry_fraction,
        deployment_risk_threshold=deployment_threshold,
        deployment_calibration_retry_count=deployment_retry_count,
        deployment_calibration_retry_rate=(deployment_retry_count / len(paired_records)),
        case_count=len(ordered_selections),
        actual_retry_count=actual_retry_count,
        actual_retry_rate=actual_retry_count / len(ordered_selections),
        selected_retry_candidate_count=sum(
            selection.selected_seed == selection.retry_seed for selection in ordered_selections
        ),
        reference_word_count=reference_word_count,
        word_error_count=word_error_count,
        corpus_word_error_rate=word_error_count / reference_word_count,
        speaker_similarity_model_digest=similarity_model_digest,
        mean_speaker_similarity=statistics.fmean(similarities) if similarities else None,
        effective_token_rtf=(
            effective_token_seconds / selected_audio_seconds
            if effective_token_seconds is not None
            else None
        ),
        effective_end_to_end_rtf=effective_end_to_end_seconds / selected_audio_seconds,
        folds=tuple(folds),
        selections=ordered_selections,
    )


def _calibrate_risk_threshold(
    calibration_risks: Sequence[float],
    requested_retry_fraction: float,
) -> float | None:
    if not calibration_risks:
        raise ValueError("risk threshold calibration requires at least one case")
    if requested_retry_fraction == 0:
        return None
    if requested_retry_fraction == 1:
        return 0.0
    requested_count = min(
        len(calibration_risks),
        math.ceil(requested_retry_fraction * len(calibration_risks)),
    )
    return sorted(calibration_risks, reverse=True)[requested_count - 1]


def _select_candidate(
    candidates: _PairedCandidates,
    *,
    fold_index: int,
    threshold: float | None,
    token_rtf_available: bool,
) -> AdaptiveRetrySelection:
    initial_risk = candidates.initial.trace.adjacent_frame_repeat_rate
    retry_risk = candidates.retry.trace.adjacent_frame_repeat_rate
    retry_requested = _risk_triggers_retry(initial_risk, threshold)
    if not retry_requested:
        selected = candidates.initial
        reason: Literal[
            "initial_below_threshold",
            "retry_lower_risk",
            "initial_lower_or_equal_risk",
        ] = "initial_below_threshold"
    elif retry_risk < initial_risk:
        selected = candidates.retry
        reason = "retry_lower_risk"
    else:
        selected = candidates.initial
        reason = "initial_lower_or_equal_risk"

    initial_end_to_end_seconds = (
        candidates.initial.record.end_to_end_rtf * candidates.initial.audio_duration_seconds
    )
    retry_end_to_end_seconds = (
        candidates.retry.record.end_to_end_rtf * candidates.retry.audio_duration_seconds
        if retry_requested
        else 0.0
    )
    effective_end_to_end_rtf = (
        initial_end_to_end_seconds + retry_end_to_end_seconds
    ) / selected.audio_duration_seconds

    effective_token_rtf: float | None = None
    if token_rtf_available:
        initial_token_rtf = _required_optional(candidates.initial.record.token_rtf)
        retry_token_rtf = _required_optional(candidates.retry.record.token_rtf)
        token_seconds = initial_token_rtf * candidates.initial.audio_duration_seconds
        if retry_requested:
            token_seconds += retry_token_rtf * candidates.retry.audio_duration_seconds
        effective_token_rtf = token_seconds / selected.audio_duration_seconds

    selected_record = selected.record
    return AdaptiveRetrySelection(
        case_id=selected_record.case_id,
        fold_index=fold_index,
        risk_threshold=threshold,
        retry_requested=retry_requested,
        selection_reason=reason,
        initial_sample_id=candidates.initial.record.sample_id,
        initial_seed=candidates.initial.record.seed,
        initial_adjacent_frame_repeat_rate=initial_risk,
        retry_sample_id=candidates.retry.record.sample_id,
        retry_seed=candidates.retry.record.seed,
        retry_adjacent_frame_repeat_rate=retry_risk,
        selected_sample_id=selected_record.sample_id,
        selected_seed=selected_record.seed,
        selected_adjacent_frame_repeat_rate=selected.trace.adjacent_frame_repeat_rate,
        selected_word_error_rate=selected_record.word_error_rate,
        selected_word_error_count=(
            selected_record.substitutions + selected_record.deletions + selected_record.insertions
        ),
        selected_reference_word_count=selected_record.reference_word_count,
        selected_speaker_similarity=selected_record.speaker_similarity,
        selected_audio_duration_seconds=selected.audio_duration_seconds,
        effective_token_rtf=effective_token_rtf,
        effective_end_to_end_rtf=effective_end_to_end_rtf,
    )


def _risk_triggers_retry(risk: float, threshold: float | None) -> bool:
    return threshold is not None and risk >= threshold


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


def _required_optional(value: float | None) -> float:
    if value is None:
        raise ValueError("a qualified optional metric is unexpectedly absent")
    return value
