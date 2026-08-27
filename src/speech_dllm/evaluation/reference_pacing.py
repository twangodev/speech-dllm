"""Prompt and target-reference pacing fidelity for completed speech runs."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from speech_dllm.evaluation.artifacts import GenerationArtifact
from speech_dllm.evaluation.evaluation_run import SpeechEvaluationRun
from speech_dllm.evaluation.json_io import write_json_atomically
from speech_dllm.evaluation.speech_comparison import SpeechEvaluationRecord
from speech_dllm.evaluation.speech_manifest import (
    SpeechEvaluationCase,
    SpeechEvaluationManifest,
)


class ReferencePacingRecord(BaseModel):
    """Duration and character-rate evidence for one matched evaluation case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1)
    generation_seed: int = Field(ge=0)
    generated_duration_seconds: float = Field(gt=0)
    prompt_duration_seconds: float = Field(gt=0)
    reference_duration_seconds: float | None = Field(default=None, gt=0)
    generated_characters_per_second: float = Field(gt=0)
    prompt_characters_per_second: float = Field(gt=0)
    reference_characters_per_second: float | None = Field(default=None, gt=0)
    generated_to_reference_duration_ratio: float | None = Field(default=None, gt=0)
    absolute_relative_duration_error: float | None = Field(default=None, ge=0)


class ReferencePacingSummary(BaseModel):
    """Distributional and prompt-conditioned pacing measurements."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluation_directory: Path
    manifest_digest: str = Field(min_length=1)
    generation_seed: int = Field(ge=0)
    sample_count: int = Field(gt=0)
    reference_sample_count: int = Field(ge=0)
    mean_generated_characters_per_second: float = Field(gt=0)
    mean_prompt_characters_per_second: float = Field(gt=0)
    mean_reference_characters_per_second: float | None = Field(default=None, gt=0)
    prompt_generation_rate_correlation: float | None = Field(default=None, ge=-1, le=1)
    prompt_reference_rate_correlation: float | None = Field(default=None, ge=-1, le=1)
    reference_generation_rate_correlation: float | None = Field(
        default=None,
        ge=-1,
        le=1,
    )
    mean_absolute_relative_duration_error: float | None = Field(default=None, ge=0)
    mean_generated_to_reference_duration_ratio: float | None = Field(default=None, gt=0)
    p05_generated_to_reference_duration_ratio: float | None = Field(default=None, gt=0)
    p50_generated_to_reference_duration_ratio: float | None = Field(default=None, gt=0)
    p95_generated_to_reference_duration_ratio: float | None = Field(default=None, gt=0)


class ReferencePacingReport(BaseModel):
    """Self-contained per-case evidence and aggregate pacing summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    records: tuple[ReferencePacingRecord, ...]
    summary: ReferencePacingSummary

    @classmethod
    def read(cls, path: str | Path) -> ReferencePacingReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def write(self, path: str | Path) -> None:
        write_json_atomically(path, self.model_dump(mode="json"))


def score_reference_pacing(
    evaluation_directory: str | Path,
    manifest_path: str | Path,
    *,
    generation_seed: int | None = None,
    output_path: str | Path | None = None,
) -> ReferencePacingReport:
    """Measure generated rate against prompts and paired real target audio."""

    run = SpeechEvaluationRun.load(evaluation_directory)
    manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)
    if run.manifest_digest != manifest.digest:
        raise ValueError("evaluation records and pacing manifest digests do not match")
    run_records = run.records_for_seed(generation_seed)
    records_by_case = {record.case_id: record for record in run_records}
    if records_by_case.keys() != {case.case_id for case in manifest.cases}:
        raise ValueError("evaluation records do not cover every pacing manifest case")

    records = tuple(
        _score_case(records_by_case[case.case_id], case)
        for case in sorted(manifest.cases, key=lambda item: item.case_id)
    )
    reference_records = tuple(
        record for record in records if record.reference_duration_seconds is not None
    )
    generated_rates = tuple(record.generated_characters_per_second for record in records)
    prompt_rates = tuple(record.prompt_characters_per_second for record in records)
    reference_rates = tuple(
        _required_optional_value(record.reference_characters_per_second)
        for record in reference_records
    )
    reference_generated_rates = tuple(
        record.generated_characters_per_second for record in reference_records
    )
    reference_prompt_rates = tuple(
        record.prompt_characters_per_second for record in reference_records
    )
    duration_ratios = tuple(
        _required_optional_value(record.generated_to_reference_duration_ratio)
        for record in reference_records
    )
    duration_errors = tuple(
        _required_optional_value(record.absolute_relative_duration_error)
        for record in reference_records
    )
    summary = ReferencePacingSummary(
        evaluation_directory=run.directory,
        manifest_digest=manifest.digest,
        generation_seed=records[0].generation_seed,
        sample_count=len(records),
        reference_sample_count=len(reference_records),
        mean_generated_characters_per_second=statistics.fmean(generated_rates),
        mean_prompt_characters_per_second=statistics.fmean(prompt_rates),
        mean_reference_characters_per_second=(
            statistics.fmean(reference_rates) if reference_rates else None
        ),
        prompt_generation_rate_correlation=_pearson_correlation(
            prompt_rates,
            generated_rates,
        ),
        prompt_reference_rate_correlation=(
            _pearson_correlation(reference_prompt_rates, reference_rates)
            if reference_rates
            else None
        ),
        reference_generation_rate_correlation=(
            _pearson_correlation(reference_rates, reference_generated_rates)
            if reference_rates
            else None
        ),
        mean_absolute_relative_duration_error=(
            statistics.fmean(duration_errors) if duration_errors else None
        ),
        mean_generated_to_reference_duration_ratio=(
            statistics.fmean(duration_ratios) if duration_ratios else None
        ),
        p05_generated_to_reference_duration_ratio=(
            _nearest_rank_percentile(duration_ratios, 0.05) if duration_ratios else None
        ),
        p50_generated_to_reference_duration_ratio=(
            _nearest_rank_percentile(duration_ratios, 0.50) if duration_ratios else None
        ),
        p95_generated_to_reference_duration_ratio=(
            _nearest_rank_percentile(duration_ratios, 0.95) if duration_ratios else None
        ),
    )
    report = ReferencePacingReport(records=records, summary=summary)
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else run.directory / f"reference-pacing-seed-{summary.generation_seed}.json"
    )
    report.write(destination)
    return report


def _score_case(
    record: SpeechEvaluationRecord,
    case: SpeechEvaluationCase,
) -> ReferencePacingRecord:
    generated_duration = _generated_duration_seconds(record)
    prompt_duration = _audio_duration_seconds(case.prompt_audio_path)
    reference_duration = (
        _audio_duration_seconds(case.reference_audio_path)
        if case.reference_audio_path is not None
        else None
    )
    target_characters = _non_whitespace_character_count(case.target_text)
    prompt_characters = _non_whitespace_character_count(case.prompt_text)
    duration_ratio = (
        generated_duration / reference_duration if reference_duration is not None else None
    )
    return ReferencePacingRecord(
        case_id=case.case_id,
        generation_seed=record.seed,
        generated_duration_seconds=generated_duration,
        prompt_duration_seconds=prompt_duration,
        reference_duration_seconds=reference_duration,
        generated_characters_per_second=target_characters / generated_duration,
        prompt_characters_per_second=prompt_characters / prompt_duration,
        reference_characters_per_second=(
            target_characters / reference_duration if reference_duration is not None else None
        ),
        generated_to_reference_duration_ratio=duration_ratio,
        absolute_relative_duration_error=(
            abs(duration_ratio - 1) if duration_ratio is not None else None
        ),
    )


def _generated_duration_seconds(record: SpeechEvaluationRecord) -> float:
    if record.audio_duration_seconds is not None:
        return record.audio_duration_seconds
    artifact = GenerationArtifact.read(record.artifact_path)
    duration = (
        artifact.timings.audio_duration_seconds
        if artifact.timings is not None
        else artifact.metrics.get("audio_duration_seconds")
    )
    if duration is None or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"record has no positive generated duration: {record.sample_id}")
    return duration


def _audio_duration_seconds(path: Path) -> float:
    import soundfile

    information = soundfile.info(str(path))
    if information.samplerate <= 0:
        raise ValueError(f"audio has no positive sample rate: {path}")
    duration = information.frames / information.samplerate
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"audio has no positive duration: {path}")
    return duration


def _non_whitespace_character_count(text: str) -> int:
    count = sum(not character.isspace() for character in text)
    if count == 0:
        raise ValueError("pacing text must contain a non-whitespace character")
    return count


def _pearson_correlation(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) != len(y):
        raise ValueError("correlation inputs must have equal lengths")
    if len(x) < 2:
        return None
    mean_x = statistics.fmean(x)
    mean_y = statistics.fmean(y)
    centered_x = tuple(value - mean_x for value in x)
    centered_y = tuple(value - mean_y for value in y)
    denominator = math.sqrt(
        sum(value * value for value in centered_x) * sum(value * value for value in centered_y)
    )
    if denominator == 0:
        return None
    correlation = (
        sum(value_x * value_y for value_x, value_y in zip(centered_x, centered_y, strict=True))
        / denominator
    )
    return max(-1.0, min(1.0, correlation))


def _nearest_rank_percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]


def _required_optional_value(value: float | None) -> float:
    if value is None:
        raise ValueError("reference pacing metric is unexpectedly absent")
    return value
