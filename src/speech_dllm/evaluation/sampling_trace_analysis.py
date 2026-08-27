"""Confidence-order and token-collapse diagnostics for completed speech runs."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor

from speech_dllm.evaluation.artifacts import GenerationArtifact
from speech_dllm.evaluation.evaluation_run import SpeechEvaluationRun
from speech_dllm.evaluation.json_io import write_json_atomically
from speech_dllm.evaluation.speech_comparison import SpeechEvaluationRecord


class SamplingStepAnalysis(BaseModel):
    """Confidence evidence for the positions committed by one denoising step."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step_index: int = Field(ge=0)
    committed_token_count: int = Field(ge=0)
    unknown_token_count_before: int = Field(ge=0)
    unknown_token_count_after: int = Field(ge=0)
    mean_committed_confidence: float | None = Field(default=None, ge=0, le=1)
    p50_committed_confidence: float | None = Field(default=None, ge=0, le=1)


class SamplingTraceRecord(BaseModel):
    """Denoising dynamics and final-token structure for one generated sample."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    step_count: int = Field(gt=0)
    committed_token_count: int = Field(gt=0)
    mean_committed_confidence: float = Field(ge=0, le=1)
    p50_committed_confidence: float = Field(ge=0, le=1)
    early_half_mean_committed_confidence: float = Field(ge=0, le=1)
    late_half_mean_committed_confidence: float = Field(ge=0, le=1)
    unique_frame_ratio: float = Field(gt=0, le=1)
    adjacent_frame_repeat_rate: float = Field(ge=0, le=1)
    longest_identical_frame_run: int = Field(gt=0)
    steps: tuple[SamplingStepAnalysis, ...]


class SamplingTraceSummary(BaseModel):
    """Aggregate confidence and collapse signals across one evaluation run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluation_directory: Path
    checkpoint_digest: str = Field(min_length=1)
    checkpoint_step: int | None = Field(default=None, ge=0)
    sample_count: int = Field(gt=0)
    seeds: tuple[int, ...]
    word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    p50_sample_word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    p95_sample_word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    mean_committed_confidence: float = Field(ge=0, le=1)
    p50_sample_committed_confidence: float = Field(ge=0, le=1)
    mean_adjacent_frame_repeat_rate: float = Field(ge=0, le=1)
    mean_unique_frame_ratio: float = Field(gt=0, le=1)
    word_error_confidence_correlation: float | None = Field(default=None, ge=-1, le=1)
    word_error_repeat_rate_correlation: float | None = Field(default=None, ge=-1, le=1)


class SamplingTraceAnalysisReport(BaseModel):
    """Self-contained sampling diagnostics with per-sample evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    records: tuple[SamplingTraceRecord, ...]
    summary: SamplingTraceSummary

    @classmethod
    def read(cls, path: str | Path) -> SamplingTraceAnalysisReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def write(self, path: str | Path) -> None:
        write_json_atomically(path, self.model_dump(mode="json"))


def analyze_sampling_traces(
    evaluation_directory: str | Path,
    *,
    generation_seed: int | None = None,
    output_path: str | Path | None = None,
) -> SamplingTraceAnalysisReport:
    """Measure confidence ordering and token collapse in persisted sampling traces."""

    run = SpeechEvaluationRun.load(evaluation_directory)
    selected_records = tuple(
        record
        for record in run.records
        if generation_seed is None or record.seed == generation_seed
    )
    if not selected_records:
        raise ValueError(
            f"evaluation run has no records for seed {generation_seed}; "
            f"available seeds: {run.seeds}"
        )

    records = tuple(_analyze_record(record) for record in selected_records)
    word_errors = sum(
        record.substitutions + record.deletions + record.insertions
        for record in selected_records
    )
    reference_words = sum(record.reference_word_count for record in selected_records)
    sample_word_error_rates = tuple(record.word_error_rate for record in records)
    committed_token_count = sum(record.committed_token_count for record in records)
    checkpoint_digests = {record.checkpoint_digest for record in selected_records}
    checkpoint_steps = {record.checkpoint_step for record in selected_records}
    if len(checkpoint_digests) != 1 or len(checkpoint_steps) != 1:
        raise ValueError("evaluation records do not share one checkpoint")

    summary = SamplingTraceSummary(
        evaluation_directory=run.directory,
        checkpoint_digest=checkpoint_digests.pop(),
        checkpoint_step=checkpoint_steps.pop(),
        sample_count=len(records),
        seeds=tuple(sorted({record.seed for record in records})),
        word_error_rate=word_errors / reference_words,
        p50_sample_word_error_rate=_nearest_rank_percentile(sample_word_error_rates, 0.50),
        p95_sample_word_error_rate=_nearest_rank_percentile(sample_word_error_rates, 0.95),
        mean_committed_confidence=(
            sum(
                record.mean_committed_confidence * record.committed_token_count
                for record in records
            )
            / committed_token_count
        ),
        p50_sample_committed_confidence=_nearest_rank_percentile(
            tuple(record.p50_committed_confidence for record in records),
            0.50,
        ),
        mean_adjacent_frame_repeat_rate=statistics.fmean(
            record.adjacent_frame_repeat_rate for record in records
        ),
        mean_unique_frame_ratio=statistics.fmean(record.unique_frame_ratio for record in records),
        word_error_confidence_correlation=_pearson_correlation(
            sample_word_error_rates,
            tuple(record.mean_committed_confidence for record in records),
        ),
        word_error_repeat_rate_correlation=_pearson_correlation(
            sample_word_error_rates,
            tuple(record.adjacent_frame_repeat_rate for record in records),
        ),
    )
    report = SamplingTraceAnalysisReport(records=records, summary=summary)
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else run.directory / "sampling-trace-analysis.json"
    )
    report.write(destination)
    return report


def _analyze_record(record: SpeechEvaluationRecord) -> SamplingTraceRecord:
    artifact = GenerationArtifact.read(record.artifact_path)
    if artifact.trace_path is None or artifact.token_path is None:
        raise ValueError(f"sample has no persisted trace and tokens: {record.sample_id}")

    trace_tensors, step_count = _load_trace(artifact.trace_path)
    final_tokens, valid_positions = _load_generated_tokens(artifact.token_path)
    valid_token_positions = valid_positions.unsqueeze(-1).expand_as(final_tokens)
    steps: list[SamplingStepAnalysis] = []
    confidence_groups: list[tuple[float, ...]] = []
    committed_token_count = 0

    for step_index in range(step_count):
        prefix = f"step_{step_index:03d}"
        committed = _required_trace_tensor(trace_tensors, f"{prefix}.committed_positions")
        confidence = _required_trace_tensor(trace_tensors, f"{prefix}.confidence")
        if committed.shape != confidence.shape or committed.shape != final_tokens.shape:
            raise ValueError(f"trace tensor shapes do not match final tokens: {record.sample_id}")
        committed = committed.bool() & valid_token_positions
        committed_confidences = tuple(
            float(value)
            for value in confidence.masked_select(committed).to(torch.float32).tolist()
        )
        confidence_groups.append(committed_confidences)
        committed_token_count += len(committed_confidences)
        steps.append(
            SamplingStepAnalysis(
                step_index=step_index,
                committed_token_count=len(committed_confidences),
                unknown_token_count_before=_single_count(
                    trace_tensors,
                    f"{prefix}.unknown_before",
                ),
                unknown_token_count_after=_single_count(
                    trace_tensors,
                    f"{prefix}.unknown_after",
                ),
                mean_committed_confidence=(
                    statistics.fmean(committed_confidences) if committed_confidences else None
                ),
                p50_committed_confidence=(
                    _nearest_rank_percentile(committed_confidences, 0.50)
                    if committed_confidences
                    else None
                ),
            )
        )

    expected_committed_token_count = int(valid_token_positions.sum().item())
    if committed_token_count != expected_committed_token_count:
        raise ValueError(
            f"trace commits {committed_token_count} tokens but output has "
            f"{expected_committed_token_count}: {record.sample_id}"
        )
    midpoint = math.ceil(step_count / 2)
    all_confidences = tuple(value for group in confidence_groups for value in group)
    early_confidences = tuple(value for group in confidence_groups[:midpoint] for value in group)
    late_confidences = tuple(value for group in confidence_groups[midpoint:] for value in group)
    if step_count == 1:
        late_confidences = early_confidences
    if not early_confidences or not late_confidences:
        raise ValueError(f"trace must commit tokens in both halves: {record.sample_id}")
    valid_frames = final_tokens[0, valid_positions[0]]

    return SamplingTraceRecord(
        sample_id=record.sample_id,
        case_id=record.case_id,
        seed=record.seed,
        word_error_rate=record.word_error_rate,
        step_count=step_count,
        committed_token_count=committed_token_count,
        mean_committed_confidence=statistics.fmean(all_confidences),
        p50_committed_confidence=_nearest_rank_percentile(all_confidences, 0.50),
        early_half_mean_committed_confidence=statistics.fmean(early_confidences),
        late_half_mean_committed_confidence=statistics.fmean(late_confidences),
        unique_frame_ratio=_unique_frame_ratio(valid_frames),
        adjacent_frame_repeat_rate=_adjacent_frame_repeat_rate(valid_frames),
        longest_identical_frame_run=_longest_identical_frame_run(valid_frames),
        steps=tuple(steps),
    )


def _load_trace(path: Path) -> tuple[dict[str, Tensor], int]:
    from safetensors import safe_open
    from safetensors.torch import load_file

    if not path.is_file():
        raise FileNotFoundError(f"sampling trace is missing: {path}")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    try:
        step_count = int(metadata["step_count"])
    except (KeyError, ValueError) as error:
        raise ValueError(f"sampling trace has no valid step_count: {path}") from error
    if step_count <= 0:
        raise ValueError(f"sampling trace has no denoising steps: {path}")
    return load_file(str(path), device="cpu"), step_count


def _load_generated_tokens(path: Path) -> tuple[Tensor, Tensor]:
    from safetensors.torch import load_file

    if not path.is_file():
        raise FileNotFoundError(f"generated tokens are missing: {path}")
    tensors = load_file(str(path), device="cpu")
    tokens = _required_trace_tensor(tensors, "tokens")
    valid_positions = _required_trace_tensor(tensors, "valid_positions")
    if tokens.ndim != 3 or tokens.shape[0] != 1:
        raise ValueError("generated token artifact must contain one [time, codebook] sequence")
    if valid_positions.shape != tokens.shape[:2] or valid_positions.dtype != torch.bool:
        raise ValueError("generated token valid_positions do not match tokens")
    if not bool(valid_positions.any().item()):
        raise ValueError("generated token artifact has no valid positions")
    return tokens, valid_positions


def _required_trace_tensor(tensors: dict[str, Tensor], key: str) -> Tensor:
    try:
        return tensors[key]
    except KeyError as error:
        raise ValueError(f"sampling artifact is missing tensor {key!r}") from error


def _single_count(tensors: dict[str, Tensor], key: str) -> int:
    tensor = _required_trace_tensor(tensors, key)
    if tensor.numel() != 1:
        raise ValueError(f"sampling trace count {key!r} must contain one value")
    return int(tensor.item())


def _unique_frame_ratio(frames: Tensor) -> float:
    return int(torch.unique(frames, dim=0).shape[0]) / frames.shape[0]


def _adjacent_frame_repeat_rate(frames: Tensor) -> float:
    if frames.shape[0] == 1:
        return 0.0
    repeated = torch.all(frames[1:] == frames[:-1], dim=1)
    return float(repeated.to(torch.float32).mean().item())


def _longest_identical_frame_run(frames: Tensor) -> int:
    longest = 1
    current = 1
    for index in range(1, frames.shape[0]):
        if bool(torch.equal(frames[index], frames[index - 1])):
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return longest


def _nearest_rank_percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]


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
