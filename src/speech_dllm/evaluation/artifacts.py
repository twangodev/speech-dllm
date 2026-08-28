"""Immutable records connecting evaluation inputs to generated evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import cast

from pydantic import TypeAdapter

from speech_dllm.evaluation.json_io import write_json_atomically


class ArtifactStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class AdaptiveRetryStopReason(str, Enum):
    """Why an adaptive generation policy stopped requesting candidates."""

    RISK_BELOW_THRESHOLD = "risk_below_threshold"
    RETRY_BUDGET_EXHAUSTED = "retry_budget_exhausted"
    NO_REPAIRABLE_SPANS = "no_repairable_spans"


class AdaptiveRetryRenderingScope(str, Enum):
    """Which adaptive candidates were converted from tokens into audio."""

    ALL_ATTEMPTS = "all_attempts"
    SELECTED_ATTEMPT = "selected_attempt"


@dataclass(frozen=True, slots=True)
class RepeatSpanEvidence:
    """One half-open repeated-frame span selected for targeted repair."""

    batch_index: int
    start_frame: int
    stop_frame: int

    def __post_init__(self) -> None:
        for name, value in (
            ("batch_index", self.batch_index),
            ("start_frame", self.start_frame),
            ("stop_frame", self.stop_frame),
        ):
            _require_non_negative_integer(value, name)
        if self.stop_frame <= self.start_frame:
            raise ValueError("repeat span stop_frame must be greater than start_frame")

    @property
    def frame_count(self) -> int:
        return self.stop_frame - self.start_frame


@dataclass(frozen=True, slots=True)
class RepeatSpanRepairArtifact:
    """Exact repeated spans and bounded sampling work used for one repair attempt."""

    minimum_run_frames: int
    sampling_steps: int
    seed: int
    spans: tuple[RepeatSpanEvidence, ...]
    remasked_frame_count: int
    remasked_token_count: int
    preserved_prefix_frames: int = 0

    def __post_init__(self) -> None:
        _require_positive_integer(self.minimum_run_frames, "minimum_run_frames")
        if self.minimum_run_frames < 2:
            raise ValueError("minimum_run_frames must be at least two")
        _require_non_negative_integer(
            self.preserved_prefix_frames,
            "preserved_prefix_frames",
        )
        if self.preserved_prefix_frames >= self.minimum_run_frames:
            raise ValueError("preserved_prefix_frames must be smaller than minimum_run_frames")
        _require_positive_integer(self.sampling_steps, "sampling_steps")
        _require_non_negative_integer(self.seed, "seed")
        _require_repeat_span_tuple(self.spans)
        _require_positive_integer(self.remasked_frame_count, "remasked_frame_count")
        _require_positive_integer(self.remasked_token_count, "remasked_token_count")
        self._validate_spans()

    def _validate_spans(self) -> None:
        observed_order = tuple(
            (span.batch_index, span.start_frame, span.stop_frame) for span in self.spans
        )
        if observed_order != tuple(sorted(observed_order)):
            raise ValueError("repeat repair spans must be ordered by batch and frame")
        for previous, current in zip(self.spans, self.spans[1:], strict=False):
            if (
                previous.batch_index == current.batch_index
                and current.start_frame < previous.stop_frame
            ):
                raise ValueError("repeat repair spans cannot overlap")
        if any(span.frame_count < self.minimum_run_frames for span in self.spans):
            raise ValueError("repeat repair span is shorter than minimum_run_frames")
        expected_frame_count = sum(
            span.frame_count - self.preserved_prefix_frames for span in self.spans
        )
        if self.remasked_frame_count != expected_frame_count:
            raise ValueError("remasked_frame_count must equal the ordered span coverage")
        if self.remasked_token_count < self.remasked_frame_count:
            raise ValueError("remasked_token_count cannot be smaller than remasked_frame_count")
        if self.remasked_token_count % self.remasked_frame_count != 0:
            raise ValueError("remasked token and frame counts imply a fractional codebook count")


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    case_id: str
    target_utterance_id: str
    prompt_utterance_id: str | None = None
    text: str | None = None
    language: str | None = None

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("case_id cannot be empty")
        if not self.target_utterance_id.strip():
            raise ValueError("target_utterance_id cannot be empty")


@dataclass(frozen=True, slots=True)
class GenerationTimings:
    denoising_seconds: float
    rendering_seconds: float
    end_to_end_seconds: float
    audio_duration_seconds: float
    denoiser_calls: int

    def __post_init__(self) -> None:
        for name, value in (
            ("denoising_seconds", self.denoising_seconds),
            ("rendering_seconds", self.rendering_seconds),
            ("end_to_end_seconds", self.end_to_end_seconds),
            ("audio_duration_seconds", self.audio_duration_seconds),
        ):
            _require_non_negative_number(value, name)
        _require_non_negative_integer(self.denoiser_calls, "denoiser_calls")


@dataclass(frozen=True, slots=True)
class GenerationAttemptArtifact:
    """Risk and durable candidate evidence for one ordered generation attempt."""

    attempt_index: int
    seed: int
    risk_score: float
    risk_features: Mapping[str, float]
    timings: GenerationTimings
    candidate_artifact_path: Path
    candidate_audio_path: Path | None = None
    candidate_token_path: Path | None = None
    candidate_trace_path: Path | None = None

    def __post_init__(self) -> None:
        _require_non_negative_integer(self.attempt_index, "attempt_index")
        _require_non_negative_integer(self.seed, "seed")
        _require_unit_interval(self.risk_score, "risk_score")
        if not self.risk_features:
            raise ValueError("risk_features cannot be empty")
        for name, value in self.risk_features.items():
            _require_non_empty_string(name, "risk feature name")
            _require_finite_number(value, f"risk feature {name!r}")
        _require_path(self.candidate_artifact_path, "candidate_artifact_path")
        if self.candidate_audio_path is not None:
            _require_path(self.candidate_audio_path, "candidate_audio_path")
        if self.candidate_token_path is not None:
            _require_path(self.candidate_token_path, "candidate_token_path")
        if self.candidate_trace_path is not None:
            _require_path(self.candidate_trace_path, "candidate_trace_path")
        self._validate_audio_timings()

    def _validate_audio_timings(self) -> None:
        if self.candidate_audio_path is None:
            if self.timings.rendering_seconds != 0:
                raise ValueError("an unrendered attempt must have zero rendering time")
            if self.timings.audio_duration_seconds != 0:
                raise ValueError("an unrendered attempt must have zero audio duration")
        elif self.timings.audio_duration_seconds <= 0:
            raise ValueError("a rendered attempt must have positive audio duration")


@dataclass(frozen=True, slots=True)
class AdaptiveRetryArtifact:
    """Policy, attempts, selection, and aggregate compute for adaptive generation.

    Aggregate compute times and denoiser calls sum every attempted candidate. Its audio
    duration is the selected candidate duration, making aggregate timings suitable for
    effective real-time-factor calculations.
    """

    policy_identity: str
    risk_threshold: float
    maximum_retries: int
    retry_count: int
    selected_attempt_index: int
    stop_reason: AdaptiveRetryStopReason
    attempts: tuple[GenerationAttemptArtifact, ...]
    aggregate_timings: GenerationTimings
    rendering_scope: AdaptiveRetryRenderingScope = AdaptiveRetryRenderingScope.ALL_ATTEMPTS
    repeat_span_repair: RepeatSpanRepairArtifact | None = None
    shared_overhead_seconds: float = 0.0

    def __post_init__(self) -> None:
        _require_non_empty_string(self.policy_identity, "policy_identity")
        _require_unit_interval(self.risk_threshold, "risk_threshold")
        _require_non_negative_integer(self.maximum_retries, "maximum_retries")
        _require_non_negative_integer(self.retry_count, "retry_count")
        _require_non_negative_integer(self.selected_attempt_index, "selected_attempt_index")
        _require_stop_reason(self.stop_reason)
        _require_rendering_scope(self.rendering_scope)
        _require_attempt_tuple(self.attempts)
        _require_non_negative_number(self.shared_overhead_seconds, "shared_overhead_seconds")
        expected_indices = tuple(range(len(self.attempts)))
        observed_indices = tuple(attempt.attempt_index for attempt in self.attempts)
        if observed_indices != expected_indices:
            raise ValueError(
                "attempts must be ordered with contiguous zero-based indices: "
                f"expected={expected_indices}, observed={observed_indices}"
            )
        if self.selected_attempt_index >= len(self.attempts):
            raise ValueError("selected_attempt_index does not identify an attempt")
        expected_retry_count = len(self.attempts) - 1
        if self.retry_count != expected_retry_count:
            raise ValueError(
                "retry_count must equal the number of attempts after the initial attempt"
            )
        if self.retry_count > self.maximum_retries:
            raise ValueError("retry_count exceeds maximum_retries")
        selected_risk = self.selected_attempt.risk_score
        if (
            self.stop_reason == AdaptiveRetryStopReason.RISK_BELOW_THRESHOLD
            and selected_risk >= self.risk_threshold
        ):
            raise ValueError("risk-below-threshold stop reason contradicts the selected risk")
        if self.stop_reason == AdaptiveRetryStopReason.RETRY_BUDGET_EXHAUSTED:
            if self.retry_count != self.maximum_retries:
                raise ValueError("retry budget is not exhausted")
            if selected_risk < self.risk_threshold:
                raise ValueError("budget-exhausted stop reason contradicts the selected risk")
        if self.stop_reason == AdaptiveRetryStopReason.NO_REPAIRABLE_SPANS:
            if self.retry_count != 0:
                raise ValueError("no-repairable-spans stop requires zero retries")
            if self.selected_attempt_index != 0:
                raise ValueError("no-repairable-spans stop requires the initial attempt")
            if selected_risk < self.risk_threshold:
                raise ValueError("no-repairable-spans stop contradicts an acceptable risk")
            if self.repeat_span_repair is not None:
                raise ValueError("no-repairable-spans stop cannot contain repair evidence")
        self._validate_repeat_span_repair()
        self._validate_rendering_scope()
        self._validate_aggregate_timings()

    @property
    def selected_attempt(self) -> GenerationAttemptArtifact:
        return self.attempts[self.selected_attempt_index]

    def _validate_repeat_span_repair(self) -> None:
        repair = self.repeat_span_repair
        if repair is None:
            return
        if self.retry_count != 1 or len(self.attempts) != 2:
            raise ValueError("repeat-span repair evidence requires exactly one repair attempt")
        repair_attempt = self.attempts[1]
        if repair.seed != repair_attempt.seed:
            raise ValueError("repeat-span repair seed must match the repair attempt")
        if repair.sampling_steps != repair_attempt.timings.denoiser_calls:
            raise ValueError("repeat-span repair sampling steps must match denoiser calls")
        if self.stop_reason == AdaptiveRetryStopReason.NO_REPAIRABLE_SPANS:
            raise ValueError("no-repairable-spans stop cannot contain repair evidence")

    def _validate_rendering_scope(self) -> None:
        rendered_indices = tuple(
            attempt.attempt_index
            for attempt in self.attempts
            if attempt.candidate_audio_path is not None
        )
        expected_indices = (
            tuple(range(len(self.attempts)))
            if self.rendering_scope is AdaptiveRetryRenderingScope.ALL_ATTEMPTS
            else (self.selected_attempt_index,)
        )
        if rendered_indices != expected_indices:
            raise ValueError(
                f"{self.rendering_scope.value} rendering requires audio for attempts "
                f"{expected_indices}, received {rendered_indices}"
            )

    def _validate_aggregate_timings(self) -> None:
        expected_values = {
            "denoising_seconds": sum(
                attempt.timings.denoising_seconds for attempt in self.attempts
            ),
            "rendering_seconds": sum(
                attempt.timings.rendering_seconds for attempt in self.attempts
            ),
            "end_to_end_seconds": (
                sum(attempt.timings.end_to_end_seconds for attempt in self.attempts)
                + self.shared_overhead_seconds
            ),
            "audio_duration_seconds": self.selected_attempt.timings.audio_duration_seconds,
        }
        mismatches = {
            name: (getattr(self.aggregate_timings, name), expected)
            for name, expected in expected_values.items()
            if not math.isclose(getattr(self.aggregate_timings, name), expected)
        }
        expected_denoiser_calls = sum(attempt.timings.denoiser_calls for attempt in self.attempts)
        if self.aggregate_timings.denoiser_calls != expected_denoiser_calls:
            mismatches["denoiser_calls"] = (
                self.aggregate_timings.denoiser_calls,
                expected_denoiser_calls,
            )
        if mismatches:
            raise ValueError(f"aggregate_timings do not match ordered attempts: {mismatches}")


@dataclass(frozen=True, slots=True)
class GenerationArtifact:
    case: EvaluationCase
    status: ArtifactStatus
    recipe_digest: str
    checkpoint_digest: str
    requested_length_frames: int | None = None
    predicted_length_frames: int | None = None
    token_path: Path | None = None
    audio_path: Path | None = None
    trace_path: Path | None = None
    timings: GenerationTimings | None = None
    failure: str | None = None
    metrics: Mapping[str, float] = field(default_factory=dict[str, float])
    adaptive_retry: AdaptiveRetryArtifact | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("requested_length_frames", self.requested_length_frames),
            ("predicted_length_frames", self.predicted_length_frames),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.status == ArtifactStatus.SUCCEEDED and self.failure is not None:
            raise ValueError("a succeeded artifact cannot contain a failure")
        if self.status == ArtifactStatus.FAILED and not self.failure:
            raise ValueError("a failed artifact must describe its failure")
        if not self.recipe_digest or not self.checkpoint_digest:
            raise ValueError("recipe and checkpoint digests are required")

    def to_json_dict(self) -> dict[str, object]:
        serialized = TypeAdapter(GenerationArtifact).dump_python(self, mode="json")
        if not isinstance(serialized, dict):
            raise TypeError("generation artifact did not serialize to a JSON object")
        payload = cast(dict[str, object], serialized)
        if self.adaptive_retry is None:
            payload.pop("adaptive_retry", None)
        elif self.adaptive_retry.rendering_scope is AdaptiveRetryRenderingScope.ALL_ATTEMPTS:
            adaptive_payload = payload.get("adaptive_retry")
            if isinstance(adaptive_payload, dict):
                adaptive_payload.pop("rendering_scope", None)
        if self.adaptive_retry is not None and self.adaptive_retry.repeat_span_repair is None:
            adaptive_payload = payload.get("adaptive_retry")
            if isinstance(adaptive_payload, dict):
                adaptive_payload.pop("repeat_span_repair", None)
        elif (
            self.adaptive_retry is not None
            and self.adaptive_retry.repeat_span_repair is not None
            and self.adaptive_retry.repeat_span_repair.preserved_prefix_frames == 0
        ):
            adaptive_payload = payload.get("adaptive_retry")
            if isinstance(adaptive_payload, dict):
                repair_payload = adaptive_payload.get("repeat_span_repair")
                if isinstance(repair_payload, dict):
                    repair_payload.pop("preserved_prefix_frames", None)
        return payload

    def write(self, path: str | Path) -> None:
        write_json_atomically(path, self.to_json_dict())

    @classmethod
    def read(cls, path: str | Path) -> GenerationArtifact:
        source = Path(path)
        return TypeAdapter(cls).validate_json(source.read_bytes())


def _require_non_negative_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _require_positive_integer(value: object, name: str) -> None:
    _require_non_negative_integer(value, name)
    if isinstance(value, int) and value == 0:
        raise ValueError(f"{name} must be positive")


def _require_finite_number(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _require_non_negative_number(value: object, name: str) -> None:
    _require_finite_number(value, name)
    if cast(int | float, value) < 0:
        raise ValueError(f"{name} must be non-negative")


def _require_unit_interval(value: object, name: str) -> None:
    _require_finite_number(value, name)
    numeric_value = cast(int | float, value)
    if not 0 <= numeric_value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")


def _require_path(value: object, name: str) -> None:
    if not isinstance(value, Path):
        raise TypeError(f"{name} must be a Path")


def _require_non_empty_string(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} cannot be empty")


def _require_stop_reason(value: object) -> None:
    if not isinstance(value, AdaptiveRetryStopReason):
        raise TypeError("stop_reason must be an AdaptiveRetryStopReason")


def _require_rendering_scope(value: object) -> None:
    if not isinstance(value, AdaptiveRetryRenderingScope):
        raise TypeError("rendering_scope must be an AdaptiveRetryRenderingScope")


def _require_attempt_tuple(value: object) -> None:
    if not isinstance(value, tuple):
        raise TypeError("attempts must be a tuple")
    if not value:
        raise ValueError("attempts cannot be empty")


def _require_repeat_span_tuple(value: object) -> None:
    if not isinstance(value, tuple):
        raise TypeError("repeat repair spans must be a tuple")
    if not value:
        raise ValueError("repeat repair spans cannot be empty")
    if not all(isinstance(span, RepeatSpanEvidence) for span in value):
        raise TypeError("repeat repair spans must contain RepeatSpanEvidence")
