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


class AdaptiveRetryRenderingScope(str, Enum):
    """Which adaptive candidates were converted from tokens into audio."""

    ALL_ATTEMPTS = "all_attempts"
    SELECTED_ATTEMPT = "selected_attempt"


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
        self._validate_rendering_scope()
        self._validate_aggregate_timings()

    @property
    def selected_attempt(self) -> GenerationAttemptArtifact:
        return self.attempts[self.selected_attempt_index]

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
