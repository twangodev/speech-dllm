"""Generation latency aggregation with explicit timing boundaries."""

from __future__ import annotations

from dataclasses import dataclass

from speech_dllm.evaluation.artifacts import GenerationTimings


@dataclass(frozen=True, slots=True)
class LatencyMetrics:
    sample_count: int
    audio_duration_seconds: float
    denoising_seconds: float
    end_to_end_seconds: float
    denoiser_calls: int

    @property
    def language_model_rtf(self) -> float:
        return _safe_ratio(self.denoising_seconds, self.audio_duration_seconds)

    @property
    def end_to_end_rtf(self) -> float:
        return _safe_ratio(self.end_to_end_seconds, self.audio_duration_seconds)

    @property
    def audio_seconds_per_wall_second(self) -> float:
        return _safe_ratio(self.audio_duration_seconds, self.end_to_end_seconds)

    @property
    def mean_denoiser_calls(self) -> float:
        return _safe_ratio(float(self.denoiser_calls), float(self.sample_count))


class LatencyAccumulator:
    """Accumulate durations before distributed aggregation or reporting."""

    def __init__(self) -> None:
        self._sample_count = 0
        self._audio_duration_seconds = 0.0
        self._denoising_seconds = 0.0
        self._end_to_end_seconds = 0.0
        self._denoiser_calls = 0

    def add(self, timings: GenerationTimings) -> None:
        self._sample_count += 1
        self._audio_duration_seconds += timings.audio_duration_seconds
        self._denoising_seconds += timings.denoising_seconds
        self._end_to_end_seconds += timings.end_to_end_seconds
        self._denoiser_calls += timings.denoiser_calls

    def merge(self, other: LatencyAccumulator) -> None:
        metrics = other.snapshot()
        self._sample_count += metrics.sample_count
        self._audio_duration_seconds += metrics.audio_duration_seconds
        self._denoising_seconds += metrics.denoising_seconds
        self._end_to_end_seconds += metrics.end_to_end_seconds
        self._denoiser_calls += metrics.denoiser_calls

    def snapshot(self) -> LatencyMetrics:
        return LatencyMetrics(
            sample_count=self._sample_count,
            audio_duration_seconds=self._audio_duration_seconds,
            denoising_seconds=self._denoising_seconds,
            end_to_end_seconds=self._end_to_end_seconds,
            denoiser_calls=self._denoiser_calls,
        )


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0
