"""Token-level metrics shared by synthetic and speech evaluations."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import zip_longest
from typing import TypeVar

TokenT = TypeVar("TokenT")


@dataclass(frozen=True, slots=True)
class MaskedTokenRecovery:
    correct_tokens: int
    selected_tokens: int

    @property
    def accuracy(self) -> float:
        return self.correct_tokens / self.selected_tokens if self.selected_tokens else 0.0


@dataclass(frozen=True, slots=True)
class LengthError:
    expected_frames: int
    predicted_frames: int

    @property
    def signed_frames(self) -> int:
        return self.predicted_frames - self.expected_frames

    @property
    def absolute_frames(self) -> int:
        return abs(self.signed_frames)

    @property
    def relative(self) -> float:
        if self.expected_frames == 0:
            return 0.0 if self.predicted_frames == 0 else float("inf")
        return self.absolute_frames / self.expected_frames


@dataclass(frozen=True, slots=True)
class ConfidenceCalibrationBin:
    lower_bound: float
    upper_bound: float
    sample_count: int
    mean_confidence: float
    accuracy: float


@dataclass(frozen=True, slots=True)
class ConfidenceCalibration:
    bins: tuple[ConfidenceCalibrationBin, ...]

    @property
    def sample_count(self) -> int:
        return sum(bin_.sample_count for bin_ in self.bins)

    @property
    def expected_calibration_error(self) -> float:
        if self.sample_count == 0:
            return 0.0
        return (
            sum(bin_.sample_count * abs(bin_.accuracy - bin_.mean_confidence) for bin_ in self.bins)
            / self.sample_count
        )


class ConfidenceCalibrationAccumulator:
    """Measure whether denoiser confidence predicts committed-token correctness."""

    def __init__(self, bin_count: int = 10) -> None:
        if bin_count <= 0:
            raise ValueError("bin_count must be positive")
        self.bin_count = bin_count
        self._counts = [0] * bin_count
        self._confidence_sums = [0.0] * bin_count
        self._correct_counts = [0] * bin_count

    def add(self, confidences: Iterable[float], correctness: Iterable[bool]) -> None:
        confidence_values = tuple(confidences)
        correctness_values = tuple(correctness)
        if len(confidence_values) != len(correctness_values):
            raise ValueError("confidence and correctness iterables must have equal length")
        for confidence, is_correct in zip(
            confidence_values,
            correctness_values,
            strict=True,
        ):
            resolved_confidence = float(confidence)
            if not 0.0 <= resolved_confidence <= 1.0:
                raise ValueError("confidence must lie in [0, 1]")
            bin_index = min(int(resolved_confidence * self.bin_count), self.bin_count - 1)
            self._counts[bin_index] += 1
            self._confidence_sums[bin_index] += resolved_confidence
            self._correct_counts[bin_index] += int(bool(is_correct))

    def snapshot(self) -> ConfidenceCalibration:
        bins: list[ConfidenceCalibrationBin] = []
        for index, count in enumerate(self._counts):
            bins.append(
                ConfidenceCalibrationBin(
                    lower_bound=index / self.bin_count,
                    upper_bound=(index + 1) / self.bin_count,
                    sample_count=count,
                    mean_confidence=self._confidence_sums[index] / count if count else 0.0,
                    accuracy=self._correct_counts[index] / count if count else 0.0,
                )
            )
        return ConfidenceCalibration(tuple(bins))


def masked_token_recovery(
    predicted_tokens: Iterable[TokenT],
    expected_tokens: Iterable[TokenT],
    selected_positions: Iterable[bool],
) -> MaskedTokenRecovery:
    """Compute exact recovery and reject silently truncated iterables."""

    sentinel = object()
    correct = 0
    selected = 0
    for predicted, expected, is_selected in zip_longest(
        predicted_tokens,
        expected_tokens,
        selected_positions,
        fillvalue=sentinel,
    ):
        if predicted is sentinel or expected is sentinel or is_selected is sentinel:
            raise ValueError("predicted, expected, and selected iterables must have equal length")
        if bool(is_selected):
            selected += 1
            correct += int(predicted == expected)
    return MaskedTokenRecovery(correct_tokens=correct, selected_tokens=selected)


def length_error(*, expected_frames: int, predicted_frames: int) -> LengthError:
    if expected_frames < 0 or predicted_frames < 0:
        raise ValueError("frame lengths cannot be negative")
    return LengthError(expected_frames=expected_frames, predicted_frames=predicted_frames)
