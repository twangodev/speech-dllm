from __future__ import annotations

import pytest

from speech_dllm.evaluation.artifacts import GenerationTimings
from speech_dllm.evaluation.latency import LatencyAccumulator
from speech_dllm.evaluation.token_metrics import (
    ConfidenceCalibrationAccumulator,
    length_error,
    masked_token_recovery,
)


def test_masked_token_recovery_counts_only_selected_positions() -> None:
    result = masked_token_recovery(
        predicted_tokens=[1, 9, 3, 0],
        expected_tokens=[1, 2, 3, 4],
        selected_positions=[True, False, True, True],
    )

    assert result.correct_tokens == 2
    assert result.selected_tokens == 3
    assert result.accuracy == pytest.approx(2 / 3)


def test_masked_token_recovery_rejects_misaligned_inputs() -> None:
    with pytest.raises(ValueError, match="equal length"):
        masked_token_recovery([1], [1, 2], [True])


def test_latency_aggregates_before_computing_rtf() -> None:
    accumulator = LatencyAccumulator()
    accumulator.add(GenerationTimings(1.0, 0.5, 1.5, 3.0, 16))
    accumulator.add(GenerationTimings(2.0, 1.0, 3.0, 5.0, 8))

    metrics = accumulator.snapshot()

    assert metrics.language_model_rtf == pytest.approx(3 / 8)
    assert metrics.end_to_end_rtf == pytest.approx(4.5 / 8)
    assert metrics.mean_denoiser_calls == 12


def test_length_error_preserves_direction_and_absolute_error() -> None:
    result = length_error(expected_frames=100, predicted_frames=92)

    assert result.signed_frames == -8
    assert result.absolute_frames == 8
    assert result.relative == pytest.approx(0.08)


def test_confidence_calibration_measures_weighted_bin_error() -> None:
    accumulator = ConfidenceCalibrationAccumulator(bin_count=2)
    accumulator.add([0.2, 0.4, 0.8], [True, False, True])

    calibration = accumulator.snapshot()

    assert calibration.sample_count == 3
    assert calibration.bins[0].mean_confidence == pytest.approx(0.3)
    assert calibration.bins[0].accuracy == pytest.approx(0.5)
    assert calibration.bins[1].accuracy == pytest.approx(1.0)
    assert calibration.expected_calibration_error == pytest.approx(0.2)
