import math

import pytest
import torch

from speech_dllm.length.learned_residual_length import (
    LENGTH_FEATURE_NAMES,
    LearnedResidualLength,
    LearnedResidualLengthArtifact,
    LengthErrorMetrics,
    LengthEstimatorTrainingEvidence,
)
from speech_dllm.length.oracle_target_length import OracleTargetLength
from speech_dllm.length.prompt_text_ratio_length import PromptTextRatioLength


def test_oracle_length_returns_an_independent_tensor() -> None:
    reference = torch.tensor([12, 24])

    estimated = OracleTargetLength().estimate(reference)

    torch.testing.assert_close(estimated, reference)
    assert estimated.data_ptr() != reference.data_ptr()


def test_prompt_ratio_scales_codec_frames_by_weighted_text() -> None:
    estimator = PromptTextRatioLength()

    estimated = estimator.estimate(torch.tensor([20]), ("four",), ("eight!!",))

    assert estimated.item() == 30


def test_learned_residual_scales_prompt_ratio_estimate() -> None:
    estimator = LearnedResidualLength(_artifact(coefficients=(math.log(1.5), 0, 0, 0, 0, 0)))

    estimated = estimator.estimate(torch.tensor([20]), ("four",), ("eight!!",))

    assert estimated.item() == 45


def test_learned_residual_applies_an_explicit_duration_scale() -> None:
    estimator = LearnedResidualLength(_artifact(), duration_scale=1.2)

    estimated = estimator.estimate(torch.tensor([20]), ("four",), ("eight!!",))

    assert estimated.item() == 36


def test_learned_residual_rejects_an_invalid_duration_scale() -> None:
    with pytest.raises(ValueError, match="duration_scale"):
        LearnedResidualLength(_artifact(), duration_scale=0)


def test_length_artifact_rejects_unknown_feature_order() -> None:
    with pytest.raises(ValueError, match="feature_names"):
        _artifact(feature_names=tuple(reversed(LENGTH_FEATURE_NAMES)))


def _artifact(
    *,
    coefficients: tuple[float, ...] = (0, 0, 0, 0, 0, 0),
    feature_names: tuple[str, ...] = LENGTH_FEATURE_NAMES,
) -> LearnedResidualLengthArtifact:
    metrics = LengthErrorMetrics(
        sample_count=2,
        mean_absolute_relative_error=0.1,
        p05_prediction_to_target_ratio=0.8,
        p50_prediction_to_target_ratio=1.0,
        p95_prediction_to_target_ratio=1.2,
    )
    return LearnedResidualLengthArtifact(
        feature_names=feature_names,
        feature_means=(0, 0, 0, 0, 0, 0),
        feature_scales=(1, 1, 1, 1, 1, 1),
        coefficients=coefficients,
        minimum_log_residual=-1,
        maximum_log_residual=1,
        training=LengthEstimatorTrainingEvidence(
            manifest_sha256="0" * 64,
            token_cache_sha256="1" * 64,
            prompt_pairing_seed=42,
            training_splits=("train",),
            validation_splits=("validation",),
            baseline_training_metrics=metrics,
            fitted_training_metrics=metrics,
            baseline_validation_metrics=metrics,
            fitted_validation_metrics=metrics,
        ),
    )
