import math

import pytest

from speech_dllm.length.residual_training import (
    LengthEstimatorFitSettings,
    LengthTrainingExample,
    fit_learned_residual_length,
)


def test_residual_fit_recovers_systematic_length_bias() -> None:
    examples = tuple(
        LengthTrainingExample(
            prompt_frames=40 + index,
            target_frames=round((40 + index) * 1.25),
            prompt_text="four words are spoken",
            target_text="four words are spoken",
        )
        for index in range(1, 40)
    )

    artifact = fit_learned_residual_length(
        examples[:30],
        examples[30:],
        manifest_sha256="0" * 64,
        token_cache_sha256="1" * 64,
        prompt_pairing_seed=42,
        training_splits=("train",),
        validation_splits=("validation",),
        settings=LengthEstimatorFitSettings(ridge_penalty=1e-6),
    )

    assert artifact.coefficients[0] == pytest.approx(math.log(1.25), abs=0.01)
    assert (
        artifact.training.fitted_validation_metrics.mean_absolute_relative_error
        < artifact.training.baseline_validation_metrics.mean_absolute_relative_error
    )
