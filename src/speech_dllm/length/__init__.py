"""Explicit policies for deciding the number of target codec frames."""

from speech_dllm.length.learned_residual_length import (
    LENGTH_FEATURE_NAMES,
    LENGTH_FEATURE_SCHEMA,
    LearnedResidualLength,
    LearnedResidualLengthArtifact,
    LengthErrorMetrics,
    LengthEstimatorFitSettings,
    LengthEstimatorTrainingEvidence,
    length_feature_vector,
)
from speech_dllm.length.oracle_target_length import OracleTargetLength
from speech_dllm.length.prompt_text_ratio_length import (
    PromptTextRatioLength,
    WeightedCharacterCount,
)
from speech_dllm.length.residual_training import (
    LengthTrainingExample,
    fit_learned_residual_length,
    paired_length_examples,
)

__all__ = [
    "LENGTH_FEATURE_NAMES",
    "LENGTH_FEATURE_SCHEMA",
    "LearnedResidualLength",
    "LearnedResidualLengthArtifact",
    "LengthErrorMetrics",
    "LengthEstimatorFitSettings",
    "LengthEstimatorTrainingEvidence",
    "LengthTrainingExample",
    "OracleTargetLength",
    "PromptTextRatioLength",
    "WeightedCharacterCount",
    "fit_learned_residual_length",
    "length_feature_vector",
    "paired_length_examples",
]
