from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator
from torch import Tensor

from speech_dllm.evaluation.json_io import write_json_atomically
from speech_dllm.length.prompt_text_ratio_length import WeightedCharacterCount

LENGTH_FEATURE_SCHEMA = "prompt-text-residual-v1"
LENGTH_FEATURE_NAMES = (
    "bias",
    "log_prompt_frames_per_weighted_character",
    "log_target_weighted_characters",
    "target_words_per_weighted_character",
    "target_punctuation_per_weighted_character",
    "target_digits_per_weighted_character",
)
_WORD_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
_DEFAULT_CHARACTER_COUNT = WeightedCharacterCount()


class LengthErrorMetrics(BaseModel):
    """Scale-free frame-count errors for one immutable split."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int = Field(gt=0)
    mean_absolute_relative_error: float = Field(ge=0, allow_inf_nan=False)
    p05_prediction_to_target_ratio: float = Field(gt=0, allow_inf_nan=False)
    p50_prediction_to_target_ratio: float = Field(gt=0, allow_inf_nan=False)
    p95_prediction_to_target_ratio: float = Field(gt=0, allow_inf_nan=False)


class LengthEstimatorFitSettings(BaseModel):
    """Numerically stable controls persisted with every fitted artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ridge_penalty: float = Field(default=1e-3, ge=0, allow_inf_nan=False)
    huber_delta: float = Field(default=0.15, gt=0, allow_inf_nan=False)
    maximum_iterations: int = Field(default=25, gt=0)
    residual_quantile: float = Field(default=0.005, ge=0, lt=0.5, allow_inf_nan=False)


class LengthEstimatorTrainingEvidence(BaseModel):
    """Data identity and held-out evidence attached to a fitted estimator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    token_cache_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_pairing_seed: int = Field(ge=0)
    training_splits: tuple[str, ...] = Field(min_length=1)
    validation_splits: tuple[str, ...] = Field(min_length=1)
    fit_settings: LengthEstimatorFitSettings = Field(default_factory=LengthEstimatorFitSettings)
    baseline_training_metrics: LengthErrorMetrics
    fitted_training_metrics: LengthErrorMetrics
    baseline_validation_metrics: LengthErrorMetrics
    fitted_validation_metrics: LengthErrorMetrics


class LearnedResidualLengthArtifact(BaseModel):
    """Portable coefficients for correcting prompt/text-ratio frame estimates."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    feature_schema: Literal["prompt-text-residual-v1"] = LENGTH_FEATURE_SCHEMA
    feature_names: tuple[str, ...] = LENGTH_FEATURE_NAMES
    feature_means: tuple[float, ...]
    feature_scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    minimum_log_residual: float = Field(allow_inf_nan=False)
    maximum_log_residual: float = Field(allow_inf_nan=False)
    minimum_frames: int = Field(default=1, gt=0)
    maximum_frames: int | None = Field(default=None, gt=0)
    training: LengthEstimatorTrainingEvidence

    @field_validator("feature_names")
    @classmethod
    def require_feature_schema_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        if names != LENGTH_FEATURE_NAMES:
            raise ValueError(f"feature_names must equal {LENGTH_FEATURE_NAMES}")
        return names

    @field_validator("feature_means", "feature_scales", "coefficients")
    @classmethod
    def require_one_value_per_feature(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if len(values) != len(LENGTH_FEATURE_NAMES):
            raise ValueError(f"expected {len(LENGTH_FEATURE_NAMES)} feature values")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("feature values must be finite")
        return values

    def model_post_init(self, __context: object) -> None:
        if self.feature_means[0] != 0.0 or self.feature_scales[0] != 1.0:
            raise ValueError("the bias feature must have mean zero and scale one")
        if any(scale <= 0 for scale in self.feature_scales):
            raise ValueError("feature scales must be positive")
        if self.minimum_log_residual > self.maximum_log_residual:
            raise ValueError("minimum_log_residual must not exceed maximum_log_residual")
        if self.maximum_frames is not None and self.maximum_frames < self.minimum_frames:
            raise ValueError("maximum_frames must not be less than minimum_frames")

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_sha256: str | None = None,
    ) -> LearnedResidualLengthArtifact:
        artifact_path = Path(path)
        if expected_sha256 is not None:
            actual_sha256 = _sha256_file(artifact_path)
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    "length estimator digest mismatch: "
                    f"expected {expected_sha256}, received {actual_sha256}"
                )
        return cls.model_validate_json(artifact_path.read_text(encoding="utf-8"))

    def publish(self, path: str | Path) -> str:
        artifact_path = Path(path)
        write_json_atomically(artifact_path, self.model_dump(mode="json"))
        return _sha256_file(artifact_path)


class LearnedResidualLength:
    """Apply a learned log-residual to the prompt/text-ratio estimate."""

    def __init__(
        self,
        artifact: LearnedResidualLengthArtifact,
        *,
        character_count: WeightedCharacterCount = _DEFAULT_CHARACTER_COUNT,
        duration_scale: float = 1.0,
    ) -> None:
        if duration_scale <= 0 or not math.isfinite(duration_scale):
            raise ValueError("duration_scale must be finite and positive")
        self.artifact = artifact
        self.character_count = character_count
        self.duration_scale = duration_scale

    def estimate(
        self,
        prompt_frame_lengths: Tensor,
        prompt_text: tuple[str, ...],
        target_text: tuple[str, ...],
    ) -> Tensor:
        if prompt_frame_lengths.ndim != 1:
            raise ValueError("prompt_frame_lengths must be rank-one")
        if len(prompt_text) != len(target_text) or len(prompt_text) != len(prompt_frame_lengths):
            raise ValueError("prompt lengths, prompt text, and target text need equal batch size")

        estimates = tuple(
            self._estimate_one(int(prompt_frames), prompt, target)
            for prompt_frames, prompt, target in zip(
                prompt_frame_lengths.tolist(), prompt_text, target_text, strict=True
            )
        )
        return torch.tensor(estimates, dtype=torch.int64, device=prompt_frame_lengths.device)

    def _estimate_one(self, prompt_frames: int, prompt_text: str, target_text: str) -> int:
        prompt_units = self.character_count(prompt_text)
        target_units = self.character_count(target_text)
        if prompt_frames < 1 or prompt_units <= 0 or target_units <= 0:
            raise ValueError("prompt frames and weighted text lengths must be positive")

        features = length_feature_vector(
            prompt_frames=prompt_frames,
            prompt_text=prompt_text,
            target_text=target_text,
            character_count=self.character_count,
        )
        standardized = tuple(
            (value - mean) / scale
            for value, mean, scale in zip(
                features,
                self.artifact.feature_means,
                self.artifact.feature_scales,
                strict=True,
            )
        )
        log_residual = sum(
            coefficient * value
            for coefficient, value in zip(self.artifact.coefficients, standardized, strict=True)
        )
        bounded_log_residual = min(
            self.artifact.maximum_log_residual,
            max(self.artifact.minimum_log_residual, log_residual),
        )
        baseline_frames = prompt_frames * target_units / prompt_units
        estimate = max(
            self.artifact.minimum_frames,
            round(baseline_frames * math.exp(bounded_log_residual) * self.duration_scale),
        )
        if self.artifact.maximum_frames is not None:
            estimate = min(estimate, self.artifact.maximum_frames)
        return estimate


def length_feature_vector(
    *,
    prompt_frames: int,
    prompt_text: str,
    target_text: str,
    character_count: WeightedCharacterCount = _DEFAULT_CHARACTER_COUNT,
) -> tuple[float, ...]:
    """Extract the stable, backend-neutral features declared by the artifact schema."""

    prompt_units = character_count(prompt_text)
    target_units = character_count(target_text)
    if prompt_frames < 1 or prompt_units <= 0 or target_units <= 0:
        raise ValueError("prompt frames and weighted text lengths must be positive")
    target_word_count = len(_WORD_PATTERN.findall(target_text))
    target_punctuation_count = sum(
        unicodedata.category(character).startswith("P") for character in target_text
    )
    target_digit_count = sum(character.isdigit() for character in target_text)
    return (
        1.0,
        math.log(prompt_frames / prompt_units),
        math.log(target_units),
        target_word_count / target_units,
        target_punctuation_count / target_units,
        target_digit_count / target_units,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
