from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from speech_dllm.data.prompt_pairing import DeterministicPromptPairer
from speech_dllm.data.speech_manifest import CorpusManifest
from speech_dllm.data.speech_token_cache import TokenCacheReader
from speech_dllm.length.learned_residual_length import (
    LENGTH_FEATURE_NAMES,
    LearnedResidualLengthArtifact,
    LengthErrorMetrics,
    LengthEstimatorTrainingEvidence,
    length_feature_vector,
)
from speech_dllm.length.prompt_text_ratio_length import WeightedCharacterCount


@dataclass(frozen=True, slots=True)
class LengthTrainingExample:
    """One prompt-conditioned frame-count target with no backend tensors attached."""

    prompt_frames: int
    target_frames: int
    prompt_text: str
    target_text: str

    def __post_init__(self) -> None:
        if self.prompt_frames <= 0 or self.target_frames <= 0:
            raise ValueError("prompt_frames and target_frames must be positive")
        if not self.prompt_text.strip() or not self.target_text.strip():
            raise ValueError("prompt_text and target_text must not be blank")


@dataclass(frozen=True, slots=True)
class LengthEstimatorFitSettings:
    """Numerically stable controls for deterministic robust log-linear fitting."""

    ridge_penalty: float = 1e-3
    huber_delta: float = 0.15
    maximum_iterations: int = 25
    residual_quantile: float = 0.005

    def __post_init__(self) -> None:
        if self.ridge_penalty < 0 or not math.isfinite(self.ridge_penalty):
            raise ValueError("ridge_penalty must be finite and non-negative")
        if self.huber_delta <= 0 or not math.isfinite(self.huber_delta):
            raise ValueError("huber_delta must be finite and positive")
        if self.maximum_iterations <= 0:
            raise ValueError("maximum_iterations must be positive")
        if not 0 <= self.residual_quantile < 0.5:
            raise ValueError("residual_quantile must be in [0, 0.5)")


def paired_length_examples(
    manifest: CorpusManifest,
    token_cache: TokenCacheReader,
    *,
    splits: Iterable[str],
    prompt_pairing_seed: int,
) -> tuple[LengthTrainingExample, ...]:
    """Mirror denoiser prompt pairing while reading only cache-index frame counts."""

    selected_splits = frozenset(splits)
    if not selected_splits:
        raise ValueError("splits must not be empty")
    selected = tuple(record for record in manifest if record.split in selected_splits)
    speaker_counts = Counter(record.speaker_id for record in selected)
    pairable = tuple(record for record in selected if speaker_counts[record.speaker_id] > 1)
    if not pairable:
        raise ValueError(f"no pairable records found in splits {sorted(selected_splits)}")

    pairing_manifest = CorpusManifest(pairable)
    pairer = DeterministicPromptPairer(pairing_manifest, seed=prompt_pairing_seed)
    records_by_id = pairing_manifest.by_utterance_id()
    examples: list[LengthTrainingExample] = []
    for target in sorted(pairable, key=lambda record: record.utterance_id):
        pair = pairer.pair(target.utterance_id)
        prompt = records_by_id[pair.prompt_utterance_id]
        examples.append(
            LengthTrainingExample(
                prompt_frames=token_cache.frame_count(prompt.utterance_id),
                target_frames=token_cache.frame_count(target.utterance_id),
                prompt_text=prompt.normalized_text,
                target_text=target.normalized_text,
            )
        )
    return tuple(examples)


def fit_learned_residual_length(
    training_examples: Sequence[LengthTrainingExample],
    validation_examples: Sequence[LengthTrainingExample],
    *,
    manifest_sha256: str,
    token_cache_sha256: str,
    prompt_pairing_seed: int,
    training_splits: tuple[str, ...],
    validation_splits: tuple[str, ...],
    settings: LengthEstimatorFitSettings | None = None,
) -> LearnedResidualLengthArtifact:
    """Fit a robust residual model and attach both baseline and held-out evidence."""

    if not training_examples or not validation_examples:
        raise ValueError("training and validation examples must not be empty")
    selected_settings = settings or LengthEstimatorFitSettings()
    character_count = WeightedCharacterCount()
    training_features, training_targets, training_baselines = _design_matrix(
        training_examples, character_count
    )
    validation_features, _, validation_baselines = _design_matrix(
        validation_examples, character_count
    )
    feature_means, feature_scales = _normalization(training_features)
    standardized_training = (training_features - feature_means) / feature_scales
    standardized_validation = (validation_features - feature_means) / feature_scales
    coefficients = _fit_huber_ridge(standardized_training, training_targets, selected_settings)

    lower_residual = float(
        torch.quantile(training_targets, selected_settings.residual_quantile).item()
    )
    upper_residual = float(
        torch.quantile(training_targets, 1 - selected_settings.residual_quantile).item()
    )
    fitted_training = _predict_frames(
        standardized_training,
        training_baselines,
        coefficients,
        minimum_log_residual=lower_residual,
        maximum_log_residual=upper_residual,
    )
    fitted_validation = _predict_frames(
        standardized_validation,
        validation_baselines,
        coefficients,
        minimum_log_residual=lower_residual,
        maximum_log_residual=upper_residual,
    )
    training_target_frames = _target_frames(training_examples)
    validation_target_frames = _target_frames(validation_examples)

    return LearnedResidualLengthArtifact(
        feature_means=tuple(float(value) for value in feature_means.tolist()),
        feature_scales=tuple(float(value) for value in feature_scales.tolist()),
        coefficients=tuple(float(value) for value in coefficients.tolist()),
        minimum_log_residual=lower_residual,
        maximum_log_residual=upper_residual,
        training=LengthEstimatorTrainingEvidence(
            manifest_sha256=manifest_sha256,
            token_cache_sha256=token_cache_sha256,
            prompt_pairing_seed=prompt_pairing_seed,
            training_splits=training_splits,
            validation_splits=validation_splits,
            baseline_training_metrics=_metrics(training_baselines, training_target_frames),
            fitted_training_metrics=_metrics(fitted_training, training_target_frames),
            baseline_validation_metrics=_metrics(validation_baselines, validation_target_frames),
            fitted_validation_metrics=_metrics(fitted_validation, validation_target_frames),
        ),
    )


def _design_matrix(
    examples: Sequence[LengthTrainingExample],
    character_count: WeightedCharacterCount,
) -> tuple[Tensor, Tensor, Tensor]:
    features: list[tuple[float, ...]] = []
    targets: list[float] = []
    baselines: list[float] = []
    for example in examples:
        prompt_units = character_count(example.prompt_text)
        target_units = character_count(example.target_text)
        baseline_frames = example.prompt_frames * target_units / prompt_units
        features.append(
            length_feature_vector(
                prompt_frames=example.prompt_frames,
                prompt_text=example.prompt_text,
                target_text=example.target_text,
                character_count=character_count,
            )
        )
        targets.append(math.log(example.target_frames / baseline_frames))
        baselines.append(baseline_frames)
    return (
        torch.tensor(features, dtype=torch.float64),
        torch.tensor(targets, dtype=torch.float64),
        torch.tensor(baselines, dtype=torch.float64),
    )


def _normalization(features: Tensor) -> tuple[Tensor, Tensor]:
    means = features.mean(dim=0)
    scales = features.std(dim=0, unbiased=False).clamp_min(1e-8)
    means[0] = 0
    scales[0] = 1
    return means, scales


def _fit_huber_ridge(
    features: Tensor,
    targets: Tensor,
    settings: LengthEstimatorFitSettings,
) -> Tensor:
    weights = torch.ones_like(targets)
    coefficients = torch.zeros(len(LENGTH_FEATURE_NAMES), dtype=torch.float64)
    ridge = torch.eye(len(LENGTH_FEATURE_NAMES), dtype=torch.float64)
    ridge[0, 0] = 0
    for _ in range(settings.maximum_iterations):
        weighted_features = features * weights.sqrt().unsqueeze(1)
        weighted_targets = targets * weights.sqrt()
        coefficients = torch.linalg.solve(
            weighted_features.T @ weighted_features + settings.ridge_penalty * ridge,
            weighted_features.T @ weighted_targets,
        )
        absolute_residual = (targets - features @ coefficients).abs()
        weights = torch.where(
            absolute_residual <= settings.huber_delta,
            torch.ones_like(absolute_residual),
            settings.huber_delta / absolute_residual,
        )
    return coefficients


def _predict_frames(
    standardized_features: Tensor,
    baseline_frames: Tensor,
    coefficients: Tensor,
    *,
    minimum_log_residual: float,
    maximum_log_residual: float,
) -> Tensor:
    residual = (standardized_features @ coefficients).clamp(
        min=minimum_log_residual,
        max=maximum_log_residual,
    )
    return (baseline_frames * residual.exp()).round().clamp_min(1)


def _target_frames(examples: Sequence[LengthTrainingExample]) -> Tensor:
    return torch.tensor([example.target_frames for example in examples], dtype=torch.float64)


def _metrics(predicted_frames: Tensor, target_frames: Tensor) -> LengthErrorMetrics:
    ratios = predicted_frames / target_frames
    return LengthErrorMetrics(
        sample_count=len(target_frames),
        mean_absolute_relative_error=float(
            ((predicted_frames - target_frames).abs() / target_frames).mean()
        ),
        p05_prediction_to_target_ratio=float(torch.quantile(ratios, 0.05)),
        p50_prediction_to_target_ratio=float(torch.quantile(ratios, 0.50)),
        p95_prediction_to_target_ratio=float(torch.quantile(ratios, 0.95)),
    )
