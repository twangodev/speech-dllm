from __future__ import annotations

import torch
from torch import nn

from speech_dllm.backends.cosyvoice3.training_objective import (
    cosyvoice3_training_objective,
)
from speech_dllm.backends.cosyvoice3.training_runner import (
    _corruption_process,
    _enable_gradient_checkpointing,
)
from speech_dllm.backends.cosyvoice3.training_settings import CosyVoice3TrainingSettings
from speech_dllm.diffusion import (
    MixedIndependentBoundedSpanMasking,
    PredictedRunContrastiveMaskedCleanTokenCrossEntropy,
    SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy,
    SemanticTransitionLossWeighting,
    SemanticTransitionWeightedMaskedCleanTokenCrossEntropy,
)
from speech_dllm.experiments import (
    DiffusionRecipe,
    MixedBoundedSpanCorruptionGeometryRecipe,
)


class CheckpointableModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enabled = False

    def gradient_checkpointing_enable(self) -> None:
        self.enabled = True


def test_gradient_checkpointing_finds_the_adapted_transformer() -> None:
    model = nn.Sequential(nn.Linear(2, 2), CheckpointableModule())

    _enable_gradient_checkpointing(model)

    assert model[1].enabled


def test_mixed_precision_training_keeps_optimizer_parameters_in_fp32() -> None:
    assert CosyVoice3TrainingSettings().parameter_dtype is torch.float32


def test_gradient_clipping_can_be_disabled_explicitly() -> None:
    settings = CosyVoice3TrainingSettings(max_gradient_norm=None)

    assert settings.max_gradient_norm is None


def test_bounded_span_recipe_builds_the_matching_corruption_process() -> None:
    geometry = MixedBoundedSpanCorruptionGeometryRecipe(
        span_probability=0.25,
        maximum_span_frames=64,
    )

    process = _corruption_process(geometry)

    assert process.masking == MixedIndependentBoundedSpanMasking(
        span_probability=0.25,
        maximum_span_frames=64,
    )


def test_transition_weighted_recipe_builds_the_matching_objective() -> None:
    recipe = DiffusionRecipe(
        process="absorbing_mask",
        timestep_distribution="uniform",
        objective="semantic_transition_weighted_masked_x0_cross_entropy",
        weighting="inverse_t",
        parameters={"transition_multiplier": 2.0},
    )

    objective = cosyvoice3_training_objective(recipe)

    assert objective == SemanticTransitionWeightedMaskedCleanTokenCrossEntropy(
        transition_weighting=SemanticTransitionLossWeighting(transition_multiplier=2)
    )


def test_transition_contrastive_recipe_builds_the_matching_objective() -> None:
    recipe = DiffusionRecipe(
        process="absorbing_mask",
        timestep_distribution="uniform",
        objective="semantic_transition_contrastive_masked_x0_cross_entropy",
        weighting="inverse_t",
        parameters={"auxiliary_weight": 0.1, "margin": 1.0},
    )

    objective = cosyvoice3_training_objective(recipe)

    assert objective == SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy(
        auxiliary_weight=0.1,
        margin=1,
    )


def test_predicted_run_contrastive_recipe_builds_the_matching_objective() -> None:
    recipe = DiffusionRecipe(
        process="absorbing_mask",
        timestep_distribution="uniform",
        objective="predicted_run_contrastive_masked_x0_cross_entropy",
        weighting="inverse_t",
        parameters={"auxiliary_weight": 0.1, "margin": 1.0, "minimum_run_length": 2},
    )

    objective = cosyvoice3_training_objective(recipe)

    assert objective == PredictedRunContrastiveMaskedCleanTokenCrossEntropy(
        auxiliary_weight=0.1,
        margin=1,
        minimum_run_length=2,
    )
