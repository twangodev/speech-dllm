"""CosyVoice3 denoising-objective composition from experiment recipes."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from speech_dllm.contracts import DenoisingObjective
from speech_dllm.diffusion import (
    MaskedCleanTokenCrossEntropy,
    PredictedRunContrastiveMaskedCleanTokenCrossEntropy,
    SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy,
    SemanticTransitionLossWeighting,
    SemanticTransitionWeightedMaskedCleanTokenCrossEntropy,
)
from speech_dllm.experiments import DiffusionRecipe

MASKED_X0_CROSS_ENTROPY = "masked_x0_cross_entropy"
SEMANTIC_TRANSITION_WEIGHTED_MASKED_X0_CROSS_ENTROPY = (
    "semantic_transition_weighted_masked_x0_cross_entropy"
)
SEMANTIC_TRANSITION_CONTRASTIVE_MASKED_X0_CROSS_ENTROPY = (
    "semantic_transition_contrastive_masked_x0_cross_entropy"
)
PREDICTED_RUN_CONTRASTIVE_MASKED_X0_CROSS_ENTROPY = (
    "predicted_run_contrastive_masked_x0_cross_entropy"
)


class SemanticTransitionObjectiveParameters(BaseModel):
    """Strict parameters for semantic-transition loss rebalancing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    transition_multiplier: float = Field(gt=1, allow_inf_nan=False)


class SemanticTransitionContrastiveObjectiveParameters(BaseModel):
    """Strict parameters for the previous-token contrastive auxiliary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    auxiliary_weight: float = Field(gt=0, allow_inf_nan=False)
    margin: float = Field(gt=0, allow_inf_nan=False)


class PredictedRunContrastiveObjectiveParameters(BaseModel):
    """Strict parameters for sparse predicted-collapse hard negatives."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    auxiliary_weight: float = Field(gt=0, allow_inf_nan=False)
    margin: float = Field(gt=0, allow_inf_nan=False)
    minimum_run_length: int = Field(ge=2)


def cosyvoice3_training_objective(recipe: DiffusionRecipe) -> DenoisingObjective:
    """Build the exact objective declared by a CosyVoice3 diffusion recipe."""

    if recipe.weighting != "inverse_t":
        raise ValueError("CosyVoice3 diffusion training supports only inverse_t weighting")
    if recipe.objective == MASKED_X0_CROSS_ENTROPY:
        if recipe.parameters:
            raise ValueError("masked_x0_cross_entropy does not accept diffusion parameters")
        return MaskedCleanTokenCrossEntropy()
    if recipe.objective == SEMANTIC_TRANSITION_WEIGHTED_MASKED_X0_CROSS_ENTROPY:
        parameters = SemanticTransitionObjectiveParameters.model_validate(recipe.parameters)
        return SemanticTransitionWeightedMaskedCleanTokenCrossEntropy(
            transition_weighting=SemanticTransitionLossWeighting(
                transition_multiplier=parameters.transition_multiplier
            )
        )
    if recipe.objective == SEMANTIC_TRANSITION_CONTRASTIVE_MASKED_X0_CROSS_ENTROPY:
        parameters = SemanticTransitionContrastiveObjectiveParameters.model_validate(
            recipe.parameters
        )
        return SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy(
            auxiliary_weight=parameters.auxiliary_weight,
            margin=parameters.margin,
        )
    if recipe.objective == PREDICTED_RUN_CONTRASTIVE_MASKED_X0_CROSS_ENTROPY:
        parameters = PredictedRunContrastiveObjectiveParameters.model_validate(recipe.parameters)
        return PredictedRunContrastiveMaskedCleanTokenCrossEntropy(
            auxiliary_weight=parameters.auxiliary_weight,
            margin=parameters.margin,
            minimum_run_length=parameters.minimum_run_length,
        )
    raise ValueError(f"unsupported CosyVoice3 diffusion objective: {recipe.objective!r}")
