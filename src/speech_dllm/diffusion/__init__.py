"""Discrete forward processes and denoising objectives."""

from speech_dllm.diffusion.absorbing_mask_process import AbsorbingMaskCorruption
from speech_dllm.diffusion.corruption_masking import (
    BoundedSpanEnrichedMasking,
    ContiguousSpanMasking,
    IndependentTokenMasking,
    MixedIndependentBoundedSpanMasking,
    MixedIndependentContiguousSpanMasking,
)
from speech_dllm.diffusion.loss_weighting import (
    InverseNoiseLevelWeighting,
    NoiseLevelLossWeighting,
    UniformLossWeighting,
)
from speech_dllm.diffusion.masked_x0_objective import (
    MaskedCleanTokenCrossEntropy,
    MaskedTokenReduction,
    PredictedRunContrastiveMaskedCleanTokenCrossEntropy,
    SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy,
    SemanticTransitionWeightedMaskedCleanTokenCrossEntropy,
)
from speech_dllm.diffusion.predicted_token_runs import (
    PredictedTokenRunSelection,
    select_wrong_predicted_token_runs,
)
from speech_dllm.diffusion.timestep_distributions import (
    StratifiedUniformNoiseLevelDistribution,
    UniformNoiseLevelDistribution,
)
from speech_dllm.diffusion.transition_loss_weighting import (
    SemanticTransitionLossWeighting,
    SemanticTransitionLossWeights,
    SemanticTransitionPartition,
    semantic_transition_partition,
)

__all__ = [
    "AbsorbingMaskCorruption",
    "BoundedSpanEnrichedMasking",
    "ContiguousSpanMasking",
    "IndependentTokenMasking",
    "InverseNoiseLevelWeighting",
    "MaskedCleanTokenCrossEntropy",
    "MaskedTokenReduction",
    "MixedIndependentBoundedSpanMasking",
    "MixedIndependentContiguousSpanMasking",
    "NoiseLevelLossWeighting",
    "PredictedRunContrastiveMaskedCleanTokenCrossEntropy",
    "PredictedTokenRunSelection",
    "SemanticTransitionContrastiveMaskedCleanTokenCrossEntropy",
    "SemanticTransitionLossWeighting",
    "SemanticTransitionLossWeights",
    "SemanticTransitionPartition",
    "SemanticTransitionWeightedMaskedCleanTokenCrossEntropy",
    "StratifiedUniformNoiseLevelDistribution",
    "UniformLossWeighting",
    "UniformNoiseLevelDistribution",
    "select_wrong_predicted_token_runs",
    "semantic_transition_partition",
]
