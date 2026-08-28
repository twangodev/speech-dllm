"""Discrete forward processes and denoising objectives."""

from speech_dllm.diffusion.absorbing_mask_process import AbsorbingMaskCorruption
from speech_dllm.diffusion.corruption_masking import (
    ContiguousSpanMasking,
    IndependentTokenMasking,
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
)
from speech_dllm.diffusion.timestep_distributions import (
    StratifiedUniformNoiseLevelDistribution,
    UniformNoiseLevelDistribution,
)

__all__ = [
    "AbsorbingMaskCorruption",
    "ContiguousSpanMasking",
    "IndependentTokenMasking",
    "InverseNoiseLevelWeighting",
    "MaskedCleanTokenCrossEntropy",
    "MaskedTokenReduction",
    "MixedIndependentContiguousSpanMasking",
    "NoiseLevelLossWeighting",
    "StratifiedUniformNoiseLevelDistribution",
    "UniformLossWeighting",
    "UniformNoiseLevelDistribution",
]
