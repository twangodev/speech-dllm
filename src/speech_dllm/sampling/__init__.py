"""Composable policies for iterative masked speech-token generation."""

from speech_dllm.sampling.adaptive import (
    AdaptiveSamplingPolicy,
    AdjacentRepeatRiskScorer,
    CandidateRiskScorer,
    CandidateSelector,
    LowestRiskCandidateSelector,
    MinimumRiskImprovementCandidateSelector,
    RetryPolicy,
    RiskScoredCandidate,
    RiskThresholdRetryPolicy,
    SamplingRiskFeatures,
    extract_sampling_risk_features,
)
from speech_dllm.sampling.denoising_transition import (
    DenoisingTransition,
    HighestConfidenceTokenTransition,
    SamplingProgressBasis,
    TransitionResult,
)
from speech_dllm.sampling.factory import (
    adaptive_policy_from_recipe,
    repair_sampler_from_recipe,
    sampler_from_recipe,
)
from speech_dllm.sampling.iterative_masked_sampler import IterativeMaskedSampler
from speech_dllm.sampling.repeat_span_repair import (
    IdenticalFrameSpan,
    MaximalIdenticalFrameRunDetector,
    RepeatSpanRepairPlan,
)
from speech_dllm.sampling.reveal_schedule import (
    CosineRevealSchedule,
    LinearRevealSchedule,
    RevealSchedule,
    TimeShiftedRevealSchedule,
)
from speech_dllm.sampling.termination import (
    AllTokensKnownOrMaximumSteps,
    SamplingTermination,
)
from speech_dllm.sampling.token_confidence import (
    NormalizedEntropyConfidence,
    PositionContrastiveConfidence,
    ProbabilityMarginConfidence,
    SampledTokenProbabilityConfidence,
    TokenConfidence,
)
from speech_dllm.sampling.token_proposal import (
    CategoricalTokenProposal,
    NucleusTokenProposal,
    ProposedTokens,
    TokenProposal,
)

__all__ = [
    "AdaptiveSamplingPolicy",
    "AdjacentRepeatRiskScorer",
    "AllTokensKnownOrMaximumSteps",
    "CandidateRiskScorer",
    "CandidateSelector",
    "CategoricalTokenProposal",
    "CosineRevealSchedule",
    "DenoisingTransition",
    "HighestConfidenceTokenTransition",
    "IdenticalFrameSpan",
    "IterativeMaskedSampler",
    "LinearRevealSchedule",
    "LowestRiskCandidateSelector",
    "MaximalIdenticalFrameRunDetector",
    "MinimumRiskImprovementCandidateSelector",
    "NormalizedEntropyConfidence",
    "NucleusTokenProposal",
    "PositionContrastiveConfidence",
    "ProbabilityMarginConfidence",
    "ProposedTokens",
    "RepeatSpanRepairPlan",
    "RetryPolicy",
    "RevealSchedule",
    "RiskScoredCandidate",
    "RiskThresholdRetryPolicy",
    "SampledTokenProbabilityConfidence",
    "SamplingProgressBasis",
    "SamplingRiskFeatures",
    "SamplingTermination",
    "TimeShiftedRevealSchedule",
    "TokenConfidence",
    "TokenProposal",
    "TransitionResult",
    "adaptive_policy_from_recipe",
    "extract_sampling_risk_features",
    "repair_sampler_from_recipe",
    "sampler_from_recipe",
]
