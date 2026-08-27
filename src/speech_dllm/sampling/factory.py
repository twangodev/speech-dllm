"""Translate typed experiment recipes into executable sampling policies."""

from __future__ import annotations

from typing import Any

from speech_dllm.experiments import SamplingRecipe
from speech_dllm.sampling.denoising_transition import HighestConfidenceTokenTransition
from speech_dllm.sampling.iterative_masked_sampler import IterativeMaskedSampler
from speech_dllm.sampling.reveal_schedule import (
    CosineRevealSchedule,
    LinearRevealSchedule,
    TimeShiftedRevealSchedule,
)
from speech_dllm.sampling.token_confidence import (
    NormalizedEntropyConfidence,
    PositionContrastiveConfidence,
    ProbabilityMarginConfidence,
    SampledTokenProbabilityConfidence,
)
from speech_dllm.sampling.token_proposal import CategoricalTokenProposal, NucleusTokenProposal


def sampler_from_recipe(recipe: SamplingRecipe) -> IterativeMaskedSampler[Any]:
    """Resolve every named policy or fail before loading model weights."""

    proposal = recipe.proposal
    if proposal.name in {"nucleus", "top_p"}:
        if proposal.top_p is None:
            raise ValueError(f"proposal {proposal.name!r} requires top_p")
        resolved_proposal = NucleusTokenProposal(
            top_p=proposal.top_p,
            top_k=proposal.top_k,
            temperature=proposal.temperature,
        )
    elif proposal.name == "categorical":
        resolved_proposal = CategoricalTokenProposal(temperature=proposal.temperature)
    else:
        raise ValueError(f"unsupported sampling proposal {proposal.name!r}")

    if recipe.confidence == "sampled_probability":
        confidence = SampledTokenProbabilityConfidence()
    elif recipe.confidence == "probability_margin":
        confidence = ProbabilityMarginConfidence()
    elif recipe.confidence == "normalized_entropy":
        confidence = NormalizedEntropyConfidence()
    elif recipe.confidence == "position_contrastive":
        confidence = PositionContrastiveConfidence()
    else:
        raise ValueError(f"unsupported sampling confidence {recipe.confidence!r}")

    schedule = recipe.schedule
    if schedule.name in {"time_shift", "time_shifted"}:
        if schedule.shift is None:
            raise ValueError(f"schedule {schedule.name!r} requires shift")
        reveal_schedule = TimeShiftedRevealSchedule(shift=schedule.shift)
    elif schedule.name == "linear":
        reveal_schedule = LinearRevealSchedule()
    elif schedule.name == "cosine":
        reveal_schedule = CosineRevealSchedule()
    else:
        raise ValueError(f"unsupported reveal schedule {schedule.name!r}")

    if recipe.transition != "monotonic_commitment":
        raise ValueError(f"unsupported denoising transition {recipe.transition!r}")

    return IterativeMaskedSampler(
        maximum_steps=recipe.steps,
        proposal=resolved_proposal,
        confidence=confidence,
        reveal_schedule=reveal_schedule,
        transition=HighestConfidenceTokenTransition(),
    )
