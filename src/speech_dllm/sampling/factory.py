"""Translate typed experiment recipes into executable sampling policies."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from speech_dllm.experiments import SamplingRecipe
from speech_dllm.experiments.experiment_recipe import (
    AdaptiveRepairRecipe,
    AdaptiveSamplingRecipe,
)
from speech_dllm.sampling.adaptive import (
    AdaptiveSamplingPolicy,
    AdjacentRepeatRiskScorer,
    LowestRiskCandidateSelector,
    MinimumRiskImprovementCandidateSelector,
    RiskThresholdRetryPolicy,
)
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

ConditioningT = TypeVar("ConditioningT")


def adaptive_policy_from_recipe(
    recipe: AdaptiveSamplingRecipe | None,
) -> AdaptiveSamplingPolicy[Any] | None:
    """Compile supported adaptive policies or reject unimplemented configuration."""

    if recipe is None:
        return None

    if recipe.risk.name != "adjacent_repeat":
        raise ValueError(f"unsupported adaptive risk scorer {recipe.risk.name!r}")
    _reject_parameters("adaptive risk scorer", recipe.risk.name, recipe.risk.parameters)

    if recipe.retry.name != "risk_threshold":
        raise ValueError(f"unsupported adaptive retry policy {recipe.retry.name!r}")
    _reject_parameters("adaptive retry policy", recipe.retry.name, recipe.retry.parameters)

    selection_recipe = recipe.selection
    if selection_recipe.name == "lowest_risk":
        if selection_recipe.minimum_risk_improvement is not None:
            raise ValueError(
                "adaptive candidate selector 'lowest_risk' does not accept minimum_risk_improvement"
            )
        selector = LowestRiskCandidateSelector()
    elif selection_recipe.name == "minimum_risk_improvement":
        minimum_improvement = selection_recipe.minimum_risk_improvement
        if minimum_improvement is None:
            raise ValueError(
                "adaptive candidate selector 'minimum_risk_improvement' requires "
                "minimum_risk_improvement"
            )
        selector = MinimumRiskImprovementCandidateSelector(
            minimum_risk_improvement=minimum_improvement
        )
    else:
        raise ValueError(f"unsupported adaptive candidate selector {recipe.selection.name!r}")
    _reject_parameters(
        "adaptive candidate selector",
        selection_recipe.name,
        selection_recipe.parameters,
    )

    return AdaptiveSamplingPolicy(
        scorer=AdjacentRepeatRiskScorer(),
        retry_policy=RiskThresholdRetryPolicy(
            risk_threshold=recipe.retry.risk_threshold,
            maximum_retries=recipe.retry.maximum_retries,
        ),
        selector=selector,
        seed_stride=recipe.retry.seed_stride,
    )


def repair_sampler_from_recipe(
    base_sampler: IterativeMaskedSampler[ConditioningT],
    recipe: AdaptiveRepairRecipe | None,
) -> IterativeMaskedSampler[ConditioningT] | None:
    """Derive a bounded linear repair sampler without replacing base sampling policies."""

    if recipe is None:
        return None
    if recipe.name != "repeat_span_remask":
        raise ValueError(f"unsupported adaptive repair strategy {recipe.name!r}")
    if recipe.schedule != "linear":
        raise ValueError(f"unsupported adaptive repair schedule {recipe.schedule!r}")
    _reject_parameters("adaptive repair strategy", recipe.name, recipe.parameters)

    return IterativeMaskedSampler(
        maximum_steps=recipe.sampling_steps,
        proposal=base_sampler.proposal,
        confidence=base_sampler.confidence,
        reveal_schedule=LinearRevealSchedule(),
        transition=base_sampler.transition,
        termination=base_sampler.termination,
    )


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


def _reject_parameters(component: str, name: str, parameters: Mapping[str, object]) -> None:
    if parameters:
        unsupported = ", ".join(sorted(parameters))
        raise ValueError(f"{component} {name!r} has unsupported parameters: {unsupported}")
