from pathlib import Path

import pytest

from speech_dllm.experiments import load_recipe
from speech_dllm.experiments.experiment_recipe import AdaptiveSamplingRecipe
from speech_dllm.sampling import (
    AdjacentRepeatRiskScorer,
    LowestRiskCandidateSelector,
    MinimumRiskImprovementCandidateSelector,
    NucleusTokenProposal,
    RiskThresholdRetryPolicy,
    SampledTokenProbabilityConfidence,
    TimeShiftedRevealSchedule,
    adaptive_policy_from_recipe,
    sampler_from_recipe,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_delta_recipe_composes_paper_sampling_policies() -> None:
    recipe = load_recipe(
        REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml"
    ).recipe

    sampler = sampler_from_recipe(recipe.sampling)

    assert sampler.maximum_steps == 16
    assert isinstance(sampler.proposal, NucleusTokenProposal)
    assert sampler.proposal.top_p == 0.8
    assert sampler.proposal.top_k is None
    assert isinstance(sampler.confidence, SampledTokenProbabilityConfidence)
    assert isinstance(sampler.reveal_schedule, TimeShiftedRevealSchedule)
    assert sampler.reveal_schedule.shift == 0.3


def adaptive_recipe() -> AdaptiveSamplingRecipe:
    return AdaptiveSamplingRecipe.model_validate(
        {
            "risk": {"name": "adjacent_repeat"},
            "retry": {
                "name": "risk_threshold",
                "risk_threshold": 0.25,
                "maximum_retries": 2,
                "seed_stride": 1_000_003,
            },
            "selection": {"name": "lowest_risk"},
        }
    )


def test_adaptive_recipe_compiles_supported_policy_bundle() -> None:
    policy = adaptive_policy_from_recipe(adaptive_recipe())

    assert policy is not None
    assert isinstance(policy.scorer, AdjacentRepeatRiskScorer)
    assert isinstance(policy.retry_policy, RiskThresholdRetryPolicy)
    assert policy.retry_policy.risk_threshold == 0.25
    assert policy.retry_policy.maximum_retries == 2
    assert isinstance(policy.selector, LowestRiskCandidateSelector)
    assert policy.seed_stride == 1_000_003
    assert adaptive_policy_from_recipe(None) is None


def test_adaptive_recipe_compiles_fail_closed_candidate_selection() -> None:
    payload = adaptive_recipe().model_dump(mode="python")
    payload["selection"] = {
        "name": "minimum_risk_improvement",
        "minimum_risk_improvement": 0.05,
    }
    recipe = AdaptiveSamplingRecipe.model_validate(payload)

    policy = adaptive_policy_from_recipe(recipe)

    assert policy is not None
    assert isinstance(policy.selector, MinimumRiskImprovementCandidateSelector)
    assert policy.selector.minimum_risk_improvement == 0.05


@pytest.mark.parametrize(
    ("component", "unsupported_name", "message"),
    (
        ("risk", "learned_risk", "risk scorer"),
        ("retry", "uncertainty_budget", "retry policy"),
        ("selection", "latest", "candidate selector"),
    ),
)
def test_adaptive_recipe_rejects_unsupported_policy_names(
    component: str,
    unsupported_name: str,
    message: str,
) -> None:
    payload = adaptive_recipe().model_dump(mode="python")
    payload[component]["name"] = unsupported_name
    recipe = AdaptiveSamplingRecipe.model_validate(payload)

    with pytest.raises(ValueError, match=message):
        adaptive_policy_from_recipe(recipe)


@pytest.mark.parametrize("component", ("risk", "retry", "selection"))
def test_adaptive_recipe_rejects_unimplemented_component_parameters(component: str) -> None:
    payload = adaptive_recipe().model_dump(mode="python")
    payload[component]["parameters"] = {"future_option": 1}
    recipe = AdaptiveSamplingRecipe.model_validate(payload)

    with pytest.raises(ValueError, match="unsupported parameters: future_option"):
        adaptive_policy_from_recipe(recipe)


def test_lowest_risk_recipe_rejects_minimum_improvement_option() -> None:
    payload = adaptive_recipe().model_dump(mode="python")
    payload["selection"]["minimum_risk_improvement"] = 0.05
    recipe = AdaptiveSamplingRecipe.model_validate(payload)

    with pytest.raises(ValueError, match="does not accept minimum_risk_improvement"):
        adaptive_policy_from_recipe(recipe)
