from pathlib import Path

from speech_dllm.experiments import load_recipe
from speech_dllm.sampling import (
    NucleusTokenProposal,
    SampledTokenProbabilityConfidence,
    TimeShiftedRevealSchedule,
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
