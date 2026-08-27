from __future__ import annotations

import pytest

from speech_dllm.generation import AdaptiveCandidateGenerator, GenerationSeedSequence
from speech_dllm.sampling import (
    AdaptiveSamplingPolicy,
    AdjacentRepeatRiskScorer,
    LowestRiskCandidateSelector,
    RiskThresholdRetryPolicy,
    SamplingRiskFeatures,
)


def test_adaptive_generation_retries_risky_candidate_and_selects_lower_risk() -> None:
    candidates = {7: 0.8, 18: 0.2}
    generated_seeds: list[int] = []
    generator = AdaptiveCandidateGenerator[float](
        AdaptiveSamplingPolicy(
            scorer=AdjacentRepeatRiskScorer(),
            retry_policy=RiskThresholdRetryPolicy(risk_threshold=0.5, maximum_retries=1),
            selector=LowestRiskCandidateSelector(),
            seed_stride=11,
        )
    )

    result = generator.generate(
        initial_seed=7,
        candidate_factory=lambda seed: generated_seeds.append(seed) or candidates[seed],
        feature_extractor=lambda risk: SamplingRiskFeatures(risk),
    )

    assert generated_seeds == [7, 18]
    assert result.retry_count == 1
    assert result.selected_attempt.seed == 18
    assert result.selected_attempt.scored_candidate.risk_score == 0.2


def test_adaptive_generation_keeps_first_candidate_on_tie_and_spends_finite_budget() -> None:
    generator = AdaptiveCandidateGenerator[str](
        AdaptiveSamplingPolicy(
            scorer=AdjacentRepeatRiskScorer(),
            retry_policy=RiskThresholdRetryPolicy(risk_threshold=0.5, maximum_retries=2),
            selector=LowestRiskCandidateSelector(),
            seed_stride=1,
        )
    )

    result = generator.generate(
        initial_seed=3,
        candidate_factory=lambda seed: f"candidate-{seed}",
        feature_extractor=lambda _: SamplingRiskFeatures(0.8),
    )

    assert [attempt.seed for attempt in result.attempts] == [3, 4, 5]
    assert result.retry_count == 2
    assert result.selected_attempt_index == 0


def test_adaptive_generation_does_not_retry_acceptable_initial_candidate() -> None:
    generator = AdaptiveCandidateGenerator[str](
        AdaptiveSamplingPolicy(
            scorer=AdjacentRepeatRiskScorer(),
            retry_policy=RiskThresholdRetryPolicy(risk_threshold=0.5),
            selector=LowestRiskCandidateSelector(),
            seed_stride=1,
        )
    )

    result = generator.generate(
        initial_seed=3,
        candidate_factory=str,
        feature_extractor=lambda _: SamplingRiskFeatures(0.49),
    )

    assert result.retry_count == 0
    assert result.selected_attempt.scored_candidate.candidate == "3"


@pytest.mark.parametrize("seed", (-1, 2**63, True))
def test_adaptive_generation_rejects_invalid_seed(seed: object) -> None:
    generator = AdaptiveCandidateGenerator[str](
        AdaptiveSamplingPolicy(
            scorer=AdjacentRepeatRiskScorer(),
            retry_policy=RiskThresholdRetryPolicy(risk_threshold=0.5),
            selector=LowestRiskCandidateSelector(),
            seed_stride=1,
        )
    )

    expected_error = TypeError if seed is True else ValueError
    with pytest.raises(expected_error):
        generator.generate(
            initial_seed=seed,  # type: ignore[arg-type]
            candidate_factory=str,
            feature_extractor=lambda _: SamplingRiskFeatures(0),
        )


def test_generation_seed_sequence_derives_independent_bounded_seeds() -> None:
    seeds = GenerationSeedSequence(initial_seed=1986, seed_stride=1_000_003)

    assert [seeds.seed_for(index) for index in range(3)] == [
        1986,
        1_001_989,
        2_001_992,
    ]


@pytest.mark.parametrize("stride", (0, -1, True))
def test_generation_seed_sequence_requires_a_positive_integer_stride(stride: object) -> None:
    error_type = TypeError if stride is True else ValueError
    with pytest.raises(error_type):
        GenerationSeedSequence(7, stride)  # type: ignore[arg-type]
