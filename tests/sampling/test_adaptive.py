from dataclasses import FrozenInstanceError

import pytest

from speech_dllm.sampling import (
    AdjacentRepeatRiskScorer,
    CandidateRiskScorer,
    CandidateSelector,
    LowestRiskCandidateSelector,
    RetryPolicy,
    RiskScoredCandidate,
    RiskThresholdRetryPolicy,
    SamplingRiskFeatures,
)


def scored_candidate(name: str, risk_score: float) -> RiskScoredCandidate[str]:
    features = SamplingRiskFeatures(adjacent_repeat_fraction=risk_score)
    return RiskScoredCandidate.from_features(name, features, AdjacentRepeatRiskScorer())


def test_adjacent_repeat_scorer_exposes_normalized_feature_as_risk() -> None:
    scorer: CandidateRiskScorer = AdjacentRepeatRiskScorer()
    features = SamplingRiskFeatures(adjacent_repeat_fraction=0.375)

    candidate = RiskScoredCandidate.from_features("tokens", features, scorer)

    assert candidate.features is features
    assert candidate.risk_score == 0.375
    with pytest.raises(FrozenInstanceError):
        candidate.risk_score = 0.0  # type: ignore[misc]


@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_risk_features_reject_non_finite_values(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        SamplingRiskFeatures(adjacent_repeat_fraction=value)
    with pytest.raises(ValueError, match="finite"):
        RiskScoredCandidate("tokens", SamplingRiskFeatures(0.5), value)
    with pytest.raises(ValueError, match="finite"):
        RiskThresholdRetryPolicy(risk_threshold=value)


@pytest.mark.parametrize("value", (-0.01, 1.01))
def test_all_normalized_risk_values_must_lie_in_unit_interval(value: float) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        SamplingRiskFeatures(adjacent_repeat_fraction=value)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        RiskScoredCandidate("tokens", SamplingRiskFeatures(0.5), value)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        RiskThresholdRetryPolicy(risk_threshold=value)


def test_boolean_values_are_not_accepted_as_normalized_numeric_inputs() -> None:
    with pytest.raises(TypeError, match="real number"):
        SamplingRiskFeatures(adjacent_repeat_fraction=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real number"):
        RiskScoredCandidate("tokens", SamplingRiskFeatures(0.5), False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real number"):
        RiskThresholdRetryPolicy(risk_threshold=True)  # type: ignore[arg-type]


def test_retry_policy_uses_strict_threshold_and_finite_retry_budget() -> None:
    policy: RetryPolicy[str] = RiskThresholdRetryPolicy(
        risk_threshold=0.4,
        maximum_retries=2,
    )

    assert not policy.should_retry(scored_candidate("acceptable", 0.4), retries_completed=0)
    assert policy.should_retry(scored_candidate("risky", 0.41), retries_completed=0)
    assert policy.should_retry(scored_candidate("risky", 0.41), retries_completed=1)
    assert not policy.should_retry(scored_candidate("risky", 0.41), retries_completed=2)


@pytest.mark.parametrize("value", (-1, 1.5, True))
def test_retry_counts_must_be_non_negative_integers(value: object) -> None:
    expected_error = TypeError if isinstance(value, (float, bool)) else ValueError
    with pytest.raises(expected_error):
        RiskThresholdRetryPolicy(  # type: ignore[arg-type]
            risk_threshold=0.5,
            maximum_retries=value,
        )
    with pytest.raises(expected_error):
        RiskThresholdRetryPolicy(risk_threshold=0.5).should_retry(
            scored_candidate("candidate", 0.6),
            retries_completed=value,  # type: ignore[arg-type]
        )


def test_lowest_risk_selector_preserves_first_candidate_on_ties() -> None:
    first_tie = scored_candidate("first", 0.2)
    second_tie = scored_candidate("second", 0.2)
    selector: CandidateSelector[str] = LowestRiskCandidateSelector[str]()

    selected = selector.select(
        (scored_candidate("higher", 0.8), first_tie, second_tie, scored_candidate("last", 0.5))
    )

    assert selected is first_tie


def test_lowest_risk_selector_rejects_an_empty_candidate_set() -> None:
    with pytest.raises(ValueError, match="at least one"):
        LowestRiskCandidateSelector[object]().select(())
