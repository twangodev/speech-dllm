from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest
import torch

from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CodebookRole,
    CodebookSpec,
    GeneratedSpeechTokenLattice,
    SpeechTokenLayout,
)
from speech_dllm.sampling import (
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


def test_retry_policy_retries_at_threshold_until_budget_is_spent() -> None:
    policy: RetryPolicy[str] = RiskThresholdRetryPolicy(
        risk_threshold=0.4,
        maximum_retries=2,
    )

    assert policy.should_retry(scored_candidate("threshold", 0.4), retries_completed=0)
    assert policy.should_retry(scored_candidate("risky", 0.41), retries_completed=0)
    assert policy.should_retry(scored_candidate("risky", 0.41), retries_completed=1)
    assert not policy.should_retry(scored_candidate("risky", 0.41), retries_completed=2)


@pytest.mark.parametrize("value", (-1, 1.5, True))
def test_retry_counts_must_be_non_negative_integers(value: object) -> None:
    expected_error = TypeError if isinstance(value, (float, bool)) else ValueError
    with pytest.raises(expected_error):
        RiskThresholdRetryPolicy(
            risk_threshold=0.5,
            maximum_retries=value,  # type: ignore[arg-type]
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


def test_minimum_improvement_selector_fails_closed_without_sufficient_improvement() -> None:
    initial = scored_candidate("initial", 0.75)
    selector: CandidateSelector[str] = MinimumRiskImprovementCandidateSelector[str](
        minimum_risk_improvement=0.25
    )

    assert selector.select((initial,)) is initial
    assert selector.select((initial, scored_candidate("tie", 0.75))) is initial
    assert selector.select((initial, scored_candidate("slightly-lower", 0.51))) is initial


def test_minimum_improvement_selector_chooses_first_lowest_risk_candidate_at_margin() -> None:
    initial = scored_candidate("initial", 0.3)
    first_lowest = scored_candidate("first-lowest", 0.2)
    second_lowest = scored_candidate("second-lowest", 0.2)
    selector = MinimumRiskImprovementCandidateSelector[str](minimum_risk_improvement=0.1)

    selected = selector.select(
        (
            initial,
            scored_candidate("sub-margin", 0.21),
            first_lowest,
            second_lowest,
        )
    )

    assert selected is first_lowest


def test_minimum_improvement_selector_rejects_an_empty_candidate_set() -> None:
    with pytest.raises(ValueError, match="at least one"):
        MinimumRiskImprovementCandidateSelector[object](0.1).select(())


@pytest.mark.parametrize(
    ("value", "error_type", "message"),
    (
        (0.0, ValueError, "strictly positive"),
        (-0.01, ValueError, r"\[0, 1\]"),
        (1.01, ValueError, r"\[0, 1\]"),
        (float("nan"), ValueError, "finite"),
        (float("inf"), ValueError, "finite"),
        (True, TypeError, "real number"),
    ),
)
def test_minimum_improvement_selector_requires_a_bounded_positive_margin(
    value: object,
    error_type: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error_type, match=message):
        MinimumRiskImprovementCandidateSelector(
            minimum_risk_improvement=value  # type: ignore[arg-type]
        )


def test_online_features_compare_complete_frames_and_ignore_padding() -> None:
    layout = SpeechTokenLayout(
        codebooks=(
            CodebookSpec("semantic", CodebookRole.SEMANTIC, 8, mask_token_id=8),
            CodebookSpec("residual", CodebookRole.RESIDUAL, 8, mask_token_id=8),
        ),
        frame_rate_hz=Fraction(25, 1),
    )
    lattice = CleanSpeechTokenLattice(
        tokens=torch.tensor(
            [
                [[1, 1], [1, 1], [1, 2], [1, 2], [7, 7]],
                [[2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
                [[3, 4], [3, 5], [7, 7], [7, 7], [7, 7]],
            ]
        ),
        valid_positions=torch.tensor(
            [
                [True, True, True, True, False],
                [True, False, False, False, False],
                [True, True, False, False, False],
            ]
        ),
        layout=layout,
    )

    features = extract_sampling_risk_features(lattice)
    wrapped_features = extract_sampling_risk_features(GeneratedSpeechTokenLattice(lattice))

    assert [item.adjacent_repeat_fraction for item in features] == pytest.approx([2 / 3, 0.0, 0.0])
    assert wrapped_features == features


def test_adaptive_policy_requires_a_positive_integer_seed_stride() -> None:
    scorer = AdjacentRepeatRiskScorer()
    retry_policy = RiskThresholdRetryPolicy(risk_threshold=0.5)
    selector = LowestRiskCandidateSelector[str]()

    with pytest.raises(ValueError, match="positive"):
        AdaptiveSamplingPolicy(scorer, retry_policy, selector, seed_stride=0)
    with pytest.raises(TypeError, match="integer"):
        AdaptiveSamplingPolicy(scorer, retry_policy, selector, seed_stride=True)  # type: ignore[arg-type]
