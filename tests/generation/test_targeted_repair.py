from __future__ import annotations

import torch

from speech_dllm.domain import TokenPositionMask
from speech_dllm.generation import TargetedRepeatSpanRepairGenerator
from speech_dllm.sampling import (
    AdaptiveSamplingPolicy,
    AdjacentRepeatRiskScorer,
    IdenticalFrameSpan,
    MinimumRiskImprovementCandidateSelector,
    RepeatSpanRepairPlan,
    RiskThresholdRetryPolicy,
    SamplingRiskFeatures,
)


def test_targeted_repair_uses_derived_seed_and_selects_safe_improvement() -> None:
    repaired_seeds: list[int] = []
    generator = TargetedRepeatSpanRepairGenerator[float](_policy())

    result = generator.generate(
        initial_candidate=0.8,
        initial_seed=1986,
        initial_elapsed_seconds=0.1,
        feature_extractor=SamplingRiskFeatures,
        repair_plan_factory=lambda _: _repair_plan(),
        repair_factory=lambda _, seed: repaired_seeds.append(seed) or 0.4,
    )

    assert repaired_seeds == [1_001_989]
    assert result.repair_requested
    assert result.repaired
    assert result.generation.selected_attempt_index == 1
    assert result.selected_attempt.scored_candidate.risk_score == 0.4


def test_targeted_repair_skips_detection_below_the_trigger_threshold() -> None:
    generator = TargetedRepeatSpanRepairGenerator[float](_policy())

    result = generator.generate(
        initial_candidate=0.2,
        initial_seed=7,
        initial_elapsed_seconds=0,
        feature_extractor=SamplingRiskFeatures,
        repair_plan_factory=lambda _: _unexpected_plan_request(),
        repair_factory=lambda *_: 0.1,
    )

    assert not result.repair_requested
    assert not result.repaired
    assert result.repair_plan is None


def test_targeted_repair_stops_when_no_qualifying_span_exists() -> None:
    repair_calls: list[int] = []
    generator = TargetedRepeatSpanRepairGenerator[float](_policy())

    result = generator.generate(
        initial_candidate=0.8,
        initial_seed=7,
        initial_elapsed_seconds=0,
        feature_extractor=SamplingRiskFeatures,
        repair_plan_factory=lambda _: _repair_plan(empty=True),
        repair_factory=lambda _, seed: repair_calls.append(seed) or 0.1,
    )

    assert result.repair_requested
    assert not result.repaired
    assert result.repair_plan is not None and result.repair_plan.is_empty
    assert repair_calls == []


def _policy() -> AdaptiveSamplingPolicy[float]:
    return AdaptiveSamplingPolicy(
        scorer=AdjacentRepeatRiskScorer(),
        retry_policy=RiskThresholdRetryPolicy(risk_threshold=0.5, maximum_retries=1),
        selector=MinimumRiskImprovementCandidateSelector(0.005),
        seed_stride=1_000_003,
    )


def _repair_plan(*, empty: bool = False) -> RepeatSpanRepairPlan:
    frame_positions = torch.tensor([[False, False, False] if empty else [True, True, True]])
    spans = () if empty else (IdenticalFrameSpan(0, 0, 3),)
    return RepeatSpanRepairPlan(
        spans=spans,
        frame_positions=frame_positions,
        token_positions=TokenPositionMask.from_time_mask(frame_positions, 1),
    )


def _unexpected_plan_request() -> RepeatSpanRepairPlan:
    raise AssertionError("repeat-span detection should not run below the risk threshold")
