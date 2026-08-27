"""Backend-neutral orchestration of one risk-triggered targeted repair phase."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Generic, TypeVar

from speech_dllm.generation.adaptive_retry import (
    AdaptiveGenerationAttempt,
    AdaptiveGenerationResult,
    GenerationSeedSequence,
)
from speech_dllm.sampling import (
    AdaptiveSamplingPolicy,
    RepeatSpanRepairPlan,
    RiskScoredCandidate,
    SamplingRiskFeatures,
)

CandidateT = TypeVar("CandidateT")


@dataclass(frozen=True, slots=True)
class TargetedRepeatSpanRepairResult(Generic[CandidateT]):
    """Initial and optional repaired candidates plus the exact remasking plan."""

    generation: AdaptiveGenerationResult[CandidateT]
    repair_requested: bool
    repair_plan: RepeatSpanRepairPlan | None

    def __post_init__(self) -> None:
        if self.generation.retry_count > 1:
            raise ValueError("targeted repeat-span repair supports at most one repair attempt")
        if not self.repair_requested:
            if self.repair_plan is not None or self.generation.retry_count != 0:
                raise ValueError("an unrequested repair cannot have a plan or retry attempt")
            return
        if self.repair_plan is None:
            raise ValueError("a requested repair requires a repeat-span plan")
        expected_retry_count = 0 if self.repair_plan.is_empty else 1
        if self.generation.retry_count != expected_retry_count:
            raise ValueError("repair attempts must agree with the repeat-span plan")

    @property
    def selected_attempt(self) -> AdaptiveGenerationAttempt[CandidateT]:
        return self.generation.selected_attempt

    @property
    def repaired(self) -> bool:
        return self.generation.retry_count == 1


@dataclass(frozen=True, slots=True)
class TargetedRepeatSpanRepairGenerator(Generic[CandidateT]):
    """Repair detected repeat spans once, then select through the configured safety policy."""

    policy: AdaptiveSamplingPolicy[CandidateT]

    def generate(
        self,
        *,
        initial_candidate: CandidateT,
        initial_seed: int,
        initial_elapsed_seconds: float,
        feature_extractor: Callable[[CandidateT], SamplingRiskFeatures],
        repair_plan_factory: Callable[[CandidateT], RepeatSpanRepairPlan],
        repair_factory: Callable[[RepeatSpanRepairPlan, int], CandidateT],
    ) -> TargetedRepeatSpanRepairResult[CandidateT]:
        initial_feature_started = perf_counter()
        initial_scored = RiskScoredCandidate.from_features(
            initial_candidate,
            feature_extractor(initial_candidate),
            self.policy.scorer,
        )
        initial_attempt = AdaptiveGenerationAttempt(
            attempt_index=0,
            seed=initial_seed,
            scored_candidate=initial_scored,
            elapsed_seconds=(initial_elapsed_seconds + perf_counter() - initial_feature_started),
        )
        if not self.policy.retry_policy.should_retry(initial_scored, retries_completed=0):
            return TargetedRepeatSpanRepairResult(
                generation=AdaptiveGenerationResult((initial_attempt,), 0),
                repair_requested=False,
                repair_plan=None,
            )

        repair_plan = repair_plan_factory(initial_candidate)
        if repair_plan.is_empty:
            return TargetedRepeatSpanRepairResult(
                generation=AdaptiveGenerationResult((initial_attempt,), 0),
                repair_requested=True,
                repair_plan=repair_plan,
            )

        repair_seed = GenerationSeedSequence(
            initial_seed,
            self.policy.seed_stride,
        ).seed_for(1)
        repair_started = perf_counter()
        repaired_candidate = repair_factory(repair_plan, repair_seed)
        repaired_scored = RiskScoredCandidate.from_features(
            repaired_candidate,
            feature_extractor(repaired_candidate),
            self.policy.scorer,
        )
        repaired_attempt = AdaptiveGenerationAttempt(
            attempt_index=1,
            seed=repair_seed,
            scored_candidate=repaired_scored,
            elapsed_seconds=perf_counter() - repair_started,
        )
        attempts = (initial_attempt, repaired_attempt)
        selected = self.policy.selector.select(
            tuple(attempt.scored_candidate for attempt in attempts)
        )
        selected_index = next(
            attempt.attempt_index for attempt in attempts if attempt.scored_candidate is selected
        )
        return TargetedRepeatSpanRepairResult(
            generation=AdaptiveGenerationResult(attempts, selected_index),
            repair_requested=True,
            repair_plan=repair_plan,
        )
