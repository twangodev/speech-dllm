"""Backend-neutral orchestration of risk-triggered candidate generation."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Generic, TypeVar

from speech_dllm.sampling import (
    AdaptiveSamplingPolicy,
    RiskScoredCandidate,
    SamplingRiskFeatures,
)

CandidateT = TypeVar("CandidateT")
MAXIMUM_GENERATION_SEED = 2**63 - 1


@dataclass(frozen=True, slots=True)
class GenerationSeedSequence:
    """Deterministically derive independent signed-64-bit generation seeds."""

    initial_seed: int
    seed_stride: int

    def __post_init__(self) -> None:
        _require_generation_seed(self.initial_seed)
        _require_non_negative_integer(self.seed_stride, "seed_stride")
        if self.seed_stride == 0:
            raise ValueError("seed_stride must be positive")

    def seed_for(self, attempt_index: int) -> int:
        _require_non_negative_integer(attempt_index, "attempt_index")
        seed = self.initial_seed + attempt_index * self.seed_stride
        if seed > MAXIMUM_GENERATION_SEED:
            raise ValueError("adaptive retry seed exceeds the supported signed 64-bit range")
        return seed


@dataclass(frozen=True, slots=True)
class AdaptiveGenerationAttempt(Generic[CandidateT]):
    """One independently seeded candidate and its inference-only risk evidence."""

    attempt_index: int
    seed: int
    scored_candidate: RiskScoredCandidate[CandidateT]
    elapsed_seconds: float

    def __post_init__(self) -> None:
        _require_non_negative_integer(self.attempt_index, "attempt_index")
        _require_generation_seed(self.seed)
        if not math.isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0:
            raise ValueError("elapsed_seconds must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class AdaptiveGenerationResult(Generic[CandidateT]):
    """Ordered attempts and the policy-selected candidate."""

    attempts: tuple[AdaptiveGenerationAttempt[CandidateT], ...]
    selected_attempt_index: int

    def __post_init__(self) -> None:
        if not self.attempts:
            raise ValueError("adaptive generation requires at least one attempt")
        expected_indices = tuple(range(len(self.attempts)))
        observed_indices = tuple(attempt.attempt_index for attempt in self.attempts)
        if observed_indices != expected_indices:
            raise ValueError("adaptive attempts must have contiguous zero-based indices")
        _require_non_negative_integer(self.selected_attempt_index, "selected_attempt_index")
        if self.selected_attempt_index >= len(self.attempts):
            raise ValueError("selected_attempt_index does not identify an attempt")

    @property
    def selected_attempt(self) -> AdaptiveGenerationAttempt[CandidateT]:
        return self.attempts[self.selected_attempt_index]

    @property
    def retry_count(self) -> int:
        return len(self.attempts) - 1


@dataclass(frozen=True, slots=True)
class AdaptiveCandidateGenerator(Generic[CandidateT]):
    """Generate candidates until the configured policy accepts one or spends its budget."""

    policy: AdaptiveSamplingPolicy[CandidateT]

    def generate(
        self,
        *,
        initial_seed: int,
        candidate_factory: Callable[[int], CandidateT],
        feature_extractor: Callable[[CandidateT], SamplingRiskFeatures],
    ) -> AdaptiveGenerationResult[CandidateT]:
        _require_generation_seed(initial_seed)
        attempts: list[AdaptiveGenerationAttempt[CandidateT]] = []
        seeds = GenerationSeedSequence(initial_seed, self.policy.seed_stride)

        while True:
            attempt_index = len(attempts)
            attempt_seed = seeds.seed_for(attempt_index)
            attempt_started = perf_counter()
            candidate = candidate_factory(attempt_seed)
            features = feature_extractor(candidate)
            scored_candidate = RiskScoredCandidate.from_features(
                candidate,
                features,
                self.policy.scorer,
            )
            attempt = AdaptiveGenerationAttempt(
                attempt_index=attempt_index,
                seed=attempt_seed,
                scored_candidate=scored_candidate,
                elapsed_seconds=perf_counter() - attempt_started,
            )
            attempts.append(attempt)

            selected = self.policy.selector.select(
                tuple(item.scored_candidate for item in attempts)
            )
            selected_attempt_index = next(
                item.attempt_index for item in attempts if item.scored_candidate is selected
            )
            if not self.policy.retry_policy.should_retry(
                selected,
                retries_completed=attempt_index,
            ):
                return AdaptiveGenerationResult(
                    attempts=tuple(attempts),
                    selected_attempt_index=selected_attempt_index,
                )


def _require_generation_seed(value: object) -> None:
    _require_non_negative_integer(value, "seed")
    if isinstance(value, int) and value > MAXIMUM_GENERATION_SEED:
        raise ValueError("seed exceeds the supported signed 64-bit range")


def _require_non_negative_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
