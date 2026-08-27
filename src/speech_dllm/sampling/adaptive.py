"""Backend-neutral policies for retrying and selecting risk-scored samples."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

import torch

from speech_dllm.domain import CleanSpeechTokenLattice, GeneratedSpeechTokenLattice

CandidateT = TypeVar("CandidateT")


@dataclass(frozen=True, slots=True)
class SamplingRiskFeatures:
    """Normalized observations used to judge one completed sampling candidate."""

    adjacent_repeat_fraction: float

    def __post_init__(self) -> None:
        _require_unit_interval(self.adjacent_repeat_fraction, "adjacent_repeat_fraction")


def extract_sampling_risk_features(
    candidate: CleanSpeechTokenLattice | GeneratedSpeechTokenLattice,
) -> tuple[SamplingRiskFeatures, ...]:
    """Measure adjacent equal complete-codebook frames for every batch item."""

    lattice = candidate.lattice if isinstance(candidate, GeneratedSpeechTokenLattice) else candidate

    adjacent_valid = lattice.valid_positions[:, :-1] & lattice.valid_positions[:, 1:]
    adjacent_equal = torch.all(lattice.tokens[:, :-1] == lattice.tokens[:, 1:], dim=-1)
    adjacent_counts = adjacent_valid.sum(dim=1)
    repeat_counts = (adjacent_valid & adjacent_equal).sum(dim=1)
    repeat_fractions = repeat_counts / adjacent_counts.clamp_min(1)
    return tuple(
        SamplingRiskFeatures(adjacent_repeat_fraction=float(fraction))
        for fraction in repeat_fractions.detach().cpu().tolist()
    )


class CandidateRiskScorer(Protocol):
    """Reduce candidate observations to a normalized risk score."""

    def score(self, features: SamplingRiskFeatures) -> float: ...


class RetryPolicy(Protocol[CandidateT]):
    """Decide whether another candidate is worth its generation cost."""

    def should_retry(
        self,
        candidate: RiskScoredCandidate[CandidateT],
        *,
        retries_completed: int,
    ) -> bool: ...


class CandidateSelector(Protocol[CandidateT]):
    """Choose one result from an ordered set of scored candidates."""

    def select(
        self,
        candidates: Sequence[RiskScoredCandidate[CandidateT]],
    ) -> RiskScoredCandidate[CandidateT]: ...


@dataclass(frozen=True, slots=True)
class AdjacentRepeatRiskScorer:
    """Treat the fraction of equal adjacent tokens as the candidate risk."""

    def score(self, features: SamplingRiskFeatures) -> float:
        return features.adjacent_repeat_fraction


@dataclass(frozen=True, slots=True)
class RiskScoredCandidate(Generic[CandidateT]):
    """Pair an arbitrary sampling result with its observations and normalized risk."""

    candidate: CandidateT
    features: SamplingRiskFeatures
    risk_score: float

    def __post_init__(self) -> None:
        _require_unit_interval(self.risk_score, "risk_score")

    @classmethod
    def from_features(
        cls,
        candidate: CandidateT,
        features: SamplingRiskFeatures,
        scorer: CandidateRiskScorer,
    ) -> RiskScoredCandidate[CandidateT]:
        return cls(candidate=candidate, features=features, risk_score=scorer.score(features))


@dataclass(frozen=True, slots=True)
class RiskThresholdRetryPolicy:
    """Retry candidates above a risk threshold while retry budget remains."""

    risk_threshold: float
    maximum_retries: int = 1

    def __post_init__(self) -> None:
        _require_unit_interval(self.risk_threshold, "risk_threshold")
        _require_non_negative_integer(self.maximum_retries, "maximum_retries")

    def should_retry(
        self,
        candidate: RiskScoredCandidate[CandidateT],
        *,
        retries_completed: int,
    ) -> bool:
        _require_non_negative_integer(retries_completed, "retries_completed")
        return (
            candidate.risk_score >= self.risk_threshold and retries_completed < self.maximum_retries
        )


@dataclass(frozen=True, slots=True)
class LowestRiskCandidateSelector(Generic[CandidateT]):
    """Select minimum risk, preserving generation order when scores tie."""

    def select(
        self,
        candidates: Sequence[RiskScoredCandidate[CandidateT]],
    ) -> RiskScoredCandidate[CandidateT]:
        if not candidates:
            raise ValueError("at least one risk-scored candidate is required")

        lowest_risk = candidates[0]
        for candidate in candidates[1:]:
            if candidate.risk_score < lowest_risk.risk_score:
                lowest_risk = candidate
        return lowest_risk


@dataclass(frozen=True, slots=True)
class MinimumRiskImprovementCandidateSelector(Generic[CandidateT]):
    """Keep the initial candidate unless the lowest risk improves by a safe margin."""

    minimum_risk_improvement: float

    def __post_init__(self) -> None:
        _require_unit_interval(self.minimum_risk_improvement, "minimum_risk_improvement")
        if self.minimum_risk_improvement == 0:
            raise ValueError("minimum_risk_improvement must be strictly positive")

    def select(
        self,
        candidates: Sequence[RiskScoredCandidate[CandidateT]],
    ) -> RiskScoredCandidate[CandidateT]:
        if not candidates:
            raise ValueError("at least one risk-scored candidate is required")

        initial_candidate = candidates[0]
        lowest_risk_candidate = LowestRiskCandidateSelector[CandidateT]().select(candidates)
        risk_improvement = initial_candidate.risk_score - lowest_risk_candidate.risk_score
        if risk_improvement >= self.minimum_risk_improvement or math.isclose(
            risk_improvement,
            self.minimum_risk_improvement,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            return lowest_risk_candidate
        return initial_candidate


@dataclass(frozen=True, slots=True)
class AdaptiveSamplingPolicy(Generic[CandidateT]):
    """Executable adaptive-sampling policies plus deterministic retry seed spacing."""

    scorer: CandidateRiskScorer
    retry_policy: RetryPolicy[CandidateT]
    selector: CandidateSelector[CandidateT]
    seed_stride: int

    def __post_init__(self) -> None:
        _require_positive_integer(self.seed_stride, "seed_stride")


def _require_unit_interval(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")


def _require_non_negative_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _require_positive_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
