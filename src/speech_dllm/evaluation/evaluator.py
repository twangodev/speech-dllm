"""Composable evaluation contracts without model-library dependencies."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

from speech_dllm.evaluation.artifacts import GenerationArtifact


class ArtifactEvaluator(Protocol):
    @property
    def metric_names(self) -> frozenset[str]: ...

    def evaluate(self, artifact: GenerationArtifact) -> Mapping[str, float]: ...


@dataclass(frozen=True, slots=True)
class EvaluationSuite:
    evaluators: tuple[ArtifactEvaluator, ...]

    def __init__(self, evaluators: Iterable[ArtifactEvaluator]) -> None:
        resolved = tuple(evaluators)
        claimed_names: set[str] = set()
        for evaluator in resolved:
            duplicate_names = claimed_names.intersection(evaluator.metric_names)
            if duplicate_names:
                names = ", ".join(sorted(duplicate_names))
                raise ValueError(f"multiple evaluators produce the same metrics: {names}")
            claimed_names.update(evaluator.metric_names)
        object.__setattr__(self, "evaluators", resolved)

    def evaluate(self, artifact: GenerationArtifact) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for evaluator in self.evaluators:
            result = evaluator.evaluate(artifact)
            undeclared = set(result).difference(evaluator.metric_names)
            if undeclared:
                names = ", ".join(sorted(undeclared))
                raise ValueError(f"evaluator returned undeclared metrics: {names}")
            metrics.update(result)
        return metrics
