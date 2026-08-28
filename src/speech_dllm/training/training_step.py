"""The complete masked-denoising operation for one training batch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Generic, TypeVar

import torch
from torch import Generator, Tensor, device

from speech_dllm.contracts.corruption_process import CorruptionProcess
from speech_dllm.contracts.denoising_objective import DenoisingObjective
from speech_dllm.contracts.noise_level_distribution import NoiseLevelDistribution
from speech_dllm.contracts.speech_denoiser import SpeechDenoiser
from speech_dllm.domain.denoising import DenoisingProblem

ConditioningT = TypeVar("ConditioningT")


@dataclass(frozen=True, slots=True)
class TrainingStepResult:
    loss: Tensor
    metrics: Mapping[str, float]
    example_count: int
    selected_token_count: int

    def __post_init__(self) -> None:
        if self.example_count <= 0:
            raise ValueError("example_count must be positive")
        if self.selected_token_count < 0:
            raise ValueError("selected_token_count cannot be negative")


@dataclass(frozen=True, slots=True)
class MaskedDenoisingTrainingStep(Generic[ConditioningT]):
    """Compose timestep sampling, corruption, denoising, and masked loss."""

    noise_level_distribution: NoiseLevelDistribution
    corruption_process: CorruptionProcess[ConditioningT]
    denoiser: SpeechDenoiser[ConditioningT]
    objective: DenoisingObjective
    device: device | str
    generator: Generator | None = field(default=None, repr=False)

    def __call__(self, problem: DenoisingProblem[ConditioningT]) -> TrainingStepResult:
        batch_size = int(problem.clean_tokens.tokens.shape[0])
        noise_levels = self.noise_level_distribution.sample(
            batch_size,
            device=self.device,
            generator=self.generator,
        )
        state = self.corruption_process.corrupt(
            problem,
            noise_levels,
            generator=self.generator,
        )
        prediction = self.denoiser.predict_clean_tokens(state, problem.conditioning)
        denoising_loss = self.objective.compute_loss(
            prediction,
            problem.clean_tokens,
            state.noisy_tokens.unknown_position_mask,
            state.noise_levels,
        )

        metrics = {
            "loss": _as_float(denoising_loss.loss),
            "loss/mean_per_target_token": _as_float(denoising_loss.mean_loss_per_target_token),
            "selected_tokens": float(denoising_loss.selected_token_count),
        }
        for index, codebook_loss in enumerate(denoising_loss.per_codebook_loss):
            metrics[f"loss/codebook_{index}"] = _as_float(codebook_loss)
        for diagnostic in getattr(denoising_loss, "diagnostics", ()):
            metrics[f"objective/{diagnostic.name}"] = _as_float(diagnostic.value)
        group_indices = getattr(state, "corruption_group_indices", None)
        group_names = getattr(state, "corruption_group_names", ())
        if group_indices is not None:
            selected_tokens_per_example = state.noisy_tokens.unknown_position_mask.count()
            for group_index, group_name in enumerate(group_names):
                selected_examples = group_indices == group_index
                group_example_count = int(selected_examples.sum().item())
                metrics[f"corruption/{group_name}/example_count"] = float(group_example_count)
                metrics[f"corruption/{group_name}/example_fraction"] = (
                    group_example_count / batch_size
                )
                if group_example_count == 0:
                    continue
                metrics[f"corruption/{group_name}/loss_per_target_token"] = _as_float(
                    denoising_loss.loss_per_target_token_per_example[selected_examples].mean()
                )
                metrics[f"corruption/{group_name}/mean_noise_level"] = _as_float(
                    state.noise_levels[selected_examples].mean()
                )
                metrics[f"corruption/{group_name}/mean_selected_tokens"] = _as_float(
                    selected_tokens_per_example[selected_examples].to(torch.float32).mean()
                )
        return TrainingStepResult(
            loss=denoising_loss.loss,
            metrics=metrics,
            example_count=batch_size,
            selected_token_count=int(denoising_loss.selected_token_count),
        )


def _as_float(value: Tensor) -> float:
    return float(value.detach().item())
