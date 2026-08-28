from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from speech_dllm.diffusion import (
    AbsorbingMaskCorruption,
    MaskedCleanTokenCrossEntropy,
    SemanticTransitionLossWeighting,
    SemanticTransitionWeightedMaskedCleanTokenCrossEntropy,
)
from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CleanTokenDistribution,
    CodebookRole,
    CodebookSpec,
    DenoisingProblem,
    DenoisingState,
    SpeechTokenLayout,
    TokenPositionMask,
)
from speech_dllm.training.training_step import MaskedDenoisingTrainingStep


class Scalar:
    def __init__(self, value: float) -> None:
        self.value = value

    def detach(self) -> Scalar:
        return self

    def item(self) -> float:
        return self.value


class NoiseLevels:
    def sample(self, batch_size: int, *, device: str, generator: object) -> str:
        assert batch_size == 2
        assert device == "cuda"
        return "noise-levels"


class Corruption:
    def corrupt(self, problem: object, noise_levels: str, *, generator: object) -> object:
        assert noise_levels == "noise-levels"
        return SimpleNamespace(
            noisy_tokens=SimpleNamespace(unknown_position_mask="unknowns"),
            noise_levels=noise_levels,
        )


class Denoiser:
    def predict_clean_tokens(self, state: object, conditioning: object) -> str:
        assert conditioning == "conditioning"
        return "prediction"


class Objective:
    def compute_loss(
        self,
        prediction: str,
        target: object,
        prediction_positions: str,
        noise_levels: str,
    ) -> object:
        assert (prediction, prediction_positions, noise_levels) == (
            "prediction",
            "unknowns",
            "noise-levels",
        )
        return SimpleNamespace(
            loss=Scalar(1.25),
            mean_loss_per_target_token=Scalar(0.75),
            selected_token_count=7,
            per_codebook_loss=(Scalar(1.25),),
        )


@dataclass
class ShapeOnlyTokens:
    shape: tuple[int, int, int] = (2, 8, 1)


def test_masked_training_step_composes_the_core_contracts() -> None:
    step = MaskedDenoisingTrainingStep(
        noise_level_distribution=NoiseLevels(),
        corruption_process=Corruption(),
        denoiser=Denoiser(),
        objective=Objective(),
        device="cuda",
        generator=None,
    )
    problem = SimpleNamespace(
        clean_tokens=SimpleNamespace(tokens=ShapeOnlyTokens()),
        conditioning="conditioning",
    )

    result = step(problem)

    assert result.loss.item() == 1.25
    assert result.example_count == 2
    assert result.selected_token_count == 7
    assert result.metrics == {
        "loss": 1.25,
        "loss/mean_per_target_token": 0.75,
        "selected_tokens": 7.0,
        "loss/codebook_0": 1.25,
    }


class MaximumNoiseLevels:
    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        del generator
        return torch.ones(batch_size, device=device)


class UniformTokenDenoiser:
    def predict_clean_tokens(
        self,
        state: DenoisingState,
        conditioning: None,
    ) -> CleanTokenDistribution:
        del conditioning
        noisy_tokens = state.noisy_tokens
        batch, time, _ = noisy_tokens.tokens.shape
        logits = torch.zeros(batch, time, 4, requires_grad=True)
        return CleanTokenDistribution(logits=(logits,), layout=noisy_tokens.layout)


def test_masked_training_step_integrates_with_the_real_diffusion_core() -> None:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 4, 4),),
        frame_rate_hz=Fraction(25),
    )
    clean_tokens = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[0], [1], [2]], [[3], [2], [1]]]),
        valid_positions=torch.ones((2, 3), dtype=torch.bool),
        layout=layout,
    )
    problem = DenoisingProblem(
        clean_tokens=clean_tokens,
        conditioning=None,
        corruptible_positions=clean_tokens.valid_token_positions,
        fixed_positions=TokenPositionMask(torch.zeros((2, 3, 1), dtype=torch.bool)),
    )
    step = MaskedDenoisingTrainingStep(
        noise_level_distribution=MaximumNoiseLevels(),
        corruption_process=AbsorbingMaskCorruption(),
        denoiser=UniformTokenDenoiser(),
        objective=MaskedCleanTokenCrossEntropy(),
        device="cpu",
    )

    result = step(problem)

    assert result.loss.requires_grad
    assert result.example_count == 2
    assert result.selected_token_count == 6
    assert result.metrics["loss"] > 0
    assert result.metrics["loss/mean_per_target_token"] == pytest.approx(
        torch.log(torch.tensor(4)).item()
    )
    assert result.metrics["corruption/independent_token/example_count"] == 2
    assert result.metrics["corruption/independent_token/example_fraction"] == 1
    assert result.metrics["corruption/independent_token/loss_per_target_token"] == pytest.approx(
        torch.log(torch.tensor(4)).item()
    )
    assert result.metrics["corruption/independent_token/mean_noise_level"] == 1
    assert result.metrics["corruption/independent_token/mean_selected_tokens"] == 3


def test_training_step_exposes_objective_diagnostics() -> None:
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 4, 4),),
        frame_rate_hz=Fraction(25),
    )
    clean_tokens = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[0], [0], [1]], [[2], [2], [3]]]),
        valid_positions=torch.ones((2, 3), dtype=torch.bool),
        layout=layout,
    )
    problem = DenoisingProblem(
        clean_tokens=clean_tokens,
        conditioning=None,
        corruptible_positions=clean_tokens.valid_token_positions,
        fixed_positions=TokenPositionMask(torch.zeros((2, 3, 1), dtype=torch.bool)),
    )
    step = MaskedDenoisingTrainingStep(
        noise_level_distribution=MaximumNoiseLevels(),
        corruption_process=AbsorbingMaskCorruption(),
        denoiser=UniformTokenDenoiser(),
        objective=SemanticTransitionWeightedMaskedCleanTokenCrossEntropy(
            transition_weighting=SemanticTransitionLossWeighting(transition_multiplier=2)
        ),
        device="cpu",
    )

    result = step(problem)

    assert result.metrics["objective/semantic_transition/selected_fraction"] == pytest.approx(1 / 3)
    assert result.metrics["objective/semantic_transition/mean_cross_entropy"] == pytest.approx(
        torch.log(torch.tensor(4)).item()
    )
