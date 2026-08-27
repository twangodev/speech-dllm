from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor

from speech_dllm.backends.cosyvoice3.conditioning import CosyVoice3RenderConditioning
from speech_dllm.backends.cosyvoice3.flow_renderer import (
    MAXIMUM_RENDER_SEED,
    CosyVoice3FlowRenderer,
)
from speech_dllm.backends.cosyvoice3.token_layout import COSYVOICE3_LAYOUT
from speech_dllm.domain import CleanSpeechTokenLattice
from speech_dllm.domain.token_generation_stages import CodecCompleteSpeechTokenLattice


class RandomWaveformModel:
    def __init__(self) -> None:
        self.hift_cache_dict: dict[str, object | None] = {}

    def token2wav(self, **arguments: Any) -> Tensor:
        token = arguments["token"]
        assert isinstance(token, Tensor)
        return torch.rand(8, device=token.device)


class FailingRandomWaveformModel(RandomWaveformModel):
    def token2wav(self, **arguments: Any) -> Tensor:
        torch.rand(8)
        raise RuntimeError("render failed")


def render_inputs(
    device: torch.device | str = "cpu",
) -> tuple[CodecCompleteSpeechTokenLattice, CosyVoice3RenderConditioning]:
    tokens = CodecCompleteSpeechTokenLattice(
        CleanSpeechTokenLattice(
            tokens=torch.tensor([[[1], [2], [3]]], device=device),
            valid_positions=torch.tensor([[True, True, True]], device=device),
            layout=COSYVOICE3_LAYOUT,
        )
    )
    conditioning = CosyVoice3RenderConditioning(
        prompt_speech_tokens=torch.tensor([[4, 5]], device=device),
        prompt_speech_lengths=torch.tensor([2], device=device),
        prompt_features=torch.zeros((1, 2, 80), device=device),
        prompt_feature_lengths=torch.tensor([2], device=device),
        speaker_embeddings=torch.zeros((1, 192), device=device),
    )
    return tokens, conditioning


def test_flow_renderer_is_deterministic_for_an_explicit_seed() -> None:
    renderer = CosyVoice3FlowRenderer(RandomWaveformModel())
    tokens, conditioning = render_inputs()

    first, first_lengths = renderer.render(tokens, conditioning, seed=17)
    second, second_lengths = renderer.render(tokens, conditioning, seed=17)
    different, _ = renderer.render(tokens, conditioning, seed=18)

    assert torch.equal(first, second)
    assert torch.equal(first_lengths, second_lengths)
    assert not torch.equal(first, different)


@pytest.mark.parametrize("seed", (None, 17))
def test_flow_renderer_restores_cpu_rng_state(seed: int | None) -> None:
    renderer = CosyVoice3FlowRenderer(RandomWaveformModel())
    tokens, conditioning = render_inputs()
    torch.manual_seed(1_986)
    state_before = torch.random.get_rng_state().clone()

    renderer.render(tokens, conditioning, seed=seed)

    assert torch.equal(torch.random.get_rng_state(), state_before)


def test_flow_renderer_restores_rng_and_cache_when_native_rendering_fails() -> None:
    native_model = FailingRandomWaveformModel()
    renderer = CosyVoice3FlowRenderer(native_model)
    tokens, conditioning = render_inputs()
    torch.manual_seed(1_986)
    state_before = torch.random.get_rng_state().clone()

    with pytest.raises(RuntimeError, match="render failed"):
        renderer.render(tokens, conditioning, seed=17)

    assert torch.equal(torch.random.get_rng_state(), state_before)
    assert native_model.hift_cache_dict == {}


@pytest.mark.parametrize(
    ("seed", "error_type"),
    (
        (-1, ValueError),
        (MAXIMUM_RENDER_SEED + 1, ValueError),
        (True, TypeError),
        (1.5, TypeError),
    ),
)
def test_flow_renderer_rejects_invalid_render_seeds(
    seed: object,
    error_type: type[Exception],
) -> None:
    renderer = CosyVoice3FlowRenderer(RandomWaveformModel())
    tokens, conditioning = render_inputs()

    with pytest.raises(error_type, match="render seed"):
        renderer.render(tokens, conditioning, seed=seed)  # type: ignore[arg-type]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_flow_renderer_restores_cuda_rng_state() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    renderer = CosyVoice3FlowRenderer(RandomWaveformModel())
    tokens, conditioning = render_inputs(device)
    torch.cuda.manual_seed(1_986)
    state_before = torch.cuda.get_rng_state(device).clone()

    renderer.render(tokens, conditioning, seed=17)

    assert torch.equal(torch.cuda.get_rng_state(device), state_before)
