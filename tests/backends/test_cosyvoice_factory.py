from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from speech_dllm.backends.cosyvoice3.factory import (
    DeltaAdaptationPlan,
    _apply_delta_adaptation,
    _encode_waveforms_with_frontend,
)
from speech_dllm.modeling.local_convolution import TransformerLayerWithLocalConvolution
from speech_dllm.modeling.parameter_adaptation import LoraAdaptation


class FreezeExistingParameters:
    def apply(self, model: nn.Module) -> nn.Module:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        return model


def test_local_convolution_is_attached_after_peft_freezes_existing_parameters() -> None:
    layers = nn.ModuleList([nn.Linear(8, 8)])
    backbone = nn.Module()
    backbone.layers = layers
    plan = DeltaAdaptationPlan(
        lora=cast(LoraAdaptation, FreezeExistingParameters()),
        local_convolution_kernel_size=3,
        local_convolution_dropout=0.0,
    )

    _apply_delta_adaptation(backbone, layers, hidden_size=8, adaptation=plan)

    wrapped = layers[0]
    assert isinstance(wrapped, TransformerLayerWithLocalConvolution)
    assert not wrapped.upstream_layer.weight.requires_grad
    assert all(parameter.requires_grad for parameter in wrapped.local_convolution.parameters())


def test_waveform_encoder_preserves_a_batch_axis_for_whisper(
    monkeypatch: Any,
) -> None:
    observed: dict[str, tuple[int, ...]] = {}

    def log_mel_spectrogram(waveform: torch.Tensor, *, n_mels: int) -> torch.Tensor:
        observed["waveform"] = tuple(waveform.shape)
        return torch.zeros(1, n_mels, 10)

    monkeypatch.setitem(
        sys.modules,
        "whisper",
        SimpleNamespace(log_mel_spectrogram=log_mel_spectrogram),
    )

    class Session:
        @staticmethod
        def get_inputs() -> list[SimpleNamespace]:
            return [SimpleNamespace(name="features"), SimpleNamespace(name="lengths")]

        @staticmethod
        def run(_: object, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert inputs["features"].shape == (1, 128, 10)
            assert inputs["lengths"].tolist() == [10]
            return [np.array([[1, 2, 3]], dtype=np.int64)]

    frontend = SimpleNamespace(speech_tokenizer_session=Session())

    tokens, lengths = _encode_waveforms_with_frontend(
        frontend,
        torch.randn(1, 80),
        torch.tensor([64]),
        16_000,
    )

    assert observed["waveform"] == (1, 64)
    assert tokens.tolist() == [[1, 2, 3]]
    assert lengths.tolist() == [3]
