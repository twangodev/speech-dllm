from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest
import torch

from speech_dllm.evaluation.whisper import _load_whisper_model


class LegacyWhisperModel:
    calls: ClassVar[list[dict[str, object]]] = []

    @classmethod
    def from_pretrained(cls, model_directory: Path, **options: object) -> object:
        cls.calls.append({"model_directory": model_directory, **options})
        if "dtype" in options:
            raise TypeError(
                "WhisperForConditionalGeneration.__init__() got an unexpected keyword "
                "argument 'dtype'"
            )
        return object()


def test_whisper_loader_falls_back_to_legacy_torch_dtype_name() -> None:
    LegacyWhisperModel.calls = []
    model_directory = Path("/models/whisper")

    loaded = _load_whisper_model(LegacyWhisperModel, model_directory, torch.float32)

    assert loaded is not None
    assert len(LegacyWhisperModel.calls) == 2
    assert LegacyWhisperModel.calls[0]["dtype"] is torch.float32
    assert LegacyWhisperModel.calls[1]["torch_dtype"] is torch.float32


class BrokenWhisperModel:
    @classmethod
    def from_pretrained(cls, model_directory: Path, **options: object) -> object:
        raise TypeError("unrelated model construction failure")


def test_whisper_loader_does_not_mask_unrelated_type_errors() -> None:
    with pytest.raises(TypeError, match="unrelated model construction failure"):
        _load_whisper_model(BrokenWhisperModel, Path("/models/whisper"), torch.float32)
