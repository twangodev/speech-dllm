"""The tiny OpenAI Whisper surface used by CosyVoice3 on modern PyTorch."""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType
from typing import Any

from speech_dllm.backends.cosyvoice3.audio_features import whisper_log_mel_spectrogram


class LegacyWhisperTokenizerUnavailable:
    """Guard against accidentally selecting CosyVoice1's legacy tokenizer path."""

    def __init__(self, *_: Any, **__: Any) -> None:
        raise RuntimeError(
            "The lightweight Whisper compatibility module supports CosyVoice3 only; "
            "install openai-whisper for the legacy CosyVoice1 tokenizer"
        )


class _WhisperTokenizerModule(ModuleType):
    Tokenizer: type[LegacyWhisperTokenizerUnavailable]

    def __init__(self) -> None:
        super().__init__("whisper.tokenizer")
        self.Tokenizer = LegacyWhisperTokenizerUnavailable


class _WhisperModule(ModuleType):
    log_mel_spectrogram: Any
    tokenizer: _WhisperTokenizerModule

    def __init__(self, tokenizer: _WhisperTokenizerModule) -> None:
        super().__init__("whisper")
        self.log_mel_spectrogram = whisper_log_mel_spectrogram
        self.tokenizer = tokenizer


def install_whisper_compatibility() -> None:
    """Provide CosyVoice3's required imports without Whisper's stale Triton pin."""

    if "whisper" in sys.modules or importlib.util.find_spec("whisper") is not None:
        return
    tokenizer_module = _WhisperTokenizerModule()
    whisper_module = _WhisperModule(tokenizer_module)
    sys.modules["whisper"] = whisper_module
    sys.modules["whisper.tokenizer"] = tokenizer_module
