from __future__ import annotations

import sys

import pytest

from speech_dllm.backends.cosyvoice3 import whisper_compatibility


def test_whisper_compatibility_installs_only_the_required_surface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "whisper", raising=False)
    monkeypatch.delitem(sys.modules, "whisper.tokenizer", raising=False)
    monkeypatch.setattr(whisper_compatibility.importlib.util, "find_spec", lambda name: None)

    whisper_compatibility.install_whisper_compatibility()

    assert sys.modules["whisper"].log_mel_spectrogram is not None
    assert sys.modules["whisper.tokenizer"].Tokenizer is not None
