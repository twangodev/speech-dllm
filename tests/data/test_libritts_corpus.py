from __future__ import annotations

import wave
from pathlib import Path

import pytest

from speech_dllm.data.corpora import LibriTtsAudioLocator, LibriTtsCorpus


def test_libritts_corpus_builds_portable_deterministic_records(tmp_path: Path) -> None:
    corpus_root = tmp_path / "LibriTTS"
    audio_path = corpus_root / "train-clean-100" / "19" / "198" / "19_198_000001_000001.wav"
    _write_utterance(audio_path)
    (corpus_root / "train-clean-100" / ".complete").touch()

    manifest = LibriTtsCorpus(corpus_root).build_manifest(("train-clean-100",))

    assert len(manifest) == 1
    record = manifest[0]
    assert record.utterance_id == "19_198_000001_000001"
    assert record.audio_uri == "libritts://train-clean-100/19/198/19_198_000001_000001.wav"
    assert record.raw_text == "Original words."
    assert record.normalized_text == "Normalized words."
    assert record.speaker_id == "19"
    assert record.sample_rate == 24_000
    assert record.num_samples == 2_400
    assert record.duration_seconds == 0.1
    assert LibriTtsAudioLocator(corpus_root).resolve(record.audio_uri) == audio_path


def test_libritts_corpus_rejects_incomplete_splits(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="absent or incomplete"):
        LibriTtsCorpus(tmp_path / "LibriTTS").build_manifest(("train-clean-100",))


def test_libritts_audio_locator_rejects_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        LibriTtsAudioLocator(tmp_path).resolve("libritts://train-clean-100/../../secret.wav")


def _write_utterance(audio_path: Path) -> None:
    audio_path.parent.mkdir(parents=True)
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24_000)
        audio.writeframes(b"\0\0" * 2_400)
    audio_path.with_suffix(".original.txt").write_text("Original words.\n", encoding="utf-8")
    audio_path.with_suffix(".normalized.txt").write_text("Normalized words.\n", encoding="utf-8")
