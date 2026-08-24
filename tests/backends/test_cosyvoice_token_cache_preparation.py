from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile

from speech_dllm.backends.cosyvoice3 import token_cache_preparation as preparation_module
from speech_dllm.backends.cosyvoice3.token_cache_preparation import (
    CosyVoice3TokenCachePreparer,
)
from speech_dllm.data import (
    CodebookFingerprint,
    CorpusManifest,
    ManifestRecord,
    SpeechTokenLayoutFingerprint,
    TokenCacheFingerprint,
    TokenCacheReader,
)
from speech_dllm.data.corpora import LibriTtsAudioLocator


class FakeBatchExtractor:
    def __init__(self) -> None:
        self.batches: list[tuple[str, ...]] = []

    def extract(self, audio_paths: tuple[Path, ...]) -> tuple[np.ndarray, ...]:
        self.batches.append(tuple(path.name for path in audio_paths))
        return tuple(
            np.array([[index + 1], [index + 2]], dtype=np.int64)
            for index, _ in enumerate(audio_paths)
        )


def test_token_cache_preparation_resumes_then_atomically_publishes(tmp_path: Path) -> None:
    corpus_root = tmp_path / "LibriTTS"
    manifest = CorpusManifest((_record("a", corpus_root), _record("b", corpus_root)))
    extractor = FakeBatchExtractor()
    preparer = CosyVoice3TokenCachePreparer(
        manifest=manifest,
        audio_locator=LibriTtsAudioLocator(corpus_root),
        extractor=extractor,
        fingerprint=_fingerprint(manifest),
        cache_root=tmp_path / "cache",
        workspace_root=tmp_path / "staging",
        batch_size=1,
    )

    partial = preparer.prepare(max_utterances=1)
    resumed = preparer.prepare()

    assert not partial.ready
    assert partial.completed == 1
    assert partial.extracted_this_run == 1
    assert resumed.ready
    assert resumed.extracted_this_run == 1
    assert extractor.batches == [("a.wav",), ("b.wav",)]
    assert resumed.cache_directory is not None
    cache = TokenCacheReader(resumed.cache_directory)
    cache.require_exact_coverage(("a", "b"))


def test_token_lengths_use_stride_four_ceiling_division() -> None:
    feature_lengths = np.asarray([4, 5, 3_109], dtype=np.int32)

    token_lengths = preparation_module._token_lengths_for_feature_lengths(feature_lengths)

    assert token_lengths.tolist() == [1, 2, 778]


def test_feature_loading_accepts_long_libritts_utterances(tmp_path: Path) -> None:
    audio_path = tmp_path / "long.wav"
    soundfile.write(audio_path, np.zeros(31 * 16_000, dtype=np.float32), 16_000)

    features = preparation_module._load_whisper_features(audio_path)

    assert features.shape[0] == 128
    assert features.shape[1] > 3_000


def _record(utterance_id: str, corpus_root: Path) -> ManifestRecord:
    path = corpus_root / "train-clean-100" / "speaker" / "chapter" / f"{utterance_id}.wav"
    return ManifestRecord(
        utterance_id=utterance_id,
        audio_uri=LibriTtsAudioLocator(corpus_root).uri_for(path),
        audio_sha256=utterance_id * 64,
        raw_text=f"Raw {utterance_id}",
        normalized_text=f"Normalized {utterance_id}",
        language="en-US",
        speaker_id="speaker",
        dataset="libritts",
        split="train-clean-100",
        sample_rate=24_000,
        duration_seconds=1.0,
        num_samples=24_000,
    )


def _fingerprint(manifest: CorpusManifest) -> TokenCacheFingerprint:
    return TokenCacheFingerprint(
        manifest_sha256=manifest.digest,
        backend_name="cosyvoice3",
        backend_revision="revision",
        checkpoint_sha256="c" * 64,
        layout=SpeechTokenLayoutFingerprint(
            frame_rate_hz=Fraction(25, 1),
            codebooks=(
                CodebookFingerprint(
                    name="semantic",
                    role="semantic",
                    vocabulary_size=6561,
                    mask_token_id=6565,
                ),
            ),
        ),
    )
