from __future__ import annotations

import pytest

from speech_dllm.data import speech_token_cache
from speech_dllm.data.speech_token_cache import (
    CodebookFingerprint,
    SpeechTokenLayoutFingerprint,
    TokenCacheEntry,
    TokenCacheFingerprint,
    TokenCacheIntegrityError,
    TokenCacheReader,
    TokenCacheWriter,
)


def _fingerprint() -> TokenCacheFingerprint:
    return TokenCacheFingerprint(
        manifest_sha256="a" * 64,
        backend_name="fixture",
        backend_revision="0123456789abcdef",
        checkpoint_sha256="b" * 64,
        preprocessing={"sample_rate": 24_000},
        layout=SpeechTokenLayoutFingerprint(
            frame_rate_hz=25,
            codebooks=(
                CodebookFingerprint(
                    name="semantic",
                    role="semantic",
                    vocabulary_size=16,
                    mask_token_id=16,
                ),
            ),
        ),
    )


def test_cache_round_trip_and_idempotent_publication(tmp_path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("safetensors")
    fingerprint = _fingerprint()
    writer = TokenCacheWriter(tmp_path, fingerprint, max_tokens_per_shard=3)
    entries = (
        TokenCacheEntry("utterance-a", np.array([[1], [2]], dtype=np.int32)),
        TokenCacheEntry("utterance-b", np.array([[3], [4]], dtype=np.int64)),
    )

    cache_path = writer.publish(entries)
    assert writer.publish(entries) == cache_path

    reader = TokenCacheReader(cache_path, expected_fingerprint=fingerprint)
    assert reader.utterance_ids() == ("utterance-a", "utterance-b")
    np.testing.assert_array_equal(reader.get("utterance-a").tokens, entries[0].tokens)


def test_cache_rejects_out_of_vocabulary_clean_tokens(tmp_path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("safetensors")

    with pytest.raises(ValueError, match="exceed clean vocabulary"):
        TokenCacheWriter(tmp_path, _fingerprint()).publish(
            (TokenCacheEntry("utterance-a", np.array([[16]], dtype=np.int64)),)
        )


def test_cache_detects_tampered_shard(tmp_path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("safetensors")
    cache_path = TokenCacheWriter(tmp_path, _fingerprint()).publish(
        (TokenCacheEntry("utterance-a", np.array([[1]], dtype=np.int64)),)
    )
    shard_path = next(cache_path.glob("*.safetensors"))
    shard_path.write_bytes(shard_path.read_bytes() + b"tampered")

    with pytest.raises(TokenCacheIntegrityError, match="Checksum mismatch"):
        TokenCacheReader(cache_path)


def test_cache_publication_rejects_partial_manifest_coverage(tmp_path) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("safetensors")
    writer = TokenCacheWriter(
        tmp_path,
        _fingerprint(),
        expected_utterance_ids=("utterance-a", "utterance-b"),
    )

    with pytest.raises(TokenCacheIntegrityError, match="coverage mismatch"):
        writer.publish((TokenCacheEntry("utterance-a", np.array([[1]], dtype=np.int64)),))


def test_reader_reuses_loaded_shards_across_utterances(tmp_path, monkeypatch) -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("safetensors")
    cache_path = TokenCacheWriter(tmp_path, _fingerprint()).publish(
        (
            TokenCacheEntry("utterance-a", np.array([[1]], dtype=np.int64)),
            TokenCacheEntry("utterance-b", np.array([[2]], dtype=np.int64)),
        )
    )
    original_loader = speech_token_cache._load_safetensors
    loaded_paths = []

    def counting_loader(path):
        loaded_paths.append(path)
        return original_loader(path)

    monkeypatch.setattr(speech_token_cache, "_load_safetensors", counting_loader)
    reader = TokenCacheReader(cache_path)

    reader.get("utterance-a")
    reader.get("utterance-b")
    reader.get("utterance-a")

    assert len(loaded_paths) == 1
