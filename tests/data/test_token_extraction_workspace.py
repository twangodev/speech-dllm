from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from speech_dllm.data.speech_token_cache import (
    CodebookFingerprint,
    SpeechTokenLayoutFingerprint,
    TokenCacheEntry,
    TokenCacheFingerprint,
    TokenCacheIntegrityError,
)
from speech_dllm.data.token_extraction_workspace import TokenExtractionWorkspace


def test_workspace_resumes_identical_entries_and_streams_in_stable_order(tmp_path: Path) -> None:
    path = tmp_path / "tokens.sqlite3"
    with TokenExtractionWorkspace(path, _fingerprint()) as workspace:
        assert workspace.store((_entry("b", 2), _entry("a", 1))) == 2
        assert workspace.completed_count == 2

    with TokenExtractionWorkspace(path, _fingerprint()) as resumed:
        assert resumed.store((_entry("a", 1),)) == 0
        assert resumed.completed_utterance_ids() == frozenset({"a", "b"})
        assert [entry.utterance_id for entry in resumed.entries()] == ["a", "b"]


def test_workspace_rejects_fingerprint_and_token_conflicts(tmp_path: Path) -> None:
    path = tmp_path / "tokens.sqlite3"
    with TokenExtractionWorkspace(path, _fingerprint()) as workspace:
        workspace.store((_entry("a", 1),))
        with pytest.raises(TokenCacheIntegrityError, match="disagrees"):
            workspace.store((_entry("a", 2),))

    with pytest.raises(TokenCacheIntegrityError, match="different fingerprint"):
        TokenExtractionWorkspace(path, _fingerprint(checkpoint="d" * 64))


def _entry(utterance_id: str, token: int) -> TokenCacheEntry:
    return TokenCacheEntry(utterance_id, np.array([[token]], dtype=np.int64))


def _fingerprint(*, checkpoint: str = "c" * 64) -> TokenCacheFingerprint:
    return TokenCacheFingerprint(
        manifest_sha256="a" * 64,
        backend_name="fixture",
        backend_revision="revision",
        checkpoint_sha256=checkpoint,
        layout=SpeechTokenLayoutFingerprint(
            frame_rate_hz=Fraction(25, 1),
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
