"""Durable, resumable staging for expensive speech-token extraction."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from speech_dllm.data.speech_token_cache import (
    IntegerTokenArray,
    TokenCacheEntry,
    TokenCacheFingerprint,
    TokenCacheIntegrityError,
)


class TokenExtractionWorkspace:
    """Checkpoint per-utterance extraction before publishing an immutable cache.

    The workspace is intentionally mutable and resumable. It becomes a training
    input only after ``TokenCacheWriter`` validates and atomically publishes it.
    """

    def __init__(self, path: str | Path, fingerprint: TokenCacheFingerprint) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fingerprint = fingerprint
        self._connection = sqlite3.connect(self.path)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA synchronous=FULL")
        self._initialize_schema()
        self._bind_fingerprint()

    def __enter__(self) -> TokenExtractionWorkspace:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    @property
    def completed_count(self) -> int:
        row = self._connection.execute("SELECT COUNT(*) FROM token_entries").fetchone()
        if row is None:
            raise TokenCacheIntegrityError("Token extraction workspace has no count row")
        return int(row[0])

    def completed_utterance_ids(self) -> frozenset[str]:
        rows = self._connection.execute("SELECT utterance_id FROM token_entries")
        return frozenset(str(row[0]) for row in rows)

    def store(self, entries: Iterable[TokenCacheEntry]) -> int:
        """Durably add a batch, rejecting conflicting results on resume."""

        inserted = 0
        with self._connection:
            for entry in entries:
                tokens = _normalized_tokens(entry.tokens, entry.utterance_id)
                token_digest = hashlib.sha256(tokens.tobytes()).hexdigest()
                existing = self._connection.execute(
                    "SELECT token_sha256 FROM token_entries WHERE utterance_id = ?",
                    (entry.utterance_id,),
                ).fetchone()
                if existing is not None:
                    if str(existing[0]) != token_digest:
                        raise TokenCacheIntegrityError(
                            f"Resumed extraction disagrees for {entry.utterance_id}"
                        )
                    continue
                self._connection.execute(
                    """
                    INSERT INTO token_entries (
                        utterance_id, frame_count, codebook_count, token_sha256, tokens
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        entry.utterance_id,
                        int(tokens.shape[0]),
                        int(tokens.shape[1]),
                        token_digest,
                        sqlite3.Binary(tokens.tobytes()),
                    ),
                )
                inserted += 1
        return inserted

    def entries(self) -> Iterator[TokenCacheEntry]:
        rows = self._connection.execute(
            """
            SELECT utterance_id, frame_count, codebook_count, token_sha256, tokens
            FROM token_entries
            ORDER BY utterance_id
            """
        )
        for utterance_id, frame_count, codebook_count, expected_digest, blob in rows:
            tokens = np.frombuffer(blob, dtype=np.int64).reshape(frame_count, codebook_count)
            actual_digest = hashlib.sha256(tokens.tobytes()).hexdigest()
            if actual_digest != expected_digest:
                raise TokenCacheIntegrityError(f"Staged token checksum mismatch for {utterance_id}")
            yield TokenCacheEntry(str(utterance_id), tokens.copy())

    def _initialize_schema(self) -> None:
        with self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS workspace_metadata (
                    name TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                ) WITHOUT ROWID
                """
            )
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS token_entries (
                    utterance_id TEXT PRIMARY KEY,
                    frame_count INTEGER NOT NULL CHECK (frame_count > 0),
                    codebook_count INTEGER NOT NULL CHECK (codebook_count > 0),
                    token_sha256 TEXT NOT NULL,
                    tokens BLOB NOT NULL
                ) WITHOUT ROWID
                """
            )

    def _bind_fingerprint(self) -> None:
        encoded = self.fingerprint.model_dump_json()
        row = self._connection.execute(
            "SELECT value FROM workspace_metadata WHERE name = 'fingerprint'"
        ).fetchone()
        if row is None:
            with self._connection:
                self._connection.execute(
                    "INSERT INTO workspace_metadata (name, value) VALUES ('fingerprint', ?)",
                    (encoded,),
                )
            return
        existing = TokenCacheFingerprint.model_validate_json(str(row[0]))
        if existing != self.fingerprint:
            raise TokenCacheIntegrityError(
                "Token extraction workspace belongs to a different fingerprint"
            )


def _normalized_tokens(tokens: IntegerTokenArray, utterance_id: str) -> IntegerTokenArray:
    array = np.asarray(tokens)
    if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
        raise ValueError(
            f"Staged tokens for {utterance_id} must have non-empty [time, codebook] shape"
        )
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"Staged tokens for {utterance_id} must use an integer dtype")
    return np.ascontiguousarray(array, dtype=np.int64)
