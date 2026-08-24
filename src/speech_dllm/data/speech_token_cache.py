"""Content-addressed, atomically published speech-token caches."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)

TOKEN_CACHE_SCHEMA_VERSION = 1
NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
IntegerTokenArray = npt.NDArray[np.integer[Any]]


class TokenCacheIntegrityError(ValueError):
    """Raised when a cache is partial, corrupt, or addressed by the wrong inputs."""


class CodebookFingerprint(BaseModel):
    """The token-ID domain for one ordered channel of a codec frame."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: NonEmptyString
    role: Literal["semantic", "residual", "acoustic", "other"]
    vocabulary_size: int = Field(gt=0)
    mask_token_id: int = Field(ge=0)
    eos_token_id: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def special_tokens_do_not_overlap_clean_vocabulary(self) -> CodebookFingerprint:
        if self.mask_token_id < self.vocabulary_size:
            raise ValueError("mask_token_id must be outside the clean-token vocabulary")
        if self.eos_token_id is not None and self.eos_token_id >= self.vocabulary_size:
            raise ValueError("eos_token_id must be a valid clean-token ID")
        return self


class SpeechTokenLayoutFingerprint(BaseModel):
    """Everything needed to interpret the `[time, codebook]` cache tensors."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    frame_rate_hz: Fraction = Field(gt=0)
    codebooks: tuple[CodebookFingerprint, ...] = Field(min_length=1)

    @field_validator("codebooks")
    @classmethod
    def require_unique_codebook_names(
        cls,
        codebooks: tuple[CodebookFingerprint, ...],
    ) -> tuple[CodebookFingerprint, ...]:
        names = [codebook.name for codebook in codebooks]
        if len(names) != len(set(names)):
            raise ValueError("codebook names must be unique")
        return codebooks


class TokenCacheFingerprint(BaseModel):
    """Inputs whose equality guarantees identical interpretation of cached tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = TOKEN_CACHE_SCHEMA_VERSION
    manifest_sha256: Sha256
    backend_name: NonEmptyString
    backend_revision: NonEmptyString
    checkpoint_sha256: Sha256
    preprocessing: Mapping[str, JsonValue] = Field(default_factory=dict)
    layout: SpeechTokenLayoutFingerprint

    @property
    def digest(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True, slots=True)
class TokenCacheEntry:
    """One clean, unpadded token lattice to publish."""

    utterance_id: str
    tokens: IntegerTokenArray


@dataclass(frozen=True, slots=True)
class CachedTokenSequence:
    """One clean token lattice reconstructed from a cache shard."""

    utterance_id: str
    tokens: IntegerTokenArray


class _TokenIndexRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    utterance_id: NonEmptyString
    shard: NonEmptyString
    offset: int = Field(ge=0)
    token_count: int = Field(gt=0)
    frame_count: int = Field(gt=0)
    codebook_count: int = Field(gt=0)
    token_sha256: Sha256


class TokenCacheWriter:
    """Stream token sequences into immutable shards and publish them as one unit."""

    def __init__(
        self,
        cache_root: str | Path,
        fingerprint: TokenCacheFingerprint,
        *,
        expected_utterance_ids: Iterable[str] | None = None,
        max_tokens_per_shard: int = 16_000_000,
    ) -> None:
        if max_tokens_per_shard <= 0:
            raise ValueError("max_tokens_per_shard must be positive")
        self.cache_root = Path(cache_root)
        self.fingerprint = fingerprint
        self.expected_utterance_ids = (
            frozenset(expected_utterance_ids) if expected_utterance_ids is not None else None
        )
        self.max_tokens_per_shard = max_tokens_per_shard

    @property
    def cache_path(self) -> Path:
        return self.cache_root / self.fingerprint.digest

    def publish(self, entries: Iterable[TokenCacheEntry]) -> Path:
        """Write all artifacts off to the side, validate, then atomically rename."""

        destination = self.cache_path
        self.cache_root.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            existing = TokenCacheReader(destination, expected_fingerprint=self.fingerprint)
            if self.expected_utterance_ids is not None:
                existing.require_exact_coverage(self.expected_utterance_ids)
            return destination

        temporary_path = Path(
            tempfile.mkdtemp(
                prefix=f".{self.fingerprint.digest}.",
                dir=self.cache_root,
            )
        )
        try:
            fingerprint_path = temporary_path / "fingerprint.json"
            _write_canonical_json(fingerprint_path, self.fingerprint.model_dump(mode="json"))

            index_records: list[_TokenIndexRecord] = []
            seen_utterance_ids: set[str] = set()
            shard_entries: list[tuple[str, IntegerTokenArray, str]] = []
            shard_token_count = 0
            shard_number = 0
            shard_hashes: dict[str, str] = {}

            def flush_shard() -> None:
                nonlocal shard_entries, shard_number, shard_token_count
                if not shard_entries:
                    return
                shard_name = f"tokens-{shard_number:05d}.safetensors"
                shard_path = temporary_path / shard_name
                flat_tokens = np.concatenate(
                    [tokens.reshape(-1) for _, tokens, _ in shard_entries]
                ).astype(np.int64, copy=False)
                _save_safetensors(shard_path, flat_tokens)

                offset = 0
                for utterance_id, tokens, token_digest in shard_entries:
                    token_count = int(tokens.size)
                    index_records.append(
                        _TokenIndexRecord(
                            utterance_id=utterance_id,
                            shard=shard_name,
                            offset=offset,
                            token_count=token_count,
                            frame_count=int(tokens.shape[0]),
                            codebook_count=int(tokens.shape[1]),
                            token_sha256=token_digest,
                        )
                    )
                    offset += token_count
                shard_hashes[shard_name] = _sha256_file(shard_path)
                shard_number += 1
                shard_entries = []
                shard_token_count = 0

            for entry in entries:
                if entry.utterance_id in seen_utterance_ids:
                    raise ValueError(f"Duplicate token-cache utterance: {entry.utterance_id}")
                seen_utterance_ids.add(entry.utterance_id)
                tokens = _validate_clean_tokens(
                    entry.tokens,
                    self.fingerprint.layout,
                    utterance_id=entry.utterance_id,
                )
                if shard_entries and (shard_token_count + tokens.size > self.max_tokens_per_shard):
                    flush_shard()
                contiguous_tokens = np.ascontiguousarray(tokens, dtype=np.int64)
                shard_entries.append(
                    (
                        entry.utterance_id,
                        contiguous_tokens,
                        hashlib.sha256(contiguous_tokens.tobytes()).hexdigest(),
                    )
                )
                shard_token_count += int(contiguous_tokens.size)
            flush_shard()

            if not index_records:
                raise ValueError("A token cache must contain at least one utterance")
            if self.expected_utterance_ids is not None:
                _require_exact_coverage(seen_utterance_ids, self.expected_utterance_ids)

            index_path = temporary_path / "entries.parquet"
            _write_token_index(index_path, index_records)
            cache_manifest = {
                "schema_version": TOKEN_CACHE_SCHEMA_VERSION,
                "complete": True,
                "fingerprint_sha256": self.fingerprint.digest,
                "entry_count": len(index_records),
                "entries_sha256": _sha256_file(index_path),
                "shards": shard_hashes,
            }
            _write_canonical_json(temporary_path / "cache.json", cache_manifest)
            TokenCacheReader(temporary_path, expected_fingerprint=self.fingerprint)

            try:
                os.replace(temporary_path, destination)
            except FileExistsError:
                TokenCacheReader(destination, expected_fingerprint=self.fingerprint)
            return destination
        finally:
            if temporary_path.exists():
                shutil.rmtree(temporary_path)


class TokenCacheReader:
    """Verify a complete cache before serving any tokens from it."""

    def __init__(
        self,
        cache_path: str | Path,
        *,
        expected_fingerprint: TokenCacheFingerprint | None = None,
        verify_checksums: bool = True,
        maximum_cached_shard_bytes: int = 1024**3,
    ) -> None:
        if maximum_cached_shard_bytes <= 0:
            raise ValueError("maximum_cached_shard_bytes must be positive")
        self.cache_path = Path(cache_path)
        try:
            fingerprint_payload = json.loads(
                (self.cache_path / "fingerprint.json").read_text(encoding="utf-8")
            )
            cache_manifest = json.loads(
                (self.cache_path / "cache.json").read_text(encoding="utf-8")
            )
        except (FileNotFoundError, json.JSONDecodeError) as error:
            raise TokenCacheIntegrityError(
                f"Token cache is incomplete or unreadable: {self.cache_path}"
            ) from error

        self.fingerprint = TokenCacheFingerprint.model_validate(fingerprint_payload)
        if expected_fingerprint is not None and self.fingerprint != expected_fingerprint:
            raise TokenCacheIntegrityError("Token cache fingerprint does not match expectation")
        if (
            cache_manifest.get("complete") is not True
            or cache_manifest.get("schema_version") != TOKEN_CACHE_SCHEMA_VERSION
            or cache_manifest.get("fingerprint_sha256") != self.fingerprint.digest
        ):
            raise TokenCacheIntegrityError("Token cache completion metadata is invalid")

        index_path = self.cache_path / "entries.parquet"
        if verify_checksums:
            _require_file_hash(index_path, cache_manifest.get("entries_sha256"))
            for shard_name, expected_hash in cache_manifest.get("shards", {}).items():
                _require_file_hash(self.cache_path / shard_name, expected_hash)

        index_records = _read_token_index(index_path)
        if len(index_records) != cache_manifest.get("entry_count"):
            raise TokenCacheIntegrityError("Token cache entry count is inconsistent")
        if len({record.utterance_id for record in index_records}) != len(index_records):
            raise TokenCacheIntegrityError("Token cache index contains duplicate utterance IDs")
        self._index = {record.utterance_id: record for record in index_records}
        self._maximum_cached_shard_bytes = maximum_cached_shard_bytes
        self._cached_shard_bytes = 0
        self._cached_shards: OrderedDict[str, IntegerTokenArray] = OrderedDict()

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, utterance_id: str) -> bool:
        return utterance_id in self._index

    def utterance_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._index))

    def require_exact_coverage(self, expected_utterance_ids: Iterable[str]) -> None:
        """Reject partial or over-broad caches before they enter a training run."""

        _require_exact_coverage(set(self._index), frozenset(expected_utterance_ids))

    def get(self, utterance_id: str) -> CachedTokenSequence:
        """Load and revalidate one unpadded `[time, codebook]` token sequence."""

        try:
            record = self._index[utterance_id]
        except KeyError as error:
            raise KeyError(f"Utterance not found in token cache: {utterance_id}") from error

        flat_tokens = self._load_shard(record.shard)
        end = record.offset + record.token_count
        if end > flat_tokens.size:
            raise TokenCacheIntegrityError(
                f"Index range for {utterance_id} exceeds shard {record.shard}"
            )
        tokens = flat_tokens[record.offset : end].reshape(
            record.frame_count,
            record.codebook_count,
        )
        token_digest = hashlib.sha256(tokens.tobytes()).hexdigest()
        if token_digest != record.token_sha256:
            raise TokenCacheIntegrityError(f"Token checksum mismatch for {utterance_id}")
        _validate_clean_tokens(
            tokens,
            self.fingerprint.layout,
            utterance_id=utterance_id,
        )
        return CachedTokenSequence(utterance_id=utterance_id, tokens=tokens.copy())

    def frame_count(self, utterance_id: str) -> int:
        try:
            return self._index[utterance_id].frame_count
        except KeyError as error:
            raise KeyError(f"Utterance not found in token cache: {utterance_id}") from error

    def __iter__(self) -> Iterator[CachedTokenSequence]:
        for utterance_id in self.utterance_ids():
            yield self.get(utterance_id)

    def _load_shard(self, shard_name: str) -> IntegerTokenArray:
        cached = self._cached_shards.pop(shard_name, None)
        if cached is not None:
            self._cached_shards[shard_name] = cached
            return cached

        loaded = _load_safetensors(self.cache_path / shard_name)
        if loaded.nbytes > self._maximum_cached_shard_bytes:
            return loaded
        while (
            self._cached_shards
            and self._cached_shard_bytes + loaded.nbytes > self._maximum_cached_shard_bytes
        ):
            _, evicted = self._cached_shards.popitem(last=False)
            self._cached_shard_bytes -= evicted.nbytes
        self._cached_shards[shard_name] = loaded
        self._cached_shard_bytes += loaded.nbytes
        return loaded


def _require_exact_coverage(actual: set[str], expected: frozenset[str]) -> None:
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise TokenCacheIntegrityError(
            f"Token cache coverage mismatch; missing={missing[:10]}, unexpected={unexpected[:10]}"
        )


def _validate_clean_tokens(
    raw_tokens: Any,
    layout: SpeechTokenLayoutFingerprint,
    *,
    utterance_id: str,
) -> IntegerTokenArray:
    tokens = np.asarray(raw_tokens)
    if tokens.ndim != 2:
        raise ValueError(
            f"Tokens for {utterance_id} must have shape [time, codebook], got {tokens.shape}"
        )
    if tokens.shape[0] == 0:
        raise ValueError(f"Tokens for {utterance_id} contain no frames")
    if tokens.shape[1] != len(layout.codebooks):
        raise ValueError(
            f"Tokens for {utterance_id} contain {tokens.shape[1]} codebooks; "
            f"layout requires {len(layout.codebooks)}"
        )
    if not np.issubdtype(tokens.dtype, np.integer):
        raise TypeError(f"Tokens for {utterance_id} must use an integer dtype")
    for codebook_index, codebook in enumerate(layout.codebooks):
        codebook_tokens = tokens[:, codebook_index]
        if bool(np.any(codebook_tokens < 0)) or bool(
            np.any(codebook_tokens >= codebook.vocabulary_size)
        ):
            raise ValueError(
                f"Tokens for {utterance_id} exceed clean vocabulary of codebook {codebook.name!r}"
            )
    return tokens


def _write_token_index(path: Path, records: list[_TokenIndexRecord]) -> None:
    pa, parquet = _import_pyarrow()
    schema = pa.schema(
        [
            ("utterance_id", pa.string(), False),
            ("shard", pa.string(), False),
            ("offset", pa.int64(), False),
            ("token_count", pa.int64(), False),
            ("frame_count", pa.int64(), False),
            ("codebook_count", pa.int32(), False),
            ("token_sha256", pa.string(), False),
        ],
        metadata={
            b"speech_dllm.schema": b"speech_token_index",
            b"speech_dllm.schema_version": str(TOKEN_CACHE_SCHEMA_VERSION).encode("ascii"),
        },
    )
    table = pa.Table.from_pylist(
        [record.model_dump(mode="json") for record in records],
        schema=schema,
    )
    parquet.write_table(table, path, compression="zstd")


def _read_token_index(path: Path) -> tuple[_TokenIndexRecord, ...]:
    _, parquet = _import_pyarrow()
    try:
        table = parquet.read_table(path)
    except Exception as error:
        raise TokenCacheIntegrityError(f"Cannot read token index: {path}") from error
    metadata = table.schema.metadata or {}
    if metadata.get(b"speech_dllm.schema") != b"speech_token_index" or metadata.get(
        b"speech_dllm.schema_version"
    ) != str(TOKEN_CACHE_SCHEMA_VERSION).encode("ascii"):
        raise TokenCacheIntegrityError("Unsupported token index schema")
    return tuple(_TokenIndexRecord.model_validate(row) for row in table.to_pylist())


def _save_safetensors(path: Path, flat_tokens: IntegerTokenArray) -> None:
    try:
        from safetensors.numpy import save_file
    except ImportError as error:  # pragma: no cover - dependency error is environment-specific
        raise RuntimeError("Token caches require the 'safetensors' project dependency") from error
    save_file({"tokens": flat_tokens}, str(path))


def _load_safetensors(path: Path) -> IntegerTokenArray:
    try:
        from safetensors.numpy import load_file
    except ImportError as error:  # pragma: no cover - dependency error is environment-specific
        raise RuntimeError("Token caches require the 'safetensors' project dependency") from error
    try:
        payload = load_file(str(path))
        return payload["tokens"]
    except Exception as error:
        raise TokenCacheIntegrityError(f"Cannot read token shard: {path}") from error


def _write_canonical_json(path: Path, payload: Mapping[str, Any]) -> None:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    path.write_text(f"{serialized}\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_file_hash(path: Path, expected_hash: object) -> None:
    try:
        actual_hash = _sha256_file(path)
    except OSError as error:
        raise TokenCacheIntegrityError(f"Missing cache artifact: {path}") from error
    if not isinstance(expected_hash, str) or actual_hash != expected_hash:
        raise TokenCacheIntegrityError(f"Checksum mismatch: {path}")


def _import_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as parquet
    except ImportError as error:  # pragma: no cover - dependency error is environment-specific
        raise RuntimeError(
            "Token-cache indexes require the 'pyarrow' project dependency"
        ) from error
    return pa, parquet
