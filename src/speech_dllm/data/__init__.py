"""Validated corpora, deterministic prompting, and immutable token caches."""

from speech_dllm.data.cached_denoising_dataset import CachedDenoisingDataset
from speech_dllm.data.dataset_validation import (
    AudioValidationOptions,
    validate_audio_assets,
)
from speech_dllm.data.prompt_pairing import (
    DeterministicPromptPairer,
    PromptPair,
    PromptPairingError,
)
from speech_dllm.data.speech_manifest import (
    CorpusManifest,
    ManifestRecord,
    ManifestValidationError,
    ValidationIssue,
    read_manifest_parquet,
    write_manifest_parquet,
)
from speech_dllm.data.speech_token_cache import (
    CachedTokenSequence,
    CodebookFingerprint,
    SpeechTokenLayoutFingerprint,
    TokenCacheEntry,
    TokenCacheFingerprint,
    TokenCacheIntegrityError,
    TokenCacheReader,
    TokenCacheWriter,
)
from speech_dllm.data.token_extraction_workspace import TokenExtractionWorkspace

__all__ = [
    "AudioValidationOptions",
    "CachedDenoisingDataset",
    "CachedTokenSequence",
    "CodebookFingerprint",
    "CorpusManifest",
    "DeterministicPromptPairer",
    "ManifestRecord",
    "ManifestValidationError",
    "PromptPair",
    "PromptPairingError",
    "SpeechTokenLayoutFingerprint",
    "TokenCacheEntry",
    "TokenCacheFingerprint",
    "TokenCacheIntegrityError",
    "TokenCacheReader",
    "TokenCacheWriter",
    "TokenExtractionWorkspace",
    "ValidationIssue",
    "read_manifest_parquet",
    "validate_audio_assets",
    "write_manifest_parquet",
]
