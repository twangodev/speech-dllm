"""Corpus-specific importers behind the canonical speech-manifest boundary."""

from speech_dllm.data.corpora.libritts import (
    LIBRITTS_TRAINING_SPLITS,
    LIBRITTS_VALIDATION_SPLITS,
    LibriTtsAudioLocator,
    LibriTtsCorpus,
)

__all__ = [
    "LIBRITTS_TRAINING_SPLITS",
    "LIBRITTS_VALIDATION_SPLITS",
    "LibriTtsAudioLocator",
    "LibriTtsCorpus",
]
