"""Stable prompt selection for training and fixed evaluation cases."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from speech_dllm.data.speech_manifest import CorpusManifest, ManifestRecord


class PromptPairingError(ValueError):
    """Raised when a target has no valid prompt under the requested policy."""


class PromptPair(BaseModel):
    """A persisted prompt-target choice suitable for evaluation case manifests."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_utterance_id: str = Field(min_length=1)
    prompt_utterance_id: str = Field(min_length=1)


class DeterministicPromptPairer:
    """Choose a same-speaker, different-utterance prompt without global RNG state."""

    def __init__(self, manifest: CorpusManifest, *, seed: int) -> None:
        self._seed = seed
        self._records_by_id = manifest.by_utterance_id()
        records_by_speaker: dict[str, list[ManifestRecord]] = defaultdict(list)
        for record in manifest:
            records_by_speaker[record.speaker_id].append(record)
        self._records_by_speaker = {
            speaker_id: tuple(sorted(records, key=lambda candidate: candidate.utterance_id))
            for speaker_id, records in records_by_speaker.items()
        }

    def pair(self, target_utterance_id: str, *, epoch: int = 0) -> PromptPair:
        """Return the same pair on every process for the same seed, epoch, and target."""

        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        try:
            target = self._records_by_id[target_utterance_id]
        except KeyError as error:
            raise PromptPairingError(f"Unknown target utterance: {target_utterance_id}") from error

        candidates = tuple(
            record
            for record in self._records_by_speaker[target.speaker_id]
            if record.utterance_id != target.utterance_id
        )
        if not candidates:
            raise PromptPairingError(
                f"Speaker {target.speaker_id!r} has no prompt other than "
                f"target {target.utterance_id!r}"
            )

        selector = hashlib.sha256(f"{self._seed}\0{epoch}\0{target.utterance_id}".encode()).digest()
        index = int.from_bytes(selector[:8], byteorder="big") % len(candidates)
        return PromptPair(
            target_utterance_id=target.utterance_id,
            prompt_utterance_id=candidates[index].utterance_id,
        )

    def pair_many(
        self,
        target_utterance_ids: Iterable[str],
        *,
        epoch: int = 0,
    ) -> tuple[PromptPair, ...]:
        return tuple(self.pair(target_id, epoch=epoch) for target_id in target_utterance_ids)
