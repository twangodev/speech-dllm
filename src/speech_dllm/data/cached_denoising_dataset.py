"""Manifest and token-cache composition into backend-neutral denoising batches."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from speech_dllm.contracts import ConditioningEncoder, TokenLatticeProjector
from speech_dllm.data.prompt_pairing import DeterministicPromptPairer
from speech_dllm.data.speech_manifest import CorpusManifest, ManifestRecord
from speech_dllm.data.speech_token_cache import TokenCacheReader
from speech_dllm.domain import CleanSpeechTokenLattice, DenoisingProblem, TokenPositionMask

RawConditioningItemT = TypeVar("RawConditioningItemT")
ConditioningT = TypeVar("ConditioningT")
RawConditioningFactory = Callable[[ManifestRecord, ManifestRecord, Tensor], RawConditioningItemT]
ConditioningDeviceTransfer = Callable[[ConditioningT, torch.device], ConditioningT]


@dataclass(frozen=True, slots=True)
class CachedDenoisingDataset(Generic[RawConditioningItemT, ConditioningT]):
    """Re-iterable, deterministic training batches over immutable corpus artifacts."""

    manifest: CorpusManifest
    token_cache: TokenCacheReader
    target_projector: TokenLatticeProjector
    conditioning_encoder: ConditioningEncoder[Sequence[RawConditioningItemT], ConditioningT]
    raw_conditioning_factory: RawConditioningFactory[RawConditioningItemT]
    conditioning_device_transfer: ConditioningDeviceTransfer[ConditioningT]
    train_splits: frozenset[str]
    batch_size: int
    batch_order: Literal["utterance_id", "length_bucketed"]
    seed: int
    device: torch.device

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not self.train_splits:
            raise ValueError("train_splits must not be empty")
        split_records = self._records_in_train_splits()
        if not split_records:
            raise ValueError(f"Manifest has no records in train splits {sorted(self.train_splits)}")
        if not self._records_with_distinct_speaker_prompts(split_records):
            raise ValueError(
                "Manifest has no training targets with a distinct same-speaker prompt"
            )
        self.token_cache.require_exact_coverage(record.utterance_id for record in self.manifest)

    def __iter__(self) -> Iterator[DenoisingProblem[ConditioningT]]:
        return iter(self.batches_for_epoch(0))

    def batches_for_epoch(self, epoch: int) -> Iterator[DenoisingProblem[ConditioningT]]:
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        records = self._selected_records(epoch)
        training_manifest = CorpusManifest(records)
        pairer = DeterministicPromptPairer(training_manifest, seed=self.seed)
        records_by_id = training_manifest.by_utterance_id()
        for offset in range(0, len(records), self.batch_size):
            targets = records[offset : offset + self.batch_size]
            prompts = tuple(
                records_by_id[pairer.pair(target.utterance_id, epoch=epoch).prompt_utterance_id]
                for target in targets
            )
            target_tokens = tuple(self._tokens(target.utterance_id) for target in targets)
            prompt_tokens = tuple(self._tokens(prompt.utterance_id) for prompt in prompts)
            padded_codec_tokens = pad_sequence(list(target_tokens), batch_first=True)
            target_lengths = torch.tensor(
                [tokens.shape[0] for tokens in target_tokens],
                device=self.device,
            )
            valid_positions = (
                torch.arange(padded_codec_tokens.shape[1], device=self.device)[None, :]
                < target_lengths[:, None]
            )
            codec_target = CleanSpeechTokenLattice(
                tokens=padded_codec_tokens,
                valid_positions=valid_positions,
                layout=self.target_projector.codec_layout,
            )
            generated_target = self.target_projector.project_training_target(codec_target)
            raw_conditioning = tuple(
                self.raw_conditioning_factory(target, prompt, prompt_tokens[index])
                for index, (target, prompt) in enumerate(zip(targets, prompts, strict=True))
            )
            conditioning = self.conditioning_device_transfer(
                self.conditioning_encoder.encode_conditioning(raw_conditioning),
                self.device,
            )
            corruptible = generated_target.valid_token_positions
            yield DenoisingProblem(
                clean_tokens=generated_target,
                conditioning=conditioning,
                corruptible_positions=corruptible,
                fixed_positions=TokenPositionMask(torch.zeros_like(corruptible.values)),
            )

    def _selected_records(self, epoch: int = 0) -> tuple[ManifestRecord, ...]:
        selected = self._records_with_distinct_speaker_prompts(
            self._records_in_train_splits()
        )
        if self.batch_order == "utterance_id":
            return tuple(sorted(selected, key=lambda record: record.utterance_id))

        ordered = sorted(
            selected,
            key=lambda record: (
                self.token_cache.frame_count(record.utterance_id),
                record.utterance_id,
            ),
        )
        randomizer = random.Random(f"{self.seed}:{epoch}")
        bucket_size = max(self.batch_size * 100, self.batch_size)
        buckets = [
            ordered[offset : offset + bucket_size] for offset in range(0, len(ordered), bucket_size)
        ]
        for bucket in buckets:
            randomizer.shuffle(bucket)
        randomizer.shuffle(buckets)
        return tuple(record for bucket in buckets for record in bucket)

    def _records_in_train_splits(self) -> tuple[ManifestRecord, ...]:
        return tuple(record for record in self.manifest if record.split in self.train_splits)

    @staticmethod
    def _records_with_distinct_speaker_prompts(
        records: Sequence[ManifestRecord],
    ) -> tuple[ManifestRecord, ...]:
        utterances_per_speaker = Counter(record.speaker_id for record in records)
        return tuple(
            record for record in records if utterances_per_speaker[record.speaker_id] > 1
        )

    def _tokens(self, utterance_id: str) -> Tensor:
        cached = self.token_cache.get(utterance_id)
        return torch.as_tensor(cached.tokens, dtype=torch.int64, device=self.device)
