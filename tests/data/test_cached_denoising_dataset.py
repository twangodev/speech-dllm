from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from speech_dllm.backends.cosyvoice3.target_projector import IdentityTargetProjector
from speech_dllm.data import (
    CachedDenoisingDataset,
    CodebookFingerprint,
    CorpusManifest,
    ManifestRecord,
    SpeechTokenLayoutFingerprint,
    TokenCacheEntry,
    TokenCacheFingerprint,
    TokenCacheReader,
    TokenCacheWriter,
)
from speech_dllm.domain import CodebookRole, CodebookSpec, SpeechTokenLayout


class TupleConditioningEncoder:
    def encode_conditioning(
        self,
        raw: tuple[tuple[str, str, tuple[int, ...]], ...],
    ) -> tuple[tuple[str, str, tuple[int, ...]], ...]:
        return raw


def test_cached_dataset_builds_denoising_problem_with_deterministic_prompt(
    tmp_path: Path,
) -> None:
    manifest = CorpusManifest(
        (
            _record("a"),
            _record("b"),
            _record("c", split="dev"),
            _record("d", speaker_id="singleton"),
        )
    )
    layout = SpeechTokenLayout(
        codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 16, 16),),
        frame_rate_hz=Fraction(25, 1),
    )
    fingerprint = TokenCacheFingerprint(
        manifest_sha256=manifest.digest,
        backend_name="fixture",
        backend_revision="revision",
        checkpoint_sha256="c" * 64,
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
    cache_path = TokenCacheWriter(
        tmp_path,
        fingerprint,
        expected_utterance_ids=("a", "b", "c", "d"),
    ).publish(
        (
            TokenCacheEntry("a", np.array([[1], [2]], dtype=np.int64)),
            TokenCacheEntry("b", np.array([[3], [4], [5]], dtype=np.int64)),
            TokenCacheEntry("c", np.array([[6]], dtype=np.int64)),
            TokenCacheEntry("d", np.array([[7], [8]], dtype=np.int64)),
        )
    )
    dataset = CachedDenoisingDataset(
        manifest=manifest,
        token_cache=TokenCacheReader(cache_path),
        target_projector=IdentityTargetProjector(layout, layout),
        conditioning_encoder=TupleConditioningEncoder(),
        raw_conditioning_factory=lambda target, prompt, prompt_tokens: (
            target.utterance_id,
            prompt.utterance_id,
            tuple(prompt_tokens.flatten().tolist()),
        ),
        conditioning_device_transfer=lambda conditioning, device: conditioning,
        train_splits=frozenset({"train"}),
        batch_size=2,
        batch_order="utterance_id",
        seed=42,
        device=torch.device("cpu"),
    )

    problem = next(iter(dataset))

    assert problem.clean_tokens.tokens.shape == (2, 3, 1)
    assert problem.clean_tokens.valid_positions.tolist() == [
        [True, True, False],
        [True, True, True],
    ]
    assert problem.conditioning == (("a", "b", (3, 4, 5)), ("b", "a", (1, 2)))


def _record(
    utterance_id: str,
    *,
    split: str = "train",
    speaker_id: str = "speaker",
) -> ManifestRecord:
    return ManifestRecord(
        utterance_id=utterance_id,
        audio_uri=f"/corpus/{utterance_id}.wav",
        audio_sha256=utterance_id * 64,
        raw_text=f"Raw {utterance_id}",
        normalized_text=f"normalized {utterance_id}",
        language="en-US",
        speaker_id=speaker_id,
        dataset="fixture",
        split=split,
        sample_rate=24_000,
        duration_seconds=1.0,
        num_samples=24_000,
    )
