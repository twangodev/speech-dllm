from __future__ import annotations

import pytest

from speech_dllm.data.prompt_pairing import DeterministicPromptPairer, PromptPairingError
from speech_dllm.data.speech_manifest import CorpusManifest, ManifestRecord


def _record(utterance_id: str, speaker_id: str) -> ManifestRecord:
    return ManifestRecord(
        utterance_id=utterance_id,
        audio_uri=f"/corpus/{utterance_id}.wav",
        audio_sha256=(utterance_id[0] * 64),
        raw_text="Text",
        normalized_text="text",
        language="en",
        speaker_id=speaker_id,
        dataset="fixture",
        split="train",
        sample_rate=24_000,
        duration_seconds=1.0,
    )


def test_pairing_is_stable_across_manifest_order() -> None:
    records = (
        _record("a-target", "speaker-a"),
        _record("b-prompt", "speaker-a"),
        _record("c-prompt", "speaker-a"),
    )

    first = DeterministicPromptPairer(CorpusManifest(records), seed=17)
    second = DeterministicPromptPairer(CorpusManifest(reversed(records)), seed=17)

    assert first.pair("a-target", epoch=3) == second.pair("a-target", epoch=3)


def test_pairing_never_selects_target_or_another_speaker() -> None:
    manifest = CorpusManifest(
        (
            _record("a-target", "speaker-a"),
            _record("b-prompt", "speaker-a"),
            _record("c-other", "speaker-b"),
        )
    )

    pair = DeterministicPromptPairer(manifest, seed=4).pair("a-target")

    assert pair.prompt_utterance_id == "b-prompt"


def test_pairing_explains_when_speaker_has_no_alternative() -> None:
    manifest = CorpusManifest((_record("a-target", "speaker-a"),))

    with pytest.raises(PromptPairingError, match="has no prompt"):
        DeterministicPromptPairer(manifest, seed=4).pair("a-target")
