from __future__ import annotations

import pytest

from speech_dllm.data.speech_manifest import (
    CorpusManifest,
    ManifestRecord,
    ManifestValidationError,
    read_manifest_parquet,
    write_manifest_parquet,
)


def _record(
    utterance_id: str,
    *,
    speaker_id: str = "speaker-a",
    split: str = "train",
    audio_sha256: str | None = None,
) -> ManifestRecord:
    return ManifestRecord(
        utterance_id=utterance_id,
        audio_uri=f"/corpus/{utterance_id}.wav",
        audio_sha256=audio_sha256 or (utterance_id[0] * 64),
        raw_text="Hello world.",
        normalized_text="hello world",
        language="en-US",
        speaker_id=speaker_id,
        dataset="fixture",
        split=split,
        sample_rate=24_000,
        duration_seconds=1.0,
        num_samples=24_000,
    )


def test_manifest_identity_does_not_depend_on_row_order() -> None:
    first = _record("a-one")
    second = _record("b-two")

    assert CorpusManifest((first, second)).digest == CorpusManifest((second, first)).digest


def test_manifest_reports_duplicate_ids_and_split_leakage_together() -> None:
    shared_audio = "c" * 64

    with pytest.raises(ManifestValidationError) as raised:
        CorpusManifest(
            (
                _record("a-one", split="train", audio_sha256=shared_audio),
                _record("a-one", split="validation", audio_sha256=shared_audio),
            )
        )

    assert {issue.code for issue in raised.value.issues} == {
        "duplicate_utterance_id",
        "audio_split_leakage",
    }


def test_manifest_parquet_round_trip_preserves_digest(tmp_path) -> None:
    pytest.importorskip("pyarrow")
    manifest = CorpusManifest((_record("a-one"), _record("b-two")))
    path = write_manifest_parquet(manifest, tmp_path / "manifest.parquet")

    loaded = CorpusManifest(read_manifest_parquet(path))

    assert loaded.digest == manifest.digest
    assert tuple(record.utterance_id for record in loaded) == ("a-one", "b-two")
