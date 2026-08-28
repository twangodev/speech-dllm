from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from speech_dllm.evaluation import (
    SpeechEvaluationRecord,
    SpeechEvaluationRescorer,
    SpeechEvaluationScoringProfile,
    SpeechEvaluationSummary,
)


class RecordingTranscriber:
    def __init__(self, hypotheses: Sequence[str]) -> None:
        self.hypotheses = iter(hypotheses)
        self.calls: list[Path] = []

    def transcribe(
        self,
        audio_paths: Sequence[str | Path],
        *,
        batch_size: int = 8,
    ) -> tuple[str, ...]:
        assert batch_size == 1
        assert len(audio_paths) == 1
        self.calls.append(Path(audio_paths[0]))
        return (next(self.hypotheses),)


def _profile(*, verification_pass_count: int = 2) -> SpeechEvaluationScoringProfile:
    return SpeechEvaluationScoringProfile(
        transcriber_name="whisper-large-v3",
        transcriber_implementation_identity="fixture-whisper-v1",
        transcriber_model_directory=Path("/models/whisper-large-v3"),
        transcriber_model_digest="1" * 64,
        transcription_dtype="float32",
        transcription_batch_size=1,
        verification_pass_count=verification_pass_count,
        language="english",
        task="transcribe",
        word_error_metric_identity="seed-tts-english-wer-v1",
    )


def _write_source_run(root: Path) -> SpeechEvaluationRecord:
    records_directory = root / "records"
    samples_directory = root / "samples"
    records_directory.mkdir(parents=True)
    samples_directory.mkdir()
    audio_path = samples_directory / "case-1--seed-7.wav"
    artifact_path = samples_directory / "case-1--seed-7.artifact.json"
    audio_path.write_bytes(b"immutable generated audio")
    artifact_path.write_text("{}", encoding="utf-8")
    record = SpeechEvaluationRecord(
        sample_id="case-1--seed-7",
        case_id="case-1",
        seed=7,
        manifest_digest="manifest",
        recipe_digest="recipe",
        checkpoint_digest="checkpoint",
        checkpoint_step=100,
        target_text="the quick brown fox",
        hypothesis="the quick fox",
        audio_path=audio_path,
        artifact_path=artifact_path,
        substitutions=0,
        deletions=1,
        insertions=0,
        reference_word_count=4,
        word_error_rate=0.25,
        audio_duration_seconds=2,
        target_words_per_second=2,
        target_characters_per_second=8,
        token_rtf=0.1,
        end_to_end_rtf=0.2,
        speaker_similarity=0.7,
        speaker_similarity_model_digest="speaker-model",
    )
    record.write(records_directory / "case-1--seed-7.json")
    SpeechEvaluationSummary(
        manifest_digest="manifest",
        recipe_digest="recipe",
        checkpoint_digest="checkpoint",
        checkpoint_step=100,
        case_count=1,
        sample_count=1,
        seeds=(7,),
        reference_word_count=4,
        word_error_count=1,
        word_error_rate=0.25,
        mean_audio_duration_seconds=2,
        p50_audio_duration_seconds=2,
        p95_audio_duration_seconds=2,
        mean_target_words_per_second=2,
        p05_target_words_per_second=2,
        p50_target_words_per_second=2,
        p95_target_words_per_second=2,
        mean_target_characters_per_second=8,
        p05_target_characters_per_second=8,
        p50_target_characters_per_second=8,
        p95_target_characters_per_second=8,
        mean_token_rtf=0.1,
        p50_token_rtf=0.1,
        p95_token_rtf=0.1,
        mean_end_to_end_rtf=0.2,
        p50_end_to_end_rtf=0.2,
        p95_end_to_end_rtf=0.2,
        speaker_similarity_model_digest="speaker-model",
        mean_speaker_similarity=0.7,
        p50_speaker_similarity=0.7,
        p95_speaker_similarity=0.7,
    ).write(root / "summary.json")
    return record


def test_rescorer_verifies_transcription_and_resumes_without_overwriting_source(
    tmp_path: Path,
) -> None:
    source_directory = tmp_path / "source"
    source_record = _write_source_run(source_directory)
    output_directory = tmp_path / "rescored"
    transcriber = RecordingTranscriber(("the quick brown fox", "the quick brown fox"))

    report = SpeechEvaluationRescorer(
        transcriber,
        _profile(),
        output_directory,
    ).run(source_directory)

    rescored = SpeechEvaluationRecord.read(
        output_directory / "records" / "case-1--seed-7.json"
    )
    assert report.newly_rescored_sample_count == 1
    assert report.changed_hypothesis_count == 1
    assert report.rescored_word_error_rate == 0
    assert len(transcriber.calls) == 2
    assert rescored.hypothesis == "the quick brown fox"
    assert rescored.scoring_profile_digest == _profile().digest
    assert rescored.scored_audio_sha256 is not None
    assert rescored.speaker_similarity == source_record.speaker_similarity
    assert SpeechEvaluationRecord.read(
        source_directory / "records" / "case-1--seed-7.json"
    ).hypothesis == "the quick fox"

    resumed = SpeechEvaluationRescorer(
        RecordingTranscriber(()),
        _profile(),
        output_directory,
    ).run(source_directory)

    assert resumed.newly_rescored_sample_count == 0
    assert resumed.resumed_sample_count == 1


def test_rescorer_rejects_non_reproducible_transcription(tmp_path: Path) -> None:
    source_directory = tmp_path / "source"
    _write_source_run(source_directory)

    with pytest.raises(RuntimeError, match="not reproducible"):
        SpeechEvaluationRescorer(
            RecordingTranscriber(("first", "second")),
            _profile(),
            tmp_path / "rescored",
        ).run(source_directory)


def test_rescorer_requires_batch_one_and_repeated_verification(tmp_path: Path) -> None:
    batch_profile = _profile().model_copy(update={"transcription_batch_size": 2})
    with pytest.raises(ValueError, match="batch_size=1"):
        SpeechEvaluationRescorer(RecordingTranscriber(()), batch_profile, tmp_path / "batch")

    with pytest.raises(ValueError, match="two verification passes"):
        SpeechEvaluationRescorer(
            RecordingTranscriber(()),
            _profile(verification_pass_count=1),
            tmp_path / "passes",
        )
