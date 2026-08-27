from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from speech_dllm.cli import app
from speech_dllm.evaluation import (
    AdaptiveRetryArtifact,
    AdaptiveRetryRenderingScope,
    AdaptiveRetryStopReason,
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    GenerationAttemptArtifact,
    GenerationTimings,
    SpeechEvaluationManifest,
    SpeechEvaluationRecord,
    SpeechEvaluationSummary,
)
from speech_dllm.evaluation.adaptive_attempt_control import (
    AdaptiveAttemptControlReport,
    AdaptiveAttemptControlRunner,
    ControlScoreOrigin,
    SpeechScoringProvenance,
)


class RecordingTranscriber:
    def __init__(self, hypotheses: tuple[str, ...]) -> None:
        self.hypotheses = hypotheses
        self.calls: list[tuple[Path, ...]] = []

    def transcribe(
        self,
        audio_paths: list[Path],
        *,
        batch_size: int = 8,
    ) -> tuple[str, ...]:
        assert batch_size == 4
        self.calls.append(tuple(audio_paths))
        return self.hypotheses


class RecordingSpeakerScorer:
    model_digest = "speaker-model"

    def __init__(self) -> None:
        self.calls: list[tuple[Path, Path]] = []

    def score(
        self,
        reference_audio_path: str | Path,
        synthesized_audio_path: str | Path,
    ) -> float:
        pair = (Path(reference_audio_path), Path(synthesized_audio_path))
        self.calls.append(pair)
        return 0.4


def test_attempt_zero_control_scores_only_content_changed_cases_and_resumes(
    tmp_path: Path,
) -> None:
    evaluation_directory, manifest = _adaptive_evaluation(tmp_path)
    output_directory = tmp_path / "control"
    transcriber = RecordingTranscriber(("five",))
    speaker_scorer = RecordingSpeakerScorer()
    runner = AdaptiveAttemptControlRunner(
        transcriber,
        output_directory,
        scoring_provenance=_provenance(),
        transcription_batch_size=4,
        speaker_similarity_scorer=speaker_scorer,
    )

    report = runner.run(evaluation_directory, manifest)

    assert len(transcriber.calls) == 1
    assert [path.name for path in transcriber.calls[0]] == ["attempt-000.wav"]
    assert "case-changed" in str(transcriber.calls[0][0])
    assert len(speaker_scorer.calls) == 1
    assert "case-changed" in str(speaker_scorer.calls[0][1])
    assert report.summary.sample_count == 4
    assert report.summary.retry_sample_count == 3
    assert report.summary.changed_audio_count == 1
    assert report.summary.reused_score_count == 3
    assert report.summary.rescored_count == 1
    assert report.summary.selected_word_error_count == 0
    assert report.summary.control_word_error_count == 1
    assert report.summary.control_word_error_rate == pytest.approx(1 / 8)
    assert report.summary.net_word_errors_removed == 1
    assert report.summary.changed_cases_improved == 1
    assert report.summary.control_mean_speaker_similarity == pytest.approx(0.7)
    assert report.summary.control_mean_token_rtf == pytest.approx(0.1)
    assert report.summary.control_mean_end_to_end_rtf == pytest.approx(0.3)
    assert report.summary.selected_mean_end_to_end_rtf == pytest.approx(0.4875)

    origins = {record.case_id: record.score_origin for record in report.records}
    assert origins == {
        "case-changed": ControlScoreOrigin.RESCORED_ATTEMPT_ZERO,
        "case-no-retry": ControlScoreOrigin.REUSED_EXACT_AUDIO,
        "case-retry-initial": ControlScoreOrigin.REUSED_EXACT_AUDIO,
        "case-same-retry": ControlScoreOrigin.REUSED_EXACT_AUDIO,
    }
    assert AdaptiveAttemptControlReport.read(output_directory / "report.json") == report
    assert len(tuple((output_directory / "records").glob("*.json"))) == 4

    resumed_transcriber = RecordingTranscriber(())
    resumed_scorer = RecordingSpeakerScorer()
    resumed = AdaptiveAttemptControlRunner(
        resumed_transcriber,
        output_directory,
        scoring_provenance=_provenance(),
        transcription_batch_size=4,
        speaker_similarity_scorer=resumed_scorer,
    ).run(evaluation_directory, manifest)

    assert resumed == report
    assert resumed_transcriber.calls == []
    assert resumed_scorer.calls == []


def test_attempt_zero_control_rejects_top_audio_that_is_not_selected_candidate(
    tmp_path: Path,
) -> None:
    evaluation_directory, manifest = _adaptive_evaluation(tmp_path)
    artifact_path = next((evaluation_directory / "samples").glob("*.artifact.json"))
    artifact = GenerationArtifact.read(artifact_path)
    assert artifact.audio_path is not None
    artifact.audio_path.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="does not match selected candidate"):
        AdaptiveAttemptControlRunner(
            RecordingTranscriber(()),
            tmp_path / "control",
            scoring_provenance=_provenance(),
            transcription_batch_size=4,
            speaker_similarity_scorer=RecordingSpeakerScorer(),
        ).run(evaluation_directory, manifest)


def test_attempt_zero_control_rejects_stale_resumed_evidence(tmp_path: Path) -> None:
    evaluation_directory, manifest = _adaptive_evaluation(tmp_path)
    output_directory = tmp_path / "control"
    runner = AdaptiveAttemptControlRunner(
        RecordingTranscriber(("five",)),
        output_directory,
        scoring_provenance=_provenance(),
        transcription_batch_size=4,
        speaker_similarity_scorer=RecordingSpeakerScorer(),
    )
    runner.run(evaluation_directory, manifest)
    record_path = output_directory / "records" / "case-no-retry--seed-7.json"
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    payload["source_record"]["sha256"] = "0" * 64
    record_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="stale"):
        runner.run(evaluation_directory, manifest)


def test_attempt_zero_control_rejects_an_unrendered_initial_attempt(
    tmp_path: Path,
) -> None:
    evaluation_directory, manifest = _adaptive_evaluation(tmp_path)
    artifact_path = evaluation_directory / "samples" / "case-changed--seed-7.artifact.json"
    artifact = GenerationArtifact.read(artifact_path)
    adaptive = artifact.adaptive_retry
    assert adaptive is not None
    initial, selected = adaptive.attempts
    unrendered_initial = replace(
        initial,
        candidate_audio_path=None,
        timings=replace(
            initial.timings,
            rendering_seconds=0,
            audio_duration_seconds=0,
        ),
    )
    aggregate_timings = replace(
        adaptive.aggregate_timings,
        rendering_seconds=selected.timings.rendering_seconds,
    )
    selected_only = replace(
        adaptive,
        attempts=(unrendered_initial, selected),
        aggregate_timings=aggregate_timings,
        rendering_scope=AdaptiveRetryRenderingScope.SELECTED_ATTEMPT,
    )
    replace(
        artifact,
        timings=aggregate_timings,
        adaptive_retry=selected_only,
    ).write(artifact_path)

    with pytest.raises(ValueError, match="attempt zero was not rendered"):
        AdaptiveAttemptControlRunner(
            RecordingTranscriber(()),
            tmp_path / "control",
            scoring_provenance=_provenance(),
            transcription_batch_size=4,
            speaker_similarity_scorer=RecordingSpeakerScorer(),
        ).run(evaluation_directory, manifest)


def test_legacy_scoring_provenance_requires_explicit_attestation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="explicitly attested"):
        SpeechScoringProvenance.declared_legacy_whisper(
            tmp_path,
            use_fp16=False,
            source_match_attested=False,
            speaker_similarity_model_digest=None,
        )


def test_attempt_zero_control_cli_requires_legacy_attestation(tmp_path: Path) -> None:
    evaluation_directory = tmp_path / "evaluation"
    evaluation_directory.mkdir()
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text("", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "score-adaptive-attempt-control",
            str(evaluation_directory),
            str(manifest_path),
        ],
    )

    assert result.exit_code != 0
    assert "explicit attestation" in result.output
    assert "is required for a legacy run" in result.output


def test_attempt_zero_control_cli_wires_source_matched_scorers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    evaluation_directory, manifest = _adaptive_evaluation(tmp_path)
    output_directory = tmp_path / "cli-control"
    transcriber = RecordingTranscriber(("five",))
    scorer = RecordingSpeakerScorer()
    observed: dict[str, Any] = {}

    def load_scorer(**kwargs: object) -> RecordingSpeakerScorer:
        observed.update(kwargs)
        return scorer

    monkeypatch.setattr(
        "speech_dllm.cli.WhisperLargeV3Transcriber",
        lambda *args, **kwargs: transcriber,
    )
    monkeypatch.setattr(
        "speech_dllm.cli.SeedTtsWavLmSpeakerSimilarity.load",
        load_scorer,
    )
    monkeypatch.setattr(
        "speech_dllm.cli.SpeechScoringProvenance.declared_legacy_whisper",
        lambda *args, **kwargs: _provenance(),
    )

    result = CliRunner().invoke(
        app,
        [
            "score-adaptive-attempt-control",
            str(evaluation_directory),
            str(manifest.source_path),
            "--output-directory",
            str(output_directory),
            "--attest-legacy-source-scoring-match",
            "--transcription-batch-size",
            "4",
        ],
    )

    assert result.exit_code == 0, result.output
    assert '"rescored_count": 1' in result.output
    assert observed["device"] == "cuda"
    assert len(transcriber.calls) == 1
    assert len(scorer.calls) == 1
    assert (output_directory / "report.json").is_file()


def _provenance() -> SpeechScoringProvenance:
    return SpeechScoringProvenance(
        source_match_attested=True,
        transcriber_model_directory=Path("/models/whisper-large-v3"),
        transcriber_model_digest="1" * 64,
        transcription_dtype="float32",
        speaker_similarity_model_digest="speaker-model",
    )


def _adaptive_evaluation(
    tmp_path: Path,
) -> tuple[Path, SpeechEvaluationManifest]:
    evaluation_directory = (tmp_path / "evaluation").resolve()
    samples_directory = evaluation_directory / "samples"
    records_directory = evaluation_directory / "records"
    samples_directory.mkdir(parents=True)
    records_directory.mkdir()
    manifest_path = tmp_path / "manifest.jsonl"
    case_specs = (
        ("case-no-retry", "one two", False, 0, False),
        ("case-retry-initial", "three four", True, 0, False),
        ("case-same-retry", "five six", True, 1, False),
        ("case-changed", "five six", True, 1, True),
    )
    manifest_lines: list[str] = []
    records: list[SpeechEvaluationRecord] = []
    for case_id, target_text, _retried, _selected_index, _changed_audio in case_specs:
        prompt_path = tmp_path / f"{case_id}.prompt.wav"
        prompt_path.write_bytes(f"prompt-{case_id}".encode())
        manifest_lines.append(
            json.dumps(
                {
                    "case_id": case_id,
                    "prompt_audio_path": str(prompt_path),
                    "prompt_text": "Prompt text.",
                    "target_text": target_text,
                }
            )
        )
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)

    for case_id, target_text, retried, selected_index, changed_audio in case_specs:
        sample_id = f"{case_id}--seed-7"
        attempts_directory = samples_directory / f"{sample_id}.attempts"
        attempts_directory.mkdir()
        attempt_zero_audio = attempts_directory / "attempt-000.wav"
        attempt_zero_audio.write_bytes(f"initial-{case_id}".encode())
        attempt_zero_artifact_path = attempts_directory / "attempt-000.artifact.json"
        attempt_zero_timings = _timings(0.25)
        _candidate_artifact(
            case_id,
            target_text,
            attempt_zero_audio,
            attempt_zero_artifact_path,
            attempt_zero_timings,
        )
        attempts = [
            GenerationAttemptArtifact(
                attempt_index=0,
                seed=7,
                risk_score=0.1 if not retried else 0.8,
                risk_features={"adjacent_repeat_fraction": 0.1 if not retried else 0.8},
                timings=attempt_zero_timings,
                candidate_artifact_path=attempt_zero_artifact_path,
                candidate_audio_path=attempt_zero_audio,
            )
        ]
        if retried:
            retry_audio = attempts_directory / "attempt-001.wav"
            retry_audio.write_bytes(
                b"changed-retry" if changed_audio else attempt_zero_audio.read_bytes()
            )
            retry_artifact_path = attempts_directory / "attempt-001.artifact.json"
            retry_timings = _timings(0.25)
            _candidate_artifact(
                case_id,
                target_text,
                retry_audio,
                retry_artifact_path,
                retry_timings,
            )
            retry_risk = 0.9 if selected_index == 0 else 0.1
            attempts.append(
                GenerationAttemptArtifact(
                    attempt_index=1,
                    seed=1_000_010,
                    risk_score=retry_risk,
                    risk_features={"adjacent_repeat_fraction": retry_risk},
                    timings=retry_timings,
                    candidate_artifact_path=retry_artifact_path,
                    candidate_audio_path=retry_audio,
                )
            )
        selected_attempt = attempts[selected_index]
        top_audio = samples_directory / f"{sample_id}.wav"
        top_audio.write_bytes(selected_attempt.candidate_audio_path.read_bytes())
        retry_count = len(attempts) - 1
        adaptive = AdaptiveRetryArtifact(
            policy_identity="adjacent-repeat-threshold-v1",
            risk_threshold=0.5,
            maximum_retries=1,
            retry_count=retry_count,
            selected_attempt_index=selected_index,
            stop_reason=(
                AdaptiveRetryStopReason.RETRY_BUDGET_EXHAUSTED
                if retried and selected_index == 0
                else AdaptiveRetryStopReason.RISK_BELOW_THRESHOLD
            ),
            attempts=tuple(attempts),
            aggregate_timings=GenerationTimings(
                denoising_seconds=0.1 * len(attempts),
                rendering_seconds=0.1 * len(attempts),
                end_to_end_seconds=0.25 * len(attempts) + 0.05,
                audio_duration_seconds=1,
                denoiser_calls=len(attempts),
            ),
            shared_overhead_seconds=0.05,
        )
        top_artifact_path = samples_directory / f"{sample_id}.artifact.json"
        GenerationArtifact(
            case=EvaluationCase(case_id, case_id, text=target_text),
            status=ArtifactStatus.SUCCEEDED,
            recipe_digest="recipe",
            checkpoint_digest="checkpoint",
            audio_path=top_audio,
            timings=adaptive.aggregate_timings,
            metrics={
                "token_rtf": 0.1 * len(attempts),
                "end_to_end_rtf": 0.25 * len(attempts) + 0.05,
            },
            adaptive_retry=adaptive,
        ).write(top_artifact_path)
        record = SpeechEvaluationRecord(
            sample_id=sample_id,
            case_id=case_id,
            seed=7,
            manifest_digest=manifest.digest,
            recipe_digest="recipe",
            checkpoint_digest="checkpoint",
            checkpoint_step=100,
            target_text=target_text,
            hypothesis=target_text,
            audio_path=top_audio,
            artifact_path=top_artifact_path,
            substitutions=0,
            deletions=0,
            insertions=0,
            reference_word_count=2,
            word_error_rate=0,
            audio_duration_seconds=1,
            target_words_per_second=2,
            target_characters_per_second=len(target_text.replace(" ", "")),
            token_rtf=0.1 * len(attempts),
            end_to_end_rtf=0.25 * len(attempts) + 0.05,
            generation_attempt_count=len(attempts),
            generation_retry_count=retry_count,
            speaker_similarity=0.8,
            speaker_similarity_model_digest="speaker-model",
        )
        record.write(records_directory / f"{sample_id}.json")
        records.append(record)

    SpeechEvaluationSummary(
        manifest_digest=manifest.digest,
        recipe_digest="recipe",
        checkpoint_digest="checkpoint",
        checkpoint_step=100,
        case_count=4,
        sample_count=4,
        seeds=(7,),
        reference_word_count=8,
        word_error_count=0,
        word_error_rate=0,
        mean_audio_duration_seconds=1,
        p50_audio_duration_seconds=1,
        p95_audio_duration_seconds=1,
        mean_target_words_per_second=2,
        p05_target_words_per_second=2,
        p50_target_words_per_second=2,
        p95_target_words_per_second=2,
        mean_target_characters_per_second=7,
        p05_target_characters_per_second=6,
        p50_target_characters_per_second=7,
        p95_target_characters_per_second=8,
        mean_token_rtf=0.175,
        p50_token_rtf=0.2,
        p95_token_rtf=0.2,
        mean_end_to_end_rtf=0.4875,
        p50_end_to_end_rtf=0.55,
        p95_end_to_end_rtf=0.55,
        mean_generation_attempt_count=1.75,
        generation_retry_count=3,
        retry_sample_count=3,
        retry_sample_fraction=0.75,
        speaker_similarity_model_digest="speaker-model",
        mean_speaker_similarity=0.8,
        p50_speaker_similarity=0.8,
        p95_speaker_similarity=0.8,
    ).write(evaluation_directory / "summary.json")
    return evaluation_directory, manifest


def _candidate_artifact(
    case_id: str,
    target_text: str,
    audio_path: Path,
    artifact_path: Path,
    timings: GenerationTimings,
) -> None:
    GenerationArtifact(
        case=EvaluationCase(case_id, case_id, text=target_text),
        status=ArtifactStatus.SUCCEEDED,
        recipe_digest="recipe",
        checkpoint_digest="checkpoint",
        audio_path=audio_path,
        timings=timings,
        metrics={"token_rtf": 0.1, "end_to_end_rtf": 0.25},
    ).write(artifact_path)


def _timings(end_to_end_seconds: float) -> GenerationTimings:
    return GenerationTimings(
        denoising_seconds=0.1,
        rendering_seconds=0.1,
        end_to_end_seconds=end_to_end_seconds,
        audio_duration_seconds=1,
        denoiser_calls=1,
    )
