from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from speech_dllm.evaluation import (
    AdaptiveRetryArtifact,
    AdaptiveRetryStopReason,
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    GenerationAttemptArtifact,
    GenerationTimings,
    SpeechComparisonRunner,
    SpeechEvaluationCase,
    SpeechEvaluationManifest,
    SpeechEvaluationScoringProfile,
)

SCORING_PROFILE = SpeechEvaluationScoringProfile(
    transcriber_name="fixture-transcriber",
    transcriber_implementation_identity="fixture-transcriber-v1",
    transcriber_model_directory=Path("/fixture/transcriber"),
    transcriber_model_digest="1" * 64,
    transcription_dtype="float32",
    transcription_batch_size=4,
    language="english",
    task="transcribe",
    word_error_metric_identity="fixture-wer-v1",
)


class FixtureGenerator:
    recipe_digest = "recipe-sha"
    checkpoint_digest = "checkpoint-sha"
    checkpoint_step = 100_000

    def __init__(
        self,
        *,
        report_token_rtf: bool = True,
        report_adaptive_retry: bool = False,
    ) -> None:
        self.generated: list[tuple[str, int]] = []
        self.report_token_rtf = report_token_rtf
        self.report_adaptive_retry = report_adaptive_retry

    def generate(
        self,
        case: SpeechEvaluationCase,
        *,
        seed: int,
        output_audio_path: Path,
    ) -> GenerationArtifact:
        self.generated.append((case.case_id, seed))
        output_audio_path.write_bytes(b"generated waveform")
        adaptive_retry = _adaptive_retry_artifact(output_audio_path, seed)
        if not self.report_adaptive_retry:
            adaptive_retry = None
        artifact = GenerationArtifact(
            case=EvaluationCase(
                case_id=case.case_id,
                target_utterance_id=case.target_utterance_id or case.case_id,
                text=case.target_text,
            ),
            status=ArtifactStatus.SUCCEEDED,
            recipe_digest=self.recipe_digest,
            checkpoint_digest=self.checkpoint_digest,
            audio_path=output_audio_path,
            metrics={
                **({"token_rtf": seed / 100} if self.report_token_rtf else {}),
                "audio_duration_seconds": seed / 10,
                "end_to_end_rtf": seed / 50,
            },
            adaptive_retry=adaptive_retry,
        )
        artifact.write(output_audio_path.with_name(f"{output_audio_path.stem}.artifact.json"))
        return artifact


class FixtureTranscriber:
    def __init__(self, hypotheses: Sequence[str]) -> None:
        self.hypotheses = tuple(hypotheses)
        self.transcribed: tuple[Path, ...] = ()

    def transcribe(
        self,
        audio_paths: Sequence[str | Path],
        *,
        batch_size: int = 8,
    ) -> tuple[str, ...]:
        assert batch_size == 4
        self.transcribed = tuple(Path(path) for path in audio_paths)
        return self.hypotheses


class FixtureSpeakerSimilarityScorer:
    model_digest = "speaker-model-sha"

    def __init__(self) -> None:
        self.scored: list[tuple[Path, Path]] = []

    def score(
        self,
        reference_audio_path: str | Path,
        synthesized_audio_path: str | Path,
    ) -> float:
        self.scored.append((Path(reference_audio_path), Path(synthesized_audio_path)))
        return 0.75


def _manifest(tmp_path: Path) -> SpeechEvaluationManifest:
    prompt_path = tmp_path / "prompt.wav"
    prompt_path.write_bytes(b"prompt waveform")
    manifest_path = tmp_path / "cases.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "case_id": "morning",
                "prompt_audio_path": str(prompt_path),
                "prompt_text": "Prompt transcript.",
                "target_text": "The morning light filled the quiet room.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return SpeechEvaluationManifest.from_jsonl(manifest_path)


def test_comparison_runner_generates_scores_summarizes_and_resumes(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    generator = FixtureGenerator()
    transcriber = FixtureTranscriber(
        (
            "The morning light filled the quiet room.",
            "But the morning filled the quiet room.",
        )
    )
    output_directory = tmp_path / "evaluation"
    runner = SpeechComparisonRunner(
        generator,
        transcriber,
        output_directory,
        scoring_profile=SCORING_PROFILE,
        transcription_batch_size=4,
    )

    summary = runner.run(manifest, seeds=(7, 11))

    assert generator.generated == [("morning", 7), ("morning", 11)]
    assert len(transcriber.transcribed) == 2
    assert summary.sample_count == 2
    assert summary.reference_word_count == 14
    assert summary.word_error_count == 2
    assert summary.word_error_rate == 2 / 14
    assert summary.mean_audio_duration_seconds == 0.9
    assert summary.mean_target_words_per_second == 90 / 11
    assert summary.p05_target_words_per_second == 70 / 11
    assert summary.p95_target_words_per_second == 10
    assert summary.mean_token_rtf == 0.09
    assert summary.p95_token_rtf == 0.11
    assert (output_directory / "summary.json").is_file()
    assert len(tuple((output_directory / "records").glob("*.json"))) == 2

    resumed_generator = FixtureGenerator()
    resumed_transcriber = FixtureTranscriber(())
    resumed = SpeechComparisonRunner(
        resumed_generator,
        resumed_transcriber,
        output_directory,
        scoring_profile=SCORING_PROFILE,
        transcription_batch_size=4,
    ).run(manifest, seeds=(7, 11))

    assert resumed == summary
    assert resumed_generator.generated == []
    assert resumed_transcriber.transcribed == ()


def test_comparison_runner_enriches_existing_records_with_speaking_rate(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    output_directory = tmp_path / "evaluation"
    SpeechComparisonRunner(
        FixtureGenerator(),
        FixtureTranscriber(("The morning light filled the quiet room.",)),
        output_directory,
        scoring_profile=SCORING_PROFILE,
        transcription_batch_size=4,
    ).run(manifest, seeds=(7,))
    record_path = next((output_directory / "records").glob("*.json"))
    payload = json.loads(record_path.read_text(encoding="utf-8"))
    del payload["audio_duration_seconds"]
    del payload["target_words_per_second"]
    del payload["target_characters_per_second"]
    record_path.write_text(json.dumps(payload), encoding="utf-8")

    summary = SpeechComparisonRunner(
        FixtureGenerator(),
        FixtureTranscriber(()),
        output_directory,
        scoring_profile=SCORING_PROFILE,
        transcription_batch_size=4,
    ).run(manifest, seeds=(7,))

    assert summary.mean_audio_duration_seconds == 0.7
    assert summary.mean_target_words_per_second == 10
    enriched = json.loads(record_path.read_text(encoding="utf-8"))
    assert enriched["target_words_per_second"] == 10


def test_comparison_runner_allows_backends_without_token_stage_timings(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    summary = SpeechComparisonRunner(
        FixtureGenerator(report_token_rtf=False),
        FixtureTranscriber(("The morning light filled the quiet room.",)),
        tmp_path / "evaluation",
        scoring_profile=SCORING_PROFILE,
        transcription_batch_size=4,
    ).run(manifest, seeds=(7,))

    assert summary.mean_token_rtf is None
    assert summary.p50_token_rtf is None
    assert summary.p95_token_rtf is None


def test_comparison_runner_summarizes_adaptive_attempts_and_retry_rate(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    output_directory = tmp_path / "evaluation"

    summary = SpeechComparisonRunner(
        FixtureGenerator(report_adaptive_retry=True),
        FixtureTranscriber(("The morning light filled the quiet room.",)),
        output_directory,
        scoring_profile=SCORING_PROFILE,
        transcription_batch_size=4,
    ).run(manifest, seeds=(7,))

    assert summary.mean_generation_attempt_count == 2
    assert summary.generation_retry_count == 1
    assert summary.retry_sample_count == 1
    assert summary.retry_sample_fraction == 1
    record = next((output_directory / "records").glob("*.json"))
    payload = json.loads(record.read_text(encoding="utf-8"))
    assert payload["generation_attempt_count"] == 2
    assert payload["generation_retry_count"] == 1


def test_comparison_runner_enriches_existing_records_with_speaker_similarity(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path)
    output_directory = tmp_path / "evaluation"
    SpeechComparisonRunner(
        FixtureGenerator(),
        FixtureTranscriber(("The morning light filled the quiet room.",)),
        output_directory,
        scoring_profile=SCORING_PROFILE,
        transcription_batch_size=4,
    ).run(manifest, seeds=(7,))
    scorer = FixtureSpeakerSimilarityScorer()

    summary = SpeechComparisonRunner(
        FixtureGenerator(),
        FixtureTranscriber(()),
        output_directory,
        scoring_profile=SCORING_PROFILE,
        transcription_batch_size=4,
        speaker_similarity_scorer=scorer,
    ).run(manifest, seeds=(7,))

    assert len(scorer.scored) == 1
    assert summary.mean_speaker_similarity == 0.75
    assert summary.p50_speaker_similarity == 0.75
    assert summary.p95_speaker_similarity == 0.75
    assert summary.speaker_similarity_model_digest == "speaker-model-sha"
    record = next((output_directory / "records").glob("*.json"))
    assert json.loads(record.read_text(encoding="utf-8"))["speaker_similarity"] == 0.75


def _adaptive_retry_artifact(audio_path: Path, seed: int) -> AdaptiveRetryArtifact:
    attempts = tuple(
        GenerationAttemptArtifact(
            attempt_index=index,
            seed=seed + index,
            risk_score=risk,
            risk_features={"adjacent_repeat_fraction": risk},
            timings=GenerationTimings(
                denoising_seconds=0.1,
                rendering_seconds=0.1,
                end_to_end_seconds=0.3,
                audio_duration_seconds=seed / 10,
                denoiser_calls=16,
            ),
            candidate_artifact_path=audio_path.with_name(f"attempt-{index}.artifact.json"),
            candidate_audio_path=audio_path.with_name(f"attempt-{index}.wav"),
            candidate_token_path=audio_path.with_name(f"attempt-{index}.tokens"),
        )
        for index, risk in enumerate((0.8, 0.2))
    )
    return AdaptiveRetryArtifact(
        policy_identity="adjacent-repeat-threshold-v1",
        risk_threshold=0.5,
        maximum_retries=1,
        retry_count=1,
        selected_attempt_index=1,
        stop_reason=AdaptiveRetryStopReason.RISK_BELOW_THRESHOLD,
        attempts=attempts,
        aggregate_timings=GenerationTimings(
            denoising_seconds=0.2,
            rendering_seconds=0.2,
            end_to_end_seconds=0.6,
            audio_duration_seconds=seed / 10,
            denoiser_calls=32,
        ),
    )
