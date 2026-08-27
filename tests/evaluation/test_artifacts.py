from __future__ import annotations

import json
from pathlib import Path

import pytest

from speech_dllm.evaluation.artifacts import (
    AdaptiveRetryArtifact,
    AdaptiveRetryStopReason,
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    GenerationAttemptArtifact,
    GenerationTimings,
)


def test_generation_artifact_is_written_atomically_as_json(tmp_path: Path) -> None:
    artifact = GenerationArtifact(
        case=EvaluationCase("case-1", "target-1", "prompt-1"),
        status=ArtifactStatus.SUCCEEDED,
        recipe_digest="recipe-sha",
        checkpoint_digest="checkpoint-sha",
        audio_path=Path("audio/case-1.wav"),
    )

    destination = tmp_path / "case-1" / "artifact.json"
    artifact.write(destination)

    payload = json.loads(destination.read_text())
    assert payload["case"]["case_id"] == "case-1"
    assert payload["status"] == "succeeded"
    assert payload["audio_path"] == "audio/case-1.wav"
    assert "adaptive_retry" not in payload
    assert not list(destination.parent.glob("*.tmp"))
    assert GenerationArtifact.read(destination) == artifact


def test_failed_artifact_requires_a_failure_description() -> None:
    with pytest.raises(ValueError, match="describe"):
        GenerationArtifact(
            case=EvaluationCase("case-1", "target-1"),
            status=ArtifactStatus.FAILED,
            recipe_digest="recipe-sha",
            checkpoint_digest="checkpoint-sha",
        )


def test_generation_artifact_round_trips_nested_adaptive_attempt_evidence(
    tmp_path: Path,
) -> None:
    adaptive_retry = _adaptive_retry_artifact()
    artifact = GenerationArtifact(
        case=EvaluationCase("case-1", "target-1", "prompt-1"),
        status=ArtifactStatus.SUCCEEDED,
        recipe_digest="recipe-sha",
        checkpoint_digest="checkpoint-sha",
        audio_path=adaptive_retry.selected_attempt.candidate_audio_path,
        token_path=adaptive_retry.selected_attempt.candidate_token_path,
        trace_path=adaptive_retry.selected_attempt.candidate_trace_path,
        timings=adaptive_retry.aggregate_timings,
        adaptive_retry=adaptive_retry,
    )
    destination = tmp_path / "adaptive.artifact.json"

    artifact.write(destination)

    payload = json.loads(destination.read_text(encoding="utf-8"))
    adaptive_payload = payload["adaptive_retry"]
    assert adaptive_payload["stop_reason"] == "risk_below_threshold"
    assert adaptive_payload["attempts"][0]["candidate_artifact_path"] == (
        "attempts/0.artifact.json"
    )
    assert adaptive_payload["attempts"][1]["candidate_audio_path"] == "attempts/1.wav"
    assert adaptive_payload["attempts"][1]["candidate_token_path"] == "attempts/1.tokens"
    assert adaptive_payload["attempts"][1]["candidate_trace_path"] == "attempts/1.trace"
    assert adaptive_payload["attempts"][1]["risk_features"] == {"adjacent_repeat_fraction": 0.1}
    restored = GenerationArtifact.read(destination)
    assert restored == artifact
    assert restored.adaptive_retry is not None
    assert restored.adaptive_retry.selected_attempt.attempt_index == 1


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"selected_attempt_index": 2}, "does not identify"),
        ({"retry_count": 0}, "retry_count must equal"),
        ({"maximum_retries": 0}, "exceeds maximum_retries"),
    ],
)
def test_adaptive_retry_artifact_rejects_inconsistent_selection_and_retry_counts(
    updates: dict[str, object],
    message: str,
) -> None:
    values = _adaptive_retry_values()
    values.update(updates)

    with pytest.raises(ValueError, match=message):
        AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]


def test_adaptive_retry_artifact_requires_contiguous_ordered_attempts() -> None:
    values = _adaptive_retry_values()
    attempts = values["attempts"]
    assert isinstance(attempts, tuple)
    values["attempts"] = tuple(reversed(attempts))

    with pytest.raises(ValueError, match="ordered with contiguous"):
        AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]


def test_adaptive_retry_artifact_validates_aggregate_timings() -> None:
    values = _adaptive_retry_values()
    values["aggregate_timings"] = GenerationTimings(
        denoising_seconds=1.8,
        rendering_seconds=0.4,
        end_to_end_seconds=2.6,
        audio_duration_seconds=2.5,
        denoiser_calls=20,
    )

    with pytest.raises(ValueError, match="aggregate_timings"):
        AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]


def test_adaptive_retry_stop_reason_must_match_final_risk_and_budget() -> None:
    values = _adaptive_retry_values()
    values["stop_reason"] = AdaptiveRetryStopReason.RETRY_BUDGET_EXHAUSTED

    with pytest.raises(ValueError, match="contradicts the selected risk"):
        AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]


def _adaptive_retry_artifact() -> AdaptiveRetryArtifact:
    return AdaptiveRetryArtifact(**_adaptive_retry_values())  # type: ignore[arg-type]


def _adaptive_retry_values() -> dict[str, object]:
    attempts = (
        GenerationAttemptArtifact(
            attempt_index=0,
            seed=7,
            risk_score=0.8,
            risk_features={"adjacent_repeat_fraction": 0.8},
            timings=GenerationTimings(
                denoising_seconds=1,
                rendering_seconds=0.2,
                end_to_end_seconds=1.5,
                audio_duration_seconds=2,
                denoiser_calls=10,
            ),
            candidate_artifact_path=Path("attempts/0.artifact.json"),
            candidate_audio_path=Path("attempts/0.wav"),
            candidate_token_path=Path("attempts/0.tokens"),
            candidate_trace_path=Path("attempts/0.trace"),
        ),
        GenerationAttemptArtifact(
            attempt_index=1,
            seed=11,
            risk_score=0.1,
            risk_features={"adjacent_repeat_fraction": 0.1},
            timings=GenerationTimings(
                denoising_seconds=0.8,
                rendering_seconds=0.2,
                end_to_end_seconds=1.2,
                audio_duration_seconds=2.5,
                denoiser_calls=10,
            ),
            candidate_artifact_path=Path("attempts/1.artifact.json"),
            candidate_audio_path=Path("attempts/1.wav"),
            candidate_token_path=Path("attempts/1.tokens"),
            candidate_trace_path=Path("attempts/1.trace"),
        ),
    )
    return {
        "policy_identity": "adjacent-repeat-threshold-v1",
        "risk_threshold": 0.5,
        "maximum_retries": 1,
        "retry_count": 1,
        "selected_attempt_index": 1,
        "stop_reason": AdaptiveRetryStopReason.RISK_BELOW_THRESHOLD,
        "attempts": attempts,
        "aggregate_timings": GenerationTimings(
            denoising_seconds=1.8,
            rendering_seconds=0.4,
            end_to_end_seconds=3.0,
            audio_duration_seconds=2.5,
            denoiser_calls=20,
        ),
        "shared_overhead_seconds": 0.3,
    }
