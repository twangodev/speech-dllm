from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from speech_dllm.evaluation.artifacts import (
    AdaptiveRetryArtifact,
    AdaptiveRetryRenderingScope,
    AdaptiveRetryStopReason,
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    GenerationAttemptArtifact,
    GenerationTimings,
    RepeatSpanEvidence,
    RepeatSpanRepairArtifact,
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
    assert "rendering_scope" not in adaptive_payload
    assert "repeat_span_repair" not in adaptive_payload
    restored = GenerationArtifact.read(destination)
    assert restored == artifact
    assert restored.adaptive_retry is not None
    assert restored.adaptive_retry.selected_attempt.attempt_index == 1
    assert restored.adaptive_retry.rendering_scope is AdaptiveRetryRenderingScope.ALL_ATTEMPTS


def test_generation_artifact_round_trips_selected_attempt_only_rendering(
    tmp_path: Path,
) -> None:
    adaptive_retry = AdaptiveRetryArtifact(**_selected_only_retry_values())  # type: ignore[arg-type]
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
    destination = tmp_path / "selected-only.artifact.json"

    artifact.write(destination)

    payload = json.loads(destination.read_text(encoding="utf-8"))
    adaptive_payload = payload["adaptive_retry"]
    assert adaptive_payload["rendering_scope"] == "selected_attempt"
    assert adaptive_payload["attempts"][0]["candidate_audio_path"] is None
    assert adaptive_payload["attempts"][0]["timings"]["rendering_seconds"] == 0
    assert adaptive_payload["attempts"][0]["timings"]["audio_duration_seconds"] == 0
    assert adaptive_payload["attempts"][1]["candidate_audio_path"] == "attempts/1.wav"
    assert GenerationArtifact.read(destination) == artifact


def test_generation_artifact_round_trips_repeat_span_repair_evidence(
    tmp_path: Path,
) -> None:
    values = _selected_only_retry_values()
    values["repeat_span_repair"] = _repeat_span_repair()
    adaptive_retry = AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]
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
    destination = tmp_path / "repeat-repair.artifact.json"

    artifact.write(destination)

    payload = json.loads(destination.read_text(encoding="utf-8"))
    repair_payload = payload["adaptive_retry"]["repeat_span_repair"]
    assert repair_payload == {
        "minimum_run_frames": 3,
        "sampling_steps": 10,
        "seed": 11,
        "spans": [
            {"batch_index": 0, "start_frame": 0, "stop_frame": 3},
            {"batch_index": 0, "start_frame": 4, "stop_frame": 8},
        ],
        "remasked_frame_count": 7,
        "remasked_token_count": 7,
    }
    assert GenerationArtifact.read(destination) == artifact


def test_generation_artifact_round_trips_anchor_preserving_repair_evidence(
    tmp_path: Path,
) -> None:
    values = _selected_only_retry_values()
    values["repeat_span_repair"] = replace(
        _repeat_span_repair(),
        preserved_prefix_frames=1,
        remasked_frame_count=5,
        remasked_token_count=5,
    )
    adaptive_retry = AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]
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
    destination = tmp_path / "anchored-repeat-repair.artifact.json"

    artifact.write(destination)

    payload = json.loads(destination.read_text(encoding="utf-8"))
    repair_payload = payload["adaptive_retry"]["repeat_span_repair"]
    assert repair_payload["preserved_prefix_frames"] == 1
    assert repair_payload["remasked_frame_count"] == 5
    assert GenerationArtifact.read(destination) == artifact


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


def test_selected_only_rendering_requires_audio_for_only_the_selected_attempt() -> None:
    values = _adaptive_retry_values()
    values["rendering_scope"] = AdaptiveRetryRenderingScope.SELECTED_ATTEMPT

    with pytest.raises(ValueError, match="selected_attempt rendering requires audio"):
        AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]

    selected_only_values = _selected_only_retry_values()
    selected_only_values["rendering_scope"] = AdaptiveRetryRenderingScope.ALL_ATTEMPTS
    with pytest.raises(ValueError, match="all_attempts rendering requires audio"):
        AdaptiveRetryArtifact(**selected_only_values)  # type: ignore[arg-type]


def test_attempt_audio_path_and_timings_must_agree() -> None:
    attempt = _adaptive_retry_values()["attempts"]
    assert isinstance(attempt, tuple)
    rendered = attempt[0]

    with pytest.raises(ValueError, match="zero rendering time"):
        replace(rendered, candidate_audio_path=None)

    zero_duration = replace(rendered.timings, audio_duration_seconds=0)
    with pytest.raises(ValueError, match="positive audio duration"):
        replace(rendered, timings=zero_duration)


def test_adaptive_retry_stop_reason_must_match_final_risk_and_budget() -> None:
    values = _adaptive_retry_values()
    values["stop_reason"] = AdaptiveRetryStopReason.RETRY_BUDGET_EXHAUSTED

    with pytest.raises(ValueError, match="contradicts the selected risk"):
        AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]


def test_no_repairable_spans_stops_on_risky_initial_attempt_without_retry() -> None:
    values = _no_repairable_span_values()

    artifact = AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]

    assert artifact.stop_reason is AdaptiveRetryStopReason.NO_REPAIRABLE_SPANS
    assert artifact.retry_count == 0
    assert artifact.selected_attempt_index == 0
    assert artifact.selected_attempt.risk_score >= artifact.risk_threshold

    risky_retry = _adaptive_retry_values()
    risky_retry["stop_reason"] = AdaptiveRetryStopReason.NO_REPAIRABLE_SPANS
    with pytest.raises(ValueError, match="requires zero retries"):
        AdaptiveRetryArtifact(**risky_retry)  # type: ignore[arg-type]

    acceptable = _no_repairable_span_values()
    attempts = acceptable["attempts"]
    assert isinstance(attempts, tuple)
    acceptable["attempts"] = (replace(attempts[0], risk_score=0.1),)
    with pytest.raises(ValueError, match="contradicts an acceptable risk"):
        AdaptiveRetryArtifact(**acceptable)  # type: ignore[arg-type]


def test_repeat_span_repair_matches_exactly_one_repair_attempt() -> None:
    values = _selected_only_retry_values()
    values["repeat_span_repair"] = _repeat_span_repair()

    AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]

    values["repeat_span_repair"] = replace(_repeat_span_repair(), seed=12)
    with pytest.raises(ValueError, match="seed must match"):
        AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]

    values["repeat_span_repair"] = replace(_repeat_span_repair(), sampling_steps=9)
    with pytest.raises(ValueError, match="sampling steps must match"):
        AdaptiveRetryArtifact(**values)  # type: ignore[arg-type]

    no_retry = _no_repairable_span_values()
    no_retry.update(
        maximum_retries=0,
        stop_reason=AdaptiveRetryStopReason.RETRY_BUDGET_EXHAUSTED,
        repeat_span_repair=_repeat_span_repair(),
    )
    with pytest.raises(ValueError, match="exactly one repair attempt"):
        AdaptiveRetryArtifact(**no_retry)  # type: ignore[arg-type]


def test_repeat_span_repair_validates_order_coverage_and_codebook_count() -> None:
    repair = _repeat_span_repair()

    with pytest.raises(ValueError, match="ordered"):
        replace(repair, spans=tuple(reversed(repair.spans)))
    with pytest.raises(ValueError, match="span coverage"):
        replace(repair, remasked_frame_count=8)
    with pytest.raises(ValueError, match="fractional codebook"):
        replace(repair, remasked_token_count=8)
    with pytest.raises(ValueError, match="shorter than minimum"):
        replace(
            repair,
            spans=(RepeatSpanEvidence(0, 0, 2),),
            remasked_frame_count=2,
            remasked_token_count=2,
        )
    with pytest.raises(ValueError, match="smaller than minimum"):
        replace(repair, preserved_prefix_frames=3)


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


def _selected_only_retry_values() -> dict[str, object]:
    values = _adaptive_retry_values()
    attempts = values["attempts"]
    aggregate_timings = values["aggregate_timings"]
    assert isinstance(attempts, tuple)
    assert isinstance(aggregate_timings, GenerationTimings)
    initial = attempts[0]
    selected = attempts[1]
    initial_timings = replace(
        initial.timings,
        rendering_seconds=0,
        audio_duration_seconds=0,
    )
    values.update(
        attempts=(
            replace(
                initial,
                timings=initial_timings,
                candidate_audio_path=None,
            ),
            selected,
        ),
        aggregate_timings=replace(
            aggregate_timings,
            rendering_seconds=selected.timings.rendering_seconds,
        ),
        rendering_scope=AdaptiveRetryRenderingScope.SELECTED_ATTEMPT,
    )
    return values


def _no_repairable_span_values() -> dict[str, object]:
    initial = _adaptive_retry_values()["attempts"]
    assert isinstance(initial, tuple)
    initial_attempt = initial[0]
    return {
        "policy_identity": "adjacent-repeat-targeted-repair-v1",
        "risk_threshold": 0.5,
        "maximum_retries": 1,
        "retry_count": 0,
        "selected_attempt_index": 0,
        "stop_reason": AdaptiveRetryStopReason.NO_REPAIRABLE_SPANS,
        "attempts": (initial_attempt,),
        "aggregate_timings": initial_attempt.timings,
    }


def _repeat_span_repair() -> RepeatSpanRepairArtifact:
    return RepeatSpanRepairArtifact(
        minimum_run_frames=3,
        sampling_steps=10,
        seed=11,
        spans=(
            RepeatSpanEvidence(0, 0, 3),
            RepeatSpanEvidence(0, 4, 8),
        ),
        remasked_frame_count=7,
        remasked_token_count=7,
    )
