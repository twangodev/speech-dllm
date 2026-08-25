from __future__ import annotations

import json
from pathlib import Path

import pytest

from speech_dllm.evaluation.artifacts import (
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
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
