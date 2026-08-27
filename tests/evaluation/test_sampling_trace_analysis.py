from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from speech_dllm.evaluation import (
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    SpeechEvaluationRecord,
    analyze_sampling_traces,
)


def test_sampling_trace_analysis_connects_confidence_and_token_collapse_to_wer(
    tmp_path: Path,
) -> None:
    run_directory = tmp_path / "evaluation"
    records_directory = run_directory / "records"
    samples_directory = run_directory / "samples"
    records_directory.mkdir(parents=True)
    samples_directory.mkdir()
    sample_id = "case-1--seed-7"
    token_path = samples_directory / f"{sample_id}.tokens.safetensors"
    trace_path = samples_directory / f"{sample_id}.trace.safetensors"
    artifact_path = samples_directory / f"{sample_id}.artifact.json"
    audio_path = samples_directory / f"{sample_id}.wav"

    save_file(
        {
            "tokens": torch.tensor([[[1], [1], [2], [3]]]),
            "valid_positions": torch.ones((1, 4), dtype=torch.bool),
        },
        str(token_path),
    )
    save_file(
        {
            "step_000.unknown_before": torch.tensor([4]),
            "step_000.unknown_after": torch.tensor([2]),
            "step_000.committed_positions": torch.tensor(
                [[[True], [True], [False], [False]]]
            ),
            "step_000.confidence": torch.tensor([[[0.9], [0.8], [0.1], [0.1]]]),
            "step_001.unknown_before": torch.tensor([2]),
            "step_001.unknown_after": torch.tensor([0]),
            "step_001.committed_positions": torch.tensor(
                [[[False], [False], [True], [True]]]
            ),
            "step_001.confidence": torch.tensor([[[0.1], [0.1], [0.3], [0.2]]]),
        },
        str(trace_path),
        metadata={"step_count": "2"},
    )
    audio_path.write_bytes(b"audio")
    GenerationArtifact(
        case=EvaluationCase(case_id="case-1", target_utterance_id="target-1"),
        status=ArtifactStatus.SUCCEEDED,
        recipe_digest="recipe",
        checkpoint_digest="checkpoint",
        token_path=token_path,
        audio_path=audio_path,
        trace_path=trace_path,
    ).write(artifact_path)
    record = SpeechEvaluationRecord(
        sample_id=sample_id,
        case_id="case-1",
        seed=7,
        manifest_digest="manifest",
        recipe_digest="recipe",
        checkpoint_digest="checkpoint",
        checkpoint_step=1_000,
        target_text="target words",
        hypothesis="target",
        audio_path=audio_path,
        artifact_path=artifact_path,
        substitutions=0,
        deletions=1,
        insertions=0,
        reference_word_count=2,
        word_error_rate=0.5,
        audio_duration_seconds=1,
        target_words_per_second=2,
        target_characters_per_second=11,
        end_to_end_rtf=0.1,
    )
    record.write(records_directory / f"{sample_id}.json")

    report = analyze_sampling_traces(run_directory)

    assert report.summary.checkpoint_step == 1_000
    assert report.summary.word_error_rate == 0.5
    assert report.summary.mean_committed_confidence == pytest.approx(0.55)
    assert report.summary.word_error_confidence_correlation is None
    trace = report.records[0]
    assert trace.early_half_mean_committed_confidence == pytest.approx(0.85)
    assert trace.late_half_mean_committed_confidence == pytest.approx(0.25)
    assert trace.unique_frame_ratio == pytest.approx(0.75)
    assert trace.adjacent_frame_repeat_rate == pytest.approx(1 / 3)
    assert trace.longest_identical_frame_run == 2
    assert (run_directory / "sampling-trace-analysis.json").is_file()
