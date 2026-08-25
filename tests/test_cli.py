from pathlib import Path
from types import SimpleNamespace
from typing import Any

from typer.testing import CliRunner

from speech_dllm.cli import app
from speech_dllm.evaluation import ArtifactStatus, EvaluationCase, GenerationArtifact

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_train_command_runs_synthetic_recipe(tmp_path: Path) -> None:
    run_directory = tmp_path / "cli-run"
    result = CliRunner().invoke(
        app,
        [
            "train",
            str(REPOSITORY_ROOT / "recipes/sanity/synthetic_masked_denoising.yaml"),
            "--run-dir",
            str(run_directory),
            "--max-steps",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "completed 1 updates" in result.output
    assert run_directory.is_dir()


def test_sample_command_forwards_traceable_inputs(monkeypatch: Any, tmp_path: Path) -> None:
    checkpoint_directory = tmp_path / "step-00000001"
    checkpoint_directory.mkdir()
    prompt_audio = tmp_path / "prompt.wav"
    prompt_audio.write_bytes(b"prompt")
    output = tmp_path / "sample.wav"
    observed: dict[str, object] = {}

    def run_sample(resolved: Any, **kwargs: object) -> SimpleNamespace:
        observed["sampling_steps"] = resolved.recipe.sampling.steps
        observed.update(kwargs)
        artifact = GenerationArtifact(
            case=EvaluationCase(case_id="sample", target_utterance_id="sample"),
            status=ArtifactStatus.SUCCEEDED,
            recipe_digest="recipe",
            checkpoint_digest="checkpoint",
            predicted_length_frames=42,
        )
        return SimpleNamespace(
            audio_path=output,
            token_path=tmp_path / "sample.tokens.safetensors",
            trace_path=tmp_path / "sample.trace.safetensors",
            artifact_path=tmp_path / "sample.artifact.json",
            artifact=artifact,
            checkpoint_step=100_000,
        )

    monkeypatch.setattr("speech_dllm.cli.run_cosyvoice3_sample", run_sample)
    result = CliRunner().invoke(
        app,
        [
            "sample",
            str(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml"),
            "--checkpoint",
            str(checkpoint_directory),
            "--prompt-audio",
            str(prompt_audio),
            "--prompt-text",
            "Prompt transcript.",
            "--text",
            "Generated sentence.",
            "--output",
            str(output),
            "--sampling-steps",
            "8",
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed["checkpoint_directory"] == checkpoint_directory
    assert observed["prompt_text"] == "Prompt transcript."
    assert observed["target_text"] == "Generated sentence."
    assert observed["sampling_steps"] == 8
    assert '"checkpoint_step": 100000' in result.output
