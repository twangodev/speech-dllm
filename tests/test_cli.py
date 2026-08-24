from pathlib import Path

from typer.testing import CliRunner

from speech_dllm.cli import app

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
