from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from speech_dllm.backends.synthetic import (
    SyntheticDenoiserArchitecture,
    SyntheticExperimentSettings,
    SyntheticGrammarDataset,
    SyntheticTokenDenoiser,
    run_synthetic_experiment,
)
from speech_dllm.diffusion import AbsorbingMaskCorruption
from speech_dllm.experiments import load_recipe
from speech_dllm.training import MetricEvent, WandbArtifactSpec

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_RECIPE = REPOSITORY_ROOT / "recipes/sanity/synthetic_masked_denoising.yaml"


def test_synthetic_denoiser_implements_clean_token_prediction_contract() -> None:
    resolved = load_recipe(SYNTHETIC_RECIPE)
    settings = SyntheticExperimentSettings.from_recipe(resolved.recipe)
    dataset = SyntheticGrammarDataset(
        layout=settings.layout,
        example_count=4,
        sequence_length=8,
        batch_size=4,
        device=torch.device("cpu"),
    )
    problem = next(iter(dataset))
    state = AbsorbingMaskCorruption().corrupt(problem, torch.full((4,), 0.5))
    model = SyntheticTokenDenoiser(
        layout=settings.layout,
        architecture=SyntheticDenoiserArchitecture(
            maximum_sequence_length=8,
            hidden_size=16,
            layer_count=1,
            attention_head_count=4,
        ),
    )

    prediction = model.predict_clean_tokens(state, problem.conditioning)

    assert prediction.logits[0].shape == (4, 8, 32)


def test_synthetic_runner_records_train_checkpoint_and_evaluation(tmp_path: Path) -> None:
    resolved = load_recipe(SYNTHETIC_RECIPE)
    run_directory = tmp_path / "synthetic-run"

    result = run_synthetic_experiment(
        resolved,
        run_directory=run_directory,
        repository_root=REPOSITORY_ROOT,
        max_steps=1,
    )

    assert result.final_state.global_step == 1
    assert 0.0 <= result.reconstruction_accuracy <= 1.0
    assert (run_directory / "config.resolved.json").is_file()
    assert (run_directory / "provenance.json").is_file()
    assert (run_directory / "checkpoints/step-00000001/manifest.json").is_file()
    assert (run_directory / "metrics/training.jsonl").is_file()
    evaluation = json.loads(
        (run_directory / "metrics/evaluation.jsonl").read_text(encoding="utf-8")
    )
    assert evaluation["step"] == 1
    statuses = [
        json.loads(line)["payload"]["status"]
        for line in (run_directory / "metrics/events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert statuses == ["running", "completed"]


def test_synthetic_runner_mirrors_metrics_checkpoint_and_lifecycle_to_wandb(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class TrackingSink:
        def __init__(self) -> None:
            self.events: list[MetricEvent] = []
            self.artifacts: list[WandbArtifactSpec] = []
            self.finish_codes: list[int] = []

        def write(self, event: MetricEvent) -> None:
            self.events.append(event)

        def publish_artifact(self, specification: WandbArtifactSpec) -> object:
            self.artifacts.append(specification)
            return specification

        def finish(self, *, exit_code: int = 0) -> None:
            self.finish_codes.append(exit_code)

    recipe_path = tmp_path / "wandb-synthetic.yaml"
    recipe_path.write_text(
        yaml.safe_dump(
            {
                "extends": str(SYNTHETIC_RECIPE),
                "tracking": {
                    "wandb": {
                        "project": "speech-dllm",
                        "checkpoint_artifacts": "final",
                    }
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    tracking_sink = TrackingSink()
    monkeypatch.setattr(
        "speech_dllm.backends.synthetic.runner.initialize_wandb_from_recipe",
        lambda *args, **kwargs: tracking_sink,
    )
    run_directory = tmp_path / "tracked-run"

    run_synthetic_experiment(
        load_recipe(recipe_path),
        run_directory=run_directory,
        repository_root=REPOSITORY_ROOT,
        max_steps=1,
    )

    assert [event.split for event in tracking_sink.events] == ["train", "validation"]
    assert tracking_sink.finish_codes == [0]
    assert len(tracking_sink.artifacts) == 1
    checkpoint_artifact = tracking_sink.artifacts[0]
    assert checkpoint_artifact.path.is_dir()
    assert checkpoint_artifact.aliases == ("step-00000001", "latest", "final")
    assert (run_directory / "metrics/training.jsonl").is_file()
    assert (run_directory / "metrics/evaluation.jsonl").is_file()


def test_synthetic_runner_preserves_local_metric_before_wandb_failure(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class FailingTrackingSink:
        def __init__(self) -> None:
            self.finish_codes: list[int] = []

        def write(self, event: MetricEvent) -> None:
            raise RuntimeError("wandb unavailable during log")

        def finish(self, *, exit_code: int = 0) -> None:
            self.finish_codes.append(exit_code)

    tracking_sink = FailingTrackingSink()
    monkeypatch.setattr(
        "speech_dllm.backends.synthetic.runner.initialize_wandb_from_recipe",
        lambda *args, **kwargs: tracking_sink,
    )
    run_directory = tmp_path / "failed-tracked-run"

    with pytest.raises(RuntimeError, match="wandb unavailable during log"):
        run_synthetic_experiment(
            load_recipe(SYNTHETIC_RECIPE),
            run_directory=run_directory,
            repository_root=REPOSITORY_ROOT,
            max_steps=1,
        )

    assert tracking_sink.finish_codes == [1]
    local_metrics = (
        (run_directory / "metrics/training.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(local_metrics) == 1
    events = [
        json.loads(line)
        for line in (run_directory / "metrics/events.jsonl").read_text().splitlines()
    ]
    assert [event["event"] for event in events] == ["status", "failure"]
