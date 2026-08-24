from __future__ import annotations

import json
from pathlib import Path

import torch

from speech_dllm.backends.synthetic import (
    SyntheticDenoiserArchitecture,
    SyntheticExperimentSettings,
    SyntheticGrammarDataset,
    SyntheticTokenDenoiser,
    run_synthetic_experiment,
)
from speech_dllm.diffusion import AbsorbingMaskCorruption
from speech_dllm.experiments import load_recipe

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
