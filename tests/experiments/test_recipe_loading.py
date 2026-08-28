from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from speech_dllm.experiments.experiment_recipe import ExperimentRecipe
from speech_dllm.experiments.recipe_loading import (
    RecipeCapabilityError,
    RecipeValidationIssue,
    load_recipe,
    with_sampling_steps,
)


def _base_recipe() -> dict[str, object]:
    return {
        "experiment": {"name": "fixture", "seed": 42},
        "backend": {"name": "cosyvoice3"},
        "data": {"name": "fixture", "train_splits": ["train", "other"]},
        "model": {
            "initialization": "autoregressive",
            "attention": "prefix_bidirectional_target",
            "preserve_label_shift": True,
        },
        "diffusion": {
            "process": "absorbing_mask",
            "timestep_distribution": "uniform",
            "objective": "masked_x0_cross_entropy",
            "weighting": "inverse_t",
        },
        "length": {"policy": "oracle"},
        "sampling": {
            "steps": 16,
            "proposal": {"name": "nucleus", "top_p": 0.8},
            "confidence": "sampled_probability",
            "schedule": {"name": "time_shift", "shift": 0.5},
        },
        "optimization": {
            "learning_rate": 0.0001,
            "effective_batch_size": 16,
        },
    }


def _write_yaml(path: Path, payload: object) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def test_explicit_inheritance_merges_mappings_and_replaces_lists(tmp_path) -> None:
    base_path = tmp_path / "base.yaml"
    child_path = tmp_path / "child.yaml"
    _write_yaml(base_path, _base_recipe())
    _write_yaml(
        child_path,
        {
            "extends": "base.yaml",
            "experiment": {"name": "child"},
            "data": {"train_splits": ["clean"]},
            "sampling": {"steps": 8},
        },
    )

    resolved = load_recipe(child_path)

    assert resolved.recipe.experiment.name == "child"
    assert resolved.recipe.data.train_splits == ("clean",)
    assert resolved.recipe.sampling.steps == 8
    assert resolved.recipe.sampling.proposal.top_p == 0.8
    assert resolved.source_paths == (base_path.resolve(), child_path.resolve())
    assert len(resolved.digest) == 64


def test_sampling_step_override_changes_canonical_identity(tmp_path: Path) -> None:
    recipe_path = tmp_path / "recipe.yaml"
    _write_yaml(recipe_path, _base_recipe())
    resolved = load_recipe(recipe_path)

    overridden = with_sampling_steps(resolved, 8)

    assert overridden.recipe.sampling.steps == 8
    assert overridden.digest != resolved.digest
    assert overridden.source_paths == resolved.source_paths

    with pytest.raises(ValueError, match="positive"):
        with_sampling_steps(resolved, 0)


def test_adaptive_sampling_configuration_is_typed_and_optional() -> None:
    payload = _base_recipe()
    sampling = payload["sampling"]
    assert isinstance(sampling, dict)
    sampling["adaptive"] = {
        "risk": {"name": "adjacent_repeat"},
        "retry": {
            "name": "risk_threshold",
            "risk_threshold": 0.25,
            "maximum_retries": 1,
            "seed_stride": 1_000_003,
        },
        "selection": {"name": "lowest_risk"},
    }

    recipe = ExperimentRecipe.model_validate(payload)

    assert recipe.sampling.adaptive is not None
    assert recipe.sampling.adaptive.retry.risk_threshold == 0.25
    assert recipe.sampling.adaptive.retry.seed_stride == 1_000_003
    assert recipe.sampling.adaptive.rendering_scope == "selected_attempt"


def test_minimum_risk_improvement_selection_requires_a_positive_typed_margin() -> None:
    payload = _base_recipe()
    sampling = payload["sampling"]
    assert isinstance(sampling, dict)
    sampling["adaptive"] = {
        "risk": {"name": "adjacent_repeat"},
        "retry": {
            "name": "risk_threshold",
            "risk_threshold": 0.25,
        },
        "selection": {
            "name": "minimum_risk_improvement",
            "minimum_risk_improvement": 0.05,
        },
    }

    recipe = ExperimentRecipe.model_validate(payload)

    assert recipe.sampling.adaptive is not None
    assert recipe.sampling.adaptive.selection.minimum_risk_improvement == 0.05

    selection = sampling["adaptive"]["selection"]
    selection.pop("minimum_risk_improvement")
    with pytest.raises(ValidationError, match="requires its improvement margin"):
        ExperimentRecipe.model_validate(payload)


def test_repeat_span_repair_configuration_is_typed_and_bounded() -> None:
    payload = _base_recipe()
    sampling = payload["sampling"]
    assert isinstance(sampling, dict)
    sampling["adaptive"] = {
        "risk": {"name": "adjacent_repeat"},
        "retry": {
            "name": "risk_threshold",
            "risk_threshold": 0.25,
            "maximum_retries": 1,
        },
        "selection": {"name": "lowest_risk"},
        "repair": {
            "name": "repeat_span_remask",
            "minimum_run_frames": 3,
            "preserved_prefix_frames": 1,
            "sampling_steps": 4,
            "schedule": "linear",
        },
    }

    recipe = ExperimentRecipe.model_validate(payload)

    assert recipe.sampling.adaptive is not None
    repair = recipe.sampling.adaptive.repair
    assert repair is not None
    assert repair.name == "repeat_span_remask"
    assert repair.minimum_run_frames == 3
    assert repair.preserved_prefix_frames == 1
    assert repair.sampling_steps == 4
    assert repair.schedule == "linear"
    assert repair.parameters == {}


@pytest.mark.parametrize(
    ("repair_update", "retry_update"),
    (
        ({"minimum_run_frames": 1}, {}),
        ({"preserved_prefix_frames": 3}, {}),
        ({"sampling_steps": 0}, {}),
        ({}, {"maximum_retries": 2}),
    ),
)
def test_repeat_span_repair_rejects_unbounded_configuration(
    repair_update: dict[str, object],
    retry_update: dict[str, object],
) -> None:
    payload = _base_recipe()
    sampling = payload["sampling"]
    assert isinstance(sampling, dict)
    repair = {
        "name": "repeat_span_remask",
        "minimum_run_frames": 3,
        "sampling_steps": 4,
        "schedule": "linear",
        **repair_update,
    }
    retry = {
        "name": "risk_threshold",
        "risk_threshold": 0.25,
        "maximum_retries": 1,
        **retry_update,
    }
    sampling["adaptive"] = {
        "risk": {"name": "adjacent_repeat"},
        "retry": retry,
        "selection": {"name": "lowest_risk"},
        "repair": repair,
    }

    with pytest.raises(ValidationError):
        ExperimentRecipe.model_validate(payload)


def test_adaptive_sampling_rejects_invalid_threshold_and_retry_budget() -> None:
    payload = _base_recipe()
    sampling = payload["sampling"]
    assert isinstance(sampling, dict)
    sampling["adaptive"] = {
        "risk": {"name": "adjacent_repeat"},
        "retry": {
            "name": "risk_threshold",
            "risk_threshold": 1.1,
            "maximum_retries": 0,
        },
        "selection": {"name": "lowest_risk"},
    }

    with pytest.raises(ValidationError):
        ExperimentRecipe.model_validate(payload)


def test_inheritance_cycle_is_rejected(tmp_path) -> None:
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    _write_yaml(first, {"extends": "second.yaml"})
    _write_yaml(second, {"extends": "first.yaml"})

    with pytest.raises(ValueError, match="inheritance cycle"):
        load_recipe(first)


def test_duplicate_yaml_keys_are_rejected(tmp_path) -> None:
    recipe_path = tmp_path / "duplicate.yaml"
    recipe_path.write_text("experiment:\n  name: first\n  name: second\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_recipe(recipe_path)


def test_capability_issues_are_aggregated(tmp_path) -> None:
    class FixtureValidator:
        def validate_recipe(
            self,
            recipe: ExperimentRecipe,
        ) -> tuple[RecipeValidationIssue, ...]:
            assert recipe.backend.name == "cosyvoice3"
            return (
                RecipeValidationIssue(path="tokens.streams", message="unsupported stream"),
                RecipeValidationIssue(path="model.attention", message="unsupported layout"),
            )

    recipe_path = tmp_path / "recipe.yaml"
    _write_yaml(recipe_path, _base_recipe())

    with pytest.raises(RecipeCapabilityError) as raised:
        load_recipe(recipe_path, validators=(FixtureValidator(),))

    assert len(raised.value.issues) == 2


def test_all_tracked_experiment_recipes_resolve() -> None:
    repository_root = Path(__file__).parents[2]
    experiment_paths = tuple(
        path
        for path in sorted((repository_root / "recipes").rglob("*.yaml"))
        if "components" not in path.parts
    )

    assert experiment_paths
    for experiment_path in experiment_paths:
        load_recipe(experiment_path)


def test_wandb_tracking_recipe_is_optional_and_strict() -> None:
    recipe = ExperimentRecipe.model_validate(
        {
            **_base_recipe(),
            "tracking": {
                "wandb": {
                    "project": "speech-dllm",
                    "mode": "offline",
                    "checkpoint_artifacts": "final",
                }
            },
        }
    )

    assert recipe.tracking.wandb is not None
    assert recipe.tracking.wandb.project == "speech-dllm"
    assert recipe.tracking.wandb.checkpoint_artifacts == "final"

    with pytest.raises(ValidationError, match="unexpected"):
        ExperimentRecipe.model_validate(
            {
                **_base_recipe(),
                "tracking": {"wandb": {"project": "speech-dllm", "unexpected": True}},
            }
        )
