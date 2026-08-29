from pathlib import Path

import pytest

from speech_dllm.backends import RegisteredBackendRecipeValidator
from speech_dllm.experiments import RecipeCapabilityError, load_recipe
from speech_dllm.experiments.experiment_recipe import AdaptiveRepairRecipe

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "relative_path",
    (
        "recipes/sanity/synthetic_masked_denoising.yaml",
        "recipes/baselines/cosyvoice3_ar.yaml",
        "recipes/papers/delta_tts/oracle_length.yaml",
        "recipes/papers/delta_tts/prompt_ratio_length.yaml",
        "recipes/papers/llada_tts/cosyvoice3_controlled.yaml",
        "recipes/calibration/delta_tts/adaptive_retry_10pct.yaml",
        "recipes/calibration/delta_tts/adaptive_repeat_span_repair_hard_q90.yaml",
        "recipes/calibration/delta_tts/adaptive_repeat_span_repair_hard_q90_anchor1_step4.yaml",
        "recipes/calibration/delta_tts/adaptive_repeat_span_repair_hard_q90_anchor1_step8.yaml",
        "recipes/calibration/delta_tts/cosyvoice3_stratified_timestep.yaml",
        "recipes/calibration/delta_tts/cosyvoice3_unclipped_prompt_ratio.yaml",
        "recipes/experiments/delta_tts/cosyvoice3_mixed_span_continuation.yaml",
        "recipes/experiments/delta_tts/cosyvoice3_bounded_span_p10_qualification.yaml",
        "recipes/experiments/delta_tts/cosyvoice3_bounded_span_p25_qualification.yaml",
        "recipes/experiments/delta_tts/cosyvoice3_continuation_control.yaml",
        "recipes/experiments/delta_tts/cosyvoice3_predicted_run_contrastive_qualification.yaml",
        "recipes/experiments/delta_tts/cosyvoice3_semantic_transition_x2_qualification.yaml",
        "recipes/qwen3_tts/semantic_oracle_length.yaml",
    ),
)
def test_tracked_recipe_has_a_valid_registered_backend_plan(relative_path: str) -> None:
    load_recipe(
        REPOSITORY_ROOT / relative_path,
        validators=(RegisteredBackendRecipeValidator(),),
    )


def test_validator_rejects_unknown_backend(tmp_path: Path) -> None:
    source = (REPOSITORY_ROOT / "recipes/sanity/synthetic_masked_denoising.yaml").read_text()
    path = tmp_path / "unknown.yaml"
    path.write_text(source.replace("name: synthetic\n", "name: unknown\n", 1))

    with pytest.raises(RecipeCapabilityError, match="unregistered backend"):
        load_recipe(path, validators=(RegisteredBackendRecipeValidator(),))


def test_delta_recipe_uses_reported_adapter_and_schedule_defaults() -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/papers/delta_tts/oracle_length.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    assert resolved.recipe.model.attention == "bidirectional"
    assert resolved.recipe.model.trainable.lora is not None
    assert resolved.recipe.model.trainable.lora.rank == 64
    assert resolved.recipe.sampling.schedule.shift == 0.3


def test_cosyvoice_adaptive_retry_recipe_matches_the_calibrated_policy() -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_retry_10pct.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    adaptive = resolved.recipe.sampling.adaptive
    assert adaptive is not None
    assert adaptive.risk.name == "adjacent_repeat"
    assert adaptive.risk.parameters == {}
    assert adaptive.retry.name == "risk_threshold"
    assert adaptive.retry.risk_threshold == 0.2199999988079071
    assert adaptive.retry.maximum_retries == 1
    assert adaptive.retry.seed_stride == 1_000_003
    assert adaptive.retry.parameters == {}
    assert adaptive.selection.name == "lowest_risk"
    assert adaptive.selection.parameters == {}


def test_cosyvoice_accepts_minimum_risk_improvement_selection() -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_retry_10pct.yaml"
    )
    adaptive = resolved.recipe.sampling.adaptive
    assert adaptive is not None
    selection = adaptive.selection.model_copy(
        update={
            "name": "minimum_risk_improvement",
            "minimum_risk_improvement": 0.05,
        }
    )
    recipe = resolved.recipe.model_copy(
        update={
            "sampling": resolved.recipe.sampling.model_copy(
                update={"adaptive": adaptive.model_copy(update={"selection": selection})}
            )
        }
    )

    assert RegisteredBackendRecipeValidator().validate_recipe(recipe) == ()


def test_cosyvoice_margin_gated_adaptive_retry_recipe_is_runnable() -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_retry_10pct_margin005.yaml"
    )

    assert RegisteredBackendRecipeValidator().validate_recipe(resolved.recipe) == ()
    adaptive = resolved.recipe.sampling.adaptive
    assert adaptive is not None
    assert adaptive.selection.name == "minimum_risk_improvement"
    assert adaptive.selection.minimum_risk_improvement == 0.005


def repeat_span_repair_recipe() -> AdaptiveRepairRecipe:
    return AdaptiveRepairRecipe.model_validate(
        {
            "name": "repeat_span_remask",
            "minimum_run_frames": 3,
            "sampling_steps": 4,
            "schedule": "linear",
        }
    )


def test_cosyvoice_accepts_bounded_repeat_span_repair() -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_retry_10pct.yaml"
    )
    adaptive = resolved.recipe.sampling.adaptive
    assert adaptive is not None
    recipe = resolved.recipe.model_copy(
        update={
            "sampling": resolved.recipe.sampling.model_copy(
                update={
                    "adaptive": adaptive.model_copy(update={"repair": repeat_span_repair_recipe()})
                }
            )
        }
    )

    assert RegisteredBackendRecipeValidator().validate_recipe(recipe) == ()


def test_cosyvoice_targeted_repair_recipe_pins_hard_set_q90_policy() -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_repeat_span_repair_hard_q90.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    adaptive = resolved.recipe.sampling.adaptive
    assert adaptive is not None
    assert adaptive.retry.risk_threshold == 0.9166666865348816
    assert adaptive.selection.name == "minimum_risk_improvement"
    assert adaptive.selection.minimum_risk_improvement == 0.005
    assert adaptive.repair == repeat_span_repair_recipe()
    assert adaptive.rendering_scope == "all_attempts"


def test_cosyvoice_anchor_preserving_recipes_isolate_repair_step_count() -> None:
    step4 = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/"
        "adaptive_repeat_span_repair_hard_q90_anchor1_step4.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )
    step8 = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/"
        "adaptive_repeat_span_repair_hard_q90_anchor1_step8.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    step4_adaptive = step4.recipe.sampling.adaptive
    step8_adaptive = step8.recipe.sampling.adaptive
    assert step4_adaptive is not None and step4_adaptive.repair is not None
    assert step8_adaptive is not None and step8_adaptive.repair is not None
    assert step4_adaptive.retry == step8_adaptive.retry
    assert step4_adaptive.selection == step8_adaptive.selection
    assert step4_adaptive.rendering_scope == step8_adaptive.rendering_scope == "all_attempts"
    assert step4_adaptive.repair.preserved_prefix_frames == 1
    assert step8_adaptive.repair.preserved_prefix_frames == 1
    assert step4_adaptive.repair.sampling_steps == 4
    assert step8_adaptive.repair.sampling_steps == 8


def test_cosyvoice_span_continuation_recipe_isolates_corruption_geometry() -> None:
    baseline = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")
    continuation = load_recipe(
        REPOSITORY_ROOT / "recipes/experiments/delta_tts/cosyvoice3_mixed_span_continuation.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    baseline_recipe = baseline.recipe
    continuation_recipe = continuation.recipe
    geometry = continuation_recipe.diffusion.corruption_geometry
    assert geometry.name == "mixed_contiguous_span"
    assert geometry.span_probability == 0.5
    assert continuation_recipe.model == baseline_recipe.model
    assert continuation_recipe.data == baseline_recipe.data
    assert continuation_recipe.optimization.learning_rate == 2.0e-5
    assert continuation_recipe.optimization.max_steps == 110_000


def test_cosyvoice_bounded_span_qualification_recipes_isolate_mixture_rate() -> None:
    p10 = load_recipe(
        REPOSITORY_ROOT
        / "recipes/experiments/delta_tts/cosyvoice3_bounded_span_p10_qualification.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )
    p25 = load_recipe(
        REPOSITORY_ROOT
        / "recipes/experiments/delta_tts/cosyvoice3_bounded_span_p25_qualification.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    p10_geometry = p10.recipe.diffusion.corruption_geometry
    p25_geometry = p25.recipe.diffusion.corruption_geometry
    assert p10_geometry.name == p25_geometry.name == "mixed_bounded_span"
    assert p10_geometry.span_probability == 0.1
    assert p25_geometry.span_probability == 0.25
    assert p10_geometry.maximum_span_frames == p25_geometry.maximum_span_frames == 64
    assert p10.recipe.model == p25.recipe.model
    assert p10.recipe.data == p25.recipe.data
    assert p10.recipe.optimization == p25.recipe.optimization
    assert p10.recipe.optimization.max_steps == 101_000


def test_cosyvoice_transition_qualification_isolates_the_training_objective() -> None:
    baseline = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")
    qualification = load_recipe(
        REPOSITORY_ROOT / "recipes/experiments/delta_tts/"
        "cosyvoice3_semantic_transition_x2_qualification.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    assert qualification.recipe.diffusion.objective == (
        "semantic_transition_weighted_masked_x0_cross_entropy"
    )
    assert qualification.recipe.diffusion.parameters == {"transition_multiplier": 2.0}
    assert qualification.recipe.diffusion.corruption_geometry.name == "independent_token"
    assert qualification.recipe.model == baseline.recipe.model
    assert qualification.recipe.data == baseline.recipe.data
    assert qualification.recipe.optimization.max_steps == 101_000


def test_cosyvoice_continuation_control_changes_only_optimization_horizon() -> None:
    baseline = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")
    control = load_recipe(
        REPOSITORY_ROOT / "recipes/experiments/delta_tts/cosyvoice3_continuation_control.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    assert control.recipe.diffusion == baseline.recipe.diffusion
    assert control.recipe.model == baseline.recipe.model
    assert control.recipe.data == baseline.recipe.data
    assert control.recipe.length == baseline.recipe.length
    assert control.recipe.optimization.learning_rate == 0.00002
    assert control.recipe.optimization.warmup_steps == 0
    assert control.recipe.optimization.max_steps == 101_000


def test_cosyvoice_rejects_unknown_transition_objective_parameters() -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/experiments/delta_tts/"
        "cosyvoice3_semantic_transition_x2_qualification.yaml"
    )
    diffusion = resolved.recipe.diffusion.model_copy(
        update={"parameters": {"transition_multiplier": 2.0, "surprise": True}}
    )
    recipe = resolved.recipe.model_copy(update={"diffusion": diffusion})

    issues = RegisteredBackendRecipeValidator().validate_recipe(recipe)

    assert any(
        issue.path == "diffusion.objective" and "surprise" in issue.message for issue in issues
    )


def test_cosyvoice_transition_contrastive_qualification_preserves_base_ce() -> None:
    baseline = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")
    qualification = load_recipe(
        REPOSITORY_ROOT / "recipes/experiments/delta_tts/"
        "cosyvoice3_semantic_transition_contrastive_qualification.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    assert qualification.recipe.diffusion.objective == (
        "semantic_transition_contrastive_masked_x0_cross_entropy"
    )
    assert qualification.recipe.diffusion.parameters == {
        "auxiliary_weight": 0.1,
        "margin": 1.0,
    }
    assert qualification.recipe.diffusion.corruption_geometry.name == "independent_token"
    assert qualification.recipe.model == baseline.recipe.model
    assert qualification.recipe.data == baseline.recipe.data
    assert qualification.recipe.optimization.max_steps == 101_000


def test_cosyvoice_predicted_run_qualification_isolates_sparse_hard_negatives() -> None:
    baseline = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")
    qualification = load_recipe(
        REPOSITORY_ROOT / "recipes/experiments/delta_tts/"
        "cosyvoice3_predicted_run_contrastive_qualification.yaml",
        validators=(RegisteredBackendRecipeValidator(),),
    )

    assert qualification.recipe.diffusion.objective == (
        "predicted_run_contrastive_masked_x0_cross_entropy"
    )
    assert qualification.recipe.diffusion.parameters == {
        "auxiliary_weight": 0.1,
        "margin": 1.0,
        "minimum_run_length": 2,
    }
    assert qualification.recipe.diffusion.corruption_geometry.name == "independent_token"
    assert qualification.recipe.model == baseline.recipe.model
    assert qualification.recipe.data == baseline.recipe.data
    assert qualification.recipe.optimization.max_steps == 101_000


def test_cosyvoice_rejects_unknown_predicted_run_objective_parameters() -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/experiments/delta_tts/"
        "cosyvoice3_predicted_run_contrastive_qualification.yaml"
    )
    diffusion = resolved.recipe.diffusion.model_copy(
        update={"parameters": {**resolved.recipe.diffusion.parameters, "surprise": True}}
    )
    recipe = resolved.recipe.model_copy(update={"diffusion": diffusion})

    issues = RegisteredBackendRecipeValidator().validate_recipe(recipe)

    assert any(
        issue.path == "diffusion.objective" and "surprise" in issue.message for issue in issues
    )


@pytest.mark.parametrize(
    ("repair_update", "expected_path"),
    (
        ({"name": "learned_repair"}, "sampling.adaptive.repair.name"),
        ({"minimum_run_frames": 1}, "sampling.adaptive.repair.minimum_run_frames"),
        (
            {"preserved_prefix_frames": 3},
            "sampling.adaptive.repair.preserved_prefix_frames",
        ),
        ({"sampling_steps": 0}, "sampling.adaptive.repair.sampling_steps"),
        ({"schedule": "cosine"}, "sampling.adaptive.repair.schedule"),
        ({"parameters": {"future": True}}, "sampling.adaptive.repair.parameters"),
    ),
)
def test_cosyvoice_rejects_unsupported_repeat_span_repair_configuration(
    repair_update: dict[str, object],
    expected_path: str,
) -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_retry_10pct.yaml"
    )
    adaptive = resolved.recipe.sampling.adaptive
    assert adaptive is not None
    repair = repeat_span_repair_recipe().model_copy(update=repair_update)
    recipe = resolved.recipe.model_copy(
        update={
            "sampling": resolved.recipe.sampling.model_copy(
                update={"adaptive": adaptive.model_copy(update={"repair": repair})}
            )
        }
    )

    issues = RegisteredBackendRecipeValidator().validate_recipe(recipe)

    assert tuple(issue.path for issue in issues) == (expected_path,)


@pytest.mark.parametrize(
    ("name", "minimum_risk_improvement"),
    (("lowest_risk", 0.05), ("minimum_risk_improvement", None)),
)
def test_cosyvoice_rejects_selection_margin_that_does_not_match_policy(
    name: str,
    minimum_risk_improvement: float | None,
) -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_retry_10pct.yaml"
    )
    adaptive = resolved.recipe.sampling.adaptive
    assert adaptive is not None
    selection = adaptive.selection.model_copy(
        update={
            "name": name,
            "minimum_risk_improvement": minimum_risk_improvement,
        }
    )
    recipe = resolved.recipe.model_copy(
        update={
            "sampling": resolved.recipe.sampling.model_copy(
                update={"adaptive": adaptive.model_copy(update={"selection": selection})}
            )
        }
    )

    issues = RegisteredBackendRecipeValidator().validate_recipe(recipe)

    assert tuple(issue.path for issue in issues) == (
        "sampling.adaptive.selection.minimum_risk_improvement",
    )


def test_cosyvoice_rejects_unsupported_adaptive_runtime_components() -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_retry_10pct.yaml"
    )
    adaptive = resolved.recipe.sampling.adaptive
    assert adaptive is not None
    invalid_adaptive = adaptive.model_copy(
        update={
            "risk": adaptive.risk.model_copy(
                update={"name": "learned_risk", "parameters": {"temperature": 1.0}}
            ),
            "retry": adaptive.retry.model_copy(
                update={
                    "name": "retry_until_safe",
                    "maximum_retries": 2,
                    "parameters": {"minimum_improvement": 0.1},
                }
            ),
            "selection": adaptive.selection.model_copy(
                update={"name": "last_attempt", "parameters": {"prefer_first": True}}
            ),
        }
    )
    invalid_recipe = resolved.recipe.model_copy(
        update={
            "sampling": resolved.recipe.sampling.model_copy(update={"adaptive": invalid_adaptive})
        }
    )

    issues = RegisteredBackendRecipeValidator().validate_recipe(invalid_recipe)

    assert {issue.path for issue in issues} == {
        "sampling.adaptive.risk.name",
        "sampling.adaptive.risk.parameters",
        "sampling.adaptive.retry.name",
        "sampling.adaptive.retry.maximum_retries",
        "sampling.adaptive.retry.parameters",
        "sampling.adaptive.selection.name",
        "sampling.adaptive.selection.parameters",
    }
