from pathlib import Path

import pytest

from speech_dllm.backends import RegisteredBackendRecipeValidator
from speech_dllm.experiments import RecipeCapabilityError, load_recipe

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "relative_path",
    (
        "recipes/sanity/synthetic_masked_denoising.yaml",
        "recipes/baselines/cosyvoice3_ar.yaml",
        "recipes/papers/delta_tts/oracle_length.yaml",
        "recipes/papers/delta_tts/prompt_ratio_length.yaml",
        "recipes/papers/llada_tts/cosyvoice3_controlled.yaml",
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
