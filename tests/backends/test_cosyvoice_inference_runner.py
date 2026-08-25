from pathlib import Path

import pytest
import torch

from speech_dllm.backends.cosyvoice3.inference_runner import _target_lengths
from speech_dllm.experiments import load_recipe

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_prompt_ratio_length_is_composed_from_recipe_parameters() -> None:
    resolved = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")

    lengths = _target_lengths(
        resolved,
        torch.tensor([25]),
        prompt_text=("four",),
        target_text=("eightish",),
        target_frames=None,
    )

    assert lengths.tolist() == [50]


def test_oracle_length_requires_explicit_target_frames() -> None:
    resolved = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/oracle_length.yaml")

    with pytest.raises(ValueError, match="explicit target_frames"):
        _target_lengths(
            resolved,
            torch.tensor([25]),
            prompt_text=("prompt",),
            target_text=("target",),
            target_frames=None,
        )

    assert _target_lengths(
        resolved,
        torch.tensor([25]),
        prompt_text=("prompt",),
        target_text=("target",),
        target_frames=37,
    ).tolist() == [37]
