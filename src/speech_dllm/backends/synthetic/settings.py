"""Typed composition settings for the backend-independent sanity experiment."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from pydantic import BaseModel, ConfigDict, Field, model_validator

from speech_dllm.domain import CodebookRole, CodebookSpec, SpeechTokenLayout
from speech_dllm.experiments import ExperimentRecipe


class _SyntheticSettingsModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SyntheticDataSettings(_SyntheticSettingsModel):
    examples: int = Field(default=128, gt=0)
    sequence_length: int = Field(default=24, gt=0)


class SyntheticTokenSettings(_SyntheticSettingsModel):
    vocabulary_size: int = Field(default=32, gt=1)
    frame_rate_hz: int = Field(default=25, gt=0)


class SyntheticModelSettings(_SyntheticSettingsModel):
    hidden_size: int = Field(default=64, gt=0)
    layer_count: int = Field(default=2, gt=0)
    attention_head_count: int = Field(default=4, gt=0)
    feed_forward_multiplier: int = Field(default=4, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def require_complete_attention_heads(self) -> SyntheticModelSettings:
        if self.hidden_size % self.attention_head_count:
            raise ValueError("hidden_size must be divisible by attention_head_count")
        return self


@dataclass(frozen=True, slots=True)
class SyntheticExperimentSettings:
    data: SyntheticDataSettings
    tokens: SyntheticTokenSettings
    model: SyntheticModelSettings

    @classmethod
    def from_recipe(cls, recipe: ExperimentRecipe) -> SyntheticExperimentSettings:
        incompatibilities = tuple(_recipe_incompatibilities(recipe))
        if incompatibilities:
            formatted = "\n".join(f"- {message}" for message in incompatibilities)
            raise ValueError(f"Recipe is not a synthetic masked-denoising run:\n{formatted}")
        return cls(
            data=SyntheticDataSettings.model_validate(recipe.data.parameters),
            tokens=SyntheticTokenSettings.model_validate(recipe.tokens.parameters),
            model=SyntheticModelSettings.model_validate(recipe.model.parameters),
        )

    @property
    def layout(self) -> SpeechTokenLayout:
        return SpeechTokenLayout(
            codebooks=(
                CodebookSpec(
                    name="semantic",
                    role=CodebookRole.SEMANTIC,
                    vocabulary_size=self.tokens.vocabulary_size,
                    mask_token_id=self.tokens.vocabulary_size,
                ),
            ),
            frame_rate_hz=Fraction(self.tokens.frame_rate_hz, 1),
        )


def _recipe_incompatibilities(recipe: ExperimentRecipe) -> list[str]:
    checks = (
        (recipe.backend.name == "synthetic", "backend.name must be 'synthetic'"),
        (recipe.data.name == "synthetic-token-grammar", "data.name is unsupported"),
        (recipe.tokens.streams == ("semantic",), "tokens.streams must be [semantic]"),
        (recipe.model.initialization == "scratch", "model.initialization must be 'scratch'"),
        (recipe.model.attention == "bidirectional", "model.attention must be 'bidirectional'"),
        (recipe.diffusion.process == "absorbing_mask", "diffusion.process is unsupported"),
        (
            recipe.diffusion.corruption_geometry.name == "independent_token",
            "diffusion.corruption_geometry is unsupported",
        ),
        (
            recipe.diffusion.timestep_distribution == "uniform",
            "diffusion.timestep_distribution is unsupported",
        ),
        (
            recipe.diffusion.objective == "masked_x0_cross_entropy",
            "diffusion.objective is unsupported",
        ),
        (recipe.diffusion.weighting == "inverse_t", "diffusion.weighting is unsupported"),
        (recipe.optimization.engine == "single_process", "optimization.engine is unsupported"),
        (recipe.optimization.optimizer == "adamw", "optimization.optimizer is unsupported"),
    )
    return [message for supported, message in checks if not supported]
