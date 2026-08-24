"""Composition-level validation for every backend name accepted by the CLI."""

from __future__ import annotations

from pydantic import ValidationError

from speech_dllm.backends.cosyvoice3.token_layout import (
    COSYVOICE3_MASK_TOKEN_ID,
    COSYVOICE3_VOCABULARY_SIZE,
)
from speech_dllm.backends.synthetic.settings import SyntheticExperimentSettings
from speech_dllm.experiments import ExperimentRecipe, RecipeValidationIssue


class RegisteredBackendRecipeValidator:
    """Reject recipes that cannot map to a known backend generation plan."""

    def validate_recipe(self, recipe: ExperimentRecipe) -> tuple[RecipeValidationIssue, ...]:
        if recipe.backend.name == "synthetic":
            return self._validate_synthetic(recipe)
        if recipe.backend.name == "cosyvoice3":
            return self._validate_cosyvoice3(recipe)
        if recipe.backend.name == "qwen3_tts":
            return self._validate_qwen3_tts_plan(recipe)
        return (self._issue("backend.name", f"unregistered backend {recipe.backend.name!r}"),)

    def _validate_synthetic(
        self,
        recipe: ExperimentRecipe,
    ) -> tuple[RecipeValidationIssue, ...]:
        try:
            SyntheticExperimentSettings.from_recipe(recipe)
        except (ValueError, ValidationError) as error:
            return (self._issue("backend", str(error)),)
        return ()

    def _validate_cosyvoice3(
        self,
        recipe: ExperimentRecipe,
    ) -> tuple[RecipeValidationIssue, ...]:
        parameters = recipe.backend.parameters
        checks = (
            (
                parameters.get("vocabulary_size") == COSYVOICE3_VOCABULARY_SIZE,
                "backend.parameters.vocabulary_size",
                f"must equal {COSYVOICE3_VOCABULARY_SIZE}",
            ),
            (
                parameters.get("mask_token_id") == COSYVOICE3_MASK_TOKEN_ID,
                "backend.parameters.mask_token_id",
                f"must equal {COSYVOICE3_MASK_TOKEN_ID}",
            ),
            (
                parameters.get("frame_rate_hz") == 25,
                "backend.parameters.frame_rate_hz",
                "must equal 25",
            ),
            (
                recipe.tokens.streams == ("semantic",),
                "tokens.streams",
                "CosyVoice3 generates exactly the semantic stream",
            ),
            (
                recipe.backend.upstream_revision is not None,
                "backend.upstream_revision",
                "must pin the external source checkout",
            ),
            (
                recipe.backend.checkpoint is not None and "@" in recipe.backend.checkpoint,
                "backend.checkpoint",
                "must include an immutable snapshot revision after '@'",
            ),
        )
        return tuple(self._issue(path, message) for valid, path, message in checks if not valid)

    def _validate_qwen3_tts_plan(
        self,
        recipe: ExperimentRecipe,
    ) -> tuple[RecipeValidationIssue, ...]:
        parameters = recipe.backend.parameters
        checks = (
            (
                parameters.get("codebook_count") == 16,
                "backend.parameters.codebook_count",
                "Qwen3-TTS 12 Hz codec must declare 16 codebooks",
            ),
            (
                parameters.get("generated_codebooks") == [0],
                "backend.parameters.generated_codebooks",
                "phase-one semantic diffusion must generate only codebook zero",
            ),
            (
                parameters.get("codec_codebook_size") == 2048,
                "backend.parameters.codec_codebook_size",
                "must match the pinned 12 Hz tokenizer metadata",
            ),
            (
                parameters.get("frame_rate_hz") == 12.5,
                "backend.parameters.frame_rate_hz",
                "must match the pinned 12 Hz tokenizer metadata",
            ),
            (
                recipe.tokens.streams == ("semantic",),
                "tokens.streams",
                "phase one generates only the semantic stream",
            ),
            (
                recipe.backend.upstream_revision is not None,
                "backend.upstream_revision",
                "must pin the external source checkout",
            ),
            (
                recipe.backend.checkpoint is not None and "@" in recipe.backend.checkpoint,
                "backend.checkpoint",
                "must include an immutable snapshot revision after '@'",
            ),
        )
        return tuple(self._issue(path, message) for valid, path, message in checks if not valid)

    @staticmethod
    def _issue(path: str, message: str) -> RecipeValidationIssue:
        return RecipeValidationIssue(path=path, message=message)
