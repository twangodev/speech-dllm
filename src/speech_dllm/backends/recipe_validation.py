"""Composition-level validation for every backend name accepted by the CLI."""

from __future__ import annotations

from pydantic import ValidationError

from speech_dllm.backends.cosyvoice3.token_layout import (
    COSYVOICE3_MASK_TOKEN_ID,
    COSYVOICE3_VOCABULARY_SIZE,
)
from speech_dllm.backends.cosyvoice3.training_objective import (
    cosyvoice3_training_objective,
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
        checks: tuple[tuple[bool, str, str], ...] = (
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
        adaptive = recipe.sampling.adaptive
        if adaptive is not None:
            checks += (
                (
                    adaptive.risk.name == "adjacent_repeat",
                    "sampling.adaptive.risk.name",
                    "CosyVoice3 adaptive sampling supports only 'adjacent_repeat' risk",
                ),
                (
                    not adaptive.risk.parameters,
                    "sampling.adaptive.risk.parameters",
                    "CosyVoice3 adjacent-repeat risk does not accept parameters",
                ),
                (
                    adaptive.retry.name == "risk_threshold",
                    "sampling.adaptive.retry.name",
                    "CosyVoice3 adaptive sampling supports only 'risk_threshold' retry",
                ),
                (
                    adaptive.retry.maximum_retries == 1,
                    "sampling.adaptive.retry.maximum_retries",
                    "CosyVoice3 adaptive sampling supports exactly one retry",
                ),
                (
                    not adaptive.retry.parameters,
                    "sampling.adaptive.retry.parameters",
                    "CosyVoice3 risk-threshold retry does not accept parameters",
                ),
                (
                    adaptive.selection.name in {"lowest_risk", "minimum_risk_improvement"},
                    "sampling.adaptive.selection.name",
                    "CosyVoice3 adaptive sampling supports only 'lowest_risk' or "
                    "'minimum_risk_improvement' selection",
                ),
                (
                    not adaptive.selection.parameters,
                    "sampling.adaptive.selection.parameters",
                    "CosyVoice3 adaptive selection does not accept generic parameters",
                ),
                (
                    adaptive.selection.name not in {"lowest_risk", "minimum_risk_improvement"}
                    or (
                        adaptive.selection.name == "lowest_risk"
                        and adaptive.selection.minimum_risk_improvement is None
                    )
                    or (
                        adaptive.selection.name == "minimum_risk_improvement"
                        and adaptive.selection.minimum_risk_improvement is not None
                    ),
                    "sampling.adaptive.selection.minimum_risk_improvement",
                    "CosyVoice3 minimum-risk-improvement selection requires only its "
                    "positive minimum_risk_improvement field",
                ),
            )
            repair = adaptive.repair
            if repair is not None:
                checks += (
                    (
                        repair.name == "repeat_span_remask",
                        "sampling.adaptive.repair.name",
                        "CosyVoice3 adaptive repair supports only 'repeat_span_remask'",
                    ),
                    (
                        repair.minimum_run_frames > 1,
                        "sampling.adaptive.repair.minimum_run_frames",
                        "CosyVoice3 adaptive repair requires minimum_run_frames greater than 1",
                    ),
                    (
                        0 <= repair.preserved_prefix_frames < repair.minimum_run_frames,
                        "sampling.adaptive.repair.preserved_prefix_frames",
                        "CosyVoice3 adaptive repair must preserve fewer frames than "
                        "its minimum run",
                    ),
                    (
                        repair.sampling_steps > 0,
                        "sampling.adaptive.repair.sampling_steps",
                        "CosyVoice3 adaptive repair requires positive sampling_steps",
                    ),
                    (
                        repair.schedule == "linear",
                        "sampling.adaptive.repair.schedule",
                        "CosyVoice3 adaptive repair supports only the 'linear' schedule",
                    ),
                    (
                        not repair.parameters,
                        "sampling.adaptive.repair.parameters",
                        "CosyVoice3 repeat-span repair does not accept generic parameters",
                    ),
                )
        issues = [self._issue(path, message) for valid, path, message in checks if not valid]
        if recipe.diffusion.process == "absorbing_mask":
            try:
                cosyvoice3_training_objective(recipe.diffusion)
            except (TypeError, ValueError) as error:
                issues.append(self._issue("diffusion.objective", str(error)))
        return tuple(issues)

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
