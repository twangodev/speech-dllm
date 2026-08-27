"""Backend-specific runtime choices absent from the paper-level recipe schema."""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from speech_dllm.experiments import ExperimentRecipe


class CosyVoice3TrainingSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    device: str = "cuda"
    tf32: bool = True
    maximum_vram_fraction: float = Field(default=0.85, gt=0, le=1)
    batch_calibration: Literal["length_bucketed", "utterance_id"] = "length_bucketed"
    micro_batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=16, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    adam_beta1: float = Field(default=0.9, gt=0, lt=1)
    adam_beta2: float = Field(default=0.999, gt=0, lt=1)
    adam_epsilon: float = Field(default=1e-8, gt=0)
    scheduler: Literal["constant_with_linear_warmup"] = "constant_with_linear_warmup"
    max_gradient_norm: float | None = Field(default=1.0, gt=0)
    log_every_steps: int = Field(default=10, gt=0)
    checkpoint_every_steps: int = Field(default=1000, gt=0)

    @classmethod
    def from_recipe(cls, recipe: ExperimentRecipe) -> CosyVoice3TrainingSettings:
        if recipe.backend.name != "cosyvoice3":
            raise ValueError("CosyVoice3TrainingSettings requires backend.name='cosyvoice3'")
        return cls.model_validate(recipe.optimization.parameters)

    def validate_effective_batch_size(self, effective_batch_size: int) -> None:
        actual = self.micro_batch_size * self.gradient_accumulation_steps
        if actual != effective_batch_size:
            raise ValueError(
                "single-GPU effective batch size mismatch: "
                f"micro_batch_size({self.micro_batch_size}) * "
                f"gradient_accumulation_steps({self.gradient_accumulation_steps}) = {actual}, "
                f"recipe declares {effective_batch_size}"
            )

    @property
    def parameter_dtype(self) -> torch.dtype:
        """Keep optimizer parameters in FP32 while the runtime autocasts compute."""

        return torch.float32
