from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

from torch import nn


@dataclass(frozen=True)
class LoraAdaptation:
    rank: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]

    def apply(self, model: nn.Module) -> nn.Module:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as error:
            raise RuntimeError("LoRA adaptation requires the 'training' project extra") from error

        available_module_names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
        missing_targets = sorted(set(self.target_modules) - available_module_names)
        if missing_targets:
            raise ValueError(f"LoRA targets are absent from the model: {missing_targets}")

        configuration = LoraConfig(
            r=self.rank,
            lora_alpha=self.alpha,
            lora_dropout=self.dropout,
            target_modules=list(self.target_modules),
            bias="none",
        )
        return cast(nn.Module, get_peft_model(cast(Any, model), configuration))


def freeze_parameters(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(False)
