from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class TrainableParameterState:
    """Checkpoint only parameters deliberately trainable in an adapted backbone."""

    model: nn.Module

    def state_dict(self) -> Mapping[str, Tensor]:
        trainable_names = {
            name for name, parameter in self.model.named_parameters() if parameter.requires_grad
        }
        return {
            name: value.detach().cpu()
            for name, value in self.model.state_dict().items()
            if name in trainable_names
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        expected = {
            name for name, parameter in self.model.named_parameters() if parameter.requires_grad
        }
        supplied = set(state_dict)
        if expected != supplied:
            raise ValueError(
                "trainable checkpoint mismatch; "
                f"missing={sorted(expected - supplied)}, unexpected={sorted(supplied - expected)}"
            )
        current = self.model.state_dict()
        current.update(state_dict)
        self.model.load_state_dict(current, strict=True)
