from __future__ import annotations

from torch import nn

from speech_dllm.backends.cosyvoice3.training_runner import _enable_gradient_checkpointing


class CheckpointableModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enabled = False

    def gradient_checkpointing_enable(self) -> None:
        self.enabled = True


def test_gradient_checkpointing_finds_the_adapted_transformer() -> None:
    model = nn.Sequential(nn.Linear(2, 2), CheckpointableModule())

    _enable_gradient_checkpointing(model)

    assert model[1].enabled
