from torch import nn

from speech_dllm.modeling.trainable_state import TrainableParameterState


def test_trainable_state_excludes_frozen_backbone_weights() -> None:
    model = nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 1))
    model[0].requires_grad_(False)

    state = TrainableParameterState(model).state_dict()

    assert set(state) == {"1.weight", "1.bias"}
    assert all(value.device.type == "cpu" for value in state.values())
