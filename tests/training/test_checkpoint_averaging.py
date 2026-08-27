from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from speech_dllm.runtime.disk_guard import DiskSpacePolicy
from speech_dllm.training import (
    TrainingCheckpointStore,
    publish_uniform_checkpoint_average,
)


class TensorState:
    def __init__(self, values: Mapping[str, Tensor]) -> None:
        self.values = dict(values)

    def state_dict(self) -> Mapping[str, Tensor]:
        return self.values

    def load_state_dict(self, state_dict: Any) -> None:
        self.values = dict(state_dict)


def test_uniform_checkpoint_average_is_verified_and_records_its_sources(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    source_store = TrainingCheckpointStore(
        source_root,
        disk_space_policy=DiskSpacePolicy(minimum_free_bytes=0, minimum_free_fraction=0),
    )
    first = source_store.save(
        "step-00000001",
        components={
            "adaptation": TensorState(
                {"weight": torch.tensor([1.0, 3.0]), "counter": torch.tensor(7)}
            )
        },
        training_state={"global_step": 1},
    )
    second = source_store.save(
        "step-00000003",
        components={
            "adaptation": TensorState(
                {"weight": torch.tensor([5.0, 7.0]), "counter": torch.tensor(7)}
            )
        },
        training_state={"global_step": 3},
    )

    result = publish_uniform_checkpoint_average(
        (first, second),
        output_root=tmp_path / "derived",
        name="early-soup",
        disk_space_policy=DiskSpacePolicy(minimum_free_bytes=0, minimum_free_fraction=0),
    )

    restored = TensorState({"weight": torch.zeros(2), "counter": torch.tensor(0)})
    derived_store = TrainingCheckpointStore(
        result.checkpoint_directory.parent,
        disk_space_policy=DiskSpacePolicy(minimum_free_bytes=0, minimum_free_fraction=0),
    )
    training_state = derived_store.load_selected(
        result.checkpoint_directory.name,
        components={"adaptation": restored},
    )
    assert torch.equal(restored.values["weight"], torch.tensor([3.0, 5.0]))
    assert restored.values["counter"].item() == 7
    assert [source.global_step for source in result.sources] == [1, 3]
    assert [source.weight for source in result.sources] == [0.5, 0.5]
    assert training_state["derivation"]["kind"] == "uniform_parameter_average"
    assert training_state["global_step"] is None


def test_uniform_checkpoint_average_rejects_incompatible_non_floating_state(
    tmp_path: Path,
) -> None:
    store = TrainingCheckpointStore(
        tmp_path / "source",
        disk_space_policy=DiskSpacePolicy(minimum_free_bytes=0, minimum_free_fraction=0),
    )
    first = store.save(
        "first",
        components={"adaptation": TensorState({"counter": torch.tensor(1)})},
        training_state={},
    )
    second = store.save(
        "second",
        components={"adaptation": TensorState({"counter": torch.tensor(2)})},
        training_state={},
    )

    with pytest.raises(ValueError, match="differs across sources"):
        publish_uniform_checkpoint_average(
            (first, second),
            output_root=tmp_path / "derived",
            disk_space_policy=DiskSpacePolicy(minimum_free_bytes=0, minimum_free_fraction=0),
        )
