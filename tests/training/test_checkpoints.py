from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from speech_dllm.runtime.disk_guard import DiskSpacePolicy
from speech_dllm.training.checkpoints import (
    TrainingCheckpointReference,
    TrainingCheckpointStore,
    capture_rng_state,
    restore_rng_state,
)


class IntegerState:
    def __init__(self, value: int) -> None:
        self.value = value

    def state_dict(self) -> dict[str, int]:
        return {"value": self.value}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        self.value = int(state_dict["value"])


def test_python_rng_can_be_replayed() -> None:
    random.seed(1234)
    checkpoint_state = capture_rng_state()
    expected = [random.random() for _ in range(3)]

    restore_rng_state(checkpoint_state)

    assert [random.random() for _ in range(3)] == expected


def test_checkpoint_round_trip_is_immutable_and_updates_latest(tmp_path: Path) -> None:
    store = TrainingCheckpointStore(
        tmp_path / "checkpoints",
        disk_space_policy=DiskSpacePolicy(
            minimum_free_bytes=0,
            minimum_free_fraction=0,
        ),
    )
    original = IntegerState(17)

    checkpoint_path = store.save(
        "step-000001",
        components={"model": original},
        training_state={"global_step": 1, "micro_step": 4},
    )
    original.value = 99
    restored_state = store.load(
        "step-000001",
        components={"model": original},
        restore_rng=False,
    )

    assert checkpoint_path.is_dir()
    assert original.value == 17
    assert restored_state == {"global_step": 1, "micro_step": 4}
    assert store.latest_name() == "step-000001"


def test_checkpoint_can_restore_one_declared_component_for_inference(tmp_path: Path) -> None:
    store = TrainingCheckpointStore(
        tmp_path / "checkpoints",
        disk_space_policy=DiskSpacePolicy(
            minimum_free_bytes=0,
            minimum_free_fraction=0,
        ),
    )
    adaptation = IntegerState(17)
    optimizer = IntegerState(23)
    store.save(
        "step-000001",
        components={"adaptation": adaptation, "optimizer": optimizer},
        training_state={"global_step": 1},
    )
    adaptation.value = 99
    optimizer.value = 101

    restored_state = store.load_selected(
        "step-000001",
        components={"adaptation": adaptation},
    )

    assert adaptation.value == 17
    assert optimizer.value == 101
    assert restored_state == {"global_step": 1}


def test_checkpoint_reference_qualifies_and_restores_one_component(tmp_path: Path) -> None:
    store = TrainingCheckpointStore(
        tmp_path / "checkpoints",
        disk_space_policy=DiskSpacePolicy(
            minimum_free_bytes=0,
            minimum_free_fraction=0,
        ),
    )
    adaptation = IntegerState(17)
    checkpoint_path = store.save(
        "step-000001",
        components={"adaptation": adaptation, "optimizer": IntegerState(23)},
        training_state={"global_step": 1},
    )
    adaptation.value = 99

    reference = TrainingCheckpointReference.resolve(checkpoint_path)
    training_state = reference.load_selected(components={"adaptation": adaptation})

    assert reference.directory == checkpoint_path.resolve()
    assert reference.manifest.global_step == 1
    assert adaptation.value == 17
    assert training_state == {"global_step": 1}


def test_checkpoint_rejects_an_undeclared_selected_component(tmp_path: Path) -> None:
    store = TrainingCheckpointStore(
        tmp_path / "checkpoints",
        disk_space_policy=DiskSpacePolicy(
            minimum_free_bytes=0,
            minimum_free_fraction=0,
        ),
    )
    store.save(
        "step-000001",
        components={"adaptation": IntegerState(17)},
        training_state={"global_step": 1},
    )

    try:
        store.load_selected(
            "step-000001",
            components={"optimizer": IntegerState(23)},
        )
    except ValueError as error:
        assert "optimizer" in str(error)
    else:
        raise AssertionError("undeclared checkpoint components must be rejected")
