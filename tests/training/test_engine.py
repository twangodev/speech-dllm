from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest

from speech_dllm.training.engine import TrainingLoop, TrainingLoopConfig, TrainingState
from speech_dllm.training.metrics import MetricEvent
from speech_dllm.training.training_step import TrainingStepResult


class FakeRuntime:
    is_main_process = True

    def __init__(self) -> None:
        self.backward_values: list[float] = []
        self.clip_calls = 0

    def backward(self, loss: float) -> None:
        self.backward_values.append(loss)

    def clip_grad_norm_(self, parameters: Any, max_norm: float) -> float:
        list(parameters)
        assert max_norm == 1.0
        self.clip_calls += 1
        return 2.5

    def no_sync(self, model: Any, *, enabled: bool) -> Any:
        return nullcontext()

    def autocast(self) -> Any:
        return nullcontext()

    def wait_for_everyone(self) -> None:
        pass

    def unwrap_model(self, model: Any) -> Any:
        return model


class FakeModel:
    def __init__(self) -> None:
        self.training = True

    def parameters(self) -> list[object]:
        return [object()]

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False


class FakeOptimizer:
    def __init__(self) -> None:
        self.steps = 0
        self.zeroes = 0
        self.param_groups = [{"lr": 0.01}]

    def step(self) -> None:
        self.steps += 1

    def zero_grad(self, *, set_to_none: bool) -> None:
        assert set_to_none
        self.zeroes += 1


class FakeEpochBatchSource:
    def __init__(self) -> None:
        self.requested_epochs: list[int] = []

    def batches_for_epoch(self, epoch: int) -> list[float]:
        self.requested_epochs.append(epoch)
        return [float(epoch + 1)]


class RecordingMetricSink:
    def __init__(self) -> None:
        self.events: list[MetricEvent] = []

    def write(self, event: MetricEvent) -> None:
        self.events.append(event)


def test_checkpoint_training_state_requires_every_non_negative_counter() -> None:
    state = TrainingState.from_checkpoint(
        {
            "global_step": 100_000,
            "micro_step": 100_000,
            "epoch": 1,
            "batches_in_epoch": 25,
            "examples_seen": 1_600_000,
            "selected_tokens_seen": 113_000_000,
        }
    )

    assert state.global_step == 100_000
    with pytest.raises(ValueError, match="fields do not match"):
        TrainingState.from_checkpoint({"global_step": 100_000})
    with pytest.raises(ValueError, match="non-negative integers"):
        TrainingState.from_checkpoint(
            {
                "global_step": -1,
                "micro_step": 100_000,
                "epoch": 1,
                "batches_in_epoch": 25,
                "examples_seen": 1_600_000,
                "selected_tokens_seen": 113_000_000,
            }
        )


def test_training_loop_accumulates_exactly_before_each_update() -> None:
    runtime = FakeRuntime()
    optimizer = FakeOptimizer()
    model = FakeModel()
    validations: list[int] = []
    checkpoints: list[int] = []

    def validate(state: TrainingState) -> dict[str, float]:
        assert not model.training
        validations.append(state.global_step)
        return {"loss": 0.5}

    loop = TrainingLoop(
        config=TrainingLoopConfig(
            max_steps=2,
            gradient_accumulation_steps=2,
            validate_every_steps=2,
            checkpoint_every_steps=1,
        ),
        runtime=runtime,
        model=model,
        optimizer=optimizer,
        training_batches=[1.0, 2.0, 3.0],
        training_step=lambda value: TrainingStepResult(
            loss=value,
            metrics={"loss": value},
            example_count=1,
            selected_token_count=4,
        ),
        validation=validate,
        checkpoint=lambda state: checkpoints.append(state.global_step),
    )

    state = loop.run()

    assert state.global_step == 2
    assert state.micro_step == 4
    assert state.examples_seen == 4
    assert state.selected_tokens_seen == 16
    assert optimizer.steps == 2
    assert runtime.backward_values == [0.5, 1.0, 1.5, 0.5]
    assert runtime.clip_calls == 2
    assert validations == [2]
    assert checkpoints == [1, 2]
    assert model.training


def test_training_loop_requests_explicit_epochs_from_epoch_batch_sources() -> None:
    source = FakeEpochBatchSource()
    loop = TrainingLoop(
        config=TrainingLoopConfig(max_steps=3),
        runtime=FakeRuntime(),
        model=FakeModel(),
        optimizer=FakeOptimizer(),
        training_batches=source,
        training_step=lambda value: TrainingStepResult(
            loss=value,
            metrics={"loss": value},
            example_count=1,
            selected_token_count=1,
        ),
    )

    state = loop.run()

    assert source.requested_epochs == [0, 1, 2]
    assert state.epoch == 2


def test_training_loop_reports_gradient_norm_and_applied_learning_rate() -> None:
    metrics = RecordingMetricSink()
    loop = TrainingLoop(
        config=TrainingLoopConfig(max_steps=1, log_every_steps=1),
        runtime=FakeRuntime(),
        model=FakeModel(),
        optimizer=FakeOptimizer(),
        training_batches=[1.0],
        training_step=lambda value: TrainingStepResult(
            loss=value,
            metrics={"loss": value},
            example_count=1,
            selected_token_count=1,
        ),
        metric_writer=metrics,
    )

    loop.run()

    assert metrics.events[0].metrics == {
        "gradient_norm": 2.5,
        "learning_rate": 0.01,
        "loss": 1.0,
    }
