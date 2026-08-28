"""A compact update-based loop with explicit accumulation and callbacks."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, fields
from typing import Any, Protocol, cast, runtime_checkable

from speech_dllm.training.metrics import MetricEvent, MetricSink
from speech_dllm.training.ports import TrainingRuntime
from speech_dllm.training.training_step import TrainingStepResult


class EmptyTrainingDataError(RuntimeError):
    """Raised when a training iterable produces no batches."""


@dataclass(frozen=True, slots=True)
class TrainingLoopConfig:
    max_steps: int
    gradient_accumulation_steps: int = 1
    log_every_steps: int = 10
    validate_every_steps: int | None = None
    checkpoint_every_steps: int | None = None
    max_gradient_norm: float | None = 1.0

    def __post_init__(self) -> None:
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        for name, value in (
            ("gradient_accumulation_steps", self.gradient_accumulation_steps),
            ("log_every_steps", self.log_every_steps),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        for name, value in (
            ("validate_every_steps", self.validate_every_steps),
            ("checkpoint_every_steps", self.checkpoint_every_steps),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive when set")
        if self.max_gradient_norm is not None and self.max_gradient_norm <= 0:
            raise ValueError("max_gradient_norm must be positive when set")


@dataclass(frozen=True, slots=True)
class TrainingState:
    global_step: int = 0
    micro_step: int = 0
    epoch: int = 0
    batches_in_epoch: int = 0
    examples_seen: int = 0
    selected_tokens_seen: int = 0

    @classmethod
    def from_checkpoint(cls, payload: Mapping[str, object]) -> TrainingState:
        expected_fields = {field.name for field in fields(cls)}
        if set(payload) != expected_fields:
            raise ValueError(
                "checkpoint training-state fields do not match the current engine; "
                f"missing={sorted(expected_fields - set(payload))}, "
                f"unexpected={sorted(set(payload) - expected_fields)}"
            )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in payload.values()
        ):
            raise ValueError("checkpoint training-state counters must be non-negative integers")
        return cls(**cast(dict[str, int], dict(payload)))

    def after_batch(
        self,
        *,
        epoch: int,
        batch_index: int,
        example_count: int,
        selected_token_count: int,
    ) -> TrainingState:
        return TrainingState(
            global_step=self.global_step,
            micro_step=self.micro_step + 1,
            epoch=epoch,
            batches_in_epoch=batch_index + 1,
            examples_seen=self.examples_seen + example_count,
            selected_tokens_seen=self.selected_tokens_seen + selected_token_count,
        )

    def after_update(self) -> TrainingState:
        return TrainingState(
            global_step=self.global_step + 1,
            micro_step=self.micro_step,
            epoch=self.epoch,
            batches_in_epoch=self.batches_in_epoch,
            examples_seen=self.examples_seen,
            selected_tokens_seen=self.selected_tokens_seen,
        )


ValidationCallback = Callable[[TrainingState], Mapping[str, float]]
CheckpointCallback = Callable[[TrainingState], None]


@runtime_checkable
class EpochBatchSource(Protocol):
    """Build a deterministic batch order and augmentations for one explicit epoch."""

    def batches_for_epoch(self, epoch: int) -> Iterable[Any]: ...


class TrainingLoop:
    def __init__(
        self,
        *,
        config: TrainingLoopConfig,
        runtime: TrainingRuntime,
        model: Any,
        optimizer: Any,
        training_batches: Iterable[Any] | EpochBatchSource,
        training_step: Callable[[Any], TrainingStepResult],
        scheduler: Any | None = None,
        metric_writer: MetricSink | None = None,
        validation: ValidationCallback | None = None,
        checkpoint: CheckpointCallback | None = None,
    ) -> None:
        self.config = config
        self.runtime = runtime
        self.model = model
        self.optimizer = optimizer
        self.training_batches = training_batches
        self.training_step = training_step
        self.scheduler = scheduler
        self.metric_writer = metric_writer
        self.validation = validation
        self.checkpoint = checkpoint

    def run(self, initial_state: TrainingState | None = None) -> TrainingState:
        state = initial_state if initial_state is not None else TrainingState()
        if state.global_step >= self.config.max_steps:
            return state

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        metrics_sum: dict[str, float] = {}
        accumulated_batches = 0
        batch_iterator = iter(_resumable_batches(self.training_batches, state))

        while state.global_step < self.config.max_steps:
            epoch, batch_index, batch = next(batch_iterator)
            accumulating = accumulated_batches + 1 < self.config.gradient_accumulation_steps
            with self.runtime.no_sync(self.model, enabled=accumulating):
                with self.runtime.autocast():
                    result = self.training_step(batch)
                    scaled_loss = result.loss / self.config.gradient_accumulation_steps
                loss_value = _loss_value(result.loss)
                if not math.isfinite(loss_value):
                    raise FloatingPointError(
                        f"non-finite training loss at micro-step {state.micro_step}"
                    )
                self.runtime.backward(scaled_loss)

            accumulated_batches += 1
            for name, value in result.metrics.items():
                metrics_sum[name] = metrics_sum.get(name, 0.0) + float(value)
            state = state.after_batch(
                epoch=epoch,
                batch_index=batch_index,
                example_count=result.example_count,
                selected_token_count=result.selected_token_count,
            )
            if accumulated_batches < self.config.gradient_accumulation_steps:
                continue

            gradient_norm: float | None = None
            if self.config.max_gradient_norm is not None:
                clipped_gradient_norm = self.runtime.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_gradient_norm,
                )
                gradient_norm = _loss_value(clipped_gradient_norm)
            learning_rate = _shared_optimizer_learning_rate(self.optimizer)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            state = state.after_update()

            averaged_metrics = {
                name: value / accumulated_batches for name, value in metrics_sum.items()
            }
            if gradient_norm is not None:
                averaged_metrics["gradient_norm"] = gradient_norm
            if learning_rate is not None:
                averaged_metrics["learning_rate"] = learning_rate
            self._after_update(state, averaged_metrics)
            metrics_sum.clear()
            accumulated_batches = 0

        return state

    def _after_update(self, state: TrainingState, training_metrics: Mapping[str, float]) -> None:
        if (
            self.metric_writer is not None
            and self.runtime.is_main_process
            and state.global_step % self.config.log_every_steps == 0
        ):
            self.metric_writer.write(
                MetricEvent(
                    step=state.global_step,
                    split="train",
                    metrics=training_metrics,
                    counters={
                        "micro_step": state.micro_step,
                        "examples_seen": state.examples_seen,
                        "selected_tokens_seen": state.selected_tokens_seen,
                    },
                )
            )

        if _is_due(state.global_step, self.config.validate_every_steps) and self.validation:
            self.model.eval()
            try:
                validation_metrics = self.validation(state)
            finally:
                self.model.train()
            if self.metric_writer is not None and self.runtime.is_main_process:
                self.metric_writer.write(
                    MetricEvent(
                        step=state.global_step,
                        split="validation",
                        metrics=validation_metrics,
                    )
                )

        if _is_due(state.global_step, self.config.checkpoint_every_steps) and self.checkpoint:
            self.runtime.wait_for_everyone()
            if self.runtime.is_main_process:
                self.checkpoint(state)
            self.runtime.wait_for_everyone()


def _resumable_batches(
    training_batches: Iterable[Any] | EpochBatchSource,
    initial_state: TrainingState,
) -> Iterator[tuple[int, int, Any]]:
    epoch = initial_state.epoch
    batches_to_skip = initial_state.batches_in_epoch
    while True:
        produced = False
        epoch_batches = (
            training_batches.batches_for_epoch(epoch)
            if isinstance(training_batches, EpochBatchSource)
            else training_batches
        )
        for batch_index, batch in enumerate(epoch_batches):
            produced = True
            if batch_index < batches_to_skip:
                continue
            yield epoch, batch_index, batch
        if not produced:
            raise EmptyTrainingDataError("training_batches produced no batches")
        epoch += 1
        batches_to_skip = 0


def _loss_value(loss: Any) -> float:
    detached = loss.detach() if hasattr(loss, "detach") else loss
    scalar = detached.item() if hasattr(detached, "item") else detached
    return float(scalar)


def _shared_optimizer_learning_rate(optimizer: Any) -> float | None:
    parameter_groups = getattr(optimizer, "param_groups", None)
    if not parameter_groups:
        return None
    learning_rates = {float(group["lr"]) for group in parameter_groups}
    return learning_rates.pop() if len(learning_rates) == 1 else None


def _is_due(step: int, interval: int | None) -> bool:
    return interval is not None and step % interval == 0
