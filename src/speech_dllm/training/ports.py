"""Narrow training-runtime ports implemented directly or through Accelerate."""

from __future__ import annotations

import importlib
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Protocol


class TrainingRuntime(Protocol):
    @property
    def is_main_process(self) -> bool: ...

    def backward(self, loss: Any) -> None: ...

    def clip_grad_norm_(self, parameters: Iterable[Any], max_norm: float) -> Any: ...

    def no_sync(self, model: Any, *, enabled: bool) -> AbstractContextManager[None]: ...

    def autocast(self) -> AbstractContextManager[None]: ...

    def wait_for_everyone(self) -> None: ...

    def unwrap_model(self, model: Any) -> Any: ...


class AccelerateRuntime:
    """Adapt the small subset of ``accelerate.Accelerator`` used by the loop."""

    def __init__(self, accelerator: Any) -> None:
        required = (
            "backward",
            "clip_grad_norm_",
            "autocast",
            "wait_for_everyone",
            "unwrap_model",
        )
        missing = [name for name in required if not hasattr(accelerator, name)]
        if missing:
            raise TypeError(f"accelerator is missing required methods: {', '.join(missing)}")
        self._accelerator = accelerator

    @property
    def is_main_process(self) -> bool:
        return bool(self._accelerator.is_main_process)

    def backward(self, loss: Any) -> None:
        self._accelerator.backward(loss)

    def clip_grad_norm_(self, parameters: Iterable[Any], max_norm: float) -> Any:
        return self._accelerator.clip_grad_norm_(parameters, max_norm)

    def no_sync(self, model: Any, *, enabled: bool) -> AbstractContextManager[None]:
        if enabled and hasattr(self._accelerator, "no_sync"):
            return self._accelerator.no_sync(model)
        return nullcontext()

    def autocast(self) -> AbstractContextManager[None]:
        return self._accelerator.autocast()

    def wait_for_everyone(self) -> None:
        self._accelerator.wait_for_everyone()

    def unwrap_model(self, model: Any) -> Any:
        return self._accelerator.unwrap_model(model)


class SingleDeviceRuntime:
    """Direct PyTorch runtime for the default one-GPU execution path."""

    def __init__(self, *, mixed_precision: str | None = "bf16", device_type: str = "cuda") -> None:
        if mixed_precision not in {None, "bf16"}:
            raise ValueError(
                "SingleDeviceRuntime supports unscaled BF16 only; use AccelerateRuntime "
                "for FP16 gradient scaling"
            )
        self._mixed_precision = mixed_precision
        self._device_type = device_type

    @property
    def is_main_process(self) -> bool:
        return True

    def backward(self, loss: Any) -> None:
        loss.backward()

    def clip_grad_norm_(self, parameters: Iterable[Any], max_norm: float) -> Any:
        torch = importlib.import_module("torch")
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    def no_sync(self, model: Any, *, enabled: bool) -> AbstractContextManager[None]:
        del model, enabled
        return nullcontext()

    def autocast(self) -> AbstractContextManager[None]:
        if self._mixed_precision is None or self._device_type == "cpu":
            return nullcontext()
        torch = importlib.import_module("torch")
        return torch.autocast(device_type=self._device_type, dtype=torch.bfloat16)

    def wait_for_everyone(self) -> None:
        return None

    def unwrap_model(self, model: Any) -> Any:
        return model
