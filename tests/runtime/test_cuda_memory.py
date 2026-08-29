import pytest
import torch

from speech_dllm.runtime import CudaProcessMemoryLimit


def test_cuda_memory_limit_uses_the_explicit_device_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[float, int]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device: calls.append((fraction, device)),
    )

    CudaProcessMemoryLimit(0.75).apply(torch.device("cuda:2"))

    assert calls == [(0.75, 2)]


def test_cuda_memory_limit_resolves_the_current_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[float, int]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device: calls.append((fraction, device)),
    )

    CudaProcessMemoryLimit.from_optimization_parameters({}).apply(torch.device("cuda"))

    assert calls == [(0.85, 3)]


def test_cuda_memory_limit_is_a_noop_for_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda *_: pytest.fail("CPU execution must not configure the CUDA allocator"),
    )

    CudaProcessMemoryLimit().apply(torch.device("cpu"))


@pytest.mark.parametrize("fraction", (0, -0.1, 1.1, float("inf"), float("nan")))
def test_cuda_memory_limit_rejects_unsafe_fractions(fraction: float) -> None:
    with pytest.raises(ValueError, match="in \\(0, 1]"):
        CudaProcessMemoryLimit(fraction)


def test_cuda_memory_limit_rejects_non_numeric_recipe_values() -> None:
    with pytest.raises(TypeError, match="must be numeric"):
        CudaProcessMemoryLimit.from_optimization_parameters({"maximum_vram_fraction": "0.85"})
