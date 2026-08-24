"""Structured, side-effect-free runtime qualification checks."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol

from speech_dllm.runtime.disk_guard import DiskSpacePolicy


class CheckStatus(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    status: CheckStatus
    summary: str
    details: Mapping[str, object] = field(default_factory=dict[str, object])


class DoctorCheck(Protocol):
    @property
    def name(self) -> str: ...

    def run(self) -> CheckResult: ...


@dataclass(frozen=True, slots=True)
class DoctorReport:
    results: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(result.status not in {CheckStatus.FAIL} for result in self.results)

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        return tuple(result for result in self.results if result.status == CheckStatus.FAIL)


@dataclass(frozen=True, slots=True)
class RuntimeDoctor:
    checks: tuple[DoctorCheck, ...]

    def __init__(self, checks: Iterable[DoctorCheck]) -> None:
        object.__setattr__(self, "checks", tuple(checks))

    def run(self) -> DoctorReport:
        results: list[CheckResult] = []
        for check in self.checks:
            try:
                results.append(check.run())
            except Exception as error:  # A doctor must report every failed check.
                results.append(
                    CheckResult(
                        name=check.name,
                        status=CheckStatus.FAIL,
                        summary=f"check raised {type(error).__name__}: {error}",
                    )
                )
        return DoctorReport(tuple(results))


@dataclass(frozen=True, slots=True)
class PythonVersionCheck:
    minimum: tuple[int, int] = (3, 10)
    maximum_exclusive: tuple[int, int] = (3, 13)
    name: str = "python"

    def run(self) -> CheckResult:
        version = sys.version_info[:2]
        compatible = self.minimum <= version < self.maximum_exclusive
        requirement = (
            f">={self.minimum[0]}.{self.minimum[1]},"
            f"<{self.maximum_exclusive[0]}.{self.maximum_exclusive[1]}"
        )
        return CheckResult(
            name=self.name,
            status=CheckStatus.PASS if compatible else CheckStatus.FAIL,
            summary=f"Python {version[0]}.{version[1]} ({requirement} required)",
            details={"executable": sys.executable, "requirement": requirement},
        )


@dataclass(frozen=True, slots=True)
class DiskSpaceCheck:
    path: Path
    policy: DiskSpacePolicy = field(default_factory=DiskSpacePolicy)
    planned_write_bytes: int = 0
    name: str = "disk-space"

    def run(self) -> CheckResult:
        snapshot = self.policy.inspect(
            self.path,
            planned_write_bytes=self.planned_write_bytes,
        )
        return CheckResult(
            name=self.name,
            status=CheckStatus.PASS if snapshot.has_capacity else CheckStatus.FAIL,
            summary=(
                f"{snapshot.free_after_write_bytes / 1024**3:.1f} GiB free after planned "
                f"write; {snapshot.required_free_bytes / 1024**3:.1f} GiB reserved"
            ),
            details={
                "path": str(snapshot.path),
                "free_bytes": snapshot.free_bytes,
                "free_after_write_bytes": snapshot.free_after_write_bytes,
                "required_free_bytes": snapshot.required_free_bytes,
            },
        )


@dataclass(frozen=True, slots=True)
class ExecutableCheck:
    executable: str
    required: bool = True

    @property
    def name(self) -> str:
        return f"executable:{self.executable}"

    def run(self) -> CheckResult:
        location = shutil.which(self.executable)
        if location:
            return CheckResult(
                name=self.name,
                status=CheckStatus.PASS,
                summary=f"found at {location}",
                details={"path": location},
            )
        return CheckResult(
            name=self.name,
            status=CheckStatus.FAIL if self.required else CheckStatus.WARN,
            summary="not found on PATH",
        )


@dataclass(frozen=True, slots=True)
class PathAccessCheck:
    """Verify a local model, dataset, or cache prerequisite is readable."""

    path: Path
    kind: str
    require_file: bool | None = None

    @property
    def name(self) -> str:
        return f"path:{self.kind}"

    def run(self) -> CheckResult:
        exists = self.path.exists()
        expected_kind = (
            self.require_file is None
            or (self.require_file and self.path.is_file())
            or (not self.require_file and self.path.is_dir())
        )
        readable = exists and os.access(self.path, os.R_OK)
        passed = exists and expected_kind and readable
        if not exists:
            summary = f"missing {self.kind}: {self.path}"
        elif not expected_kind:
            expected = "file" if self.require_file else "directory"
            summary = f"{self.kind} must be a {expected}: {self.path}"
        elif not readable:
            summary = f"{self.kind} is not readable: {self.path}"
        else:
            summary = f"readable at {self.path}"
        return CheckResult(
            self.name,
            CheckStatus.PASS if passed else CheckStatus.FAIL,
            summary,
            {"path": str(self.path)},
        )


@dataclass(frozen=True, slots=True)
class NvidiaSmiCheck:
    """Report host-visible GPU identity, VRAM, driver, and compute capability."""

    name: str = "nvidia-smi"

    def run(self) -> CheckResult:
        executable = shutil.which("nvidia-smi")
        if executable is None:
            return CheckResult(self.name, CheckStatus.FAIL, "nvidia-smi is not on PATH")
        completed = subprocess.run(
            (
                executable,
                "--query-gpu=index,name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ),
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if completed.returncode != 0:
            error = completed.stderr.strip() or completed.stdout.strip()
            return CheckResult(
                self.name,
                CheckStatus.FAIL,
                f"nvidia-smi failed with exit code {completed.returncode}: {error}",
            )

        gpus: list[dict[str, object]] = []
        for line in completed.stdout.splitlines():
            fields = [field.strip() for field in line.split(",")]
            if len(fields) != 5:
                return CheckResult(
                    self.name,
                    CheckStatus.FAIL,
                    f"unexpected nvidia-smi output: {line}",
                )
            index, model, memory_mib, driver, capability = fields
            gpus.append(
                {
                    "index": int(index),
                    "model": model,
                    "memory_mib": int(memory_mib),
                    "driver": driver,
                    "compute_capability": capability,
                }
            )
        if not gpus:
            return CheckResult(self.name, CheckStatus.FAIL, "nvidia-smi reported no GPUs")
        return CheckResult(
            self.name,
            CheckStatus.PASS,
            f"found {len(gpus)} CUDA GPU(s)",
            {"gpus": gpus},
        )


@dataclass(frozen=True, slots=True)
class GitCheckoutCheck:
    path: Path
    expected_revision: str
    require_clean: bool = True
    name: str = "upstream-checkout"

    def run(self) -> CheckResult:
        if not self.path.is_dir():
            return CheckResult(self.name, CheckStatus.FAIL, f"missing checkout: {self.path}")

        head = _git(self.path, "rev-parse", "HEAD")
        is_clean = not _git(self.path, "status", "--porcelain")
        revision_matches = head == self.expected_revision
        passed = revision_matches and (is_clean or not self.require_clean)
        problems: list[str] = []
        if not revision_matches:
            problems.append(f"HEAD is {head}, expected {self.expected_revision}")
        if self.require_clean and not is_clean:
            problems.append("checkout contains local changes")
        return CheckResult(
            name=self.name,
            status=CheckStatus.PASS if passed else CheckStatus.FAIL,
            summary="revision and cleanliness verified" if passed else "; ".join(problems),
            details={"path": str(self.path), "head": head, "clean": is_clean},
        )


@dataclass(frozen=True, slots=True)
class TorchCudaCheck:
    """Qualify CUDA, BF16 backward, and scaled-dot-product attention."""

    require_cuda: bool = True
    name: str = "torch-cuda"

    def run(self) -> CheckResult:
        try:
            torch = importlib.import_module("torch")
        except ModuleNotFoundError:
            return CheckResult(self.name, CheckStatus.FAIL, "PyTorch is not installed")

        cuda_available = bool(torch.cuda.is_available())
        if not cuda_available:
            return CheckResult(
                self.name,
                CheckStatus.FAIL if self.require_cuda else CheckStatus.SKIP,
                "CUDA is not available to PyTorch",
                {"torch_version": torch.__version__},
            )

        device = torch.device("cuda")
        properties = torch.cuda.get_device_properties(device)
        try:
            left = torch.randn((16, 16), device=device, dtype=torch.bfloat16, requires_grad=True)
            right = torch.randn((16, 16), device=device, dtype=torch.bfloat16)
            left.matmul(right).float().mean().backward()
            query = torch.randn((1, 2, 8, 16), device=device, dtype=torch.bfloat16)
            torch.nn.functional.scaled_dot_product_attention(query, query, query)
            torch.cuda.synchronize(device)
        except Exception as error:
            return CheckResult(
                self.name,
                CheckStatus.FAIL,
                f"CUDA qualification failed: {type(error).__name__}: {error}",
                {"device": properties.name, "torch_version": torch.__version__},
            )

        return CheckResult(
            self.name,
            CheckStatus.PASS,
            "CUDA BF16 backward and scaled-dot-product attention passed",
            {
                "device": properties.name,
                "total_memory_bytes": properties.total_memory,
                "compute_capability": f"{properties.major}.{properties.minor}",
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
            },
        )


def _git(path: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ("git", "-C", str(path), *arguments),
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return completed.stdout.strip()
