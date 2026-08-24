"""Prevent large artifacts from exhausting the experiment filesystem."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

GIB = 1024**3


class DiskSpaceError(RuntimeError):
    """Raised before a material write would violate the disk reserve."""


@dataclass(frozen=True, slots=True)
class DiskSpaceSnapshot:
    """A point-in-time view of the filesystem containing ``path``."""

    path: Path
    total_bytes: int
    used_bytes: int
    free_bytes: int
    required_free_bytes: int
    planned_write_bytes: int

    @property
    def free_after_write_bytes(self) -> int:
        return self.free_bytes - self.planned_write_bytes

    @property
    def has_capacity(self) -> bool:
        return self.free_after_write_bytes >= self.required_free_bytes


class DiskUsage(Protocol):
    @property
    def total(self) -> int: ...

    @property
    def used(self) -> int: ...

    @property
    def free(self) -> int: ...


DiskUsageReader = Callable[[Path], DiskUsage]


@dataclass(frozen=True, slots=True)
class DiskSpacePolicy:
    """Require both an absolute and proportional reserve after a write."""

    minimum_free_bytes: int = 100 * GIB
    minimum_free_fraction: float = 0.10

    def __post_init__(self) -> None:
        if self.minimum_free_bytes < 0:
            raise ValueError("minimum_free_bytes cannot be negative")
        if not 0.0 <= self.minimum_free_fraction < 1.0:
            raise ValueError("minimum_free_fraction must be in [0, 1)")

    def inspect(
        self,
        path: str | Path,
        *,
        planned_write_bytes: int = 0,
        usage_reader: DiskUsageReader = shutil.disk_usage,
    ) -> DiskSpaceSnapshot:
        if planned_write_bytes < 0:
            raise ValueError("planned_write_bytes cannot be negative")

        resolved_path = _nearest_existing_path(Path(path))
        usage = usage_reader(resolved_path)
        proportional_reserve = int(usage.total * self.minimum_free_fraction)
        required_free_bytes = max(self.minimum_free_bytes, proportional_reserve)
        return DiskSpaceSnapshot(
            path=resolved_path,
            total_bytes=usage.total,
            used_bytes=usage.used,
            free_bytes=usage.free,
            required_free_bytes=required_free_bytes,
            planned_write_bytes=planned_write_bytes,
        )

    def require_capacity(
        self,
        path: str | Path,
        *,
        planned_write_bytes: int = 0,
        usage_reader: DiskUsageReader = shutil.disk_usage,
    ) -> DiskSpaceSnapshot:
        snapshot = self.inspect(
            path,
            planned_write_bytes=planned_write_bytes,
            usage_reader=usage_reader,
        )
        if not snapshot.has_capacity:
            raise DiskSpaceError(
                f"write blocked on {snapshot.path}: "
                f"{_format_gib(snapshot.free_after_write_bytes)} GiB would remain, "
                f"but {_format_gib(snapshot.required_free_bytes)} GiB is reserved"
            )
        return snapshot


def _nearest_existing_path(path: Path) -> Path:
    candidate = path.expanduser().resolve(strict=False)
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            raise FileNotFoundError(f"cannot find an existing parent for {path}")
        candidate = parent
    return candidate


def _format_gib(byte_count: int) -> str:
    return f"{byte_count / GIB:.1f}"
