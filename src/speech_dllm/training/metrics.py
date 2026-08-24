"""Append-only local metric events suitable for interrupted research runs."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


@dataclass(frozen=True, slots=True)
class MetricEvent:
    step: int
    split: str
    metrics: Mapping[str, float]
    counters: Mapping[str, int] = field(default_factory=dict[str, int])
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError("step cannot be negative")
        if not self.split.strip():
            raise ValueError("split cannot be empty")
        invalid = [name for name, value in self.metrics.items() if not math.isfinite(value)]
        if invalid:
            raise ValueError(f"metrics must be finite: {', '.join(sorted(invalid))}")

    def to_json_dict(self) -> dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "step": self.step,
            "split": self.split,
            "metrics": dict(sorted(self.metrics.items())),
            "counters": dict(sorted(self.counters.items())),
        }


class JsonlMetricWriter:
    """Write each event with one append operation and optional durability."""

    def __init__(self, path: str | Path, *, fsync_each_event: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fsync_each_event = fsync_each_event
        self._lock = Lock()

    def write(self, event: MetricEvent) -> None:
        encoded = (
            json.dumps(event.to_json_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
        with self._lock:
            descriptor = os.open(self.path, flags, 0o644)
            try:
                written = os.write(descriptor, encoded)
                if written != len(encoded):
                    raise OSError(f"partial metric write: wrote {written} of {len(encoded)} bytes")
                if self._fsync_each_event:
                    os.fsync(descriptor)
            finally:
                os.close(descriptor)
