from __future__ import annotations

import json
from pathlib import Path

import pytest

from speech_dllm.training.metrics import JsonlMetricWriter, MetricEvent


def test_jsonl_writer_appends_one_canonical_event_per_line(tmp_path: Path) -> None:
    path = tmp_path / "metrics" / "events.jsonl"
    writer = JsonlMetricWriter(path)

    writer.write(MetricEvent(step=1, split="train", metrics={"loss": 2.0}))
    writer.write(MetricEvent(step=2, split="train", metrics={"loss": 1.0}))

    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [event["step"] for event in events] == [1, 2]
    assert events[1]["metrics"] == {"loss": 1.0}


def test_metric_event_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        MetricEvent(step=1, split="train", metrics={"loss": float("nan")})
