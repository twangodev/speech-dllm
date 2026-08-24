from __future__ import annotations

import json
from pathlib import Path

import pytest

from speech_dllm.training.metrics import CompositeMetricSink, JsonlMetricWriter, MetricEvent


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


def test_composite_sink_persists_primary_before_mirror_failure() -> None:
    calls: list[str] = []

    class RecordingSink:
        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.name = name
            self.fail = fail

        def write(self, event: MetricEvent) -> None:
            calls.append(self.name)
            if self.fail:
                raise RuntimeError("mirror unavailable")

    sink = CompositeMetricSink(
        RecordingSink("local"),
        RecordingSink("wandb", fail=True),
    )

    with pytest.raises(RuntimeError, match="mirror unavailable"):
        sink.write(MetricEvent(step=1, split="train", metrics={"loss": 1.0}))

    assert calls == ["local", "wandb"]
