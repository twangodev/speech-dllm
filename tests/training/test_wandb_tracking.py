from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from speech_dllm.training import wandb_tracking
from speech_dllm.training.metrics import MetricEvent
from speech_dllm.training.wandb_tracking import (
    WandbArtifactSpec,
    WandbRunConfiguration,
    WandbTrackingSink,
    WandbUnavailableError,
)


class FakeArtifact:
    def __init__(self, name: str, *, type: str, metadata: dict[str, object]) -> None:
        self.name = name
        self.type = type
        self.metadata = metadata
        self.files: list[str] = []
        self.directories: list[str] = []

    def add_file(self, local_path: str) -> None:
        self.files.append(local_path)

    def add_dir(self, local_path: str) -> None:
        self.directories.append(local_path)


class FakeRun:
    def __init__(self) -> None:
        self.metric_definitions: list[tuple[str, dict[str, object]]] = []
        self.logged: list[dict[str, object]] = []
        self.artifacts: list[tuple[FakeArtifact, list[str] | None]] = []
        self.finished_with: int | None = None

    def define_metric(self, name: str, **kwargs: object) -> None:
        self.metric_definitions.append((name, kwargs))

    def log(self, data: dict[str, object]) -> None:
        self.logged.append(data)

    def log_artifact(
        self,
        artifact: FakeArtifact,
        *,
        aliases: list[str] | None = None,
    ) -> FakeArtifact:
        self.artifacts.append((artifact, aliases))
        return artifact

    def finish(self, *, exit_code: int = 0) -> None:
        self.finished_with = exit_code


class FakeWandb:
    def __init__(self) -> None:
        self.run = FakeRun()
        self.initialization_parameters: dict[str, object] | None = None
        self.created_artifacts: list[FakeArtifact] = []

    def init(self, **kwargs: object) -> FakeRun:
        self.initialization_parameters = kwargs
        return self.run

    def Artifact(self, name: str, *, type: str, metadata: dict[str, object]) -> FakeArtifact:
        artifact = FakeArtifact(name, type=type, metadata=metadata)
        self.created_artifacts.append(artifact)
        return artifact


def test_tracking_sink_namespaces_metrics_and_uses_framework_global_step(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_wandb = FakeWandb()
    monkeypatch.setattr(wandb_tracking.importlib, "import_module", lambda name: fake_wandb)

    sink = WandbTrackingSink.initialize(
        WandbRunConfiguration(
            project="speech-dllm",
            name="delta-smoke",
            run_id="recipe-digest",
            tags=("cosyvoice", "smoke"),
            config={"recipe_sha256": "abc"},
            directory=tmp_path,
        )
    )
    sink.write(
        MetricEvent(
            step=7,
            split="train",
            metrics={"loss": 1.25},
            counters={"selected_tokens_seen": 256},
        )
    )
    sink.finish()

    assert fake_wandb.initialization_parameters == {
        "project": "speech-dllm",
        "config": {"recipe_sha256": "abc"},
        "tags": ["cosyvoice", "smoke"],
        "mode": "online",
        "name": "delta-smoke",
        "id": "recipe-digest",
        "dir": str(tmp_path),
        "resume": "allow",
    }
    assert fake_wandb.run.metric_definitions == [
        ("global_step", {}),
        ("*", {"step_metric": "global_step"}),
    ]
    assert fake_wandb.run.logged == [
        {
            "global_step": 7,
            "train/loss": 1.25,
            "counters/selected_tokens_seen": 256,
        }
    ]
    assert fake_wandb.run.finished_with == 0


def test_finish_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_wandb = FakeWandb()
    monkeypatch.setattr(wandb_tracking.importlib, "import_module", lambda name: fake_wandb)
    sink = WandbTrackingSink.initialize(WandbRunConfiguration(project="speech-dllm"))

    sink.finish(exit_code=1)
    sink.finish(exit_code=0)

    assert fake_wandb.run.finished_with == 1


@pytest.mark.parametrize("artifact_kind", ["file", "directory"])
def test_tracking_sink_publishes_file_and_directory_artifacts(
    artifact_kind: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_wandb = FakeWandb()
    monkeypatch.setattr(wandb_tracking.importlib, "import_module", lambda name: fake_wandb)
    sink = WandbTrackingSink.initialize(WandbRunConfiguration(project="speech-dllm"))
    path = tmp_path / artifact_kind
    path.mkdir() if artifact_kind == "directory" else path.write_text("checkpoint")

    published = sink.publish_artifact(
        WandbArtifactSpec(
            path=path,
            name="step-00000007",
            artifact_type="checkpoint",
            aliases=("latest",),
            metadata={"global_step": 7},
        )
    )

    assert published is fake_wandb.created_artifacts[0]
    artifact, aliases = fake_wandb.run.artifacts[0]
    assert aliases == ["latest"]
    assert artifact.metadata == {"global_step": 7}
    assert artifact.directories == ([str(path)] if artifact_kind == "directory" else [])
    assert artifact.files == ([str(path)] if artifact_kind == "file" else [])


def test_tracking_sink_reports_missing_optional_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_wandb(name: str) -> Any:
        raise ModuleNotFoundError("No module named 'wandb'", name="wandb")

    monkeypatch.setattr(wandb_tracking.importlib, "import_module", missing_wandb)

    with pytest.raises(WandbUnavailableError, match="optional 'wandb' package"):
        WandbTrackingSink.initialize(WandbRunConfiguration(project="speech-dllm"))


def test_tracking_sink_rejects_missing_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_wandb = FakeWandb()
    monkeypatch.setattr(wandb_tracking.importlib, "import_module", lambda name: fake_wandb)
    sink = WandbTrackingSink.initialize(WandbRunConfiguration(project="speech-dllm"))

    with pytest.raises(FileNotFoundError, match="artifact path does not exist"):
        sink.publish_artifact(
            WandbArtifactSpec(
                path=tmp_path / "missing",
                name="checkpoint",
                artifact_type="checkpoint",
            )
        )


def test_run_configuration_requires_an_id_for_mandatory_resume() -> None:
    with pytest.raises(ValueError, match="requires a run_id"):
        WandbRunConfiguration(project="speech-dllm", resume="must")
