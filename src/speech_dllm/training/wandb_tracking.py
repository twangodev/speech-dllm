"""Optional Weights & Biases metric and artifact tracking."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast

from speech_dllm.experiments import ResolvedRecipe
from speech_dllm.training.metrics import MetricEvent

WandbResumeMode = Literal["allow", "must", "never", "auto"]


class WandbUnavailableError(RuntimeError):
    """Raised when W&B tracking is requested without a usable installation."""


@dataclass(frozen=True, slots=True)
class WandbRunConfiguration:
    """Values that establish one W&B run without changing local run identity."""

    project: str
    name: str | None = None
    entity: str | None = None
    run_id: str | None = None
    group: str | None = None
    job_type: str | None = None
    tags: tuple[str, ...] = ()
    config: Mapping[str, object] = field(default_factory=dict[str, object])
    directory: Path | None = None
    resume: WandbResumeMode = "allow"
    mode: Literal["online", "offline"] = "online"

    def __post_init__(self) -> None:
        if not self.project.strip():
            raise ValueError("W&B project cannot be empty")
        for field_name in ("name", "entity", "run_id", "group", "job_type"):
            value = getattr(self, field_name)
            if value is not None and not value.strip():
                raise ValueError(f"W&B {field_name} cannot be empty")
        if any(not tag.strip() for tag in self.tags):
            raise ValueError("W&B tags cannot contain empty values")
        if self.resume == "must" and self.run_id is None:
            raise ValueError("W&B resume='must' requires a run_id")

    def initialization_parameters(self) -> dict[str, object]:
        parameters: dict[str, object] = {
            "project": self.project,
            "config": dict(self.config),
            "tags": list(self.tags),
            "mode": self.mode,
        }
        optional_parameters = {
            "name": self.name,
            "entity": self.entity,
            "id": self.run_id,
            "group": self.group,
            "job_type": self.job_type,
            "dir": str(self.directory) if self.directory is not None else None,
        }
        parameters.update(
            {name: value for name, value in optional_parameters.items() if value is not None}
        )
        if self.run_id is not None:
            parameters["resume"] = self.resume
        return parameters


@dataclass(frozen=True, slots=True)
class WandbArtifactSpec:
    """A local file or directory to publish as an immutable W&B artifact version."""

    path: Path
    name: str
    artifact_type: str
    aliases: tuple[str, ...] = ()
    metadata: Mapping[str, object] = field(default_factory=dict[str, object])

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("W&B artifact name cannot be empty")
        if not self.artifact_type.strip():
            raise ValueError("W&B artifact type cannot be empty")
        if any(not alias.strip() for alias in self.aliases):
            raise ValueError("W&B artifact aliases cannot contain empty values")


class WandbTrackingSink:
    """Mirror local metric events and selected artifacts into one W&B run."""

    def __init__(self, module: _WandbModule, run: _WandbRun) -> None:
        self._module = module
        self._run = run
        self._finished = False

    @classmethod
    def initialize(cls, configuration: WandbRunConfiguration) -> WandbTrackingSink:
        module = _load_wandb()
        run = module.init(**configuration.initialization_parameters())
        run.define_metric("global_step")
        run.define_metric("*", step_metric="global_step")
        return cls(module, run)

    def write(self, event: MetricEvent) -> None:
        """Publish an event using its framework step rather than W&B's event index."""

        payload: dict[str, object] = {"global_step": event.step}
        payload.update(
            {f"{event.split}/{name}": value for name, value in event.metrics.items()}
        )
        payload.update({f"counters/{name}": value for name, value in event.counters.items()})
        self._run.log(payload)

    def publish_artifact(self, specification: WandbArtifactSpec) -> object:
        path = specification.path.expanduser()
        if not path.exists():
            raise FileNotFoundError(f"W&B artifact path does not exist: {path}")

        artifact = self._module.Artifact(
            specification.name,
            type=specification.artifact_type,
            metadata=dict(specification.metadata),
        )
        if path.is_dir():
            artifact.add_dir(str(path))
        else:
            artifact.add_file(str(path))
        aliases = list(specification.aliases) if specification.aliases else None
        return self._run.log_artifact(artifact, aliases=aliases)

    def finish(self, *, exit_code: int = 0) -> None:
        if self._finished:
            return
        self._finished = True
        self._run.finish(exit_code=exit_code)


def initialize_wandb_from_recipe(
    resolved_recipe: ResolvedRecipe,
    *,
    local_run_id: str,
    run_directory: str | Path,
) -> WandbTrackingSink | None:
    """Create the configured W&B mirror, or avoid importing W&B when disabled."""

    settings = resolved_recipe.recipe.tracking.wandb
    if settings is None:
        return None
    experiment = resolved_recipe.recipe.experiment
    tags = tuple(dict.fromkeys((*experiment.tags, *settings.tags)))
    return WandbTrackingSink.initialize(
        WandbRunConfiguration(
            project=settings.project,
            name=settings.run_name or experiment.name,
            entity=settings.entity,
            group=settings.group,
            job_type=settings.job_type,
            tags=tags,
            config={
                "local_run_id": local_run_id,
                "recipe_sha256": resolved_recipe.digest,
                "recipe": resolved_recipe.recipe.model_dump(mode="json"),
            },
            directory=Path(run_directory),
            mode=settings.mode,
        )
    )


class _WandbArtifact(Protocol):
    def add_file(self, local_path: str) -> object: ...

    def add_dir(self, local_path: str) -> object: ...


class _WandbRun(Protocol):
    def define_metric(self, name: str, **kwargs: object) -> object: ...

    def log(self, data: Mapping[str, object]) -> None: ...

    def log_artifact(
        self,
        artifact: _WandbArtifact,
        *,
        aliases: list[str] | None = None,
    ) -> object: ...

    def finish(self, *, exit_code: int = 0) -> None: ...


class _WandbModule(Protocol):
    def init(self, **kwargs: object) -> _WandbRun: ...

    def Artifact(
        self,
        name: str,
        *,
        type: str,
        metadata: Mapping[str, object],
    ) -> _WandbArtifact: ...


def _load_wandb() -> _WandbModule:
    try:
        return cast(_WandbModule, importlib.import_module("wandb"))
    except ModuleNotFoundError as error:
        if error.name != "wandb":
            raise
        raise WandbUnavailableError(
            "Weights & Biases tracking requires the optional 'wandb' package"
        ) from error
