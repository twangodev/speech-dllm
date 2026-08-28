"""Atomic local checkpoints including every reproducibility-relevant RNG."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from speech_dllm.runtime.disk_guard import DiskSpacePolicy


class Stateful(Protocol):
    def state_dict(self) -> Mapping[str, Any]: ...

    def load_state_dict(self, state_dict: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class TorchGeneratorState:
    """Checkpoint an explicit generator independently from PyTorch's global RNG."""

    generator: Any

    def state_dict(self) -> Mapping[str, Any]:
        return {"state": self.generator.get_state()}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        if set(state_dict) != {"state"}:
            raise ValueError("TorchGeneratorState requires exactly one 'state' value")
        self.generator.set_state(state_dict["state"])


@dataclass(frozen=True, slots=True)
class RngState:
    python: object
    numpy: object | None
    torch_cpu: object | None
    torch_cuda: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class CheckpointManifest:
    schema_version: int
    name: str
    payload_sha256: str
    components: tuple[str, ...]
    global_step: int | None


@dataclass(frozen=True, slots=True)
class TrainingCheckpointReference:
    """A qualified immutable checkpoint directory and its verified manifest."""

    directory: Path
    manifest: CheckpointManifest

    @classmethod
    def resolve(cls, checkpoint_directory: str | Path) -> TrainingCheckpointReference:
        directory = Path(checkpoint_directory).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"checkpoint directory is missing: {directory}")
        store = TrainingCheckpointStore(directory.parent)
        return cls(directory=directory, manifest=store.read_manifest(directory.name))

    def load_selected(
        self,
        *,
        components: Mapping[str, Stateful],
        map_location: str | Any = "cpu",
    ) -> dict[str, Any]:
        return TrainingCheckpointStore(self.directory.parent).load_selected(
            self.directory.name,
            components=components,
            map_location=map_location,
        )


class TrainingCheckpointStore:
    """Publish immutable checkpoint directories and an atomic latest pointer."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        root: str | Path,
        *,
        disk_space_policy: DiskSpacePolicy | None = None,
    ) -> None:
        self.root = Path(root)
        self.disk_space_policy = disk_space_policy or DiskSpacePolicy()
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        name: str,
        *,
        components: Mapping[str, Stateful],
        training_state: Mapping[str, Any],
        rng_state: RngState | None = None,
    ) -> Path:
        _validate_checkpoint_name(name)
        self.disk_space_policy.require_capacity(self.root)
        destination = self.root / name
        if destination.exists():
            raise FileExistsError(f"checkpoint already exists: {destination}")

        temporary = Path(tempfile.mkdtemp(dir=self.root, prefix=f".{name}."))
        try:
            payload = {
                "components": {
                    component_name: component.state_dict()
                    for component_name, component in sorted(components.items())
                },
                "training_state": dict(training_state),
                "rng_state": rng_state or capture_rng_state(),
            }
            payload_path = temporary / "training-state.pt"
            _torch_save(payload, payload_path)
            payload_sha256 = _sha256(payload_path)
            global_step = training_state.get("global_step")
            manifest = CheckpointManifest(
                schema_version=self.SCHEMA_VERSION,
                name=name,
                payload_sha256=payload_sha256,
                components=tuple(sorted(components)),
                global_step=int(global_step) if global_step is not None else None,
            )
            _write_json(temporary / "manifest.json", asdict(manifest))
            _fsync_directory(temporary)
            os.replace(temporary, destination)
            _fsync_directory(self.root)
            _write_latest(self.root / "latest.json", manifest)
            return destination
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def load(
        self,
        name: str,
        *,
        components: Mapping[str, Stateful],
        restore_rng: bool = True,
        map_location: str | Any = "cpu",
    ) -> dict[str, Any]:
        checkpoint_path = self.root / name
        manifest = self.read_manifest(name)
        expected_components = set(manifest.components)
        supplied_components = set(components)
        if expected_components != supplied_components:
            missing = expected_components - supplied_components
            unexpected = supplied_components - expected_components
            raise ValueError(
                f"checkpoint component mismatch; missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
        payload = self._read_verified_payload(checkpoint_path, manifest, map_location)
        for component_name, component in components.items():
            component.load_state_dict(payload["components"][component_name])
        if restore_rng:
            restore_rng_state(payload["rng_state"])
        return dict(payload["training_state"])

    def load_selected(
        self,
        name: str,
        *,
        components: Mapping[str, Stateful],
        map_location: str | Any = "cpu",
    ) -> dict[str, Any]:
        """Restore a declared component subset without restoring training RNG state."""

        if not components:
            raise ValueError("selected checkpoint components must not be empty")
        checkpoint_path = self.root / name
        manifest = self.read_manifest(name)
        unexpected = set(components).difference(manifest.components)
        if unexpected:
            raise ValueError(
                f"checkpoint does not declare selected components: {sorted(unexpected)}"
            )

        payload = self._read_verified_payload(checkpoint_path, manifest, map_location)
        for component_name, component in components.items():
            component.load_state_dict(payload["components"][component_name])
        return dict(payload["training_state"])

    def read_component_state(
        self,
        name: str,
        component_name: str,
        *,
        map_location: str | Any = "cpu",
    ) -> dict[str, Any]:
        """Read one verified component without constructing its runtime object."""

        checkpoint_path = self.root / name
        manifest = self.read_manifest(name)
        if component_name not in manifest.components:
            raise ValueError(
                f"checkpoint {name!r} does not declare component {component_name!r}"
            )
        payload = self._read_verified_payload(checkpoint_path, manifest, map_location)
        component_state = payload["components"][component_name]
        if not isinstance(component_state, Mapping):
            raise TypeError(f"checkpoint component {component_name!r} is not a state mapping")
        return dict(component_state)

    @staticmethod
    def _read_verified_payload(
        checkpoint_path: Path,
        manifest: CheckpointManifest,
        map_location: str | Any,
    ) -> Mapping[str, Any]:
        payload_path = checkpoint_path / "training-state.pt"
        actual_digest = _sha256(payload_path)
        if actual_digest != manifest.payload_sha256:
            raise OSError(
                f"checkpoint payload digest mismatch: expected {manifest.payload_sha256}, "
                f"found {actual_digest}"
            )
        return cast(Mapping[str, Any], _torch_load(payload_path, map_location=map_location))

    def read_manifest(self, name: str) -> CheckpointManifest:
        _validate_checkpoint_name(name)
        path = self.root / name / "manifest.json"
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        manifest = CheckpointManifest(
            schema_version=int(payload["schema_version"]),
            name=str(payload["name"]),
            payload_sha256=str(payload["payload_sha256"]),
            components=tuple(payload["components"]),
            global_step=payload["global_step"],
        )
        if manifest.schema_version != self.SCHEMA_VERSION:
            raise ValueError(
                f"unsupported checkpoint schema {manifest.schema_version}; "
                f"expected {self.SCHEMA_VERSION}"
            )
        return manifest

    def latest_name(self) -> str | None:
        latest_path = self.root / "latest.json"
        if not latest_path.exists():
            return None
        with latest_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        name = str(payload["name"])
        self.read_manifest(name)
        return name


def capture_rng_state() -> RngState:
    numpy_state: object | None = None
    try:
        numpy = importlib.import_module("numpy")
        numpy_state = numpy.random.get_state()
    except ModuleNotFoundError:
        pass

    torch_cpu: object | None = None
    torch_cuda: tuple[object, ...] = ()
    try:
        torch = importlib.import_module("torch")
        torch_cpu = torch.random.get_rng_state()
        if torch.cuda.is_available():
            torch_cuda = tuple(torch.cuda.get_rng_state_all())
    except ModuleNotFoundError:
        pass
    return RngState(
        python=random.getstate(),
        numpy=numpy_state,
        torch_cpu=torch_cpu,
        torch_cuda=torch_cuda,
    )


def restore_rng_state(state: RngState) -> None:
    random.setstate(cast(tuple[Any, ...], state.python))
    if state.numpy is not None:
        numpy = importlib.import_module("numpy")
        numpy.random.set_state(state.numpy)
    if state.torch_cpu is not None:
        torch = importlib.import_module("torch")
        torch.random.set_rng_state(state.torch_cpu)
        if state.torch_cuda:
            if not torch.cuda.is_available():
                raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
            torch.cuda.set_rng_state_all(list(state.torch_cuda))


def _validate_checkpoint_name(name: str) -> None:
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("checkpoint name must be one non-empty path component")


def _torch_save(payload: object, path: Path) -> None:
    try:
        torch = importlib.import_module("torch")
    except ModuleNotFoundError as error:
        raise RuntimeError("saving training checkpoints requires PyTorch") from error
    torch.save(payload, path)
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _torch_load(path: Path, *, map_location: str | Any) -> Any:
    try:
        torch = importlib.import_module("torch")
    except ModuleNotFoundError as error:
        raise RuntimeError("loading training checkpoints requires PyTorch") from error
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch before the weights_only argument.
        return torch.load(path, map_location=map_location)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_latest(path: Path, manifest: CheckpointManifest) -> None:
    descriptor, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=".latest.")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(
                {"name": manifest.name, "global_step": manifest.global_step},
                stream,
                sort_keys=True,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
