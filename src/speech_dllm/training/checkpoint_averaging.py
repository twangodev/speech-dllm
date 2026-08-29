"""Immutable parameter-space averages derived from verified training checkpoints."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from speech_dllm.runtime.disk_guard import DiskSpacePolicy
from speech_dllm.training.checkpoints import TrainingCheckpointStore


@dataclass(frozen=True, slots=True)
class CheckpointAverageSource:
    checkpoint_directory: Path
    payload_sha256: str
    global_step: int | None
    weight: float


@dataclass(frozen=True, slots=True)
class CheckpointAverageResult:
    checkpoint_directory: Path
    component_name: str
    sources: tuple[CheckpointAverageSource, ...]


CheckpointCombinationSource = CheckpointAverageSource
CheckpointCombinationResult = CheckpointAverageResult


@dataclass(frozen=True, slots=True)
class _StateMapping:
    values: Mapping[str, Tensor]

    def state_dict(self) -> Mapping[str, Tensor]:
        return self.values

    def load_state_dict(self, state_dict: Any) -> None:
        raise TypeError("derived checkpoint state is write-only")


def publish_uniform_checkpoint_average(
    checkpoint_directories: Sequence[str | Path],
    *,
    output_root: str | Path,
    name: str = "uniform-average",
    component_name: str = "adaptation",
    disk_space_policy: DiskSpacePolicy | None = None,
) -> CheckpointAverageResult:
    """Average one tensor component and publish a digest-verified derived checkpoint."""

    source_directories = _resolve_source_directories(checkpoint_directories)
    source_weight = 1.0 / len(source_directories)
    return _publish_checkpoint_combination(
        source_directories,
        (source_weight,) * len(source_directories),
        output_root=output_root,
        name=name,
        component_name=component_name,
        derivation_kind="uniform_parameter_average",
        disk_space_policy=disk_space_policy,
    )


def publish_affine_checkpoint_combination(
    checkpoint_directories: Sequence[str | Path],
    weights: Sequence[float],
    *,
    output_root: str | Path,
    name: str = "affine-combination",
    component_name: str = "adaptation",
    disk_space_policy: DiskSpacePolicy | None = None,
) -> CheckpointCombinationResult:
    """Publish a weighted tensor combination whose finite source weights sum to one."""

    source_directories = _resolve_source_directories(checkpoint_directories)
    source_weights = _validate_affine_weights(weights, len(source_directories))
    return _publish_checkpoint_combination(
        source_directories,
        source_weights,
        output_root=output_root,
        name=name,
        component_name=component_name,
        derivation_kind="affine_parameter_combination",
        disk_space_policy=disk_space_policy,
    )


def _resolve_source_directories(
    checkpoint_directories: Sequence[str | Path],
) -> tuple[Path, ...]:
    source_directories = tuple(
        Path(directory).expanduser().resolve() for directory in checkpoint_directories
    )
    if len(source_directories) < 2:
        raise ValueError("checkpoint combination requires at least two source checkpoints")
    if len(set(source_directories)) != len(source_directories):
        raise ValueError("checkpoint combination sources must be unique")
    return source_directories


def _validate_affine_weights(weights: Sequence[float], source_count: int) -> tuple[float, ...]:
    source_weights = tuple(float(weight) for weight in weights)
    if len(source_weights) != source_count:
        raise ValueError(
            "checkpoint combination requires one weight per source; "
            f"received {len(source_weights)} weights for {source_count} sources"
        )
    if not all(math.isfinite(weight) for weight in source_weights):
        raise ValueError("checkpoint combination weights must be finite")
    weight_sum = math.fsum(source_weights)
    if not math.isclose(weight_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"affine checkpoint weights must sum to one; found {weight_sum}")
    return source_weights


def _publish_checkpoint_combination(
    source_directories: Sequence[Path],
    source_weights: Sequence[float],
    *,
    output_root: str | Path,
    name: str,
    component_name: str,
    derivation_kind: str,
    disk_space_policy: DiskSpacePolicy | None,
) -> CheckpointCombinationResult:
    source_records: list[CheckpointAverageSource] = []
    accumulated_state: dict[str, Tensor] | None = None
    reference_dtypes: dict[str, torch.dtype] = {}

    for source_directory, source_weight in zip(
        source_directories,
        source_weights,
        strict=True,
    ):
        store = TrainingCheckpointStore(source_directory.parent)
        manifest = store.read_manifest(source_directory.name)
        raw_state = store.read_component_state(
            source_directory.name,
            component_name,
            map_location="cpu",
        )
        tensor_state = _require_tensor_state(raw_state, component_name)
        if accumulated_state is None:
            reference_dtypes = {key: value.dtype for key, value in tensor_state.items()}
            accumulated_state = {
                key: _weighted_accumulation_copy(value, source_weight)
                for key, value in tensor_state.items()
            }
        else:
            _accumulate_compatible_state(
                accumulated_state,
                tensor_state,
                reference_dtypes,
                source_weight,
            )
        source_records.append(
            CheckpointAverageSource(
                checkpoint_directory=source_directory,
                payload_sha256=manifest.payload_sha256,
                global_step=manifest.global_step,
                weight=source_weight,
            )
        )

    if accumulated_state is None:
        raise AssertionError("validated checkpoint sources unexpectedly produced no state")
    combined_state = {
        key: _finish_combination(value, reference_dtypes[key])
        for key, value in accumulated_state.items()
    }
    output_store = TrainingCheckpointStore(
        Path(output_root).expanduser().resolve(),
        disk_space_policy=disk_space_policy,
    )
    checkpoint_directory = output_store.save(
        name,
        components={component_name: _StateMapping(combined_state)},
        training_state={
            "global_step": None,
            "derivation": {
                "kind": derivation_kind,
                "component": component_name,
                "sources": [
                    {
                        "checkpoint_directory": str(source.checkpoint_directory),
                        "payload_sha256": source.payload_sha256,
                        "global_step": source.global_step,
                        "weight": source.weight,
                    }
                    for source in source_records
                ],
            },
        },
    )
    return CheckpointAverageResult(
        checkpoint_directory=checkpoint_directory,
        component_name=component_name,
        sources=tuple(source_records),
    )


def _require_tensor_state(
    state: Mapping[str, Any],
    component_name: str,
) -> dict[str, Tensor]:
    if not state:
        raise ValueError(f"checkpoint component {component_name!r} has no state")
    non_tensors = sorted(key for key, value in state.items() if not isinstance(value, Tensor))
    if non_tensors:
        raise TypeError(
            f"checkpoint component {component_name!r} contains non-tensor values: {non_tensors}"
        )
    return {key: value for key, value in state.items() if isinstance(value, Tensor)}


def _weighted_accumulation_copy(value: Tensor, weight: float) -> Tensor:
    if value.is_floating_point():
        return value.to(dtype=torch.float32).mul(weight)
    return value.clone()


def _accumulate_compatible_state(
    accumulated: dict[str, Tensor],
    candidate: Mapping[str, Tensor],
    reference_dtypes: Mapping[str, torch.dtype],
    weight: float,
) -> None:
    if set(candidate) != set(accumulated):
        raise ValueError(
            "checkpoint component keys differ; "
            f"missing={sorted(set(accumulated) - set(candidate))}, "
            f"unexpected={sorted(set(candidate) - set(accumulated))}"
        )
    for key, value in candidate.items():
        reference = accumulated[key]
        if value.shape != reference.shape:
            raise ValueError(
                f"checkpoint tensor {key!r} shape differs: {value.shape} != {reference.shape}"
            )
        if value.dtype != reference_dtypes[key]:
            raise ValueError(
                f"checkpoint tensor {key!r} dtype differs: {value.dtype} != {reference_dtypes[key]}"
            )
        if value.is_floating_point():
            reference.add_(value.to(dtype=torch.float32), alpha=weight)
        elif not torch.equal(reference, value):
            raise ValueError(f"non-floating checkpoint tensor {key!r} differs across sources")


def _finish_combination(value: Tensor, dtype: torch.dtype) -> Tensor:
    if value.is_floating_point():
        return value.to(dtype=dtype)
    return value
