"""Deterministic YAML inheritance and backend-independent validation hooks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field

from speech_dllm.experiments.experiment_recipe import ExperimentRecipe


class RecipeValidationIssue(BaseModel):
    """A validator-owned incompatibility in a resolved recipe."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    message: str = Field(min_length=1)


class CapabilityValidator(Protocol):
    """Backends can validate recipes without being imported by the loader."""

    def validate_recipe(
        self,
        recipe: ExperimentRecipe,
    ) -> Sequence[RecipeValidationIssue]: ...


class RecipeCapabilityError(ValueError):
    def __init__(self, issues: Sequence[RecipeValidationIssue]) -> None:
        self.issues = tuple(issues)
        rendered = "\n".join(f"- {issue.path}: {issue.message}" for issue in issues)
        super().__init__(f"Recipe is incompatible with selected capabilities:\n{rendered}")


@dataclass(frozen=True, slots=True)
class ResolvedRecipe:
    """A typed recipe together with its exact transitive YAML inputs."""

    recipe: ExperimentRecipe
    source_paths: tuple[Path, ...]
    canonical_json: str
    digest: str


def with_max_steps(resolved: ResolvedRecipe, max_steps: int) -> ResolvedRecipe:
    """Materialize a CLI duration choice into the canonical run identity."""

    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    optimization = resolved.recipe.optimization.model_copy(update={"max_steps": max_steps})
    recipe = resolved.recipe.model_copy(update={"optimization": optimization})
    return _resolved_recipe(recipe, resolved.source_paths)


def with_sampling_steps(resolved: ResolvedRecipe, sampling_steps: int) -> ResolvedRecipe:
    """Materialize an inference-step choice into the canonical sample identity."""

    if sampling_steps <= 0:
        raise ValueError("sampling_steps must be positive")
    sampling = resolved.recipe.sampling.model_copy(update={"steps": sampling_steps})
    recipe = resolved.recipe.model_copy(update={"sampling": sampling})
    return _resolved_recipe(recipe, resolved.source_paths)


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(
    loader: _UniqueKeyLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_recipe(
    path: str | Path,
    *,
    validators: Iterable[CapabilityValidator] = (),
) -> ResolvedRecipe:
    """Resolve explicit inheritance, type-check, validate capabilities, and hash."""

    resolved_payload, source_paths = _resolve_recipe(Path(path), active_paths=())
    recipe = ExperimentRecipe.model_validate(resolved_payload)
    issues = tuple(issue for validator in validators for issue in validator.validate_recipe(recipe))
    if issues:
        raise RecipeCapabilityError(issues)

    return _resolved_recipe(recipe, source_paths)


def _resolved_recipe(
    recipe: ExperimentRecipe,
    source_paths: tuple[Path, ...],
) -> ResolvedRecipe:
    canonical_json = json.dumps(
        recipe.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return ResolvedRecipe(
        recipe=recipe,
        source_paths=source_paths,
        canonical_json=canonical_json,
        digest=hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
    )


def _resolve_recipe(
    path: Path,
    *,
    active_paths: tuple[Path, ...],
) -> tuple[dict[str, Any], tuple[Path, ...]]:
    canonical_path = path.expanduser().resolve()
    if canonical_path in active_paths:
        cycle = " -> ".join(str(item) for item in (*active_paths, canonical_path))
        raise ValueError(f"Recipe inheritance cycle: {cycle}")
    if not canonical_path.is_file():
        raise FileNotFoundError(f"Recipe does not exist: {canonical_path}")

    raw_payload = yaml.load(
        canonical_path.read_text(encoding="utf-8"),
        Loader=_UniqueKeyLoader,
    )
    if not isinstance(raw_payload, dict):
        raise TypeError(f"Recipe root must be a mapping: {canonical_path}")
    payload = dict(raw_payload)
    extends = payload.pop("extends", ())
    parent_references = _normalize_extends(extends, source=canonical_path)

    merged: dict[str, Any] = {}
    sources: list[Path] = []
    next_active_paths = (*active_paths, canonical_path)
    for parent_reference in parent_references:
        parent_path = Path(parent_reference)
        if not parent_path.is_absolute():
            parent_path = canonical_path.parent / parent_path
        parent_payload, parent_sources = _resolve_recipe(
            parent_path,
            active_paths=next_active_paths,
        )
        merged = _deep_merge(merged, parent_payload)
        for source_path in parent_sources:
            if source_path not in sources:
                sources.append(source_path)

    merged = _deep_merge(merged, payload)
    sources.append(canonical_path)
    return merged, tuple(sources)


def _normalize_extends(extends: Any, *, source: Path) -> tuple[str, ...]:
    if extends in (None, ()):
        return ()
    if isinstance(extends, str) and extends.strip():
        return (extends,)
    if isinstance(extends, list) and all(
        isinstance(parent, str) and parent.strip() for parent in extends
    ):
        return tuple(extends)
    raise TypeError(f"extends must be a path or list of paths in {source}")


def _deep_merge(
    inherited: Mapping[str, Any],
    override: Mapping[str, Any],
) -> dict[str, Any]:
    """Merge mappings recursively; every other value, including lists, replaces."""

    merged = dict(inherited)
    for key, override_value in override.items():
        inherited_value = merged.get(key)
        if isinstance(inherited_value, Mapping) and isinstance(override_value, Mapping):
            merged[key] = _deep_merge(inherited_value, override_value)
        else:
            merged[key] = override_value
    return merged
