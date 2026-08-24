from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import yaml

from speech_dllm.experiments.provenance import (
    GitState,
    ProvenanceRecord,
    RunDirectory,
    RunRecord,
)
from speech_dllm.experiments.recipe_loading import load_recipe


def _resolved_recipe(tmp_path):
    payload = {
        "experiment": {"name": "fixture"},
        "backend": {"name": "fixture"},
        "data": {"name": "fixture"},
        "model": {
            "initialization": "autoregressive",
            "attention": "prefix_bidirectional_target",
        },
        "diffusion": {
            "process": "absorbing_mask",
            "timestep_distribution": "uniform",
            "objective": "masked_x0_cross_entropy",
            "weighting": "inverse_t",
        },
        "length": {"policy": "oracle"},
        "sampling": {
            "steps": 2,
            "proposal": {"name": "argmax"},
            "confidence": "probability",
            "schedule": {"name": "linear"},
        },
        "optimization": {"learning_rate": 0.001, "effective_batch_size": 1},
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return load_recipe(path)


def test_run_directory_records_resolved_identity_and_contiguous_events(tmp_path) -> None:
    resolved = _resolved_recipe(tmp_path)
    lock_path = tmp_path / "uv.lock"
    lock_path.write_text("fixture lock", encoding="utf-8")
    lock_digest = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    provenance = ProvenanceRecord(
        run_id="fixture-run",
        created_at=datetime.now(timezone.utc),
        recipe_sha256=resolved.digest,
        framework_git=GitState(repository_root=str(tmp_path), commit="abc123", dirty=True),
        dataset_manifest_sha256="a" * 64,
        package_lock_sha256=lock_digest,
        hardware={"gpu": "fixture"},
        precision="bf16",
        seeds={"global": 42},
        deterministic_algorithms=False,
    )
    run = RunDirectory(tmp_path / "run")

    run.initialize(resolved, provenance)
    run.records.append(
        RunRecord(
            sequence=0,
            timestamp=datetime.now(timezone.utc),
            event="status",
            payload={"state": "started"},
        )
    )
    run.records.append(
        RunRecord(
            sequence=1,
            timestamp=datetime.now(timezone.utc),
            event="metric",
            step=1,
            payload={"loss": 0.5},
        )
    )

    assert (run.path / "config.resolved.json").is_file()
    assert (run.path / "provenance.json").is_file()
    assert tuple(record.sequence for record in run.records.read_all()) == (0, 1)
