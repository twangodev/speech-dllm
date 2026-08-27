"""Composition root for an executable, fully recorded synthetic experiment."""

from __future__ import annotations

import hashlib
import json
import random
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from pydantic import JsonValue

from speech_dllm.backends.synthetic.denoiser import (
    SyntheticDenoiserArchitecture,
    SyntheticTokenDenoiser,
)
from speech_dllm.backends.synthetic.grammar import (
    SyntheticGrammarConditioning,
    SyntheticGrammarDataset,
)
from speech_dllm.backends.synthetic.settings import SyntheticExperimentSettings
from speech_dllm.diffusion import (
    AbsorbingMaskCorruption,
    MaskedCleanTokenCrossEntropy,
    UniformNoiseLevelDistribution,
)
from speech_dllm.domain import DenoisingState
from speech_dllm.experiments import (
    ProvenanceRecord,
    ResolvedRecipe,
    RunDirectory,
    RunRecord,
    capture_git_state,
    with_max_steps,
)
from speech_dllm.experiments.provenance import sha256_file
from speech_dllm.runtime.disk_guard import GIB, DiskSpacePolicy
from speech_dllm.sampling import CategoricalTokenProposal, IterativeMaskedSampler
from speech_dllm.training import (
    CompositeMetricSink,
    JsonlMetricWriter,
    MaskedDenoisingTrainingStep,
    MetricEvent,
    SingleDeviceRuntime,
    TorchGeneratorState,
    TrainingCheckpointStore,
    TrainingLoop,
    TrainingLoopConfig,
    TrainingState,
    WandbArtifactSpec,
    WandbTrackingSink,
    initialize_wandb_from_recipe,
)


@dataclass(frozen=True, slots=True)
class SyntheticRunResult:
    run_directory: Path
    final_state: TrainingState
    reconstruction_accuracy: float


def run_synthetic_experiment(
    resolved_recipe: ResolvedRecipe,
    *,
    run_directory: str | Path,
    repository_root: str | Path,
    device: str = "cpu",
    max_steps: int | None = None,
) -> SyntheticRunResult:
    """Train, checkpoint, sample, and evaluate the synthetic recipe."""

    if max_steps is not None:
        resolved_recipe = with_max_steps(resolved_recipe, max_steps)
    recipe = resolved_recipe.recipe
    settings = SyntheticExperimentSettings.from_recipe(recipe)
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    total_steps = recipe.optimization.max_steps
    if total_steps is None or total_steps <= 0:
        raise ValueError("A positive max_steps value is required")

    _seed_everything(recipe.experiment.seed)
    dataset = SyntheticGrammarDataset(
        layout=settings.layout,
        example_count=settings.data.examples,
        sequence_length=settings.data.sequence_length,
        batch_size=recipe.optimization.effective_batch_size,
        device=selected_device,
    )
    run = RunDirectory(run_directory)
    repository = Path(repository_root).resolve()
    lock_path = repository / "uv.lock"
    provenance = ProvenanceRecord(
        run_id=run.path.name,
        created_at=datetime.now(timezone.utc),
        recipe_sha256=resolved_recipe.digest,
        framework_git=capture_git_state(repository),
        dataset_manifest_sha256=dataset.digest,
        package_lock_sha256=sha256_file(lock_path),
        hardware=_hardware_identity(selected_device),
        precision=recipe.optimization.precision,
        seeds={
            "python": recipe.experiment.seed,
            "numpy": recipe.experiment.seed,
            "torch": recipe.experiment.seed,
        },
        deterministic_algorithms=False,
    )
    run.initialize(resolved_recipe, provenance)
    run.records.append(
        RunRecord(
            sequence=0,
            timestamp=datetime.now(timezone.utc),
            event="status",
            payload={"status": "running", "device": str(selected_device)},
        )
    )

    wandb_sink: WandbTrackingSink | None = None
    try:
        wandb_sink = initialize_wandb_from_recipe(
            resolved_recipe,
            local_run_id=run.path.name,
            run_directory=run.path,
        )
        local_metric_sink = JsonlMetricWriter(run.path / "metrics" / "training.jsonl")
        metric_sink = (
            CompositeMetricSink(local_metric_sink, wandb_sink)
            if wandb_sink is not None
            else local_metric_sink
        )
        model = SyntheticTokenDenoiser(
            layout=settings.layout,
            architecture=SyntheticDenoiserArchitecture(
                maximum_sequence_length=settings.data.sequence_length,
                hidden_size=settings.model.hidden_size,
                layer_count=settings.model.layer_count,
                attention_head_count=settings.model.attention_head_count,
                feed_forward_multiplier=settings.model.feed_forward_multiplier,
                dropout=settings.model.dropout,
            ),
        ).to(selected_device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.optimization.learning_rate)
        random_generator = torch.Generator(device=selected_device).manual_seed(
            recipe.experiment.seed
        )
        training_step: MaskedDenoisingTrainingStep[SyntheticGrammarConditioning] = (
            MaskedDenoisingTrainingStep(
                noise_level_distribution=UniformNoiseLevelDistribution(),
                corruption_process=AbsorbingMaskCorruption(),
                denoiser=model,
                objective=MaskedCleanTokenCrossEntropy(),
                device=selected_device,
                generator=random_generator,
            )
        )
        checkpoint_store = TrainingCheckpointStore(
            run.path / "checkpoints",
            disk_space_policy=DiskSpacePolicy(
                minimum_free_bytes=GIB,
                minimum_free_fraction=0.01,
            ),
        )
        checkpoint_store.disk_space_policy.require_capacity(checkpoint_store.root)

        def checkpoint(state: TrainingState) -> None:
            checkpoint_path = checkpoint_store.save(
                f"step-{state.global_step:08d}",
                components={
                    "diffusion_generator": TorchGeneratorState(random_generator),
                    "model": model,
                    "optimizer": optimizer,
                },
                training_state=asdict(state),
            )
            tracking = recipe.tracking.wandb
            is_final = state.global_step >= total_steps
            if (
                wandb_sink is not None
                and tracking is not None
                and (
                    tracking.checkpoint_artifacts == "all"
                    or (tracking.checkpoint_artifacts == "final" and is_final)
                )
            ):
                wandb_sink.publish_artifact(
                    WandbArtifactSpec(
                        path=checkpoint_path,
                        name=_wandb_checkpoint_name(run.path.name),
                        artifact_type="training-checkpoint",
                        aliases=(
                            f"step-{state.global_step:08d}",
                            "latest",
                            *(("final",) if is_final else ()),
                        ),
                        metadata={
                            "global_step": state.global_step,
                            "local_run_id": run.path.name,
                            "recipe_sha256": resolved_recipe.digest,
                        },
                    )
                )

        loop = TrainingLoop(
            config=TrainingLoopConfig(
                max_steps=total_steps,
                log_every_steps=1,
                checkpoint_every_steps=total_steps,
            ),
            runtime=SingleDeviceRuntime(
                mixed_precision="bf16" if recipe.optimization.precision == "bf16" else None,
                device_type=selected_device.type,
            ),
            model=model,
            optimizer=optimizer,
            training_batches=dataset,
            training_step=training_step,
            metric_writer=metric_sink,
            checkpoint=checkpoint,
        )
        final_state = loop.run()
        reconstruction_accuracy = _evaluate_reconstruction(
            model=model,
            dataset=dataset,
            sampling_steps=recipe.sampling.steps,
            temperature=recipe.sampling.proposal.temperature,
            seed=recipe.experiment.seed + 1,
        )
        evaluation_event = MetricEvent(
            step=final_state.global_step,
            split="validation",
            metrics={"reconstruction_accuracy": reconstruction_accuracy},
        )
        JsonlMetricWriter(run.path / "metrics" / "evaluation.jsonl").write(evaluation_event)
        if wandb_sink is not None:
            wandb_sink.write(evaluation_event)
            wandb_sink.finish()
            wandb_sink = None
        run.records.append(
            RunRecord(
                sequence=1,
                timestamp=datetime.now(timezone.utc),
                event="status",
                step=final_state.global_step,
                payload={
                    "status": "completed",
                    "reconstruction_accuracy": reconstruction_accuracy,
                },
            )
        )
        return SyntheticRunResult(
            run_directory=run.path,
            final_state=final_state,
            reconstruction_accuracy=reconstruction_accuracy,
        )
    except BaseException as error:
        if wandb_sink is not None:
            with suppress(Exception):
                wandb_sink.finish(exit_code=1)
        run.records.append(
            RunRecord(
                sequence=1,
                timestamp=datetime.now(timezone.utc),
                event="failure",
                payload={"error_type": type(error).__name__, "message": str(error)},
            )
        )
        raise


@torch.no_grad()
def _evaluate_reconstruction(
    *,
    model: SyntheticTokenDenoiser,
    dataset: SyntheticGrammarDataset,
    sampling_steps: int,
    temperature: float,
    seed: int,
) -> float:
    model.eval()
    sampler = IterativeMaskedSampler(
        maximum_steps=sampling_steps,
        proposal=CategoricalTokenProposal(temperature=temperature),
    )
    generator = torch.Generator(device=dataset.device).manual_seed(seed)
    correct = 0
    selected = 0
    for problem in dataset:
        initial_lattice = problem.clean_tokens.corrupt(problem.corruptible_positions)
        unknown_counts = initial_lattice.unknown_positions.flatten(start_dim=1).sum(dim=1)
        valid_token_counts = problem.clean_tokens.valid_token_positions.count()
        result = sampler.sample(
            model,
            DenoisingState(
                noisy_tokens=initial_lattice,
                noise_levels=(unknown_counts / valid_token_counts.clamp_min(1)).to(
                    dtype=torch.float32
                ),
            ),
            problem.conditioning,
            generator=generator,
        )
        mask = problem.corruptible_positions.values
        correct += int((result.tokens.tokens[mask] == problem.clean_tokens.tokens[mask]).sum())
        selected += int(mask.sum())
    return correct / selected


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _hardware_identity(device: torch.device) -> dict[str, JsonValue]:
    identity: dict[str, JsonValue] = {
        "device": str(device),
        "torch": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        identity.update(
            {
                "gpu_name": properties.name,
                "gpu_memory_bytes": properties.total_memory,
                "compute_capability": f"{properties.major}.{properties.minor}",
            }
        )
    return identity


def _wandb_checkpoint_name(local_run_id: str) -> str:
    run_digest = hashlib.sha256(local_run_id.encode("utf-8")).hexdigest()[:16]
    return f"run-{run_digest}-checkpoint"


def synthetic_dataset_digest(settings: SyntheticExperimentSettings, batch_size: int) -> str:
    """Return the data identity without allocating a dataset; useful to tooling."""

    payload = {
        "data": settings.data.model_dump(mode="json"),
        "tokens": settings.tokens.model_dump(mode="json"),
        "batch_size": batch_size,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
