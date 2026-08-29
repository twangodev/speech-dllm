"""Executable DELTA-style CosyVoice 3 single-GPU training composition."""

from __future__ import annotations

import hashlib
import random
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import numpy as np
import torch
from pydantic import JsonValue
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from speech_dllm.backends.cosyvoice3.conditioning import CosyVoice3Conditioning
from speech_dllm.backends.cosyvoice3.conditioning_encoder import CosyVoice3ConditioningInput
from speech_dllm.backends.cosyvoice3.factory import (
    DeltaAdaptationPlan,
    load_cosyvoice3_delta_backend,
)
from speech_dllm.backends.cosyvoice3.model_snapshot import (
    CosyVoice3ModelSnapshot,
    parse_hugging_face_checkpoint,
)
from speech_dllm.backends.cosyvoice3.prompts import DEFAULT_COSYVOICE3_INSTRUCTION
from speech_dllm.backends.cosyvoice3.source_checkout import CosyVoiceSourceCheckout
from speech_dllm.backends.cosyvoice3.token_cache_preparation import (
    TOKENIZER_FILENAME,
    cosyvoice3_token_cache_fingerprint,
)
from speech_dllm.backends.cosyvoice3.training_objective import (
    cosyvoice3_training_objective,
)
from speech_dllm.backends.cosyvoice3.training_settings import CosyVoice3TrainingSettings
from speech_dllm.contracts import NoiseLevelDistribution
from speech_dllm.data import (
    CachedDenoisingDataset,
    CorpusManifest,
    ManifestRecord,
    TokenCacheReader,
)
from speech_dllm.diffusion import (
    AbsorbingMaskCorruption,
    MixedIndependentBoundedSpanMasking,
    MixedIndependentContiguousSpanMasking,
    StratifiedUniformNoiseLevelDistribution,
    UniformNoiseLevelDistribution,
)
from speech_dllm.experiments import (
    ArtifactIdentity,
    CorruptionGeometryRecipe,
    IndependentCorruptionGeometryRecipe,
    MixedContiguousSpanCorruptionGeometryRecipe,
    ProvenanceRecord,
    ResolvedRecipe,
    RunDirectory,
    RunRecord,
    UpstreamState,
    capture_git_state,
    with_max_steps,
)
from speech_dllm.experiments.provenance import sha256_file
from speech_dllm.modeling import LoraAdaptation, TrainableParameterState
from speech_dllm.runtime import CudaProcessMemoryLimit
from speech_dllm.training import (
    CompositeMetricSink,
    JsonlMetricWriter,
    MaskedDenoisingTrainingStep,
    SingleDeviceRuntime,
    TorchGeneratorState,
    TrainingCheckpointReference,
    TrainingCheckpointStore,
    TrainingLoop,
    TrainingLoopConfig,
    TrainingState,
    WandbArtifactSpec,
    WandbTrackingSink,
    initialize_wandb_from_recipe,
)


@dataclass(frozen=True, slots=True)
class CosyVoice3TrainingResult:
    run_directory: Path
    final_state: TrainingState


def run_cosyvoice3_training(
    resolved_recipe: ResolvedRecipe,
    *,
    run_directory: str | Path,
    repository_root: str | Path,
    source_directory: str | Path,
    model_directory: str | Path,
    token_cache_directory: str | Path,
    max_steps: int | None = None,
    initial_checkpoint_directory: str | Path | None = None,
) -> CosyVoice3TrainingResult:
    if max_steps is not None:
        resolved_recipe = with_max_steps(resolved_recipe, max_steps)
    recipe = resolved_recipe.recipe
    total_steps = recipe.optimization.max_steps
    if total_steps is None:
        raise ValueError(
            "DELTA-TTS does not report total training steps; provide --max-steps so the "
            "choice is materialized into run provenance"
        )
    settings = CosyVoice3TrainingSettings.from_recipe(recipe)
    settings.validate_effective_batch_size(recipe.optimization.effective_batch_size)
    if recipe.model.trainable.lora is None or recipe.model.trainable.local_convolution is None:
        raise ValueError("CosyVoice DELTA training requires LoRA and local convolution settings")
    if not recipe.model.trainable.local_convolution.enabled:
        raise ValueError("CosyVoice DELTA training requires local convolution to be enabled")
    source_revision = recipe.backend.upstream_revision
    if source_revision is None:
        raise ValueError("CosyVoice recipe must pin backend.upstream_revision")
    manifest_path = recipe.data.manifest
    if manifest_path is None:
        raise ValueError("CosyVoice training recipe must name a manifest")

    selected_device = torch.device(settings.device)
    if selected_device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CosyVoice DELTA training requires a visible CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = settings.tf32
    CudaProcessMemoryLimit(settings.maximum_vram_fraction).apply(selected_device)
    configured_device_index = cast(int | None, selected_device.index)
    selected_device_index = (
        configured_device_index
        if configured_device_index is not None
        else torch.cuda.current_device()
    )
    torch.cuda.reset_peak_memory_stats(selected_device_index)
    _seed_everything(recipe.experiment.seed)

    source = CosyVoiceSourceCheckout(Path(source_directory), source_revision)
    source.qualify()
    manifest = CorpusManifest.from_parquet(manifest_path)
    run = RunDirectory(run_directory)
    repository = Path(repository_root).resolve()
    checkpoint_reference = recipe.backend.checkpoint
    if checkpoint_reference is None:
        raise ValueError("CosyVoice recipe must pin backend.checkpoint")
    _, checkpoint_revision = parse_hugging_face_checkpoint(checkpoint_reference)
    model_snapshot = CosyVoice3ModelSnapshot(Path(model_directory), checkpoint_revision)
    model_snapshot.qualify()
    expected_token_cache = cosyvoice3_token_cache_fingerprint(
        manifest,
        tokenizer_checkpoint=model_snapshot.root / TOKENIZER_FILENAME,
        backend_revision=source_revision,
    )
    token_cache = TokenCacheReader(
        token_cache_directory,
        expected_fingerprint=expected_token_cache,
    )
    token_cache.require_exact_coverage(record.utterance_id for record in manifest)
    warm_start = (
        TrainingCheckpointReference.resolve(initial_checkpoint_directory)
        if initial_checkpoint_directory is not None
        else None
    )
    if warm_start is not None:
        if "adaptation" not in warm_start.manifest.components:
            raise ValueError("initial checkpoint does not contain an adaptation component")
        if warm_start.manifest.global_step is None:
            raise ValueError("initial checkpoint does not declare its global step")
        if warm_start.manifest.global_step >= total_steps:
            raise ValueError(
                "optimization.max_steps must exceed the initial checkpoint global step"
            )
    run.initialize(
        resolved_recipe,
        ProvenanceRecord(
            run_id=run.path.name,
            created_at=datetime.now(timezone.utc),
            recipe_sha256=resolved_recipe.digest,
            framework_git=capture_git_state(repository),
            upstreams=(
                UpstreamState(
                    name="cosyvoice",
                    repository_url="https://github.com/FunAudioLLM/CosyVoice.git",
                    revision=source_revision,
                ),
            ),
            checkpoints=(
                ArtifactIdentity(
                    name="cosyvoice3-llm",
                    uri=str((model_snapshot.root / "llm.pt").resolve()),
                    sha256=model_snapshot.file_sha256("llm.pt"),
                ),
                ArtifactIdentity(
                    name="cosyvoice3-speech-tokenizer",
                    uri=str((model_snapshot.root / TOKENIZER_FILENAME).resolve()),
                    sha256=expected_token_cache.checkpoint_sha256,
                ),
                *(
                    (
                        ArtifactIdentity(
                            name="initial-training-checkpoint",
                            uri=str(warm_start.directory),
                            sha256=warm_start.manifest.payload_sha256,
                        ),
                    )
                    if warm_start is not None
                    else ()
                ),
            ),
            dataset_manifest_sha256=manifest.digest,
            token_cache_sha256=token_cache.fingerprint.digest,
            package_lock_sha256=sha256_file(repository / "environments" / "cosyvoice" / "uv.lock"),
            hardware=_hardware_identity(selected_device),
            precision=recipe.optimization.precision,
            seeds={
                "python": recipe.experiment.seed,
                "numpy": recipe.experiment.seed,
                "torch": recipe.experiment.seed,
            },
            deterministic_algorithms=False,
        ),
    )
    run.records.append(
        RunRecord(
            sequence=0,
            timestamp=datetime.now(timezone.utc),
            event="status",
            payload={
                "status": "loading_backend",
                "device": str(selected_device),
                **(
                    {"initial_global_step": warm_start.manifest.global_step}
                    if warm_start is not None
                    else {}
                ),
            },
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
        lora = recipe.model.trainable.lora
        local_convolution = recipe.model.trainable.local_convolution
        loaded = load_cosyvoice3_delta_backend(
            source=source,
            model_directory=Path(model_directory),
            adaptation=DeltaAdaptationPlan(
                lora=LoraAdaptation(
                    rank=lora.rank,
                    alpha=int(lora.alpha),
                    dropout=lora.dropout,
                    target_modules=lora.targets,
                ),
                local_convolution_kernel_size=local_convolution.kernel_size,
                local_convolution_dropout=local_convolution.dropout,
                local_convolution_initialize_as_identity=(local_convolution.initialize_as_identity),
            ),
            device=selected_device,
            parameter_dtype=settings.parameter_dtype,
        )
        model = cast(nn.Module, loaded.backend.denoiser)
        if recipe.optimization.gradient_checkpointing:
            _enable_gradient_checkpointing(model)
        initial_state = TrainingState()
        if warm_start is not None:
            restored_training_state = warm_start.load_selected(
                components={"adaptation": TrainableParameterState(model)},
                map_location="cpu",
            )
            initial_state = TrainingState.from_checkpoint(restored_training_state)
            if initial_state.global_step != warm_start.manifest.global_step:
                raise ValueError(
                    "initial checkpoint manifest and training state disagree on global step"
                )
        dataset = CachedDenoisingDataset[
            CosyVoice3ConditioningInput,
            CosyVoice3Conditioning,
        ](
            manifest=manifest,
            token_cache=token_cache,
            target_projector=loaded.backend.target_projector,
            conditioning_encoder=loaded.backend.conditioning_encoder,
            raw_conditioning_factory=_conditioning_input,
            conditioning_device_transfer=lambda conditioning, device: conditioning.to(device),
            train_splits=frozenset(recipe.data.train_splits),
            batch_size=settings.micro_batch_size,
            batch_order=settings.batch_calibration,
            seed=recipe.experiment.seed,
            device=selected_device,
        )
        trainable_parameters = tuple(
            parameter for parameter in model.parameters() if parameter.requires_grad
        )
        if not trainable_parameters:
            raise RuntimeError("CosyVoice adaptation produced no trainable parameters")
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=recipe.optimization.learning_rate,
            betas=(settings.adam_beta1, settings.adam_beta2),
            eps=settings.adam_epsilon,
            weight_decay=settings.weight_decay,
        )
        scheduler = LambdaLR(
            optimizer,
            lr_lambda=lambda step: min((step + 1) / max(recipe.optimization.warmup_steps, 1), 1.0),
        )
        generator = torch.Generator(device=selected_device).manual_seed(recipe.experiment.seed)
        training_step: MaskedDenoisingTrainingStep[CosyVoice3Conditioning] = (
            MaskedDenoisingTrainingStep(
                noise_level_distribution=_noise_level_distribution(
                    recipe.diffusion.timestep_distribution
                ),
                corruption_process=_corruption_process(recipe.diffusion.corruption_geometry),
                denoiser=loaded.backend.denoiser,
                objective=cosyvoice3_training_objective(recipe.diffusion),
                device=selected_device,
                generator=generator,
            )
        )
        checkpoint_store = TrainingCheckpointStore(run.path / "checkpoints")
        checkpoint_store.disk_space_policy.require_capacity(checkpoint_store.root)

        def checkpoint(state: TrainingState) -> None:
            checkpoint_path = checkpoint_store.save(
                f"step-{state.global_step:08d}",
                components={
                    "adaptation": TrainableParameterState(model),
                    "diffusion_generator": TorchGeneratorState(generator),
                    "optimizer": optimizer,
                    "scheduler": scheduler,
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

        final_state = TrainingLoop(
            config=TrainingLoopConfig(
                max_steps=total_steps,
                gradient_accumulation_steps=settings.gradient_accumulation_steps,
                log_every_steps=settings.log_every_steps,
                checkpoint_every_steps=settings.checkpoint_every_steps,
                max_gradient_norm=settings.max_gradient_norm,
            ),
            runtime=SingleDeviceRuntime(
                mixed_precision=("bf16" if recipe.optimization.precision == "bf16" else None),
                device_type=selected_device.type,
            ),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            training_batches=dataset,
            training_step=training_step,
            metric_writer=metric_sink,
            checkpoint=checkpoint,
        ).run(initial_state=initial_state)
        if final_state.global_step % settings.checkpoint_every_steps:
            checkpoint(final_state)
        peak_vram_bytes = int(torch.cuda.max_memory_allocated(selected_device_index))
        _offload_completed_training_state(model, optimizer)
        if wandb_sink is not None:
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
                    "peak_vram_bytes": peak_vram_bytes,
                },
            )
        )
        return CosyVoice3TrainingResult(run.path, final_state)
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


def _conditioning_input(
    target: ManifestRecord,
    prompt: ManifestRecord,
    prompt_tokens: torch.Tensor,
) -> CosyVoice3ConditioningInput:
    return CosyVoice3ConditioningInput(
        instruction=DEFAULT_COSYVOICE3_INSTRUCTION,
        prompt_text=prompt.normalized_text,
        target_text=target.normalized_text,
        prompt_speech_tokens=prompt_tokens[..., 0],
    )


def _noise_level_distribution(name: str) -> NoiseLevelDistribution:
    if name == "uniform":
        return UniformNoiseLevelDistribution()
    if name == "stratified_uniform":
        return StratifiedUniformNoiseLevelDistribution()
    raise ValueError(f"unsupported CosyVoice3 timestep distribution: {name!r}")


def _corruption_process(
    corruption_geometry: CorruptionGeometryRecipe,
) -> AbsorbingMaskCorruption:
    if isinstance(corruption_geometry, IndependentCorruptionGeometryRecipe):
        return AbsorbingMaskCorruption()
    if isinstance(corruption_geometry, MixedContiguousSpanCorruptionGeometryRecipe):
        return AbsorbingMaskCorruption(
            masking=MixedIndependentContiguousSpanMasking(corruption_geometry.span_probability)
        )
    return AbsorbingMaskCorruption(
        masking=MixedIndependentBoundedSpanMasking(
            span_probability=corruption_geometry.span_probability,
            maximum_span_frames=corruption_geometry.maximum_span_frames,
        )
    )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _offload_completed_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> None:
    """Release accelerator residency before potentially slow artifact uploads."""

    model.to(device="cpu")
    for parameter_state in optimizer.state.values():
        for name, value in parameter_state.items():
            if isinstance(value, torch.Tensor):
                parameter_state[name] = value.cpu()
    torch.cuda.empty_cache()


def _hardware_identity(device: torch.device) -> dict[str, JsonValue]:
    properties = torch.cuda.get_device_properties(device)
    return {
        "device": str(device),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "gpu_name": properties.name,
        "gpu_memory_bytes": properties.total_memory,
        "compute_capability": f"{properties.major}.{properties.minor}",
    }


def _wandb_checkpoint_name(local_run_id: str) -> str:
    run_digest = hashlib.sha256(local_run_id.encode("utf-8")).hexdigest()[:16]
    return f"run-{run_digest}-checkpoint"


def _enable_gradient_checkpointing(model: nn.Module) -> None:
    for module in model.modules():
        enable = getattr(module, "gradient_checkpointing_enable", None)
        if callable(enable):
            enable()
            return
    raise RuntimeError(
        "Recipe requires gradient checkpointing, but the adapted CosyVoice model "
        "does not expose gradient_checkpointing_enable()"
    )
