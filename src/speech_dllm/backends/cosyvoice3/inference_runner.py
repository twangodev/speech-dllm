"""Executable DELTA-style CosyVoice inference composition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import cast

import torch
from torch import nn

from speech_dllm.backends.cosyvoice3.conditioning import (
    CosyVoice3Conditioning,
    CosyVoice3RenderConditioning,
)
from speech_dllm.backends.cosyvoice3.factory import (
    DeltaAdaptationPlan,
    load_cosyvoice3_delta_inference_backend,
)
from speech_dllm.backends.cosyvoice3.inference_frontend import (
    CosyVoice3InferenceFrontend,
    CosyVoice3InferenceInput,
)
from speech_dllm.backends.cosyvoice3.model_snapshot import (
    CosyVoice3ModelSnapshot,
    parse_hugging_face_checkpoint,
)
from speech_dllm.backends.cosyvoice3.prompts import DEFAULT_COSYVOICE3_INSTRUCTION
from speech_dllm.backends.cosyvoice3.source_checkout import CosyVoiceSourceCheckout
from speech_dllm.evaluation import (
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    GenerationTimings,
)
from speech_dllm.experiments import ResolvedRecipe
from speech_dllm.generation import SpeechGenerationResult, SpeechGenerator
from speech_dllm.length import PromptTextRatioLength, WeightedCharacterCount
from speech_dllm.modeling import LoraAdaptation, TrainableParameterState
from speech_dllm.sampling import sampler_from_recipe
from speech_dllm.training import TrainingCheckpointStore

COSYVOICE3_SAMPLE_RATE_HZ = 24_000


@dataclass(frozen=True, slots=True)
class CosyVoice3SampleResult:
    audio_path: Path
    token_path: Path
    trace_path: Path | None
    artifact_path: Path
    artifact: GenerationArtifact
    checkpoint_step: int | None


@dataclass(frozen=True, slots=True)
class CosyVoice3InferenceSession:
    """Keep one restored CosyVoice checkpoint resident across many samples."""

    resolved_recipe: ResolvedRecipe
    device: torch.device
    inference_frontend: CosyVoice3InferenceFrontend
    speech_generator: SpeechGenerator[
        CosyVoice3Conditioning,
        CosyVoice3RenderConditioning,
        CosyVoice3RenderConditioning,
    ]
    checkpoint_digest: str
    checkpoint_step: int | None

    @classmethod
    def load(
        cls,
        resolved_recipe: ResolvedRecipe,
        *,
        checkpoint_directory: str | Path,
        source_directory: str | Path,
        model_directory: str | Path,
        device: str = "cuda",
    ) -> CosyVoice3InferenceSession:
        recipe = resolved_recipe.recipe
        if recipe.backend.name != "cosyvoice3":
            raise ValueError("CosyVoice sampling requires backend.name='cosyvoice3'")
        selected_device = torch.device(device)
        if selected_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

        checkpoint_path = Path(checkpoint_directory).expanduser().resolve()
        if not checkpoint_path.is_dir():
            raise FileNotFoundError(f"checkpoint directory is missing: {checkpoint_path}")
        upstream_revision = recipe.backend.upstream_revision
        checkpoint_reference = recipe.backend.checkpoint
        if upstream_revision is None or checkpoint_reference is None:
            raise ValueError("CosyVoice recipe must pin source and model revisions")
        source_path = Path(source_directory).expanduser().resolve()
        model_path = Path(model_directory).expanduser().resolve()
        source = CosyVoiceSourceCheckout(source_path, upstream_revision)
        source.qualify()
        _, model_revision = parse_hugging_face_checkpoint(checkpoint_reference)
        CosyVoice3ModelSnapshot(model_path, model_revision).qualify()

        lora = recipe.model.trainable.lora
        local_convolution = recipe.model.trainable.local_convolution
        if lora is None or local_convolution is None or not local_convolution.enabled:
            raise ValueError("CosyVoice DELTA inference requires LoRA and local convolution")
        loaded = load_cosyvoice3_delta_inference_backend(
            source=source,
            model_directory=model_path,
            adaptation=DeltaAdaptationPlan(
                lora=LoraAdaptation(
                    rank=lora.rank,
                    alpha=int(lora.alpha),
                    dropout=lora.dropout,
                    target_modules=lora.targets,
                ),
                local_convolution_kernel_size=local_convolution.kernel_size,
                local_convolution_dropout=local_convolution.dropout,
                local_convolution_initialize_as_identity=(
                    local_convolution.initialize_as_identity
                ),
            ),
            device=selected_device,
            parameter_dtype=(
                torch.bfloat16 if recipe.optimization.precision == "bf16" else torch.float32
            ),
        )
        denoiser_module = cast(nn.Module, loaded.backend.denoiser)
        checkpoint_store = TrainingCheckpointStore(checkpoint_path.parent)
        checkpoint_manifest = checkpoint_store.read_manifest(checkpoint_path.name)
        training_state = checkpoint_store.load_selected(
            checkpoint_path.name,
            components={"adaptation": TrainableParameterState(denoiser_module)},
            map_location="cpu",
        )
        denoiser_module.eval()
        checkpoint_step_value = training_state.get("global_step")
        checkpoint_step = int(checkpoint_step_value) if checkpoint_step_value is not None else None
        return cls(
            resolved_recipe=resolved_recipe,
            device=selected_device,
            inference_frontend=loaded.inference_frontend,
            speech_generator=SpeechGenerator(
                generated_layout=loaded.backend.generated_layout,
                denoiser=loaded.backend.denoiser,
                sampler=sampler_from_recipe(recipe.sampling),
                lattice_completer=loaded.backend.lattice_completer,
                waveform_renderer=loaded.backend.waveform_renderer,
            ),
            checkpoint_digest=checkpoint_manifest.payload_sha256,
            checkpoint_step=checkpoint_step,
        )

    def sample(
        self,
        *,
        prompt_audio_path: str | Path,
        prompt_text: str,
        target_text: str,
        output_audio_path: str | Path,
        seed: int | None = None,
        target_frames: int | None = None,
        instruction: str = DEFAULT_COSYVOICE3_INSTRUCTION,
        case_id: str | None = None,
        prompt_utterance_id: str | None = None,
        target_utterance_id: str | None = None,
        language: str | None = None,
    ) -> CosyVoice3SampleResult:
        prompt_path = Path(prompt_audio_path).expanduser().resolve()
        if not prompt_path.is_file():
            raise FileNotFoundError(f"prompt audio is missing: {prompt_path}")
        output_path = Path(output_audio_path).expanduser().resolve()
        token_path = output_path.with_name(f"{output_path.stem}.tokens.safetensors")
        trace_path = output_path.with_name(f"{output_path.stem}.trace.safetensors")
        artifact_path = output_path.with_name(f"{output_path.stem}.artifact.json")
        _require_new_outputs((output_path, token_path, trace_path, artifact_path))

        prompt_waveform, prompt_sample_rate_hz = _load_audio(prompt_path)
        generation_started = perf_counter()
        prepared = self.inference_frontend.prepare(
            (
                CosyVoice3InferenceInput(
                    instruction=instruction,
                    prompt_text=prompt_text,
                    target_text=target_text,
                    prompt_waveform=prompt_waveform,
                ),
            ),
            sample_rate_hz=prompt_sample_rate_hz,
        )
        predicted_lengths = _target_lengths(
            self.resolved_recipe,
            prepared.prompt_frame_lengths,
            prompt_text=(prompt_text,),
            target_text=(target_text,),
            target_frames=target_frames,
        )
        recipe = self.resolved_recipe.recipe
        selected_seed = recipe.experiment.seed if seed is None else seed
        random_generator = torch.Generator(device=self.device).manual_seed(selected_seed)
        generation = self.speech_generator.generate(
            target_lengths=predicted_lengths,
            denoiser_conditioning=prepared.denoiser,
            completion_conditioning=prepared.renderer,
            render_conditioning=prepared.renderer,
            random_generator=random_generator,
            record_trace=recipe.sampling.collect_traces,
        )
        end_to_end_seconds = perf_counter() - generation_started

        output_path.parent.mkdir(parents=True, exist_ok=True)
        waveform_length = int(generation.waveform_lengths[0].item())
        _write_audio(output_path, generation.waveforms[0, :waveform_length])
        _write_tokens(token_path, generation)
        written_trace_path = _write_trace(trace_path, generation)
        audio_duration_seconds = waveform_length / COSYVOICE3_SAMPLE_RATE_HZ
        denoiser_calls = (
            len(generation.trace.steps) if generation.trace is not None else recipe.sampling.steps
        )
        resolved_case_id = output_path.stem if case_id is None else case_id
        artifact = GenerationArtifact(
            case=EvaluationCase(
                case_id=resolved_case_id,
                target_utterance_id=target_utterance_id or resolved_case_id,
                prompt_utterance_id=prompt_utterance_id,
                text=target_text,
                language=language,
            ),
            status=ArtifactStatus.SUCCEEDED,
            recipe_digest=self.resolved_recipe.digest,
            checkpoint_digest=self.checkpoint_digest,
            requested_length_frames=target_frames,
            predicted_length_frames=int(predicted_lengths[0].item()),
            token_path=token_path,
            audio_path=output_path,
            trace_path=written_trace_path,
            timings=GenerationTimings(
                denoising_seconds=generation.denoising_seconds,
                rendering_seconds=generation.rendering_seconds,
                end_to_end_seconds=end_to_end_seconds,
                audio_duration_seconds=audio_duration_seconds,
                denoiser_calls=denoiser_calls,
            ),
            metrics={
                "token_rtf": generation.denoising_seconds / audio_duration_seconds,
                "end_to_end_rtf": end_to_end_seconds / audio_duration_seconds,
            },
        )
        artifact.write(artifact_path)
        return CosyVoice3SampleResult(
            audio_path=output_path,
            token_path=token_path,
            trace_path=written_trace_path,
            artifact_path=artifact_path,
            artifact=artifact,
            checkpoint_step=self.checkpoint_step,
        )


def run_cosyvoice3_sample(
    resolved_recipe: ResolvedRecipe,
    *,
    checkpoint_directory: str | Path,
    prompt_audio_path: str | Path,
    prompt_text: str,
    target_text: str,
    output_audio_path: str | Path,
    source_directory: str | Path,
    model_directory: str | Path,
    device: str = "cuda",
    seed: int | None = None,
    target_frames: int | None = None,
    instruction: str = DEFAULT_COSYVOICE3_INSTRUCTION,
) -> CosyVoice3SampleResult:
    """Restore one checkpoint and materialize one self-contained generation artifact."""

    session = CosyVoice3InferenceSession.load(
        resolved_recipe,
        checkpoint_directory=checkpoint_directory,
        source_directory=source_directory,
        model_directory=model_directory,
        device=device,
    )
    return session.sample(
        prompt_audio_path=prompt_audio_path,
        prompt_text=prompt_text,
        target_text=target_text,
        output_audio_path=output_audio_path,
        seed=seed,
        target_frames=target_frames,
        instruction=instruction,
    )


def _target_lengths(
    resolved_recipe: ResolvedRecipe,
    prompt_frame_lengths: torch.Tensor,
    *,
    prompt_text: tuple[str, ...],
    target_text: tuple[str, ...],
    target_frames: int | None,
) -> torch.Tensor:
    if target_frames is not None:
        if target_frames <= 0:
            raise ValueError("target_frames must be positive")
        return torch.full_like(prompt_frame_lengths, target_frames)

    length_recipe = resolved_recipe.recipe.length
    if length_recipe.policy == "oracle":
        raise ValueError("oracle length sampling requires an explicit target_frames value")
    if length_recipe.policy != "prompt_text_ratio":
        raise ValueError(f"unsupported inference length policy {length_recipe.policy!r}")

    parameters = dict(length_recipe.parameters)
    character_count = WeightedCharacterCount(
        alphanumeric_weight=_number(parameters.pop("alphanumeric_weight", 1.0)),
        punctuation_weight=_number(parameters.pop("punctuation_weight", 0.5)),
        whitespace_weight=_number(parameters.pop("whitespace_weight", 0.25)),
        other_weight=_number(parameters.pop("other_weight", 1.0)),
    )
    minimum_frames = _integer(parameters.pop("minimum_frames", 1), "minimum_frames")
    maximum_value = parameters.pop("maximum_frames", None)
    maximum_frames = None if maximum_value is None else _integer(maximum_value, "maximum_frames")
    if parameters:
        raise ValueError(f"unsupported prompt-ratio length parameters: {sorted(parameters)}")
    return PromptTextRatioLength(
        character_count=character_count,
        minimum_frames=minimum_frames,
        maximum_frames=maximum_frames,
    ).estimate(prompt_frame_lengths, prompt_text, target_text)


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"expected a numeric recipe parameter, received {value!r}")
    return float(value)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _load_audio(path: Path) -> tuple[torch.Tensor, int]:
    import soundfile

    audio, sample_rate_hz = soundfile.read(path, always_2d=True, dtype="float32")
    waveform = torch.from_numpy(audio).mean(dim=1)
    return waveform, int(sample_rate_hz)


def _write_audio(path: Path, waveform: torch.Tensor) -> None:
    import soundfile

    soundfile.write(
        path,
        waveform.detach().to(torch.float32).cpu().numpy(),
        COSYVOICE3_SAMPLE_RATE_HZ,
    )


def _write_tokens(path: Path, generation: SpeechGenerationResult) -> None:
    from safetensors.torch import save_file

    save_file(
        {
            "tokens": generation.codec_tokens.lattice.tokens.detach().cpu(),
            "valid_positions": generation.codec_tokens.lattice.valid_positions.detach().cpu(),
        },
        str(path),
    )


def _write_trace(path: Path, generation: SpeechGenerationResult) -> Path | None:
    from safetensors.torch import save_file

    if generation.trace is None:
        return None
    tensors: dict[str, torch.Tensor] = {}
    for step_index, step in enumerate(generation.trace.steps):
        prefix = f"step_{step_index:03d}"
        tensors[f"{prefix}.unknown_before"] = step.unknown_before
        tensors[f"{prefix}.unknown_after"] = step.unknown_after
        tensors[f"{prefix}.committed_positions"] = step.committed_positions
        tensors[f"{prefix}.confidence"] = step.confidence
        tensors[f"{prefix}.tokens_after"] = step.tokens_after
        tensors[f"{prefix}.noise_levels_after"] = step.noise_levels_after
    save_file(
        tensors,
        str(path),
        metadata={"step_count": str(len(generation.trace.steps))},
    )
    return path


def _require_new_outputs(paths: tuple[Path, ...]) -> None:
    existing = tuple(path for path in paths if path.exists())
    if existing:
        raise FileExistsError(f"sample outputs already exist: {[str(path) for path in existing]}")
