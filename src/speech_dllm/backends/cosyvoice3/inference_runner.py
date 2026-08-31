"""Executable DELTA-style CosyVoice inference composition."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from functools import lru_cache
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
    CosyVoice3PreparedConditioning,
)
from speech_dllm.backends.cosyvoice3.model_snapshot import (
    CosyVoice3ModelSnapshot,
    parse_hugging_face_checkpoint,
)
from speech_dllm.backends.cosyvoice3.prompts import DEFAULT_COSYVOICE3_INSTRUCTION
from speech_dllm.backends.cosyvoice3.source_checkout import CosyVoiceSourceCheckout
from speech_dllm.domain.sampling_trace import SamplingTrace
from speech_dllm.domain.token_generation_stages import GeneratedSpeechTokenLattice
from speech_dllm.evaluation import (
    AdaptiveRetryArtifact,
    AdaptiveRetryRenderingScope,
    AdaptiveRetryStopReason,
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    GenerationAttemptArtifact,
    GenerationTimings,
    RepeatSpanEvidence,
    RepeatSpanRepairArtifact,
)
from speech_dllm.experiments import ResolvedRecipe
from speech_dllm.generation import (
    AdaptiveCandidateGenerator,
    AdaptiveGenerationAttempt,
    AdaptiveGenerationResult,
    SpeechGenerationResult,
    SpeechGenerator,
    SpeechTokenGenerationResult,
    TargetedRepeatSpanRepairGenerator,
)
from speech_dllm.length import (
    LearnedResidualLength,
    LearnedResidualLengthArtifact,
    PromptTextRatioLength,
    WeightedCharacterCount,
)
from speech_dllm.modeling import LoraAdaptation, TrainableParameterState
from speech_dllm.runtime import CudaProcessMemoryLimit
from speech_dllm.sampling import (
    AdaptiveSamplingPolicy,
    IterativeMaskedSampler,
    MaximalIdenticalFrameRunDetector,
    RepeatSpanRepairPlan,
    RiskThresholdRetryPolicy,
    SamplingRiskFeatures,
    adaptive_policy_from_recipe,
    extract_sampling_risk_features,
    repair_sampler_from_recipe,
    sampler_from_recipe,
)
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
class _GenerationEvidencePaths:
    audio: Path
    tokens: Path
    trace: Path
    artifact: Path


@dataclass(frozen=True, slots=True)
class _AdaptiveTokenGeneration:
    """Adaptive candidates plus the exact work needed to explain each attempt."""

    generation: AdaptiveGenerationResult[SpeechTokenGenerationResult]
    policy_identity: str
    fallback_denoiser_calls: tuple[int, ...]
    repair_requested: bool = False
    repair_plan: RepeatSpanRepairPlan | None = None
    repair_minimum_run_frames: int | None = None

    def __post_init__(self) -> None:
        if len(self.fallback_denoiser_calls) != len(self.generation.attempts):
            raise ValueError("each adaptive attempt requires a denoiser-call fallback")
        if self.repair_requested != (self.repair_plan is not None):
            raise ValueError("requested targeted repair requires an explicit repair plan")
        if (self.repair_plan is None) != (self.repair_minimum_run_frames is None):
            raise ValueError(
                "targeted repair plan and minimum run length must be recorded together"
            )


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
    adaptive_policy: AdaptiveSamplingPolicy[SpeechTokenGenerationResult] | None = None
    repair_sampler: IterativeMaskedSampler[CosyVoice3Conditioning] | None = None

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
        CudaProcessMemoryLimit.from_optimization_parameters(recipe.optimization.parameters).apply(
            selected_device
        )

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
                local_convolution_initialize_as_identity=(local_convolution.initialize_as_identity),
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
        sampler = sampler_from_recipe(recipe.sampling)
        adaptive_recipe = recipe.sampling.adaptive
        return cls(
            resolved_recipe=resolved_recipe,
            device=selected_device,
            inference_frontend=loaded.inference_frontend,
            speech_generator=SpeechGenerator(
                generated_layout=loaded.backend.generated_layout,
                denoiser=loaded.backend.denoiser,
                sampler=sampler,
                lattice_completer=loaded.backend.lattice_completer,
                waveform_renderer=loaded.backend.waveform_renderer,
            ),
            checkpoint_digest=checkpoint_manifest.payload_sha256,
            checkpoint_step=checkpoint_step,
            adaptive_policy=cast(
                AdaptiveSamplingPolicy[SpeechTokenGenerationResult] | None,
                adaptive_policy_from_recipe(recipe.sampling.adaptive),
            ),
            repair_sampler=cast(
                IterativeMaskedSampler[CosyVoice3Conditioning] | None,
                repair_sampler_from_recipe(
                    sampler,
                    adaptive_recipe.repair if adaptive_recipe is not None else None,
                ),
            ),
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
        output_paths = _canonical_evidence_paths(output_path)
        attempts_directory = output_path.with_name(f"{output_path.stem}.attempts")
        guarded_paths = (
            (*_all_evidence_paths(output_paths), attempts_directory)
            if self.adaptive_policy is not None
            else _all_evidence_paths(output_paths)
        )
        _require_new_outputs(guarded_paths)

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
        resolved_case_id = output_path.stem if case_id is None else case_id
        evaluation_case = EvaluationCase(
            case_id=resolved_case_id,
            target_utterance_id=target_utterance_id or resolved_case_id,
            prompt_utterance_id=prompt_utterance_id,
            text=target_text,
            language=language,
        )
        if self.adaptive_policy is None:
            return self._sample_once(
                prepared=prepared,
                predicted_lengths=predicted_lengths,
                selected_seed=selected_seed,
                generation_started=generation_started,
                output_paths=output_paths,
                evaluation_case=evaluation_case,
                requested_length_frames=target_frames,
            )
        return self._sample_adaptively(
            prepared=prepared,
            predicted_lengths=predicted_lengths,
            selected_seed=selected_seed,
            generation_started=generation_started,
            output_paths=output_paths,
            attempts_directory=attempts_directory,
            evaluation_case=evaluation_case,
            requested_length_frames=target_frames,
        )

    def _sample_once(
        self,
        *,
        prepared: CosyVoice3PreparedConditioning,
        predicted_lengths: torch.Tensor,
        selected_seed: int,
        generation_started: float,
        output_paths: _GenerationEvidencePaths,
        evaluation_case: EvaluationCase,
        requested_length_frames: int | None,
    ) -> CosyVoice3SampleResult:
        generation = self._generate_candidate(prepared, predicted_lengths, selected_seed)
        timings = _generation_timings(
            generation,
            end_to_end_seconds=perf_counter() - generation_started,
            fallback_denoiser_calls=self.resolved_recipe.recipe.sampling.steps,
        )
        artifact = _materialize_generation(
            output_paths,
            generation,
            evaluation_case=evaluation_case,
            recipe_digest=self.resolved_recipe.digest,
            checkpoint_digest=self.checkpoint_digest,
            requested_length_frames=requested_length_frames,
            predicted_length_frames=int(predicted_lengths[0].item()),
            timings=timings,
        )
        return _sample_result(output_paths, artifact, self.checkpoint_step)

    def _sample_adaptively(
        self,
        *,
        prepared: CosyVoice3PreparedConditioning,
        predicted_lengths: torch.Tensor,
        selected_seed: int,
        generation_started: float,
        output_paths: _GenerationEvidencePaths,
        attempts_directory: Path,
        evaluation_case: EvaluationCase,
        requested_length_frames: int | None,
    ) -> CosyVoice3SampleResult:
        policy = self.adaptive_policy
        if policy is None:
            raise RuntimeError("adaptive generation requires an adaptive policy")
        outcome = self._generate_adaptive_tokens(
            policy,
            prepared=prepared,
            predicted_lengths=predicted_lengths,
            selected_seed=selected_seed,
        )
        adaptive_generation = outcome.generation
        rendering_scope = self._adaptive_rendering_scope()
        rendered_generations = {
            attempt.attempt_index: self.speech_generator.render_tokens(
                attempt.scored_candidate.candidate,
                completion_conditioning=prepared.renderer,
                render_conditioning=prepared.renderer,
                seed=attempt.seed,
            )
            for attempt in adaptive_generation.attempts
            if rendering_scope is AdaptiveRetryRenderingScope.ALL_ATTEMPTS
            or attempt.attempt_index == adaptive_generation.selected_attempt_index
        }
        generation_finished = perf_counter()
        attempt_artifacts = tuple(
            _materialize_adaptive_attempt(
                attempt,
                rendered_generation=rendered_generations.get(attempt.attempt_index),
                paths=_attempt_evidence_paths(attempts_directory, attempt.attempt_index),
                evaluation_case=evaluation_case,
                recipe_digest=self.resolved_recipe.digest,
                checkpoint_digest=self.checkpoint_digest,
                requested_length_frames=requested_length_frames,
                predicted_length_frames=int(predicted_lengths[0].item()),
                fallback_denoiser_calls=outcome.fallback_denoiser_calls[attempt.attempt_index],
            )
            for attempt in adaptive_generation.attempts
        )
        selected_attempt = attempt_artifacts[adaptive_generation.selected_attempt_index]
        written_trace_path = _promote_selected_attempt(
            selected_attempt,
            output_paths=output_paths,
        )
        aggregate_timings, shared_overhead_seconds = _aggregate_adaptive_timings(
            adaptive_generation,
            attempt_artifacts,
            generation_started=generation_started,
            generation_finished=generation_finished,
        )
        retry_policy = policy.retry_policy
        if not isinstance(retry_policy, RiskThresholdRetryPolicy):
            raise TypeError("CosyVoice adaptive generation requires risk-threshold retry")
        selected_risk = selected_attempt.risk_score
        stop_reason = _adaptive_stop_reason(
            outcome,
            selected_risk=selected_risk,
            risk_threshold=retry_policy.risk_threshold,
        )
        repeat_span_repair = _repeat_span_repair_artifact(outcome, attempt_artifacts)
        adaptive_retry = AdaptiveRetryArtifact(
            policy_identity=outcome.policy_identity,
            risk_threshold=retry_policy.risk_threshold,
            maximum_retries=retry_policy.maximum_retries,
            retry_count=adaptive_generation.retry_count,
            selected_attempt_index=adaptive_generation.selected_attempt_index,
            stop_reason=stop_reason,
            attempts=attempt_artifacts,
            aggregate_timings=aggregate_timings,
            rendering_scope=rendering_scope,
            repeat_span_repair=repeat_span_repair,
            shared_overhead_seconds=shared_overhead_seconds,
        )
        audio_duration_seconds = aggregate_timings.audio_duration_seconds
        artifact = GenerationArtifact(
            case=evaluation_case,
            status=ArtifactStatus.SUCCEEDED,
            recipe_digest=self.resolved_recipe.digest,
            checkpoint_digest=self.checkpoint_digest,
            requested_length_frames=requested_length_frames,
            predicted_length_frames=int(predicted_lengths[0].item()),
            token_path=output_paths.tokens,
            audio_path=output_paths.audio,
            trace_path=written_trace_path,
            timings=aggregate_timings,
            metrics={
                "token_rtf": aggregate_timings.denoising_seconds / audio_duration_seconds,
                "end_to_end_rtf": aggregate_timings.end_to_end_seconds / audio_duration_seconds,
                "generation_attempt_count": float(len(attempt_artifacts)),
                "generation_retry_count": float(adaptive_generation.retry_count),
                "selected_attempt_risk": selected_risk,
            },
            adaptive_retry=adaptive_retry,
        )
        artifact.write(output_paths.artifact)
        return _sample_result(output_paths, artifact, self.checkpoint_step)

    def _adaptive_rendering_scope(self) -> AdaptiveRetryRenderingScope:
        adaptive_recipe = self.resolved_recipe.recipe.sampling.adaptive
        if adaptive_recipe is None:
            raise RuntimeError("adaptive rendering requires an adaptive recipe")
        return AdaptiveRetryRenderingScope(adaptive_recipe.rendering_scope)

    def _generate_adaptive_tokens(
        self,
        policy: AdaptiveSamplingPolicy[SpeechTokenGenerationResult],
        *,
        prepared: CosyVoice3PreparedConditioning,
        predicted_lengths: torch.Tensor,
        selected_seed: int,
    ) -> _AdaptiveTokenGeneration:
        sampling_recipe = self.resolved_recipe.recipe.sampling
        adaptive_recipe = sampling_recipe.adaptive
        repair_recipe = adaptive_recipe.repair if adaptive_recipe is not None else None
        if repair_recipe is None:
            generation = AdaptiveCandidateGenerator(policy).generate(
                initial_seed=selected_seed,
                candidate_factory=lambda attempt_seed: self._generate_token_candidate(
                    prepared,
                    predicted_lengths,
                    attempt_seed,
                ),
                feature_extractor=_single_candidate_risk_features,
            )
            return _AdaptiveTokenGeneration(
                generation=generation,
                policy_identity="adjacent-repeat-threshold-v1",
                fallback_denoiser_calls=(sampling_recipe.steps,) * len(generation.attempts),
            )

        repair_sampler = self.repair_sampler
        if repair_sampler is None:
            raise RuntimeError("targeted repair recipe requires a repair sampler")
        initial_started = perf_counter()
        initial_candidate = self._generate_token_candidate(
            prepared,
            predicted_lengths,
            selected_seed,
        )
        repair = TargetedRepeatSpanRepairGenerator(policy).generate(
            initial_candidate=initial_candidate,
            initial_seed=selected_seed,
            initial_elapsed_seconds=perf_counter() - initial_started,
            feature_extractor=_single_candidate_risk_features,
            repair_plan_factory=lambda candidate: MaximalIdenticalFrameRunDetector(
                minimum_run_frames=repair_recipe.minimum_run_frames,
                preserved_prefix_frames=repair_recipe.preserved_prefix_frames,
            ).detect(candidate.generated_tokens),
            repair_factory=lambda plan, attempt_seed: self._repair_token_candidate(
                initial_candidate,
                plan,
                prepared=prepared,
                repair_sampler=repair_sampler,
                seed=attempt_seed,
            ),
        )
        generation = repair.generation
        fallback_denoiser_calls = (sampling_recipe.steps,)
        if repair.repaired:
            fallback_denoiser_calls += (repair_recipe.sampling_steps,)
        return _AdaptiveTokenGeneration(
            generation=generation,
            policy_identity="adjacent-repeat-targeted-repair-v1",
            fallback_denoiser_calls=fallback_denoiser_calls,
            repair_requested=repair.repair_requested,
            repair_plan=repair.repair_plan,
            repair_minimum_run_frames=(
                repair_recipe.minimum_run_frames if repair.repair_requested else None
            ),
        )

    def _generate_candidate(
        self,
        prepared: CosyVoice3PreparedConditioning,
        predicted_lengths: torch.Tensor,
        seed: int,
    ) -> SpeechGenerationResult:
        random_generator = torch.Generator(device=self.device).manual_seed(seed)
        return self.speech_generator.generate(
            target_lengths=predicted_lengths,
            denoiser_conditioning=prepared.denoiser,
            completion_conditioning=prepared.renderer,
            render_conditioning=prepared.renderer,
            random_generator=random_generator,
            record_trace=self.resolved_recipe.recipe.sampling.collect_traces,
        )

    def _generate_token_candidate(
        self,
        prepared: CosyVoice3PreparedConditioning,
        predicted_lengths: torch.Tensor,
        seed: int,
    ) -> SpeechTokenGenerationResult:
        random_generator = torch.Generator(device=self.device).manual_seed(seed)
        return self.speech_generator.generate_tokens(
            target_lengths=predicted_lengths,
            denoiser_conditioning=prepared.denoiser,
            random_generator=random_generator,
            record_trace=self.resolved_recipe.recipe.sampling.collect_traces,
        )

    def _repair_token_candidate(
        self,
        initial_candidate: SpeechTokenGenerationResult,
        repair_plan: RepeatSpanRepairPlan,
        *,
        prepared: CosyVoice3PreparedConditioning,
        repair_sampler: IterativeMaskedSampler[CosyVoice3Conditioning],
        seed: int,
    ) -> SpeechTokenGenerationResult:
        random_generator = torch.Generator(device=self.device).manual_seed(seed)
        return self.speech_generator.repair_tokens(
            initial_candidate,
            repair_plan.token_positions,
            denoiser_conditioning=prepared.denoiser,
            repair_sampler=repair_sampler,
            random_generator=random_generator,
            record_trace=self.resolved_recipe.recipe.sampling.collect_traces,
        )


def _canonical_evidence_paths(output_audio_path: Path) -> _GenerationEvidencePaths:
    return _GenerationEvidencePaths(
        audio=output_audio_path,
        tokens=output_audio_path.with_name(f"{output_audio_path.stem}.tokens.safetensors"),
        trace=output_audio_path.with_name(f"{output_audio_path.stem}.trace.safetensors"),
        artifact=output_audio_path.with_name(f"{output_audio_path.stem}.artifact.json"),
    )


def _attempt_evidence_paths(
    attempts_directory: Path,
    attempt_index: int,
) -> _GenerationEvidencePaths:
    stem = f"attempt-{attempt_index:03d}"
    return _GenerationEvidencePaths(
        audio=attempts_directory / f"{stem}.wav",
        tokens=attempts_directory / f"{stem}.tokens.safetensors",
        trace=attempts_directory / f"{stem}.trace.safetensors",
        artifact=attempts_directory / f"{stem}.artifact.json",
    )


def _all_evidence_paths(paths: _GenerationEvidencePaths) -> tuple[Path, ...]:
    return (paths.audio, paths.tokens, paths.trace, paths.artifact)


def _single_candidate_risk_features(
    generation: SpeechTokenGenerationResult,
) -> SamplingRiskFeatures:
    features = extract_sampling_risk_features(generation.generated_tokens)
    if len(features) != 1:
        raise ValueError("CosyVoice sample generation requires exactly one candidate")
    return features[0]


def _adaptive_stop_reason(
    outcome: _AdaptiveTokenGeneration,
    *,
    selected_risk: float,
    risk_threshold: float,
) -> AdaptiveRetryStopReason:
    if (
        outcome.repair_requested
        and outcome.repair_plan is not None
        and outcome.repair_plan.is_empty
    ):
        return AdaptiveRetryStopReason.NO_REPAIRABLE_SPANS
    if selected_risk < risk_threshold:
        return AdaptiveRetryStopReason.RISK_BELOW_THRESHOLD
    return AdaptiveRetryStopReason.RETRY_BUDGET_EXHAUSTED


def _repeat_span_repair_artifact(
    outcome: _AdaptiveTokenGeneration,
    attempt_artifacts: tuple[GenerationAttemptArtifact, ...],
) -> RepeatSpanRepairArtifact | None:
    repair_plan = outcome.repair_plan
    if repair_plan is None or repair_plan.is_empty:
        return None
    if len(attempt_artifacts) != 2:
        raise ValueError("a non-empty repeat repair plan requires exactly two attempts")
    repair_attempt = attempt_artifacts[1]
    return RepeatSpanRepairArtifact(
        minimum_run_frames=cast(int, outcome.repair_minimum_run_frames),
        sampling_steps=repair_attempt.timings.denoiser_calls,
        seed=repair_attempt.seed,
        spans=tuple(
            RepeatSpanEvidence(
                batch_index=span.batch_index,
                start_frame=span.start_frame,
                stop_frame=span.stop_frame,
            )
            for span in repair_plan.spans
        ),
        remasked_frame_count=int(repair_plan.remasked_frame_counts.sum().item()),
        remasked_token_count=int(repair_plan.remasked_token_counts.sum().item()),
        preserved_prefix_frames=repair_plan.preserved_prefix_frames,
    )


def _generation_timings(
    generation: SpeechGenerationResult,
    *,
    end_to_end_seconds: float,
    fallback_denoiser_calls: int,
) -> GenerationTimings:
    waveform_length = _single_waveform_length(generation)
    return GenerationTimings(
        denoising_seconds=generation.denoising_seconds,
        rendering_seconds=generation.rendering_seconds,
        end_to_end_seconds=end_to_end_seconds,
        audio_duration_seconds=waveform_length / COSYVOICE3_SAMPLE_RATE_HZ,
        denoiser_calls=(
            len(generation.trace.steps) if generation.trace is not None else fallback_denoiser_calls
        ),
    )


def _materialize_generation(
    paths: _GenerationEvidencePaths,
    generation: SpeechGenerationResult,
    *,
    evaluation_case: EvaluationCase,
    recipe_digest: str,
    checkpoint_digest: str,
    requested_length_frames: int | None,
    predicted_length_frames: int,
    timings: GenerationTimings,
) -> GenerationArtifact:
    paths.audio.parent.mkdir(parents=True, exist_ok=True)
    waveform_length = _single_waveform_length(generation)
    _write_audio(paths.audio, generation.waveforms[0, :waveform_length])
    _write_tokens(paths.tokens, generation)
    written_trace_path = _write_trace(paths.trace, generation)
    if timings.audio_duration_seconds <= 0:
        raise ValueError("generated audio duration must be positive")
    artifact = GenerationArtifact(
        case=evaluation_case,
        status=ArtifactStatus.SUCCEEDED,
        recipe_digest=recipe_digest,
        checkpoint_digest=checkpoint_digest,
        requested_length_frames=requested_length_frames,
        predicted_length_frames=predicted_length_frames,
        token_path=paths.tokens,
        audio_path=paths.audio,
        trace_path=written_trace_path,
        timings=timings,
        metrics={
            "token_rtf": timings.denoising_seconds / timings.audio_duration_seconds,
            "end_to_end_rtf": timings.end_to_end_seconds / timings.audio_duration_seconds,
        },
    )
    artifact.write(paths.artifact)
    return artifact


def _materialize_adaptive_attempt(
    attempt: AdaptiveGenerationAttempt[SpeechTokenGenerationResult],
    *,
    rendered_generation: SpeechGenerationResult | None,
    paths: _GenerationEvidencePaths,
    evaluation_case: EvaluationCase,
    recipe_digest: str,
    checkpoint_digest: str,
    requested_length_frames: int | None,
    predicted_length_frames: int,
    fallback_denoiser_calls: int,
) -> GenerationAttemptArtifact:
    token_generation = attempt.scored_candidate.candidate
    if rendered_generation is None:
        timings = _token_candidate_timings(
            token_generation,
            end_to_end_seconds=attempt.elapsed_seconds,
            fallback_denoiser_calls=fallback_denoiser_calls,
        )
        candidate_artifact = _materialize_token_candidate(
            paths,
            token_generation,
            evaluation_case=evaluation_case,
            recipe_digest=recipe_digest,
            checkpoint_digest=checkpoint_digest,
            requested_length_frames=requested_length_frames,
            predicted_length_frames=predicted_length_frames,
            timings=timings,
        )
    else:
        timings = _generation_timings(
            rendered_generation,
            end_to_end_seconds=attempt.elapsed_seconds + rendered_generation.rendering_seconds,
            fallback_denoiser_calls=fallback_denoiser_calls,
        )
        candidate_artifact = _materialize_generation(
            paths,
            rendered_generation,
            evaluation_case=evaluation_case,
            recipe_digest=recipe_digest,
            checkpoint_digest=checkpoint_digest,
            requested_length_frames=requested_length_frames,
            predicted_length_frames=predicted_length_frames,
            timings=timings,
        )
    features = attempt.scored_candidate.features
    return GenerationAttemptArtifact(
        attempt_index=attempt.attempt_index,
        seed=attempt.seed,
        risk_score=attempt.scored_candidate.risk_score,
        risk_features={
            "adjacent_repeat_fraction": features.adjacent_repeat_fraction,
        },
        timings=timings,
        candidate_artifact_path=paths.artifact,
        candidate_audio_path=paths.audio if rendered_generation is not None else None,
        candidate_token_path=paths.tokens,
        candidate_trace_path=candidate_artifact.trace_path,
    )


def _token_candidate_timings(
    generation: SpeechTokenGenerationResult,
    *,
    end_to_end_seconds: float,
    fallback_denoiser_calls: int,
) -> GenerationTimings:
    return GenerationTimings(
        denoising_seconds=generation.denoising_seconds,
        rendering_seconds=0,
        end_to_end_seconds=end_to_end_seconds,
        audio_duration_seconds=0,
        denoiser_calls=(
            len(generation.trace.steps) if generation.trace is not None else fallback_denoiser_calls
        ),
    )


def _materialize_token_candidate(
    paths: _GenerationEvidencePaths,
    generation: SpeechTokenGenerationResult,
    *,
    evaluation_case: EvaluationCase,
    recipe_digest: str,
    checkpoint_digest: str,
    requested_length_frames: int | None,
    predicted_length_frames: int,
    timings: GenerationTimings,
) -> GenerationArtifact:
    paths.tokens.parent.mkdir(parents=True, exist_ok=True)
    _write_generated_tokens(paths.tokens, generation.generated_tokens)
    written_trace_path = _write_sampling_trace(paths.trace, generation.trace)
    artifact = GenerationArtifact(
        case=evaluation_case,
        status=ArtifactStatus.SUCCEEDED,
        recipe_digest=recipe_digest,
        checkpoint_digest=checkpoint_digest,
        requested_length_frames=requested_length_frames,
        predicted_length_frames=predicted_length_frames,
        token_path=paths.tokens,
        trace_path=written_trace_path,
        timings=timings,
    )
    artifact.write(paths.artifact)
    return artifact


def _promote_selected_attempt(
    selected_attempt: GenerationAttemptArtifact,
    *,
    output_paths: _GenerationEvidencePaths,
) -> Path | None:
    candidate_audio_path = selected_attempt.candidate_audio_path
    if candidate_audio_path is None:
        raise ValueError("selected adaptive attempt has no rendered audio evidence")
    candidate_token_path = selected_attempt.candidate_token_path
    if candidate_token_path is None:
        raise ValueError("selected adaptive attempt has no token evidence")
    output_paths.audio.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate_audio_path, output_paths.audio)
    shutil.copy2(candidate_token_path, output_paths.tokens)
    if selected_attempt.candidate_trace_path is None:
        return None
    shutil.copy2(selected_attempt.candidate_trace_path, output_paths.trace)
    return output_paths.trace


def _aggregate_adaptive_timings(
    adaptive_generation: AdaptiveGenerationResult[SpeechTokenGenerationResult],
    attempt_artifacts: tuple[GenerationAttemptArtifact, ...],
    *,
    generation_started: float,
    generation_finished: float,
) -> tuple[GenerationTimings, float]:
    end_to_end_seconds = generation_finished - generation_started
    attempted_end_to_end_seconds = sum(
        attempt.timings.end_to_end_seconds for attempt in attempt_artifacts
    )
    shared_overhead_seconds = end_to_end_seconds - attempted_end_to_end_seconds
    if shared_overhead_seconds < 0:
        raise RuntimeError("adaptive generation timing intervals overlap")
    selected_timings = attempt_artifacts[adaptive_generation.selected_attempt_index].timings
    return (
        GenerationTimings(
            denoising_seconds=sum(
                attempt.timings.denoising_seconds for attempt in attempt_artifacts
            ),
            rendering_seconds=sum(
                attempt.timings.rendering_seconds for attempt in attempt_artifacts
            ),
            end_to_end_seconds=end_to_end_seconds,
            audio_duration_seconds=selected_timings.audio_duration_seconds,
            denoiser_calls=sum(attempt.timings.denoiser_calls for attempt in attempt_artifacts),
        ),
        shared_overhead_seconds,
    )


def _single_waveform_length(generation: SpeechGenerationResult) -> int:
    if generation.waveforms.shape[0] != 1 or generation.waveform_lengths.shape != (1,):
        raise ValueError("CosyVoice sample generation requires one waveform")
    waveform_length = int(generation.waveform_lengths[0].item())
    if waveform_length <= 0:
        raise ValueError("generated waveform must contain at least one sample")
    return waveform_length


def _sample_result(
    output_paths: _GenerationEvidencePaths,
    artifact: GenerationArtifact,
    checkpoint_step: int | None,
) -> CosyVoice3SampleResult:
    return CosyVoice3SampleResult(
        audio_path=output_paths.audio,
        token_path=output_paths.tokens,
        trace_path=artifact.trace_path,
        artifact_path=output_paths.artifact,
        artifact=artifact,
        checkpoint_step=checkpoint_step,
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

    if length_recipe.policy == "learned_residual":
        artifact_path = _string(parameters.pop("artifact_path", None), "artifact_path")
        artifact_sha256 = _sha256(parameters.pop("artifact_sha256", None), "artifact_sha256")
        duration_scale = _number(parameters.pop("duration_scale", 1.0))
        if parameters:
            raise ValueError(
                f"unsupported learned-residual length parameters: {sorted(parameters)}"
            )
        estimator = _load_learned_residual_estimator(artifact_path, artifact_sha256)
        if minimum_frames != estimator.artifact.minimum_frames:
            raise ValueError("recipe minimum_frames disagrees with the learned length artifact")
        if maximum_frames != estimator.artifact.maximum_frames:
            raise ValueError("recipe maximum_frames disagrees with the learned length artifact")
        return LearnedResidualLength(
            estimator.artifact,
            character_count=character_count,
            duration_scale=duration_scale,
        ).estimate(prompt_frame_lengths, prompt_text, target_text)

    if length_recipe.policy != "prompt_text_ratio":
        raise ValueError(f"unsupported inference length policy {length_recipe.policy!r}")
    if parameters:
        raise ValueError(f"unsupported prompt-ratio length parameters: {sorted(parameters)}")
    return PromptTextRatioLength(
        character_count=character_count,
        minimum_frames=minimum_frames,
        maximum_frames=maximum_frames,
    ).estimate(prompt_frame_lengths, prompt_text, target_text)


@lru_cache(maxsize=8)
def _load_learned_residual_estimator(
    artifact_path: str,
    artifact_sha256: str,
) -> LearnedResidualLength:
    artifact = LearnedResidualLengthArtifact.load(
        Path(artifact_path).expanduser().resolve(),
        expected_sha256=artifact_sha256,
    )
    return LearnedResidualLength(artifact)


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


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{name} must be a non-empty string")
    return value


def _sha256(value: object, name: str) -> str:
    normalized = _string(value, name).lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ValueError(f"{name} must contain exactly 64 hexadecimal digits")
    return normalized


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


def _write_generated_tokens(path: Path, generation: GeneratedSpeechTokenLattice) -> None:
    from safetensors.torch import save_file

    lattice = generation.lattice
    save_file(
        {
            "tokens": lattice.tokens.detach().cpu(),
            "valid_positions": lattice.valid_positions.detach().cpu(),
        },
        str(path),
    )


def _write_trace(path: Path, generation: SpeechGenerationResult) -> Path | None:
    return _write_sampling_trace(path, generation.trace)


def _write_sampling_trace(path: Path, trace: SamplingTrace | None) -> Path | None:
    from safetensors.torch import save_file

    if trace is None:
        return None
    tensors: dict[str, torch.Tensor] = {}
    for step_index, step in enumerate(trace.steps):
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
        metadata={"step_count": str(len(trace.steps))},
    )
    return path


def _require_new_outputs(paths: tuple[Path, ...]) -> None:
    existing = tuple(path for path in paths if path.exists())
    if existing:
        raise FileExistsError(f"sample outputs already exist: {[str(path) for path in existing]}")
