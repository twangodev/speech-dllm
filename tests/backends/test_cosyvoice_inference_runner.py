from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file

from speech_dllm.backends.cosyvoice3.inference_runner import (
    CosyVoice3InferenceSession,
    _target_lengths,
)
from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CodebookRole,
    CodebookSpec,
    SpeechTokenLayout,
)
from speech_dllm.domain.token_generation_stages import (
    CodecCompleteSpeechTokenLattice,
    GeneratedSpeechTokenLattice,
)
from speech_dllm.evaluation import AdaptiveRetryRenderingScope, AdaptiveRetryStopReason
from speech_dllm.experiments import AdaptiveRepairRecipe, LengthRecipe, load_recipe
from speech_dllm.generation import SpeechGenerationResult, SpeechTokenGenerationResult
from speech_dllm.length import (
    LearnedResidualLengthArtifact,
    LengthErrorMetrics,
    LengthEstimatorTrainingEvidence,
)
from speech_dllm.sampling import (
    IterativeMaskedSampler,
    adaptive_policy_from_recipe,
    repair_sampler_from_recipe,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_prompt_ratio_length_is_composed_from_recipe_parameters() -> None:
    resolved = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")

    lengths = _target_lengths(
        resolved,
        torch.tensor([25]),
        prompt_text=("four",),
        target_text=("eightish",),
        target_frames=None,
    )

    assert lengths.tolist() == [50]


def test_oracle_length_requires_explicit_target_frames() -> None:
    resolved = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/oracle_length.yaml")

    with pytest.raises(ValueError, match="explicit target_frames"):
        _target_lengths(
            resolved,
            torch.tensor([25]),
            prompt_text=("prompt",),
            target_text=("target",),
            target_frames=None,
        )

    assert _target_lengths(
        resolved,
        torch.tensor([25]),
        prompt_text=("prompt",),
        target_text=("target",),
        target_frames=37,
    ).tolist() == [37]


def test_learned_residual_length_is_loaded_from_a_pinned_artifact(tmp_path: Path) -> None:
    resolved = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")
    artifact_path = tmp_path / "length.json"
    artifact_sha256 = _length_artifact(coefficients=(0.2, 0, 0, 0, 0, 0)).publish(
        artifact_path
    )
    resolved = replace(
        resolved,
        recipe=resolved.recipe.model_copy(
            update={
                "length": LengthRecipe(
                    policy="learned_residual",
                    parameters={
                        "artifact_path": str(artifact_path),
                        "artifact_sha256": artifact_sha256,
                        "duration_scale": 1.2,
                    },
                )
            }
        ),
    )

    lengths = _target_lengths(
        resolved,
        torch.tensor([20]),
        prompt_text=("four",),
        target_text=("eight!!",),
        target_frames=None,
    )

    assert lengths.tolist() == [44]


def test_learned_residual_length_rejects_an_unpinned_artifact(tmp_path: Path) -> None:
    resolved = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")
    artifact_path = tmp_path / "length.json"
    _length_artifact().publish(artifact_path)
    resolved = replace(
        resolved,
        recipe=resolved.recipe.model_copy(
            update={
                "length": LengthRecipe(
                    policy="learned_residual",
                    parameters={
                        "artifact_path": str(artifact_path),
                        "artifact_sha256": "0" * 64,
                    },
                )
            }
        ),
    )

    with pytest.raises(ValueError, match="digest mismatch"):
        _target_lengths(
            resolved,
            torch.tensor([20]),
            prompt_text=("four",),
            target_text=("eight!!",),
            target_frames=None,
        )


def test_adaptive_inference_reuses_conditioning_selects_retry_and_charges_both_attempts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_retry_10pct.yaml"
    )
    frontend = _FixtureFrontend()
    generator = _FixtureSpeechGenerator()
    policy = adaptive_policy_from_recipe(resolved.recipe.sampling.adaptive)
    assert policy is not None
    session = CosyVoice3InferenceSession(
        resolved_recipe=resolved,
        device=torch.device("cpu"),
        inference_frontend=cast(Any, frontend),
        speech_generator=cast(Any, generator),
        checkpoint_digest="checkpoint",
        checkpoint_step=100_000,
        adaptive_policy=cast(Any, policy),
    )
    prompt_path = tmp_path / "prompt.wav"
    prompt_path.write_bytes(b"prompt")
    output_path = tmp_path / "sample.wav"
    monkeypatch.setattr(
        "speech_dllm.backends.cosyvoice3.inference_runner._load_audio",
        lambda _: (torch.zeros(160), 16_000),
    )
    monkeypatch.setattr(
        "speech_dllm.backends.cosyvoice3.inference_runner._write_audio",
        lambda path, _: path.write_bytes(b"waveform"),
    )

    result = session.sample(
        prompt_audio_path=prompt_path,
        prompt_text="short prompt",
        target_text="a somewhat longer target sentence",
        output_audio_path=output_path,
        seed=1986,
    )

    assert frontend.prepare_count == 1
    assert generator.seeds == [1986, 1_001_989]
    assert generator.render_count == 1
    assert generator.render_seed == 1_001_989
    assert result.artifact.adaptive_retry is not None
    adaptive = result.artifact.adaptive_retry
    assert adaptive.retry_count == 1
    assert adaptive.selected_attempt_index == 1
    assert adaptive.stop_reason is AdaptiveRetryStopReason.RISK_BELOW_THRESHOLD
    assert result.artifact.metrics["generation_attempt_count"] == 2
    assert result.artifact.metrics["generation_retry_count"] == 1
    assert result.artifact.timings is not None
    assert result.artifact.timings.denoising_seconds == pytest.approx(0.2)
    assert result.artifact.timings.rendering_seconds == pytest.approx(generator.rendering_seconds)
    assert result.artifact.timings.denoiser_calls == 32
    assert [
        attempt.risk_features["adjacent_repeat_fraction"] for attempt in adaptive.attempts
    ] == pytest.approx([2 / 3, 0])
    assert load_file(str(result.token_path))["tokens"].squeeze().tolist() == [1, 2, 3, 4]
    assert all(attempt.candidate_artifact_path.is_file() for attempt in adaptive.attempts)
    assert [attempt.candidate_audio_path is not None for attempt in adaptive.attempts] == [
        False,
        True,
    ]
    assert all(
        attempt.candidate_token_path is not None and attempt.candidate_token_path.is_file()
        for attempt in adaptive.attempts
    )


def _length_artifact(
    *,
    coefficients: tuple[float, ...] = (0, 0, 0, 0, 0, 0),
) -> LearnedResidualLengthArtifact:
    metrics = LengthErrorMetrics(
        sample_count=2,
        mean_absolute_relative_error=0.1,
        p05_prediction_to_target_ratio=0.8,
        p50_prediction_to_target_ratio=1.0,
        p95_prediction_to_target_ratio=1.2,
    )
    return LearnedResidualLengthArtifact(
        feature_means=(0, 0, 0, 0, 0, 0),
        feature_scales=(1, 1, 1, 1, 1, 1),
        coefficients=coefficients,
        minimum_log_residual=-1,
        maximum_log_residual=1,
        training=LengthEstimatorTrainingEvidence(
            manifest_sha256="0" * 64,
            token_cache_sha256="1" * 64,
            prompt_pairing_seed=42,
            training_splits=("train",),
            validation_splits=("validation",),
            baseline_training_metrics=metrics,
            fitted_training_metrics=metrics,
            baseline_validation_metrics=metrics,
            fitted_validation_metrics=metrics,
        ),
    )


def test_targeted_repair_remasks_only_repeated_spans_and_charges_bounded_work(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    resolved = load_recipe(
        REPOSITORY_ROOT / "recipes/calibration/delta_tts/adaptive_retry_10pct_margin005.yaml"
    )
    repair_recipe = AdaptiveRepairRecipe(
        name="repeat_span_remask",
        minimum_run_frames=3,
        preserved_prefix_frames=1,
        sampling_steps=4,
        schedule="linear",
    )
    adaptive_recipe = resolved.recipe.sampling.adaptive
    assert adaptive_recipe is not None
    sampling_recipe = resolved.recipe.sampling.model_copy(
        update={
            "adaptive": adaptive_recipe.model_copy(
                update={
                    "repair": repair_recipe,
                    "rendering_scope": "all_attempts",
                }
            )
        }
    )
    resolved = replace(
        resolved,
        recipe=resolved.recipe.model_copy(update={"sampling": sampling_recipe}),
        canonical_json="targeted-repair-test",
        digest="targeted-repair-test",
    )
    frontend = _FixtureFrontend()
    generator = _FixtureSpeechGenerator()
    policy = adaptive_policy_from_recipe(resolved.recipe.sampling.adaptive)
    assert policy is not None
    repair_sampler = repair_sampler_from_recipe(
        IterativeMaskedSampler(maximum_steps=resolved.recipe.sampling.steps),
        repair_recipe,
    )
    assert repair_sampler is not None
    session = CosyVoice3InferenceSession(
        resolved_recipe=resolved,
        device=torch.device("cpu"),
        inference_frontend=cast(Any, frontend),
        speech_generator=cast(Any, generator),
        checkpoint_digest="checkpoint",
        checkpoint_step=100_000,
        adaptive_policy=cast(Any, policy),
        repair_sampler=cast(Any, repair_sampler),
    )
    prompt_path = tmp_path / "prompt.wav"
    prompt_path.write_bytes(b"prompt")
    output_path = tmp_path / "sample.wav"
    monkeypatch.setattr(
        "speech_dllm.backends.cosyvoice3.inference_runner._load_audio",
        lambda _: (torch.zeros(160), 16_000),
    )
    monkeypatch.setattr(
        "speech_dllm.backends.cosyvoice3.inference_runner._write_audio",
        lambda path, _: path.write_bytes(b"waveform"),
    )

    result = session.sample(
        prompt_audio_path=prompt_path,
        prompt_text="short prompt",
        target_text="a somewhat longer target sentence",
        output_audio_path=output_path,
        seed=1986,
    )

    assert frontend.prepare_count == 1
    assert generator.seeds == [1986]
    assert generator.repair_seeds == [1_001_989]
    assert generator.repair_positions is not None
    assert generator.repair_positions.values.squeeze(-1).tolist() == [[False, True, True, False]]
    assert generator.render_count == 2
    assert generator.render_seeds == [1986, 1_001_989]
    assert generator.render_seed == 1_001_989
    adaptive = result.artifact.adaptive_retry
    assert adaptive is not None
    assert adaptive.policy_identity == "adjacent-repeat-targeted-repair-v1"
    assert adaptive.rendering_scope is AdaptiveRetryRenderingScope.ALL_ATTEMPTS
    assert adaptive.retry_count == 1
    assert adaptive.selected_attempt_index == 1
    assert adaptive.stop_reason is AdaptiveRetryStopReason.RISK_BELOW_THRESHOLD
    assert adaptive.aggregate_timings.denoiser_calls == 20
    repair = adaptive.repeat_span_repair
    assert repair is not None
    assert repair.minimum_run_frames == 3
    assert repair.preserved_prefix_frames == 1
    assert repair.sampling_steps == 4
    assert repair.seed == 1_001_989
    assert [(span.start_frame, span.stop_frame) for span in repair.spans] == [(0, 3)]
    assert repair.remasked_frame_count == 2
    assert repair.remasked_token_count == 2


class _FixtureFrontend:
    def __init__(self) -> None:
        self.prepare_count = 0

    def prepare(self, *_: object, **__: object) -> SimpleNamespace:
        self.prepare_count += 1
        return SimpleNamespace(
            denoiser=object(),
            renderer=object(),
            prompt_frame_lengths=torch.tensor([25]),
        )


class _FixtureSpeechGenerator:
    def __init__(self) -> None:
        self.seeds: list[int] = []
        self.repair_seeds: list[int] = []
        self.repair_positions: Any | None = None
        self.render_count = 0
        self.render_seeds: list[int] = []
        self.render_seed: int | None = None
        self.rendering_seconds = 0.0

    def generate_tokens(self, **kwargs: object) -> SpeechTokenGenerationResult:
        random_generator = kwargs["random_generator"]
        assert isinstance(random_generator, torch.Generator)
        seed = random_generator.initial_seed()
        self.seeds.append(seed)
        tokens = [1, 1, 1, 2] if len(self.seeds) == 1 else [1, 2, 3, 4]
        layout = SpeechTokenLayout(
            codebooks=(
                CodebookSpec(
                    name="semantic",
                    role=CodebookRole.SEMANTIC,
                    vocabulary_size=8,
                    mask_token_id=8,
                ),
            ),
            frame_rate_hz=Fraction(25, 1),
        )
        lattice = CleanSpeechTokenLattice(
            tokens=torch.tensor(tokens, dtype=torch.int64).reshape(1, 4, 1),
            valid_positions=torch.ones((1, 4), dtype=torch.bool),
            layout=layout,
        )
        return SpeechTokenGenerationResult(
            generated_tokens=GeneratedSpeechTokenLattice(lattice),
            trace=None,
            denoising_seconds=0.1,
        )

    def repair_tokens(
        self,
        token_generation: SpeechTokenGenerationResult,
        repair_positions: Any,
        **kwargs: object,
    ) -> SpeechTokenGenerationResult:
        random_generator = kwargs["random_generator"]
        assert isinstance(random_generator, torch.Generator)
        self.repair_seeds.append(random_generator.initial_seed())
        self.repair_positions = repair_positions
        lattice = token_generation.generated_tokens.lattice
        repaired_lattice = CleanSpeechTokenLattice(
            tokens=torch.tensor([1, 2, 3, 2], dtype=torch.int64).reshape(1, 4, 1),
            valid_positions=lattice.valid_positions,
            layout=lattice.layout,
        )
        return SpeechTokenGenerationResult(
            generated_tokens=GeneratedSpeechTokenLattice(repaired_lattice),
            trace=None,
            denoising_seconds=0.025,
        )

    def render_tokens(
        self,
        token_generation: SpeechTokenGenerationResult,
        **kwargs: object,
    ) -> SpeechGenerationResult:
        rendering_started = perf_counter()
        self.render_count += 1
        seed = kwargs["seed"]
        assert isinstance(seed, int)
        self.render_seeds.append(seed)
        self.render_seed = seed
        lattice = token_generation.generated_tokens.lattice
        self.rendering_seconds = perf_counter() - rendering_started
        return SpeechGenerationResult(
            generated_tokens=token_generation.generated_tokens,
            codec_tokens=CodecCompleteSpeechTokenLattice(lattice),
            waveforms=torch.zeros((1, 24_000)),
            waveform_lengths=torch.tensor([24_000]),
            trace=token_generation.trace,
            denoising_seconds=token_generation.denoising_seconds,
            rendering_seconds=self.rendering_seconds,
        )
