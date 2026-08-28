"""Strict configuration types at the experiment composition boundary."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class StrictRecipeModel(BaseModel):
    """Recipes reject typos rather than silently ignoring experimental choices."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ExperimentIdentity(StrictRecipeModel):
    name: NonEmptyString
    seed: int = 42
    description: str | None = None
    tags: tuple[NonEmptyString, ...] = ()


class BackendRecipe(StrictRecipeModel):
    name: NonEmptyString
    checkpoint: NonEmptyString | None = None
    upstream_revision: NonEmptyString | None = None
    freeze_tokenizer: bool = True
    freeze_renderer: bool = True
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class TokenRecipe(StrictRecipeModel):
    streams: tuple[NonEmptyString, ...] = ("semantic",)
    mask_token_initialization: Literal["embedding_mean", "random_normal", "checkpoint"] = (
        "embedding_mean"
    )
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("streams")
    @classmethod
    def require_unique_streams(cls, streams: tuple[str, ...]) -> tuple[str, ...]:
        if not streams:
            raise ValueError("tokens.streams must not be empty")
        if len(streams) != len(set(streams)):
            raise ValueError("tokens.streams must be unique")
        return streams


class LoraRecipe(StrictRecipeModel):
    rank: int = Field(gt=0)
    alpha: float = Field(gt=0, allow_inf_nan=False)
    dropout: float = Field(default=0.0, ge=0, lt=1, allow_inf_nan=False)
    targets: tuple[NonEmptyString, ...] = Field(min_length=1)


class LocalConvolutionRecipe(StrictRecipeModel):
    enabled: bool = True
    kernel_size: int = Field(default=31, gt=0)
    dropout: float = Field(default=0.1, ge=0, lt=1, allow_inf_nan=False)
    initialize_as_identity: bool = False

    @field_validator("kernel_size")
    @classmethod
    def require_odd_kernel(cls, kernel_size: int) -> int:
        if kernel_size % 2 == 0:
            raise ValueError("local convolution kernel_size must be odd")
        return kernel_size


class TrainableParametersRecipe(StrictRecipeModel):
    backbone: bool = False
    lora: LoraRecipe | None = None
    local_convolution: LocalConvolutionRecipe | None = None


class ModelRecipe(StrictRecipeModel):
    initialization: Literal["autoregressive", "scratch"] = "autoregressive"
    attention: NonEmptyString
    preserve_label_shift: bool = True
    trainable: TrainableParametersRecipe = Field(default_factory=TrainableParametersRecipe)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class IndependentCorruptionGeometryRecipe(StrictRecipeModel):
    name: Literal["independent_token"] = "independent_token"


class MixedContiguousSpanCorruptionGeometryRecipe(StrictRecipeModel):
    name: Literal["mixed_contiguous_span"] = "mixed_contiguous_span"
    span_probability: float = Field(gt=0, le=1, allow_inf_nan=False)


class MixedBoundedSpanCorruptionGeometryRecipe(StrictRecipeModel):
    name: Literal["mixed_bounded_span"] = "mixed_bounded_span"
    span_probability: float = Field(gt=0, le=1, allow_inf_nan=False)
    maximum_span_frames: int = Field(gt=0)


CorruptionGeometryRecipe = Annotated[
    IndependentCorruptionGeometryRecipe
    | MixedContiguousSpanCorruptionGeometryRecipe
    | MixedBoundedSpanCorruptionGeometryRecipe,
    Field(discriminator="name"),
]


class DiffusionRecipe(StrictRecipeModel):
    process: NonEmptyString
    timestep_distribution: NonEmptyString
    objective: NonEmptyString
    weighting: NonEmptyString
    corruption_geometry: CorruptionGeometryRecipe = Field(
        default_factory=IndependentCorruptionGeometryRecipe
    )
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class LengthRecipe(StrictRecipeModel):
    policy: NonEmptyString
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class ProposalRecipe(StrictRecipeModel):
    name: NonEmptyString
    top_p: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    top_k: int | None = Field(default=None, gt=0)
    temperature: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def nucleus_requires_top_p(self) -> ProposalRecipe:
        if self.name in {"nucleus", "top_p"} and self.top_p is None:
            raise ValueError(f"proposal {self.name!r} requires top_p")
        return self


class RevealScheduleRecipe(StrictRecipeModel):
    name: NonEmptyString
    shift: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def time_shift_requires_shift(self) -> RevealScheduleRecipe:
        if self.name in {"time_shift", "time_shifted"} and self.shift is None:
            raise ValueError(f"schedule {self.name!r} requires shift")
        return self


class CandidateRiskRecipe(StrictRecipeModel):
    name: NonEmptyString
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class RetryPolicyRecipe(StrictRecipeModel):
    name: NonEmptyString
    risk_threshold: float = Field(ge=0, le=1, allow_inf_nan=False)
    maximum_retries: int = Field(default=1, gt=0)
    seed_stride: int = Field(default=1, gt=0)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class CandidateSelectionRecipe(StrictRecipeModel):
    name: NonEmptyString
    minimum_risk_improvement: float | None = Field(
        default=None,
        gt=0,
        le=1,
        allow_inf_nan=False,
    )
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def improvement_selector_requires_margin(self) -> CandidateSelectionRecipe:
        if self.name == "minimum_risk_improvement" and self.minimum_risk_improvement is None:
            raise ValueError("minimum_risk_improvement selection requires its improvement margin")
        return self


class AdaptiveRepairRecipe(StrictRecipeModel):
    name: NonEmptyString
    minimum_run_frames: int = Field(gt=1)
    preserved_prefix_frames: int = Field(default=0, ge=0)
    sampling_steps: int = Field(gt=0)
    schedule: NonEmptyString
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def preserved_prefix_leaves_repairable_frames(self) -> AdaptiveRepairRecipe:
        if self.preserved_prefix_frames >= self.minimum_run_frames:
            raise ValueError("preserved_prefix_frames must be smaller than minimum_run_frames")
        return self


class AdaptiveSamplingRecipe(StrictRecipeModel):
    risk: CandidateRiskRecipe
    retry: RetryPolicyRecipe
    selection: CandidateSelectionRecipe
    repair: AdaptiveRepairRecipe | None = None
    rendering_scope: Literal["selected_attempt", "all_attempts"] = "selected_attempt"

    @model_validator(mode="after")
    def targeted_repair_allows_one_bounded_phase(self) -> AdaptiveSamplingRecipe:
        if self.repair is not None and self.retry.maximum_retries != 1:
            raise ValueError("adaptive repair requires maximum_retries to equal 1")
        return self


class SamplingRecipe(StrictRecipeModel):
    steps: int = Field(gt=0)
    proposal: ProposalRecipe
    confidence: NonEmptyString
    schedule: RevealScheduleRecipe
    transition: NonEmptyString = "monotonic_commitment"
    collect_traces: bool = False
    adaptive: AdaptiveSamplingRecipe | None = None
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class DataRecipe(StrictRecipeModel):
    name: NonEmptyString
    manifest: NonEmptyString | None = None
    train_splits: tuple[NonEmptyString, ...] = ()
    validation_splits: tuple[NonEmptyString, ...] = ()
    token_cache_root: NonEmptyString | None = None
    prompt_policy: NonEmptyString = "same_speaker_different_utterance"
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class OptimizationRecipe(StrictRecipeModel):
    engine: Literal["accelerate", "single_process"] = "accelerate"
    precision: Literal["bf16", "fp32"] = "bf16"
    optimizer: NonEmptyString = "adamw"
    learning_rate: float = Field(gt=0, allow_inf_nan=False)
    warmup_steps: int = Field(default=0, ge=0)
    effective_batch_size: int = Field(gt=0)
    gradient_checkpointing: bool = False
    max_steps: int | None = Field(default=None, gt=0)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class EvaluationRecipe(StrictRecipeModel):
    suites: tuple[NonEmptyString, ...] = ()
    metrics: tuple[NonEmptyString, ...] = ()
    sample_count: int | None = Field(default=None, gt=0)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)


class WandbTrackingRecipe(StrictRecipeModel):
    """Optional remote mirror; local run artifacts remain authoritative."""

    project: NonEmptyString
    entity: NonEmptyString | None = None
    run_name: NonEmptyString | None = None
    group: NonEmptyString | None = None
    job_type: NonEmptyString | None = None
    tags: tuple[NonEmptyString, ...] = ()
    mode: Literal["online", "offline"] = "online"
    checkpoint_artifacts: Literal["none", "final", "all"] = "none"


class TrackingRecipe(StrictRecipeModel):
    wandb: WandbTrackingRecipe | None = None


class ExperimentRecipe(StrictRecipeModel):
    """Fully resolved experiment; inheritance exists only in source YAML."""

    schema_version: Literal[1] = 1
    experiment: ExperimentIdentity
    backend: BackendRecipe
    data: DataRecipe
    tokens: TokenRecipe = Field(default_factory=TokenRecipe)
    model: ModelRecipe
    diffusion: DiffusionRecipe
    length: LengthRecipe
    sampling: SamplingRecipe
    optimization: OptimizationRecipe
    evaluation: EvaluationRecipe = Field(default_factory=EvaluationRecipe)
    tracking: TrackingRecipe = Field(default_factory=TrackingRecipe)
    extensions: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def reject_semantically_inconsistent_choices(self) -> ExperimentRecipe:
        if self.model.initialization == "scratch" and self.model.preserve_label_shift:
            raise ValueError(
                "model.preserve_label_shift is meaningful only with autoregressive initialization"
            )
        return self
