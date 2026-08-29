"""Single-GPU training orchestration with explicit framework ports."""

from speech_dllm.training.checkpoint_averaging import (
    CheckpointAverageResult,
    CheckpointAverageSource,
    CheckpointCombinationResult,
    CheckpointCombinationSource,
    publish_affine_checkpoint_combination,
    publish_uniform_checkpoint_average,
)
from speech_dllm.training.checkpoints import (
    CheckpointManifest,
    RngState,
    TorchGeneratorState,
    TrainingCheckpointReference,
    TrainingCheckpointStore,
    capture_rng_state,
    restore_rng_state,
)
from speech_dllm.training.engine import (
    EmptyTrainingDataError,
    TrainingLoop,
    TrainingLoopConfig,
    TrainingState,
)
from speech_dllm.training.metrics import (
    CompositeMetricSink,
    JsonlMetricWriter,
    MetricEvent,
    MetricSink,
)
from speech_dllm.training.ports import AccelerateRuntime, SingleDeviceRuntime, TrainingRuntime
from speech_dllm.training.training_step import (
    MaskedDenoisingTrainingStep,
    TrainingStepResult,
)
from speech_dllm.training.wandb_tracking import (
    WandbArtifactSpec,
    WandbRunConfiguration,
    WandbTrackingSink,
    WandbUnavailableError,
    initialize_wandb_from_recipe,
)

__all__ = [
    "AccelerateRuntime",
    "CheckpointAverageResult",
    "CheckpointAverageSource",
    "CheckpointCombinationResult",
    "CheckpointCombinationSource",
    "CheckpointManifest",
    "CompositeMetricSink",
    "EmptyTrainingDataError",
    "JsonlMetricWriter",
    "MaskedDenoisingTrainingStep",
    "MetricEvent",
    "MetricSink",
    "RngState",
    "SingleDeviceRuntime",
    "TorchGeneratorState",
    "TrainingCheckpointReference",
    "TrainingCheckpointStore",
    "TrainingLoop",
    "TrainingLoopConfig",
    "TrainingRuntime",
    "TrainingState",
    "TrainingStepResult",
    "WandbArtifactSpec",
    "WandbRunConfiguration",
    "WandbTrackingSink",
    "WandbUnavailableError",
    "capture_rng_state",
    "initialize_wandb_from_recipe",
    "publish_affine_checkpoint_combination",
    "publish_uniform_checkpoint_average",
    "restore_rng_state",
]
