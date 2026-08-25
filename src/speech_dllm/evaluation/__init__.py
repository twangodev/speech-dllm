"""Evaluation artifacts, metrics, and optional model-backed evaluators."""

from speech_dllm.evaluation.artifacts import (
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    GenerationTimings,
)
from speech_dllm.evaluation.evaluator import ArtifactEvaluator, EvaluationSuite
from speech_dllm.evaluation.latency import LatencyAccumulator, LatencyMetrics
from speech_dllm.evaluation.seed_tts import (
    SEED_TTS_ENGLISH_CASE_COUNT,
    SEED_TTS_EVAL_REPOSITORY,
    SEED_TTS_EVAL_REVISION,
    SeedTtsEvaluationSet,
    SeedTtsManifestMaterialization,
)
from speech_dllm.evaluation.speech_comparison import (
    SpeakerSimilarityScorer,
    SpeechComparisonRunner,
    SpeechEvaluationObserver,
    SpeechEvaluationRecord,
    SpeechEvaluationSummary,
    SpeechSampleGenerator,
    SpeechTranscriber,
)
from speech_dllm.evaluation.speech_manifest import (
    SpeechEvaluationCase,
    SpeechEvaluationManifest,
)
from speech_dllm.evaluation.token_metrics import (
    ConfidenceCalibration,
    ConfidenceCalibrationAccumulator,
    ConfidenceCalibrationBin,
    LengthError,
    MaskedTokenRecovery,
    length_error,
    masked_token_recovery,
)
from speech_dllm.evaluation.wandb_tracking import WandbSpeechEvaluationObserver
from speech_dllm.evaluation.whisper import WhisperLargeV3Transcriber
from speech_dllm.evaluation.word_error_rate import (
    WordErrorRate,
    seed_tts_english_word_error_rate,
)

__all__ = [
    "SEED_TTS_ENGLISH_CASE_COUNT",
    "SEED_TTS_EVAL_REPOSITORY",
    "SEED_TTS_EVAL_REVISION",
    "ArtifactEvaluator",
    "ArtifactStatus",
    "ConfidenceCalibration",
    "ConfidenceCalibrationAccumulator",
    "ConfidenceCalibrationBin",
    "EvaluationCase",
    "EvaluationSuite",
    "GenerationArtifact",
    "GenerationTimings",
    "LatencyAccumulator",
    "LatencyMetrics",
    "LengthError",
    "MaskedTokenRecovery",
    "SeedTtsEvaluationSet",
    "SeedTtsManifestMaterialization",
    "SpeakerSimilarityScorer",
    "SpeechComparisonRunner",
    "SpeechEvaluationCase",
    "SpeechEvaluationManifest",
    "SpeechEvaluationObserver",
    "SpeechEvaluationRecord",
    "SpeechEvaluationSummary",
    "SpeechSampleGenerator",
    "SpeechTranscriber",
    "WandbSpeechEvaluationObserver",
    "WhisperLargeV3Transcriber",
    "WordErrorRate",
    "length_error",
    "masked_token_recovery",
    "seed_tts_english_word_error_rate",
]
