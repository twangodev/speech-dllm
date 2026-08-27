"""Evaluation artifacts, metrics, and optional model-backed evaluators."""

from speech_dllm.evaluation.artifacts import (
    ArtifactStatus,
    EvaluationCase,
    GenerationArtifact,
    GenerationTimings,
)
from speech_dllm.evaluation.evaluator import ArtifactEvaluator, EvaluationSuite
from speech_dllm.evaluation.keyed_benchmark import (
    KeyedBenchmarkManifestMaterialization,
    KeyedSpeechBenchmark,
    KeyedSpeechEvaluationSet,
)
from speech_dllm.evaluation.latency import LatencyAccumulator, LatencyMetrics
from speech_dllm.evaluation.run_comparison import (
    SpeechEvaluationAcceptanceCheck,
    SpeechEvaluationAcceptancePolicy,
    SpeechEvaluationComparison,
    SpeechEvaluationVerdict,
    compare_speech_evaluation_runs,
)
from speech_dllm.evaluation.seed_tts import (
    SEED_TTS_ENGLISH_CASE_COUNT,
    SEED_TTS_EVAL_REPOSITORY,
    SEED_TTS_EVAL_REVISION,
    SeedTtsEvaluationSet,
    SeedTtsManifestMaterialization,
)
from speech_dllm.evaluation.seed_tts_speaker_similarity import (
    S3PRL_WAVLM_CHECKPOINT_SHA256,
    S3PRL_WAVLM_LOADER_REVISION,
    SEED_TTS_EVALUATOR_REVISION,
    WAVLM_LARGE_SV_CHECKPOINT_SHA256,
    SeedTtsWavLmSpeakerSimilarity,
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
    "S3PRL_WAVLM_CHECKPOINT_SHA256",
    "S3PRL_WAVLM_LOADER_REVISION",
    "SEED_TTS_ENGLISH_CASE_COUNT",
    "SEED_TTS_EVALUATOR_REVISION",
    "SEED_TTS_EVAL_REPOSITORY",
    "SEED_TTS_EVAL_REVISION",
    "WAVLM_LARGE_SV_CHECKPOINT_SHA256",
    "ArtifactEvaluator",
    "ArtifactStatus",
    "ConfidenceCalibration",
    "ConfidenceCalibrationAccumulator",
    "ConfidenceCalibrationBin",
    "EvaluationCase",
    "EvaluationSuite",
    "GenerationArtifact",
    "GenerationTimings",
    "KeyedBenchmarkManifestMaterialization",
    "KeyedSpeechBenchmark",
    "KeyedSpeechEvaluationSet",
    "LatencyAccumulator",
    "LatencyMetrics",
    "LengthError",
    "MaskedTokenRecovery",
    "SeedTtsEvaluationSet",
    "SeedTtsManifestMaterialization",
    "SeedTtsWavLmSpeakerSimilarity",
    "SpeakerSimilarityScorer",
    "SpeechComparisonRunner",
    "SpeechEvaluationAcceptanceCheck",
    "SpeechEvaluationAcceptancePolicy",
    "SpeechEvaluationCase",
    "SpeechEvaluationComparison",
    "SpeechEvaluationManifest",
    "SpeechEvaluationObserver",
    "SpeechEvaluationRecord",
    "SpeechEvaluationSummary",
    "SpeechEvaluationVerdict",
    "SpeechSampleGenerator",
    "SpeechTranscriber",
    "WandbSpeechEvaluationObserver",
    "WhisperLargeV3Transcriber",
    "WordErrorRate",
    "compare_speech_evaluation_runs",
    "length_error",
    "masked_token_recovery",
    "seed_tts_english_word_error_rate",
]
