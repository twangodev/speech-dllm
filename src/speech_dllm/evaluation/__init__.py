"""Evaluation artifacts, metrics, and optional model-backed evaluators."""

from speech_dllm.evaluation.adaptive_attempt_control import (
    AdaptiveAttemptControlCaseEvidence,
    AdaptiveAttemptControlReport,
    AdaptiveAttemptControlRunner,
    AdaptiveAttemptControlSummary,
    ControlScoreOrigin,
    FileEvidence,
    SpeechScoringProvenance,
)
from speech_dllm.evaluation.adaptive_retry import (
    AdaptiveRetryAnalysisReport,
    AdaptiveRetryFoldResult,
    AdaptiveRetryPolicyResult,
    AdaptiveRetrySelection,
    analyze_adaptive_retry,
)
from speech_dllm.evaluation.artifact_export import (
    BenchmarkAudioExport,
    BlindedListeningTestExport,
    ReferenceAudioSource,
    export_benchmark_audio,
    export_blinded_listening_test,
)
from speech_dllm.evaluation.artifacts import (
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
from speech_dllm.evaluation.clustered_bootstrap import (
    ClusteredSpeechBootstrapReport,
    bootstrap_paired_speech_evaluations,
)
from speech_dllm.evaluation.evaluation_run import SpeechEvaluationRun
from speech_dllm.evaluation.evaluator import ArtifactEvaluator, EvaluationSuite
from speech_dllm.evaluation.keyed_benchmark import (
    KeyedBenchmarkManifestMaterialization,
    KeyedSpeechBenchmark,
    KeyedSpeechEvaluationSet,
)
from speech_dllm.evaluation.latency import LatencyAccumulator, LatencyMetrics
from speech_dllm.evaluation.reference_pacing import (
    ReferencePacingRecord,
    ReferencePacingReport,
    ReferencePacingSummary,
    score_reference_pacing,
)
from speech_dllm.evaluation.reference_pacing_gate import (
    ReferencePacingAcceptancePolicy,
    ReferencePacingVerdict,
    assess_reference_pacing,
)
from speech_dllm.evaluation.run_comparison import (
    SpeechEvaluationAcceptanceCheck,
    SpeechEvaluationAcceptancePolicy,
    SpeechEvaluationComparison,
    SpeechEvaluationVerdict,
    compare_speech_evaluation_runs,
)
from speech_dllm.evaluation.sampling_trace_analysis import (
    SamplingStepAnalysis,
    SamplingTraceAnalysisReport,
    SamplingTraceRecord,
    SamplingTraceSummary,
    analyze_sampling_traces,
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
from speech_dllm.evaluation.speech_rescoring import (
    SpeechEvaluationRescorer,
    SpeechEvaluationRescoreReport,
)
from speech_dllm.evaluation.speech_scoring import SpeechEvaluationScoringProfile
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
    "AdaptiveAttemptControlCaseEvidence",
    "AdaptiveAttemptControlReport",
    "AdaptiveAttemptControlRunner",
    "AdaptiveAttemptControlSummary",
    "AdaptiveRetryAnalysisReport",
    "AdaptiveRetryArtifact",
    "AdaptiveRetryFoldResult",
    "AdaptiveRetryPolicyResult",
    "AdaptiveRetryRenderingScope",
    "AdaptiveRetrySelection",
    "AdaptiveRetryStopReason",
    "ArtifactEvaluator",
    "ArtifactStatus",
    "BenchmarkAudioExport",
    "BlindedListeningTestExport",
    "ClusteredSpeechBootstrapReport",
    "ConfidenceCalibration",
    "ConfidenceCalibrationAccumulator",
    "ConfidenceCalibrationBin",
    "ControlScoreOrigin",
    "EvaluationCase",
    "EvaluationSuite",
    "FileEvidence",
    "GenerationArtifact",
    "GenerationAttemptArtifact",
    "GenerationTimings",
    "KeyedBenchmarkManifestMaterialization",
    "KeyedSpeechBenchmark",
    "KeyedSpeechEvaluationSet",
    "LatencyAccumulator",
    "LatencyMetrics",
    "LengthError",
    "MaskedTokenRecovery",
    "ReferenceAudioSource",
    "ReferencePacingAcceptancePolicy",
    "ReferencePacingRecord",
    "ReferencePacingReport",
    "ReferencePacingSummary",
    "ReferencePacingVerdict",
    "RepeatSpanEvidence",
    "RepeatSpanRepairArtifact",
    "SamplingStepAnalysis",
    "SamplingTraceAnalysisReport",
    "SamplingTraceRecord",
    "SamplingTraceSummary",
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
    "SpeechEvaluationRescoreReport",
    "SpeechEvaluationRescorer",
    "SpeechEvaluationRun",
    "SpeechEvaluationScoringProfile",
    "SpeechEvaluationSummary",
    "SpeechEvaluationVerdict",
    "SpeechSampleGenerator",
    "SpeechScoringProvenance",
    "SpeechTranscriber",
    "WandbSpeechEvaluationObserver",
    "WhisperLargeV3Transcriber",
    "WordErrorRate",
    "analyze_adaptive_retry",
    "analyze_sampling_traces",
    "assess_reference_pacing",
    "bootstrap_paired_speech_evaluations",
    "compare_speech_evaluation_runs",
    "export_benchmark_audio",
    "export_blinded_listening_test",
    "length_error",
    "masked_token_recovery",
    "score_reference_pacing",
    "seed_tts_english_word_error_rate",
]
