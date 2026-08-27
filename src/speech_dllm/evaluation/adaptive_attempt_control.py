"""Exact attempt-zero controls projected from completed adaptive speech runs."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from speech_dllm.evaluation.artifacts import (
    AdaptiveRetryArtifact,
    GenerationArtifact,
    GenerationAttemptArtifact,
)
from speech_dllm.evaluation.evaluation_run import SpeechEvaluationRun
from speech_dllm.evaluation.json_io import write_json_atomically
from speech_dllm.evaluation.speech_comparison import (
    SpeakerSimilarityScorer,
    SpeechEvaluationRecord,
    SpeechEvaluationSummary,
    SpeechTranscriber,
)
from speech_dllm.evaluation.speech_manifest import (
    SpeechEvaluationCase,
    SpeechEvaluationManifest,
)
from speech_dllm.evaluation.word_error_rate import (
    seed_tts_english_word_error_rate,
)

_WHISPER_SNAPSHOT_FILES = (
    "added_tokens.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "normalizer.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


class ControlScoreOrigin(str, Enum):
    """How attempt-zero quality evidence was obtained."""

    REUSED_EXACT_AUDIO = "reused_exact_audio"
    RESCORED_ATTEMPT_ZERO = "rescored_attempt_zero"


class FileEvidence(BaseModel):
    """Resolved path and immutable content identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class SpeechScoringProvenance(BaseModel):
    """Explicit scorer identity for a legacy run without persisted ASR provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verification_status: Literal["declared_legacy"] = "declared_legacy"
    source_match_attested: Literal[True]
    transcriber_name: Literal["whisper-large-v3"] = "whisper-large-v3"
    transcriber_model_directory: Path
    transcriber_model_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    transcription_dtype: Literal["float16", "float32"]
    language: Literal["english"] = "english"
    task: Literal["transcribe"] = "transcribe"
    word_error_metric_identity: Literal["seed-tts-english-wer-v1"] = "seed-tts-english-wer-v1"
    speaker_similarity_model_digest: str | None = Field(default=None, min_length=1)

    @classmethod
    def declared_legacy_whisper(
        cls,
        model_directory: str | Path,
        *,
        use_fp16: bool,
        source_match_attested: bool,
        speaker_similarity_model_digest: str | None,
    ) -> SpeechScoringProvenance:
        if not source_match_attested:
            raise ValueError("legacy source scoring match must be explicitly attested")
        resolved_model_directory = Path(model_directory).expanduser().resolve()
        return cls(
            source_match_attested=True,
            transcriber_model_directory=resolved_model_directory,
            transcriber_model_digest=_whisper_snapshot_digest(resolved_model_directory),
            transcription_dtype="float16" if use_fp16 else "float32",
            speaker_similarity_model_digest=speaker_similarity_model_digest,
        )

    @property
    def digest(self) -> str:
        return _canonical_digest(self.model_dump(mode="json"))


class AdaptiveAttemptControlCaseEvidence(BaseModel):
    """Source identity, score origin, and selected-versus-initial evidence for one case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    generation_seed: int = Field(ge=0)
    manifest_digest: str = Field(min_length=1)
    recipe_digest: str = Field(min_length=1)
    checkpoint_digest: str = Field(min_length=1)
    checkpoint_step: int | None = Field(default=None, ge=0)
    policy_identity: str = Field(min_length=1)
    risk_threshold: float = Field(ge=0, le=1, allow_inf_nan=False)
    generation_attempt_count: int = Field(gt=0)
    generation_retry_count: int = Field(ge=0)
    selected_attempt_index: int = Field(ge=0)
    attempt_zero_risk: float = Field(ge=0, le=1, allow_inf_nan=False)
    selected_attempt_risk: float = Field(ge=0, le=1, allow_inf_nan=False)
    scoring_provenance_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    score_origin: ControlScoreOrigin
    source_record: FileEvidence
    source_artifact: FileEvidence
    selected_audio: FileEvidence
    attempt_zero_artifact: FileEvidence
    attempt_zero_audio: FileEvidence
    target_text: str = Field(min_length=1)
    selected_hypothesis: str
    control_hypothesis: str
    reference_word_count: int = Field(gt=0)
    selected_word_error_count: int = Field(ge=0)
    control_word_error_count: int = Field(ge=0)
    selected_word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    control_word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    speaker_similarity_model_digest: str | None = Field(default=None, min_length=1)
    selected_speaker_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )
    control_speaker_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )
    selected_audio_duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    control_audio_duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    adaptive_token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    control_token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    adaptive_end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)
    control_end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_score_evidence(self) -> AdaptiveAttemptControlCaseEvidence:
        if self.generation_retry_count != self.generation_attempt_count - 1:
            raise ValueError("generation retries must equal attempts after the initial candidate")
        if self.selected_attempt_index >= self.generation_attempt_count:
            raise ValueError("selected attempt index exceeds generation attempts")
        for name, error_count, error_rate in (
            (
                "selected",
                self.selected_word_error_count,
                self.selected_word_error_rate,
            ),
            ("control", self.control_word_error_count, self.control_word_error_rate),
        ):
            if not math.isclose(
                error_rate,
                error_count / self.reference_word_count,
                abs_tol=1e-12,
            ):
                raise ValueError(f"{name} WER does not match its counts")
        same_audio = self.selected_audio.sha256 == self.attempt_zero_audio.sha256
        if same_audio != (self.score_origin is ControlScoreOrigin.REUSED_EXACT_AUDIO):
            raise ValueError("score origin does not match selected and attempt-zero audio")
        if self.score_origin is ControlScoreOrigin.REUSED_EXACT_AUDIO:
            reused_values = (
                (self.selected_hypothesis, self.control_hypothesis),
                (self.selected_word_error_count, self.control_word_error_count),
                (self.selected_word_error_rate, self.control_word_error_rate),
                (self.selected_speaker_similarity, self.control_speaker_similarity),
            )
            if any(selected != control for selected, control in reused_values):
                raise ValueError("exact-audio reuse must preserve selected quality evidence")
        similarities = (
            self.selected_speaker_similarity,
            self.control_speaker_similarity,
        )
        if any(value is not None for value in similarities) != all(
            value is not None for value in similarities
        ):
            raise ValueError("selected and control speaker similarity must be paired")
        if bool(self.speaker_similarity_model_digest) != all(
            value is not None for value in similarities
        ):
            raise ValueError("speaker similarity and its model digest must appear together")
        if (self.adaptive_token_rtf is None) != (self.control_token_rtf is None):
            raise ValueError("selected and control token RTF must be paired")
        return self

    @classmethod
    def read(cls, path: str | Path) -> AdaptiveAttemptControlCaseEvidence:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def write(self, path: str | Path) -> None:
        write_json_atomically(path, self.model_dump(mode="json"))


class AdaptiveAttemptControlSummary(BaseModel):
    """Corpus quality and cost for selected output versus attempt zero."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_count: int = Field(gt=0)
    retry_sample_count: int = Field(ge=0)
    changed_audio_count: int = Field(ge=0)
    reused_score_count: int = Field(ge=0)
    rescored_count: int = Field(ge=0)
    reference_word_count: int = Field(gt=0)
    selected_word_error_count: int = Field(ge=0)
    control_word_error_count: int = Field(ge=0)
    selected_word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    control_word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    word_error_rate_delta: float
    net_word_errors_removed: int
    changed_cases_improved: int = Field(ge=0)
    changed_cases_tied: int = Field(ge=0)
    changed_cases_worsened: int = Field(ge=0)
    speaker_similarity_model_digest: str | None = Field(default=None, min_length=1)
    selected_mean_speaker_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )
    control_mean_speaker_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )
    mean_speaker_similarity_delta: float | None = Field(
        default=None,
        ge=-2,
        le=2,
        allow_inf_nan=False,
    )
    selected_mean_token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    control_mean_token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    selected_mean_end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)
    control_mean_end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_summary_counts(self) -> AdaptiveAttemptControlSummary:
        if self.changed_audio_count != self.rescored_count:
            raise ValueError("changed audio and rescored counts must match")
        if self.reused_score_count + self.rescored_count != self.sample_count:
            raise ValueError("reuse and rescore counts must cover every sample")
        if (
            self.changed_cases_improved + self.changed_cases_tied + self.changed_cases_worsened
            != self.changed_audio_count
        ):
            raise ValueError("changed-case outcomes must cover changed audio")
        if not math.isclose(
            self.selected_word_error_rate,
            self.selected_word_error_count / self.reference_word_count,
        ):
            raise ValueError("selected corpus WER does not match its counts")
        if not math.isclose(
            self.control_word_error_rate,
            self.control_word_error_count / self.reference_word_count,
        ):
            raise ValueError("control corpus WER does not match its counts")
        if not math.isclose(
            self.word_error_rate_delta,
            self.selected_word_error_rate - self.control_word_error_rate,
        ):
            raise ValueError("WER delta does not match corpus rates")
        if self.net_word_errors_removed != (
            self.control_word_error_count - self.selected_word_error_count
        ):
            raise ValueError("net word errors removed does not match corpus counts")
        return self


class AdaptiveAttemptControlReport(BaseModel):
    """Self-contained strict report over a completed adaptive evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    evaluation_directory: Path
    output_directory: Path
    source_summary: FileEvidence
    manifest: FileEvidence
    manifest_digest: str = Field(min_length=1)
    recipe_digest: str = Field(min_length=1)
    checkpoint_digest: str = Field(min_length=1)
    checkpoint_step: int | None = Field(default=None, ge=0)
    generation_seed: int = Field(ge=0)
    policy_identity: str = Field(min_length=1)
    risk_threshold: float = Field(ge=0, le=1, allow_inf_nan=False)
    scoring_provenance: SpeechScoringProvenance
    summary: AdaptiveAttemptControlSummary
    records: tuple[AdaptiveAttemptControlCaseEvidence, ...]

    @model_validator(mode="after")
    def validate_report_records(self) -> AdaptiveAttemptControlReport:
        if len(self.records) != self.summary.sample_count:
            raise ValueError("report records do not match summary sample count")
        if len({record.sample_id for record in self.records}) != len(self.records):
            raise ValueError("report records contain duplicate sample IDs")
        identities = {
            (
                record.manifest_digest,
                record.recipe_digest,
                record.checkpoint_digest,
                record.checkpoint_step,
                record.generation_seed,
                record.policy_identity,
                record.risk_threshold,
                record.scoring_provenance_digest,
            )
            for record in self.records
        }
        expected_identity = {
            (
                self.manifest_digest,
                self.recipe_digest,
                self.checkpoint_digest,
                self.checkpoint_step,
                self.generation_seed,
                self.policy_identity,
                self.risk_threshold,
                self.scoring_provenance.digest,
            )
        }
        if identities != expected_identity:
            raise ValueError("case evidence does not share report provenance")
        return self

    @classmethod
    def read(cls, path: str | Path) -> AdaptiveAttemptControlReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def write(self, path: str | Path) -> None:
        write_json_atomically(path, self.model_dump(mode="json"))


@dataclass(frozen=True, slots=True)
class _QualifiedCase:
    case: SpeechEvaluationCase
    record: SpeechEvaluationRecord
    source_record: FileEvidence
    artifact: GenerationArtifact
    source_artifact: FileEvidence
    adaptive: AdaptiveRetryArtifact
    attempt_zero: GenerationAttemptArtifact
    attempt_zero_artifact: GenerationArtifact
    attempt_zero_artifact_evidence: FileEvidence
    selected_audio: FileEvidence
    attempt_zero_audio: FileEvidence


class AdaptiveAttemptControlRunner:
    """Resume an exact within-run attempt-zero projection without regenerating speech."""

    def __init__(
        self,
        transcriber: SpeechTranscriber,
        output_directory: str | Path,
        *,
        scoring_provenance: SpeechScoringProvenance,
        transcription_batch_size: int = 8,
        speaker_similarity_scorer: SpeakerSimilarityScorer | None = None,
    ) -> None:
        if transcription_batch_size <= 0:
            raise ValueError("transcription_batch_size must be positive")
        if not scoring_provenance.source_match_attested:
            raise ValueError("legacy source scoring match must be attested")
        self.transcriber = transcriber
        self.output_directory = Path(output_directory).expanduser().resolve()
        self.scoring_provenance = scoring_provenance
        self.transcription_batch_size = transcription_batch_size
        self.speaker_similarity_scorer = speaker_similarity_scorer

    def run(
        self,
        evaluation_directory: str | Path,
        manifest: SpeechEvaluationManifest,
    ) -> AdaptiveAttemptControlReport:
        run = SpeechEvaluationRun.load(evaluation_directory)
        if len(run.seeds) != 1:
            raise ValueError("attempt-zero control requires a completed single-seed run")
        if run.manifest_digest != manifest.digest:
            raise ValueError("evaluation run and control manifest digests do not match")
        source_summary_path = run.directory / "summary.json"
        if not source_summary_path.is_file():
            raise FileNotFoundError(f"evaluation summary is missing: {source_summary_path}")
        source_summary = SpeechEvaluationSummary.model_validate_json(
            source_summary_path.read_text(encoding="utf-8")
        )
        _qualify_source_summary(run, source_summary)
        cases_by_id = {case.case_id: case for case in manifest.cases}
        if cases_by_id.keys() != {record.case_id for record in run.records}:
            raise ValueError("evaluation run does not exactly cover the control manifest")
        _qualify_speaker_similarity(
            run.records,
            provenance=self.scoring_provenance,
            scorer=self.speaker_similarity_scorer,
        )

        qualified = tuple(
            _qualify_case(
                run.directory,
                record,
                cases_by_id[record.case_id],
            )
            for record in sorted(run.records, key=lambda item: item.sample_id)
        )
        _qualify_uniform_adaptive_identity(qualified)
        records_directory = self.output_directory / "records"
        records_directory.mkdir(parents=True, exist_ok=True)
        completed: list[AdaptiveAttemptControlCaseEvidence] = []
        pending: list[_QualifiedCase] = []
        for item in qualified:
            record_path = records_directory / f"{item.record.sample_id}.json"
            if record_path.is_file():
                existing = AdaptiveAttemptControlCaseEvidence.read(record_path)
                _qualify_resumed_record(existing, item, self.scoring_provenance)
                completed.append(existing)
            elif item.selected_audio.sha256 == item.attempt_zero_audio.sha256:
                evidence = _build_case_evidence(
                    item,
                    provenance=self.scoring_provenance,
                    control_hypothesis=item.record.hypothesis,
                    control_word_error_count=_word_error_count(item.record),
                    control_speaker_similarity=item.record.speaker_similarity,
                    score_origin=ControlScoreOrigin.REUSED_EXACT_AUDIO,
                )
                evidence.write(record_path)
                completed.append(evidence)
            else:
                pending.append(item)

        hypotheses = (
            self.transcriber.transcribe(
                [item.attempt_zero_audio.path for item in pending],
                batch_size=self.transcription_batch_size,
            )
            if pending
            else ()
        )
        if len(hypotheses) != len(pending):
            raise RuntimeError(
                f"transcriber returned {len(hypotheses)} hypotheses for {len(pending)} cases"
            )
        for item, hypothesis in zip(pending, hypotheses, strict=True):
            word_error = seed_tts_english_word_error_rate(item.case.target_text, hypothesis)
            similarity = (
                float(
                    self.speaker_similarity_scorer.score(
                        item.case.prompt_audio_path,
                        item.attempt_zero_audio.path,
                    )
                )
                if self.speaker_similarity_scorer is not None
                else None
            )
            if similarity is not None and (
                not math.isfinite(similarity) or not -1 <= similarity <= 1
            ):
                raise ValueError("speaker similarity must be finite and within [-1, 1]")
            evidence = _build_case_evidence(
                item,
                provenance=self.scoring_provenance,
                control_hypothesis=hypothesis,
                control_word_error_count=(
                    word_error.substitutions + word_error.deletions + word_error.insertions
                ),
                control_speaker_similarity=similarity,
                score_origin=ControlScoreOrigin.RESCORED_ATTEMPT_ZERO,
            )
            evidence.write(records_directory / f"{item.record.sample_id}.json")
            completed.append(evidence)

        records = tuple(sorted(completed, key=lambda item: item.sample_id))
        first = records[0]
        report = AdaptiveAttemptControlReport(
            evaluation_directory=run.directory,
            output_directory=self.output_directory,
            source_summary=_file_evidence(source_summary_path),
            manifest=_file_evidence(manifest.source_path),
            manifest_digest=run.manifest_digest,
            recipe_digest=first.recipe_digest,
            checkpoint_digest=first.checkpoint_digest,
            checkpoint_step=first.checkpoint_step,
            generation_seed=run.seeds[0],
            policy_identity=first.policy_identity,
            risk_threshold=first.risk_threshold,
            scoring_provenance=self.scoring_provenance,
            summary=_summarize(records),
            records=records,
        )
        self.output_directory.mkdir(parents=True, exist_ok=True)
        report.write(self.output_directory / "report.json")
        return report


def _qualify_source_summary(
    run: SpeechEvaluationRun,
    summary: SpeechEvaluationSummary,
) -> None:
    if summary.sample_count != len(run.records):
        raise ValueError("evaluation summary sample count does not match records")
    if summary.manifest_digest != run.manifest_digest or set(summary.seeds) != set(run.seeds):
        raise ValueError("evaluation summary identity does not match records")
    first = run.records[0]
    expected = (
        first.recipe_digest,
        first.checkpoint_digest,
        first.checkpoint_step,
    )
    observed = (
        summary.recipe_digest,
        summary.checkpoint_digest,
        summary.checkpoint_step,
    )
    if observed != expected:
        raise ValueError("evaluation summary model identity does not match records")


def _qualify_speaker_similarity(
    records: Sequence[SpeechEvaluationRecord],
    *,
    provenance: SpeechScoringProvenance,
    scorer: SpeakerSimilarityScorer | None,
) -> None:
    scores = tuple(record.speaker_similarity for record in records)
    available_scores = tuple(score for score in scores if score is not None)
    digests = {
        record.speaker_similarity_model_digest
        for record in records
        if record.speaker_similarity_model_digest is not None
    }
    if available_scores and len(available_scores) != len(records):
        raise ValueError("source speaker similarity must be complete or omitted")
    if bool(available_scores) != bool(digests):
        raise ValueError("source speaker similarity and model identity must appear together")
    if len(digests) > 1:
        raise ValueError("source speaker similarity uses multiple model identities")
    source_digest = next(iter(digests), None)
    if source_digest != provenance.speaker_similarity_model_digest:
        raise ValueError("scoring provenance speaker model does not match source records")
    if source_digest is None:
        if scorer is not None:
            raise ValueError("speaker scorer cannot be added to a source run without similarity")
    elif scorer is None or scorer.model_digest != source_digest:
        raise ValueError("matching speaker scorer is required for changed attempt-zero audio")


def _qualify_case(
    evaluation_directory: Path,
    record: SpeechEvaluationRecord,
    case: SpeechEvaluationCase,
) -> _QualifiedCase:
    source_record_path = evaluation_directory / "records" / f"{record.sample_id}.json"
    if record.target_text != case.target_text or record.case_id != case.case_id:
        raise ValueError(f"source record does not match manifest case: {record.sample_id}")
    if not record.artifact_path.is_file() or not record.audio_path.is_file():
        raise FileNotFoundError(f"source record evidence is missing: {record.sample_id}")
    artifact = GenerationArtifact.read(record.artifact_path)
    adaptive = artifact.adaptive_retry
    if adaptive is None:
        raise ValueError(f"source artifact has no adaptive attempt evidence: {record.sample_id}")
    if artifact.case.case_id != record.case_id or artifact.case.text != record.target_text:
        raise ValueError(f"source artifact does not match record: {record.sample_id}")
    if artifact.recipe_digest != record.recipe_digest:
        raise ValueError(f"source artifact recipe does not match record: {record.sample_id}")
    if artifact.checkpoint_digest != record.checkpoint_digest:
        raise ValueError(f"source artifact checkpoint does not match record: {record.sample_id}")
    if artifact.audio_path != record.audio_path:
        raise ValueError(f"source artifact audio does not match record: {record.sample_id}")
    if record.generation_attempt_count != len(adaptive.attempts):
        raise ValueError(f"source attempt count does not match artifact: {record.sample_id}")
    if record.generation_retry_count != adaptive.retry_count:
        raise ValueError(f"source retry count does not match artifact: {record.sample_id}")

    attempt_zero = adaptive.attempts[0]
    if attempt_zero.seed != record.seed:
        raise ValueError(f"attempt-zero seed does not match source record: {record.sample_id}")
    attempt_zero_audio_path = attempt_zero.candidate_audio_path
    if attempt_zero_audio_path is None:
        raise ValueError(
            "exact attempt-zero control is unavailable because attempt zero was not rendered: "
            f"{record.sample_id}"
        )
    attempt_zero_artifact = GenerationArtifact.read(attempt_zero.candidate_artifact_path)
    _qualify_attempt_artifact(record, attempt_zero, attempt_zero_artifact)
    selected_attempt = adaptive.selected_attempt
    selected_candidate_audio_path = selected_attempt.candidate_audio_path
    if selected_candidate_audio_path is None:
        raise ValueError(f"selected attempt was not rendered: {record.sample_id}")
    selected_audio = _file_evidence(record.audio_path)
    selected_candidate_audio = _file_evidence(selected_candidate_audio_path)
    if selected_audio.sha256 != selected_candidate_audio.sha256:
        raise ValueError(f"top-level audio does not match selected candidate: {record.sample_id}")
    return _QualifiedCase(
        case=case,
        record=record,
        source_record=_file_evidence(source_record_path),
        artifact=artifact,
        source_artifact=_file_evidence(record.artifact_path),
        adaptive=adaptive,
        attempt_zero=attempt_zero,
        attempt_zero_artifact=attempt_zero_artifact,
        attempt_zero_artifact_evidence=_file_evidence(attempt_zero.candidate_artifact_path),
        selected_audio=selected_audio,
        attempt_zero_audio=_file_evidence(attempt_zero_audio_path),
    )


def _qualify_attempt_artifact(
    record: SpeechEvaluationRecord,
    attempt: GenerationAttemptArtifact,
    artifact: GenerationArtifact,
) -> None:
    if artifact.adaptive_retry is not None:
        raise ValueError(
            f"candidate artifact unexpectedly contains adaptive evidence: {record.sample_id}"
        )
    expected = (
        record.case_id,
        record.target_text,
        record.recipe_digest,
        record.checkpoint_digest,
        attempt.candidate_audio_path,
        attempt.candidate_token_path,
        attempt.candidate_trace_path,
        attempt.timings,
    )
    observed = (
        artifact.case.case_id,
        artifact.case.text,
        artifact.recipe_digest,
        artifact.checkpoint_digest,
        artifact.audio_path,
        artifact.token_path,
        artifact.trace_path,
        artifact.timings,
    )
    if observed != expected:
        raise ValueError(
            f"attempt-zero artifact does not match nested evidence: {record.sample_id}"
        )


def _qualify_uniform_adaptive_identity(cases: Sequence[_QualifiedCase]) -> None:
    identities = {
        (
            item.record.manifest_digest,
            item.record.recipe_digest,
            item.record.checkpoint_digest,
            item.record.checkpoint_step,
            item.record.seed,
            item.adaptive.policy_identity,
            item.adaptive.risk_threshold,
        )
        for item in cases
    }
    if len(identities) != 1:
        raise ValueError("adaptive control source does not share one run and policy identity")


def _qualify_resumed_record(
    existing: AdaptiveAttemptControlCaseEvidence,
    item: _QualifiedCase,
    provenance: SpeechScoringProvenance,
) -> None:
    expected = {
        "sample_id": item.record.sample_id,
        "case_id": item.record.case_id,
        "generation_seed": item.record.seed,
        "manifest_digest": item.record.manifest_digest,
        "recipe_digest": item.record.recipe_digest,
        "checkpoint_digest": item.record.checkpoint_digest,
        "checkpoint_step": item.record.checkpoint_step,
        "policy_identity": item.adaptive.policy_identity,
        "risk_threshold": item.adaptive.risk_threshold,
        "generation_attempt_count": len(item.adaptive.attempts),
        "generation_retry_count": item.adaptive.retry_count,
        "selected_attempt_index": item.adaptive.selected_attempt_index,
        "attempt_zero_risk": item.attempt_zero.risk_score,
        "selected_attempt_risk": item.adaptive.selected_attempt.risk_score,
        "scoring_provenance_digest": provenance.digest,
        "source_record": item.source_record,
        "source_artifact": item.source_artifact,
        "selected_audio": item.selected_audio,
        "attempt_zero_artifact": item.attempt_zero_artifact_evidence,
        "attempt_zero_audio": item.attempt_zero_audio,
        "target_text": item.record.target_text,
        "speaker_similarity_model_digest": item.record.speaker_similarity_model_digest,
    }
    mismatches = {
        name: (getattr(existing, name), value)
        for name, value in expected.items()
        if getattr(existing, name) != value
    }
    expected_origin = (
        ControlScoreOrigin.REUSED_EXACT_AUDIO
        if item.selected_audio.sha256 == item.attempt_zero_audio.sha256
        else ControlScoreOrigin.RESCORED_ATTEMPT_ZERO
    )
    if existing.score_origin is not expected_origin:
        mismatches["score_origin"] = (existing.score_origin, expected_origin)
    if mismatches:
        raise ValueError(
            f"resumed control evidence is stale for {item.record.sample_id}: {mismatches}"
        )


def _build_case_evidence(
    item: _QualifiedCase,
    *,
    provenance: SpeechScoringProvenance,
    control_hypothesis: str,
    control_word_error_count: int,
    control_speaker_similarity: float | None,
    score_origin: ControlScoreOrigin,
) -> AdaptiveAttemptControlCaseEvidence:
    record = item.record
    adaptive = item.adaptive
    attempt_zero_timings = item.attempt_zero.timings
    control_duration = attempt_zero_timings.audio_duration_seconds
    control_token_rtf = (
        attempt_zero_timings.denoising_seconds / control_duration
        if record.token_rtf is not None
        else None
    )
    control_end_to_end_rtf = (
        attempt_zero_timings.end_to_end_seconds + adaptive.shared_overhead_seconds
    ) / control_duration
    return AdaptiveAttemptControlCaseEvidence(
        sample_id=record.sample_id,
        case_id=record.case_id,
        generation_seed=record.seed,
        manifest_digest=record.manifest_digest,
        recipe_digest=record.recipe_digest,
        checkpoint_digest=record.checkpoint_digest,
        checkpoint_step=record.checkpoint_step,
        policy_identity=adaptive.policy_identity,
        risk_threshold=adaptive.risk_threshold,
        generation_attempt_count=len(adaptive.attempts),
        generation_retry_count=adaptive.retry_count,
        selected_attempt_index=adaptive.selected_attempt_index,
        attempt_zero_risk=item.attempt_zero.risk_score,
        selected_attempt_risk=adaptive.selected_attempt.risk_score,
        scoring_provenance_digest=provenance.digest,
        score_origin=score_origin,
        source_record=item.source_record,
        source_artifact=item.source_artifact,
        selected_audio=item.selected_audio,
        attempt_zero_artifact=item.attempt_zero_artifact_evidence,
        attempt_zero_audio=item.attempt_zero_audio,
        target_text=record.target_text,
        selected_hypothesis=record.hypothesis,
        control_hypothesis=control_hypothesis,
        reference_word_count=record.reference_word_count,
        selected_word_error_count=_word_error_count(record),
        control_word_error_count=control_word_error_count,
        selected_word_error_rate=record.word_error_rate,
        control_word_error_rate=control_word_error_count / record.reference_word_count,
        speaker_similarity_model_digest=record.speaker_similarity_model_digest,
        selected_speaker_similarity=record.speaker_similarity,
        control_speaker_similarity=control_speaker_similarity,
        selected_audio_duration_seconds=_required_record_duration(record),
        control_audio_duration_seconds=control_duration,
        adaptive_token_rtf=record.token_rtf,
        control_token_rtf=control_token_rtf,
        adaptive_end_to_end_rtf=record.end_to_end_rtf,
        control_end_to_end_rtf=control_end_to_end_rtf,
    )


def _summarize(
    records: Sequence[AdaptiveAttemptControlCaseEvidence],
) -> AdaptiveAttemptControlSummary:
    reference_words = sum(record.reference_word_count for record in records)
    selected_errors = sum(record.selected_word_error_count for record in records)
    control_errors = sum(record.control_word_error_count for record in records)
    changed = tuple(
        record
        for record in records
        if record.score_origin is ControlScoreOrigin.RESCORED_ATTEMPT_ZERO
    )
    selected_similarities = tuple(
        record.selected_speaker_similarity
        for record in records
        if record.selected_speaker_similarity is not None
    )
    control_similarities = tuple(
        record.control_speaker_similarity
        for record in records
        if record.control_speaker_similarity is not None
    )
    selected_token_rtfs = tuple(
        record.adaptive_token_rtf for record in records if record.adaptive_token_rtf is not None
    )
    control_token_rtfs = tuple(
        record.control_token_rtf for record in records if record.control_token_rtf is not None
    )
    selected_mean_similarity = (
        statistics.fmean(selected_similarities) if selected_similarities else None
    )
    control_mean_similarity = (
        statistics.fmean(control_similarities) if control_similarities else None
    )
    selected_wer = selected_errors / reference_words
    control_wer = control_errors / reference_words
    return AdaptiveAttemptControlSummary(
        sample_count=len(records),
        retry_sample_count=sum(record.generation_retry_count > 0 for record in records),
        changed_audio_count=len(changed),
        reused_score_count=len(records) - len(changed),
        rescored_count=len(changed),
        reference_word_count=reference_words,
        selected_word_error_count=selected_errors,
        control_word_error_count=control_errors,
        selected_word_error_rate=selected_wer,
        control_word_error_rate=control_wer,
        word_error_rate_delta=selected_wer - control_wer,
        net_word_errors_removed=control_errors - selected_errors,
        changed_cases_improved=sum(
            record.selected_word_error_count < record.control_word_error_count for record in changed
        ),
        changed_cases_tied=sum(
            record.selected_word_error_count == record.control_word_error_count
            for record in changed
        ),
        changed_cases_worsened=sum(
            record.selected_word_error_count > record.control_word_error_count for record in changed
        ),
        speaker_similarity_model_digest=records[0].speaker_similarity_model_digest,
        selected_mean_speaker_similarity=selected_mean_similarity,
        control_mean_speaker_similarity=control_mean_similarity,
        mean_speaker_similarity_delta=(
            selected_mean_similarity - control_mean_similarity
            if selected_mean_similarity is not None and control_mean_similarity is not None
            else None
        ),
        selected_mean_token_rtf=(
            statistics.fmean(selected_token_rtfs) if selected_token_rtfs else None
        ),
        control_mean_token_rtf=(
            statistics.fmean(control_token_rtfs) if control_token_rtfs else None
        ),
        selected_mean_end_to_end_rtf=statistics.fmean(
            record.adaptive_end_to_end_rtf for record in records
        ),
        control_mean_end_to_end_rtf=statistics.fmean(
            record.control_end_to_end_rtf for record in records
        ),
    )


def _required_record_duration(record: SpeechEvaluationRecord) -> float:
    if record.audio_duration_seconds is None:
        raise ValueError(f"source record has no audio duration: {record.sample_id}")
    return record.audio_duration_seconds


def _word_error_count(record: SpeechEvaluationRecord) -> int:
    return record.substitutions + record.deletions + record.insertions


def _file_evidence(path: str | Path) -> FileEvidence:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"evidence file is missing: {resolved}")
    return FileEvidence(path=resolved, sha256=_sha256_file(resolved))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _whisper_snapshot_digest(model_directory: Path) -> str:
    if not model_directory.is_dir():
        raise FileNotFoundError(f"Whisper model directory is missing: {model_directory}")
    digest = hashlib.sha256()
    for relative_name in _WHISPER_SNAPSHOT_FILES:
        path = model_directory / relative_name
        if not path.is_file():
            raise FileNotFoundError(f"Whisper snapshot file is missing: {path}")
        digest.update(relative_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(_sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _canonical_digest(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
