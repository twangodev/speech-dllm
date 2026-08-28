"""Deterministic, resumable rescoring of immutable generated speech audio."""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from speech_dllm.evaluation.evaluation_run import SpeechEvaluationRun
from speech_dllm.evaluation.json_io import write_json_atomically
from speech_dllm.evaluation.speech_comparison import (
    SpeechEvaluationRecord,
    SpeechEvaluationSummary,
    SpeechTranscriber,
)
from speech_dllm.evaluation.speech_scoring import SpeechEvaluationScoringProfile
from speech_dllm.evaluation.word_error_rate import seed_tts_english_word_error_rate


class SpeechEvaluationRescoreReport(BaseModel):
    """Auditable source identity and aggregate result for one rescore projection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=1, frozen=True)
    source_directory: Path
    output_directory: Path
    source_summary_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_scoring_profile_digest: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )
    scoring_profile: SpeechEvaluationScoringProfile
    sample_count: int = Field(gt=0)
    newly_rescored_sample_count: int = Field(ge=0)
    resumed_sample_count: int = Field(ge=0)
    changed_hypothesis_count: int = Field(ge=0)
    reference_word_count: int = Field(gt=0)
    source_word_error_count: int = Field(ge=0)
    source_word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    rescored_word_error_count: int = Field(ge=0)
    rescored_word_error_rate: float = Field(ge=0, allow_inf_nan=False)

    def write(self, path: str | Path) -> None:
        write_json_atomically(path, self.model_dump(mode="json"))


class SpeechEvaluationRescorer:
    """Project existing audio into a batch-invariant, twice-verified scoring run."""

    def __init__(
        self,
        transcriber: SpeechTranscriber,
        scoring_profile: SpeechEvaluationScoringProfile,
        output_directory: str | Path,
    ) -> None:
        if scoring_profile.transcription_batch_size != 1:
            raise ValueError("deterministic rescoring requires transcription_batch_size=1")
        if scoring_profile.verification_pass_count < 2:
            raise ValueError("deterministic rescoring requires at least two verification passes")
        self.transcriber = transcriber
        self.scoring_profile = scoring_profile
        self.output_directory = Path(output_directory).expanduser().resolve()

    def run(self, source_directory: str | Path) -> SpeechEvaluationRescoreReport:
        source_run = SpeechEvaluationRun.load(source_directory)
        if source_run.directory == self.output_directory:
            raise ValueError("rescoring output must not overwrite the source evaluation")
        source_summary_path = source_run.directory / "summary.json"
        if not source_summary_path.is_file():
            raise FileNotFoundError(f"evaluation summary is missing: {source_summary_path}")
        source_summary = SpeechEvaluationSummary.model_validate_json(
            source_summary_path.read_text(encoding="utf-8")
        )
        _qualify_source_summary(source_run, source_summary)

        records_directory = self.output_directory / "records"
        records_directory.mkdir(parents=True, exist_ok=True)
        rescored_records: list[SpeechEvaluationRecord] = []
        newly_rescored_count = 0
        resumed_count = 0
        for source_record in sorted(source_run.records, key=lambda record: record.sample_id):
            audio_sha256 = _sha256_file(source_record.audio_path)
            output_path = records_directory / f"{source_record.sample_id}.json"
            if output_path.is_file():
                rescored_record = SpeechEvaluationRecord.read(output_path)
                _qualify_resumed_record(
                    rescored_record,
                    source_record,
                    scoring_profile=self.scoring_profile,
                    audio_sha256=audio_sha256,
                )
                resumed_count += 1
            else:
                hypothesis = self._verified_transcription(source_record.audio_path)
                word_error = seed_tts_english_word_error_rate(
                    source_record.target_text,
                    hypothesis,
                )
                rescored_record = source_record.model_copy(
                    update={
                        "hypothesis": hypothesis,
                        "substitutions": word_error.substitutions,
                        "deletions": word_error.deletions,
                        "insertions": word_error.insertions,
                        "reference_word_count": word_error.reference_word_count,
                        "word_error_rate": word_error.value,
                        "scoring_profile_digest": self.scoring_profile.digest,
                        "scored_audio_sha256": audio_sha256,
                    }
                )
                rescored_record.write(output_path)
                newly_rescored_count += 1
            rescored_records.append(rescored_record)

        reference_word_count = sum(record.reference_word_count for record in rescored_records)
        rescored_word_error_count = sum(_word_error_count(record) for record in rescored_records)
        rescored_summary = source_summary.model_copy(
            update={
                "reference_word_count": reference_word_count,
                "word_error_count": rescored_word_error_count,
                "word_error_rate": rescored_word_error_count / reference_word_count,
                "scoring_profile_digest": self.scoring_profile.digest,
            }
        )
        rescored_summary.write(self.output_directory / "summary.json")

        source_word_error_count = sum(_word_error_count(record) for record in source_run.records)
        report = SpeechEvaluationRescoreReport(
            source_directory=source_run.directory,
            output_directory=self.output_directory,
            source_summary_sha256=_sha256_file(source_summary_path),
            source_scoring_profile_digest=source_summary.scoring_profile_digest,
            scoring_profile=self.scoring_profile,
            sample_count=len(rescored_records),
            newly_rescored_sample_count=newly_rescored_count,
            resumed_sample_count=resumed_count,
            changed_hypothesis_count=sum(
                source.hypothesis != rescored.hypothesis
                for source, rescored in zip(
                    sorted(source_run.records, key=lambda record: record.sample_id),
                    rescored_records,
                    strict=True,
                )
            ),
            reference_word_count=reference_word_count,
            source_word_error_count=source_word_error_count,
            source_word_error_rate=source_word_error_count / reference_word_count,
            rescored_word_error_count=rescored_word_error_count,
            rescored_word_error_rate=rescored_word_error_count / reference_word_count,
        )
        report.write(self.output_directory / "rescore-report.json")
        return report

    def _verified_transcription(self, audio_path: Path) -> str:
        hypotheses = tuple(
            self.transcriber.transcribe((audio_path,), batch_size=1)[0]
            for _ in range(self.scoring_profile.verification_pass_count)
        )
        if len(set(hypotheses)) != 1:
            raise RuntimeError(
                "speech transcription was not reproducible across verification passes: "
                f"{audio_path}"
            )
        return hypotheses[0]


def _qualify_source_summary(
    source_run: SpeechEvaluationRun,
    source_summary: SpeechEvaluationSummary,
) -> None:
    first = source_run.records[0]
    expected = (
        first.manifest_digest,
        first.recipe_digest,
        first.checkpoint_digest,
        first.checkpoint_step,
        len(source_run.records),
    )
    observed = (
        source_summary.manifest_digest,
        source_summary.recipe_digest,
        source_summary.checkpoint_digest,
        source_summary.checkpoint_step,
        source_summary.sample_count,
    )
    if observed != expected:
        raise ValueError("evaluation summary identity does not match its source records")


def _qualify_resumed_record(
    rescored: SpeechEvaluationRecord,
    source: SpeechEvaluationRecord,
    *,
    scoring_profile: SpeechEvaluationScoringProfile,
    audio_sha256: str,
) -> None:
    if _generation_and_auxiliary_identity(rescored) != _generation_and_auxiliary_identity(source):
        raise ValueError(f"rescored generation identity is stale: {source.sample_id}")
    if rescored.scoring_profile_digest != scoring_profile.digest:
        raise ValueError(f"rescored scoring profile is stale: {source.sample_id}")
    if rescored.scored_audio_sha256 != audio_sha256:
        raise ValueError(f"rescored audio content is stale: {source.sample_id}")


def _generation_and_auxiliary_identity(record: SpeechEvaluationRecord) -> tuple[object, ...]:
    return (
        record.sample_id,
        record.case_id,
        record.seed,
        record.manifest_digest,
        record.recipe_digest,
        record.checkpoint_digest,
        record.checkpoint_step,
        record.target_text,
        record.audio_path,
        record.artifact_path,
        record.audio_duration_seconds,
        record.target_words_per_second,
        record.target_characters_per_second,
        record.token_rtf,
        record.end_to_end_rtf,
        record.generation_attempt_count,
        record.generation_retry_count,
        record.speaker_similarity,
        record.speaker_similarity_model_digest,
    )


def _word_error_count(record: SpeechEvaluationRecord) -> int:
    return record.substitutions + record.deletions + record.insertions


def _sha256_file(path: str | Path) -> str:
    resolved_path = Path(path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"scoring evidence file is missing: {resolved_path}")
    digest = hashlib.sha256()
    with resolved_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
