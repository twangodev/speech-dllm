"""Resumable backend-neutral generation and intelligibility comparison."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from speech_dllm.evaluation.artifacts import GenerationArtifact
from speech_dllm.evaluation.json_io import write_json_atomically
from speech_dllm.evaluation.speech_manifest import (
    SpeechEvaluationCase,
    SpeechEvaluationManifest,
)
from speech_dllm.evaluation.speech_scoring import SpeechEvaluationScoringProfile
from speech_dllm.evaluation.word_error_rate import seed_tts_english_word_error_rate


class SpeechSampleGenerator(Protocol):
    @property
    def recipe_digest(self) -> str: ...

    @property
    def checkpoint_digest(self) -> str: ...

    @property
    def checkpoint_step(self) -> int | None: ...

    def generate(
        self,
        case: SpeechEvaluationCase,
        *,
        seed: int,
        output_audio_path: Path,
    ) -> GenerationArtifact: ...


class SpeechTranscriber(Protocol):
    def transcribe(
        self,
        audio_paths: Sequence[str | Path],
        *,
        batch_size: int = 8,
    ) -> tuple[str, ...]: ...


class SpeakerSimilarityScorer(Protocol):
    @property
    def model_digest(self) -> str: ...

    def score(
        self,
        reference_audio_path: str | Path,
        synthesized_audio_path: str | Path,
    ) -> float: ...


class SpeechEvaluationObserver(Protocol):
    def sample_completed(self, record: SpeechEvaluationRecord) -> None: ...

    def evaluation_completed(self, summary: SpeechEvaluationSummary) -> None: ...


class SpeechEvaluationRecord(BaseModel):
    """Durable evidence for one manifest case and one stochastic sample seed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    manifest_digest: str = Field(min_length=1)
    recipe_digest: str = Field(min_length=1)
    checkpoint_digest: str = Field(min_length=1)
    checkpoint_step: int | None = Field(default=None, ge=0)
    target_text: str = Field(min_length=1)
    hypothesis: str
    audio_path: Path
    artifact_path: Path
    substitutions: int = Field(ge=0)
    deletions: int = Field(ge=0)
    insertions: int = Field(ge=0)
    reference_word_count: int = Field(gt=0)
    word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    audio_duration_seconds: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    target_words_per_second: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    target_characters_per_second: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
    )
    token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)
    generation_attempt_count: int = Field(default=1, gt=0)
    generation_retry_count: int = Field(default=0, ge=0)
    speaker_similarity: float | None = Field(default=None, ge=-1, le=1, allow_inf_nan=False)
    speaker_similarity_model_digest: str | None = Field(default=None, min_length=1)
    scoring_profile_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    scored_audio_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_generation_attempt_counts(self) -> SpeechEvaluationRecord:
        if self.generation_retry_count != self.generation_attempt_count - 1:
            raise ValueError("generation retries must equal attempts after the initial candidate")
        return self

    @classmethod
    def read(cls, path: str | Path) -> SpeechEvaluationRecord:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def write(self, path: str | Path) -> None:
        write_json_atomically(path, self.model_dump(mode="json"))


class SpeechEvaluationSummary(BaseModel):
    """Aggregate metrics across every requested case and seed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_digest: str = Field(min_length=1)
    recipe_digest: str = Field(min_length=1)
    checkpoint_digest: str = Field(min_length=1)
    checkpoint_step: int | None = Field(default=None, ge=0)
    case_count: int = Field(gt=0)
    sample_count: int = Field(gt=0)
    seeds: tuple[int, ...]
    reference_word_count: int = Field(gt=0)
    word_error_count: int = Field(ge=0)
    word_error_rate: float = Field(ge=0, allow_inf_nan=False)
    mean_audio_duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    p50_audio_duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    p95_audio_duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    mean_target_words_per_second: float = Field(gt=0, allow_inf_nan=False)
    p05_target_words_per_second: float = Field(gt=0, allow_inf_nan=False)
    p50_target_words_per_second: float = Field(gt=0, allow_inf_nan=False)
    p95_target_words_per_second: float = Field(gt=0, allow_inf_nan=False)
    mean_target_characters_per_second: float = Field(gt=0, allow_inf_nan=False)
    p05_target_characters_per_second: float = Field(gt=0, allow_inf_nan=False)
    p50_target_characters_per_second: float = Field(gt=0, allow_inf_nan=False)
    p95_target_characters_per_second: float = Field(gt=0, allow_inf_nan=False)
    mean_token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    p50_token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    p95_token_rtf: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    mean_end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)
    p50_end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)
    p95_end_to_end_rtf: float = Field(ge=0, allow_inf_nan=False)
    mean_generation_attempt_count: float = Field(default=1, ge=1, allow_inf_nan=False)
    generation_retry_count: int = Field(default=0, ge=0)
    retry_sample_count: int = Field(default=0, ge=0)
    retry_sample_fraction: float = Field(default=0, ge=0, le=1, allow_inf_nan=False)
    speaker_similarity_model_digest: str | None = Field(default=None, min_length=1)
    mean_speaker_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )
    p50_speaker_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )
    p95_speaker_similarity: float | None = Field(
        default=None,
        ge=-1,
        le=1,
        allow_inf_nan=False,
    )
    scoring_profile_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    def write(self, path: str | Path) -> None:
        write_json_atomically(path, self.model_dump(mode="json"))


class SpeechComparisonRunner:
    """Generate missing samples, batch-transcribe them, and resume from local records."""

    def __init__(
        self,
        generator: SpeechSampleGenerator,
        transcriber: SpeechTranscriber,
        output_directory: str | Path,
        *,
        scoring_profile: SpeechEvaluationScoringProfile,
        transcription_batch_size: int = 8,
        speaker_similarity_scorer: SpeakerSimilarityScorer | None = None,
        observers: Sequence[SpeechEvaluationObserver] = (),
    ) -> None:
        if transcription_batch_size <= 0:
            raise ValueError("transcription_batch_size must be positive")
        self.generator = generator
        self.transcriber = transcriber
        self.output_directory = Path(output_directory).expanduser().resolve()
        self.transcription_batch_size = transcription_batch_size
        if scoring_profile.transcription_batch_size != transcription_batch_size:
            raise ValueError("scoring profile batch size does not match the comparison runner")
        self.scoring_profile = scoring_profile
        self.speaker_similarity_scorer = speaker_similarity_scorer
        self.observers = tuple(observers)

    def run(
        self,
        manifest: SpeechEvaluationManifest,
        *,
        seeds: Sequence[int],
    ) -> SpeechEvaluationSummary:
        resolved_seeds = _validate_seeds(seeds)
        samples_directory = self.output_directory / "samples"
        records_directory = self.output_directory / "records"
        samples_directory.mkdir(parents=True, exist_ok=True)
        records_directory.mkdir(parents=True, exist_ok=True)

        completed_records: list[SpeechEvaluationRecord] = []
        pending: list[
            tuple[SpeechEvaluationCase, int, str, Path, Path, Path, GenerationArtifact]
        ] = []
        for case in manifest.cases:
            for seed in resolved_seeds:
                sample_id = f"{case.case_id}--seed-{seed}"
                audio_path = samples_directory / f"{sample_id}.wav"
                artifact_path = samples_directory / f"{sample_id}.artifact.json"
                record_path = records_directory / f"{sample_id}.json"
                if record_path.is_file():
                    record = SpeechEvaluationRecord.read(record_path)
                    _qualify_record(
                        record,
                        manifest,
                        case,
                        seed,
                        self.generator,
                        self.scoring_profile,
                    )
                    completed_records.append(record)
                    continue

                artifact = _load_or_generate_artifact(
                    self.generator,
                    case,
                    seed=seed,
                    audio_path=audio_path,
                    artifact_path=artifact_path,
                )
                pending.append(
                    (case, seed, sample_id, audio_path, artifact_path, record_path, artifact)
                )

        hypotheses = self.transcriber.transcribe(
            [item[3] for item in pending],
            batch_size=self.transcription_batch_size,
        )
        if len(hypotheses) != len(pending):
            raise RuntimeError(
                f"transcriber returned {len(hypotheses)} hypotheses for {len(pending)} samples"
            )
        for pending_sample, hypothesis in zip(pending, hypotheses, strict=True):
            case, seed, sample_id, audio_path, artifact_path, record_path, artifact = pending_sample
            score = seed_tts_english_word_error_rate(case.target_text, hypothesis)
            audio_duration_seconds = _audio_duration_seconds(artifact)
            generation_attempt_count, generation_retry_count = _generation_attempt_counts(
                artifact
            )
            record = SpeechEvaluationRecord(
                sample_id=sample_id,
                case_id=case.case_id,
                seed=seed,
                manifest_digest=manifest.digest,
                recipe_digest=self.generator.recipe_digest,
                checkpoint_digest=self.generator.checkpoint_digest,
                checkpoint_step=self.generator.checkpoint_step,
                target_text=case.target_text,
                hypothesis=hypothesis,
                audio_path=audio_path,
                artifact_path=artifact_path,
                substitutions=score.substitutions,
                deletions=score.deletions,
                insertions=score.insertions,
                reference_word_count=score.reference_word_count,
                word_error_rate=score.value,
                audio_duration_seconds=audio_duration_seconds,
                target_words_per_second=(score.reference_word_count / audio_duration_seconds),
                target_characters_per_second=(
                    _non_whitespace_character_count(case.target_text) / audio_duration_seconds
                ),
                token_rtf=_optional_metric(artifact, "token_rtf"),
                end_to_end_rtf=_required_metric(artifact, "end_to_end_rtf"),
                generation_attempt_count=generation_attempt_count,
                generation_retry_count=generation_retry_count,
                scoring_profile_digest=self.scoring_profile.digest,
            )
            record.write(record_path)
            completed_records.append(record)

        completed_records = _enrich_missing_speaking_rates(
            completed_records,
            records_directory=records_directory,
        )
        completed_records = _score_missing_speaker_similarities(
            completed_records,
            manifest=manifest,
            records_directory=records_directory,
            scorer=self.speaker_similarity_scorer,
        )
        summary = _summarize(
            completed_records,
            manifest=manifest,
            generator=self.generator,
            seeds=resolved_seeds,
            scoring_profile=self.scoring_profile,
        )
        summary.write(self.output_directory / "summary.json")
        for observer in self.observers:
            for record in completed_records:
                observer.sample_completed(record)
            observer.evaluation_completed(summary)
        return summary


def _load_or_generate_artifact(
    generator: SpeechSampleGenerator,
    case: SpeechEvaluationCase,
    *,
    seed: int,
    audio_path: Path,
    artifact_path: Path,
) -> GenerationArtifact:
    if artifact_path.is_file():
        artifact = GenerationArtifact.read(artifact_path)
    elif audio_path.exists():
        raise FileExistsError(f"sample audio exists without its artifact: {audio_path}")
    else:
        artifact = generator.generate(case, seed=seed, output_audio_path=audio_path)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"generator did not persist its artifact: {artifact_path}")
    if artifact.audio_path != audio_path or not audio_path.is_file():
        raise ValueError(f"generation artifact does not resolve to expected audio: {audio_path}")
    if artifact.recipe_digest != generator.recipe_digest:
        raise ValueError("generation artifact recipe digest does not match active generator")
    if artifact.checkpoint_digest != generator.checkpoint_digest:
        raise ValueError("generation artifact checkpoint digest does not match active generator")
    if artifact.case.case_id != case.case_id or artifact.case.text != case.target_text:
        raise ValueError("generation artifact case does not match evaluation manifest")
    return artifact


def _qualify_record(
    record: SpeechEvaluationRecord,
    manifest: SpeechEvaluationManifest,
    case: SpeechEvaluationCase,
    seed: int,
    generator: SpeechSampleGenerator,
    scoring_profile: SpeechEvaluationScoringProfile,
) -> None:
    expected = {
        "case_id": case.case_id,
        "seed": seed,
        "manifest_digest": manifest.digest,
        "recipe_digest": generator.recipe_digest,
        "checkpoint_digest": generator.checkpoint_digest,
        "target_text": case.target_text,
        "scoring_profile_digest": scoring_profile.digest,
    }
    mismatches = {
        name: (getattr(record, name), value)
        for name, value in expected.items()
        if getattr(record, name) != value
    }
    if mismatches:
        raise ValueError(f"existing evaluation record does not match active run: {mismatches}")
    if not record.audio_path.is_file() or not record.artifact_path.is_file():
        raise FileNotFoundError(
            f"existing evaluation record has missing evidence: {record.sample_id}"
        )
    artifact = GenerationArtifact.read(record.artifact_path)
    expected_attempts, expected_retries = _generation_attempt_counts(artifact)
    if (
        record.generation_attempt_count,
        record.generation_retry_count,
    ) != (expected_attempts, expected_retries):
        raise ValueError("existing evaluation record does not match adaptive attempt evidence")


def _required_metric(artifact: GenerationArtifact, name: str) -> float:
    if name not in artifact.metrics:
        raise ValueError(f"generation artifact is missing required metric {name!r}")
    value = float(artifact.metrics[name])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"generation artifact metric {name!r} must be finite and non-negative")
    return value


def _optional_metric(artifact: GenerationArtifact, name: str) -> float | None:
    return _required_metric(artifact, name) if name in artifact.metrics else None


def _audio_duration_seconds(artifact: GenerationArtifact) -> float:
    duration = (
        artifact.timings.audio_duration_seconds
        if artifact.timings is not None
        else _required_metric(artifact, "audio_duration_seconds")
    )
    if duration <= 0:
        raise ValueError("generated audio duration must be positive")
    return duration


def _generation_attempt_counts(artifact: GenerationArtifact) -> tuple[int, int]:
    if artifact.adaptive_retry is None:
        return 1, 0
    return len(artifact.adaptive_retry.attempts), artifact.adaptive_retry.retry_count


def _non_whitespace_character_count(text: str) -> int:
    character_count = sum(not character.isspace() for character in text)
    if character_count == 0:
        raise ValueError("speaking-rate text must contain a non-whitespace character")
    return character_count


def _validate_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    resolved = tuple(dict.fromkeys(seeds))
    if not resolved:
        raise ValueError("at least one evaluation seed is required")
    if any(seed < 0 for seed in resolved):
        raise ValueError("evaluation seeds cannot be negative")
    return resolved


def _score_missing_speaker_similarities(
    records: Sequence[SpeechEvaluationRecord],
    *,
    manifest: SpeechEvaluationManifest,
    records_directory: Path,
    scorer: SpeakerSimilarityScorer | None,
) -> list[SpeechEvaluationRecord]:
    if scorer is None:
        return list(records)
    cases_by_id = {case.case_id: case for case in manifest.cases}
    scored_records: list[SpeechEvaluationRecord] = []
    for record in records:
        if record.speaker_similarity is not None:
            if record.speaker_similarity_model_digest != scorer.model_digest:
                raise ValueError("existing speaker similarity was produced by a different model")
            scored_records.append(record)
            continue
        if record.speaker_similarity_model_digest is not None:
            raise ValueError("speaker similarity model digest exists without a score")
        case = cases_by_id[record.case_id]
        similarity = float(scorer.score(case.prompt_audio_path, record.audio_path))
        if not math.isfinite(similarity) or not -1 <= similarity <= 1:
            raise ValueError("speaker similarity must be finite and within [-1, 1]")
        scored = record.model_copy(
            update={
                "speaker_similarity": similarity,
                "speaker_similarity_model_digest": scorer.model_digest,
            }
        )
        scored.write(records_directory / f"{record.sample_id}.json")
        scored_records.append(scored)
    return scored_records


def _enrich_missing_speaking_rates(
    records: Sequence[SpeechEvaluationRecord],
    *,
    records_directory: Path,
) -> list[SpeechEvaluationRecord]:
    enriched_records: list[SpeechEvaluationRecord] = []
    for record in records:
        existing_values = (
            record.audio_duration_seconds,
            record.target_words_per_second,
            record.target_characters_per_second,
        )
        if all(value is not None for value in existing_values):
            enriched_records.append(record)
            continue
        if any(value is not None for value in existing_values):
            raise ValueError("speaking-rate metrics must be recorded together")
        artifact = GenerationArtifact.read(record.artifact_path)
        audio_duration_seconds = _audio_duration_seconds(artifact)
        enriched = record.model_copy(
            update={
                "audio_duration_seconds": audio_duration_seconds,
                "target_words_per_second": (record.reference_word_count / audio_duration_seconds),
                "target_characters_per_second": (
                    _non_whitespace_character_count(record.target_text) / audio_duration_seconds
                ),
            }
        )
        enriched.write(records_directory / f"{record.sample_id}.json")
        enriched_records.append(enriched)
    return enriched_records


def _summarize(
    records: Sequence[SpeechEvaluationRecord],
    *,
    manifest: SpeechEvaluationManifest,
    generator: SpeechSampleGenerator,
    seeds: tuple[int, ...],
    scoring_profile: SpeechEvaluationScoringProfile,
) -> SpeechEvaluationSummary:
    expected_sample_count = len(manifest.cases) * len(seeds)
    if len(records) != expected_sample_count:
        raise RuntimeError(
            f"expected {expected_sample_count} evaluation records, received {len(records)}"
        )
    reference_word_count = sum(record.reference_word_count for record in records)
    word_error_count = sum(
        record.substitutions + record.deletions + record.insertions for record in records
    )
    token_rtfs = tuple(record.token_rtf for record in records if record.token_rtf is not None)
    if token_rtfs and len(token_rtfs) != len(records):
        raise ValueError("token RTF must be present for every record or omitted for every record")
    end_to_end_rtfs = tuple(record.end_to_end_rtf for record in records)
    generation_retry_count = sum(record.generation_retry_count for record in records)
    retry_sample_count = sum(record.generation_retry_count > 0 for record in records)
    audio_durations = tuple(
        _required_record_metric(record, "audio_duration_seconds") for record in records
    )
    target_word_rates = tuple(
        _required_record_metric(record, "target_words_per_second") for record in records
    )
    target_character_rates = tuple(
        _required_record_metric(record, "target_characters_per_second") for record in records
    )
    speaker_similarities = tuple(
        record.speaker_similarity for record in records if record.speaker_similarity is not None
    )
    if speaker_similarities and len(speaker_similarities) != len(records):
        raise ValueError(
            "speaker similarity must be present for every record or omitted for every record"
        )
    similarity_model_digests = {
        record.speaker_similarity_model_digest
        for record in records
        if record.speaker_similarity_model_digest is not None
    }
    if len(similarity_model_digests) > 1:
        raise ValueError("speaker similarity records were produced by different models")
    similarity_model_digest = next(iter(similarity_model_digests), None)
    if bool(speaker_similarities) != bool(similarity_model_digest):
        raise ValueError("speaker similarity scores and model identity must be recorded together")
    return SpeechEvaluationSummary(
        manifest_digest=manifest.digest,
        recipe_digest=generator.recipe_digest,
        checkpoint_digest=generator.checkpoint_digest,
        checkpoint_step=generator.checkpoint_step,
        case_count=len(manifest.cases),
        sample_count=len(records),
        seeds=seeds,
        reference_word_count=reference_word_count,
        word_error_count=word_error_count,
        word_error_rate=word_error_count / reference_word_count,
        mean_audio_duration_seconds=statistics.fmean(audio_durations),
        p50_audio_duration_seconds=_nearest_rank_percentile(audio_durations, 0.50),
        p95_audio_duration_seconds=_nearest_rank_percentile(audio_durations, 0.95),
        mean_target_words_per_second=statistics.fmean(target_word_rates),
        p05_target_words_per_second=_nearest_rank_percentile(target_word_rates, 0.05),
        p50_target_words_per_second=_nearest_rank_percentile(target_word_rates, 0.50),
        p95_target_words_per_second=_nearest_rank_percentile(target_word_rates, 0.95),
        mean_target_characters_per_second=statistics.fmean(target_character_rates),
        p05_target_characters_per_second=_nearest_rank_percentile(
            target_character_rates,
            0.05,
        ),
        p50_target_characters_per_second=_nearest_rank_percentile(
            target_character_rates,
            0.50,
        ),
        p95_target_characters_per_second=_nearest_rank_percentile(
            target_character_rates,
            0.95,
        ),
        mean_token_rtf=statistics.fmean(token_rtfs) if token_rtfs else None,
        p50_token_rtf=_nearest_rank_percentile(token_rtfs, 0.50) if token_rtfs else None,
        p95_token_rtf=_nearest_rank_percentile(token_rtfs, 0.95) if token_rtfs else None,
        mean_end_to_end_rtf=statistics.fmean(end_to_end_rtfs),
        p50_end_to_end_rtf=_nearest_rank_percentile(end_to_end_rtfs, 0.50),
        p95_end_to_end_rtf=_nearest_rank_percentile(end_to_end_rtfs, 0.95),
        mean_generation_attempt_count=statistics.fmean(
            record.generation_attempt_count for record in records
        ),
        generation_retry_count=generation_retry_count,
        retry_sample_count=retry_sample_count,
        retry_sample_fraction=retry_sample_count / len(records),
        speaker_similarity_model_digest=similarity_model_digest,
        mean_speaker_similarity=(
            statistics.fmean(speaker_similarities) if speaker_similarities else None
        ),
        p50_speaker_similarity=(
            _nearest_rank_percentile(speaker_similarities, 0.50) if speaker_similarities else None
        ),
        p95_speaker_similarity=(
            _nearest_rank_percentile(speaker_similarities, 0.95) if speaker_similarities else None
        ),
        scoring_profile_digest=scoring_profile.digest,
    )


def _required_record_metric(record: SpeechEvaluationRecord, name: str) -> float:
    value = getattr(record, name)
    if value is None:
        raise ValueError(f"evaluation record is missing required metric {name!r}")
    return value


def _nearest_rank_percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]
