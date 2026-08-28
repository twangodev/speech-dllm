"""Optional W&B mirror for locally authoritative speech comparisons."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

from speech_dllm.evaluation.speech_comparison import (
    SpeechEvaluationRecord,
    SpeechEvaluationSummary,
)
from speech_dllm.experiments import ResolvedRecipe
from speech_dllm.training.wandb_tracking import WandbUnavailableError


class WandbSpeechEvaluationObserver:
    """Publish aggregates, with an explicitly enabled sample audio table."""

    def __init__(
        self,
        run: _WandbRun,
        table: _WandbTable | None,
        module: _WandbModule,
    ) -> None:
        self._run = run
        self._table = table
        self._module = module
        self._finished = False

    @classmethod
    def initialize(
        cls,
        resolved_recipe: ResolvedRecipe,
        *,
        manifest_digest: str,
        checkpoint_digest: str,
        checkpoint_step: int | None,
        scoring_profile_digest: str,
        seeds: Sequence[int],
        output_directory: str | Path,
        include_sample_table: bool = False,
        generation_mode: str = "diffusion",
        generation_recipe_digest: str | None = None,
    ) -> WandbSpeechEvaluationObserver:
        settings = resolved_recipe.recipe.tracking.wandb
        if settings is None:
            raise ValueError("W&B evaluation requires recipe tracking.wandb settings")
        module = _load_wandb()
        resolved_generation_digest = generation_recipe_digest or resolved_recipe.digest
        identity_payload = {
            "recipe_digest": resolved_generation_digest,
            "manifest_digest": manifest_digest,
            "checkpoint_digest": checkpoint_digest,
            "generation_mode": generation_mode,
            "scoring_profile_digest": scoring_profile_digest,
            "seeds": list(seeds),
        }
        identity_json = json.dumps(identity_payload, sort_keys=True, separators=(",", ":"))
        run_id = hashlib.sha256(identity_json.encode("utf-8")).hexdigest()[:24]
        experiment = resolved_recipe.recipe.experiment
        sampling_steps = (
            resolved_recipe.recipe.sampling.steps if generation_mode == "diffusion" else None
        )
        generation_label = (
            f"{sampling_steps}step" if sampling_steps is not None else generation_mode
        )
        run_name = (
            settings.run_name
            or f"{experiment.name}-eval-"
            f"{checkpoint_step or checkpoint_digest[:8]}-{generation_label}"
        )
        run = module.init(
            project=settings.project,
            entity=settings.entity,
            id=run_id,
            resume="allow",
            name=run_name,
            group=settings.group,
            job_type="evaluation",
            tags=list(dict.fromkeys((*experiment.tags, *settings.tags, "evaluation"))),
            mode=settings.mode,
            dir=str(Path(output_directory).expanduser().resolve()),
            config={
                **identity_payload,
                "checkpoint_step": checkpoint_step,
                "sampling_steps": sampling_steps,
                "include_sample_table": include_sample_table,
                "recipe": resolved_recipe.recipe.model_dump(mode="json"),
            },
        )
        table = (
            module.Table(
                columns=[
                    "sample_id",
                    "case_id",
                    "seed",
                    "target_text",
                    "hypothesis",
                    "wer",
                    "audio_duration_seconds",
                    "target_words_per_second",
                    "target_characters_per_second",
                    "token_rtf",
                    "end_to_end_rtf",
                    "generation_attempt_count",
                    "generation_retry_count",
                    "speaker_similarity",
                    "audio",
                ]
            )
            if include_sample_table
            else None
        )
        return cls(run, table, module)

    def sample_completed(self, record: SpeechEvaluationRecord) -> None:
        if self._table is None:
            return
        self._table.add_data(
            record.sample_id,
            record.case_id,
            record.seed,
            record.target_text,
            record.hypothesis,
            record.word_error_rate,
            record.audio_duration_seconds,
            record.target_words_per_second,
            record.target_characters_per_second,
            record.token_rtf,
            record.end_to_end_rtf,
            record.generation_attempt_count,
            record.generation_retry_count,
            record.speaker_similarity,
            self._module.Audio(
                str(record.audio_path),
                caption=f"{record.case_id} seed={record.seed}: {record.hypothesis}",
            ),
        )

    def evaluation_completed(self, summary: SpeechEvaluationSummary) -> None:
        global_step = summary.checkpoint_step or 0
        payload: dict[str, object] = {
            "global_step": global_step,
            "evaluation/wer": summary.word_error_rate,
            "evaluation/word_errors": summary.word_error_count,
            "evaluation/reference_words": summary.reference_word_count,
            "evaluation/mean_audio_duration_seconds": summary.mean_audio_duration_seconds,
            "evaluation/p50_audio_duration_seconds": summary.p50_audio_duration_seconds,
            "evaluation/p95_audio_duration_seconds": summary.p95_audio_duration_seconds,
            "evaluation/mean_target_words_per_second": (summary.mean_target_words_per_second),
            "evaluation/p05_target_words_per_second": (summary.p05_target_words_per_second),
            "evaluation/p50_target_words_per_second": (summary.p50_target_words_per_second),
            "evaluation/p95_target_words_per_second": (summary.p95_target_words_per_second),
            "evaluation/mean_target_characters_per_second": (
                summary.mean_target_characters_per_second
            ),
            "evaluation/p05_target_characters_per_second": (
                summary.p05_target_characters_per_second
            ),
            "evaluation/p50_target_characters_per_second": (
                summary.p50_target_characters_per_second
            ),
            "evaluation/p95_target_characters_per_second": (
                summary.p95_target_characters_per_second
            ),
            "evaluation/mean_end_to_end_rtf": summary.mean_end_to_end_rtf,
            "evaluation/p50_end_to_end_rtf": summary.p50_end_to_end_rtf,
            "evaluation/p95_end_to_end_rtf": summary.p95_end_to_end_rtf,
            "evaluation/mean_generation_attempt_count": (
                summary.mean_generation_attempt_count
            ),
            "evaluation/generation_retry_count": summary.generation_retry_count,
            "evaluation/retry_sample_count": summary.retry_sample_count,
            "evaluation/retry_sample_fraction": summary.retry_sample_fraction,
        }
        if summary.mean_token_rtf is not None:
            payload["evaluation/mean_token_rtf"] = summary.mean_token_rtf
            payload["evaluation/p50_token_rtf"] = summary.p50_token_rtf
            payload["evaluation/p95_token_rtf"] = summary.p95_token_rtf
        if summary.mean_speaker_similarity is not None:
            payload["evaluation/mean_speaker_similarity"] = summary.mean_speaker_similarity
            payload["evaluation/p50_speaker_similarity"] = summary.p50_speaker_similarity
            payload["evaluation/p95_speaker_similarity"] = summary.p95_speaker_similarity
        if self._table is not None:
            payload["evaluation/samples"] = self._table
        self._run.log(payload)

    def finish(self, *, exit_code: int = 0) -> None:
        if self._finished:
            return
        self._finished = True
        self._run.finish(exit_code=exit_code)


class _WandbTable(Protocol):
    def add_data(self, *data: object) -> None: ...


class _WandbRun(Protocol):
    def log(self, data: Mapping[str, object]) -> None: ...

    def finish(self, *, exit_code: int = 0) -> None: ...


class _WandbModule(Protocol):
    def init(self, **kwargs: object) -> _WandbRun: ...

    def Table(self, *, columns: Sequence[str]) -> _WandbTable: ...

    def Audio(self, path: str, *, caption: str) -> object: ...


def _load_wandb() -> _WandbModule:
    try:
        return cast(_WandbModule, importlib.import_module("wandb"))
    except ModuleNotFoundError as error:
        if error.name != "wandb":
            raise
        raise WandbUnavailableError(
            "Weights & Biases tracking requires the optional 'wandb' package"
        ) from error
