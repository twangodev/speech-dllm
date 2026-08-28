from __future__ import annotations

from pathlib import Path
from typing import Any

from speech_dllm.evaluation import SpeechEvaluationRecord, SpeechEvaluationSummary, wandb_tracking
from speech_dllm.evaluation.wandb_tracking import WandbSpeechEvaluationObserver
from speech_dllm.experiments import load_recipe

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class FakeTable:
    def __init__(self, columns: list[str]) -> None:
        self.columns = columns
        self.rows: list[tuple[object, ...]] = []

    def add_data(self, *data: object) -> None:
        self.rows.append(data)


class FakeRun:
    def __init__(self) -> None:
        self.logged: list[dict[str, object]] = []
        self.finished_with: int | None = None

    def log(self, data: dict[str, object]) -> None:
        self.logged.append(data)

    def finish(self, *, exit_code: int = 0) -> None:
        self.finished_with = exit_code


class FakeWandb:
    def __init__(self) -> None:
        self.initialization_parameters: dict[str, object] = {}
        self.run = FakeRun()
        self.table: FakeTable | None = None

    def init(self, **kwargs: object) -> FakeRun:
        self.initialization_parameters = dict(kwargs)
        return self.run

    def Table(self, *, columns: list[str]) -> FakeTable:
        self.table = FakeTable(columns)
        return self.table

    def Audio(self, path: str, *, caption: str) -> tuple[str, str]:
        return path, caption


def test_wandb_evaluation_observer_logs_audio_table_and_summary(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    fake_wandb = FakeWandb()
    monkeypatch.setattr(wandb_tracking.importlib, "import_module", lambda name: fake_wandb)
    resolved = load_recipe(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml")
    observer = WandbSpeechEvaluationObserver.initialize(
        resolved,
        manifest_digest="manifest-sha",
        checkpoint_digest="checkpoint-sha",
        checkpoint_step=100_000,
        scoring_profile_digest="scoring-profile-sha",
        seeds=(7,),
        output_directory=tmp_path,
        include_sample_table=True,
        generation_mode="autoregressive",
        generation_recipe_digest="ar-recipe-sha",
    )
    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"waveform")
    observer.sample_completed(
        SpeechEvaluationRecord(
            sample_id="case--seed-7",
            case_id="case",
            seed=7,
            manifest_digest="manifest-sha",
            recipe_digest=resolved.digest,
            checkpoint_digest="checkpoint-sha",
            checkpoint_step=100_000,
            target_text="Target sentence.",
            hypothesis="target sentence",
            audio_path=audio_path,
            artifact_path=tmp_path / "sample.artifact.json",
            substitutions=0,
            deletions=0,
            insertions=0,
            reference_word_count=2,
            word_error_rate=0,
            audio_duration_seconds=1.5,
            target_words_per_second=4 / 3,
            target_characters_per_second=10,
            token_rtf=0.15,
            end_to_end_rtf=0.27,
            generation_attempt_count=2,
            generation_retry_count=1,
            speaker_similarity=0.75,
            speaker_similarity_model_digest="speaker-model-sha",
        )
    )
    observer.evaluation_completed(
        SpeechEvaluationSummary(
            manifest_digest="manifest-sha",
            recipe_digest=resolved.digest,
            checkpoint_digest="checkpoint-sha",
            checkpoint_step=100_000,
            case_count=1,
            sample_count=1,
            seeds=(7,),
            reference_word_count=2,
            word_error_count=0,
            word_error_rate=0,
            mean_audio_duration_seconds=1.5,
            p50_audio_duration_seconds=1.5,
            p95_audio_duration_seconds=1.5,
            mean_target_words_per_second=4 / 3,
            p05_target_words_per_second=4 / 3,
            p50_target_words_per_second=4 / 3,
            p95_target_words_per_second=4 / 3,
            mean_target_characters_per_second=10,
            p05_target_characters_per_second=10,
            p50_target_characters_per_second=10,
            p95_target_characters_per_second=10,
            mean_token_rtf=0.15,
            p50_token_rtf=0.15,
            p95_token_rtf=0.15,
            mean_end_to_end_rtf=0.27,
            p50_end_to_end_rtf=0.27,
            p95_end_to_end_rtf=0.27,
            mean_generation_attempt_count=2,
            generation_retry_count=1,
            retry_sample_count=1,
            retry_sample_fraction=1,
            speaker_similarity_model_digest="speaker-model-sha",
            mean_speaker_similarity=0.75,
            p50_speaker_similarity=0.75,
            p95_speaker_similarity=0.75,
        )
    )
    observer.finish()

    assert fake_wandb.initialization_parameters["job_type"] == "evaluation"
    assert fake_wandb.initialization_parameters["resume"] == "allow"
    assert fake_wandb.initialization_parameters["config"]["recipe_digest"] == "ar-recipe-sha"
    assert (
        fake_wandb.initialization_parameters["config"]["scoring_profile_digest"]
        == "scoring-profile-sha"
    )
    assert fake_wandb.initialization_parameters["config"]["sampling_steps"] is None
    assert fake_wandb.table is not None
    assert len(fake_wandb.table.rows) == 1
    assert fake_wandb.run.logged[0]["evaluation/wer"] == 0
    assert fake_wandb.run.logged[0]["evaluation/p05_target_words_per_second"] == 4 / 3
    assert fake_wandb.run.logged[0]["evaluation/mean_speaker_similarity"] == 0.75
    assert fake_wandb.run.logged[0]["evaluation/retry_sample_fraction"] == 1
    assert fake_wandb.table.columns[-4:-2] == [
        "generation_attempt_count",
        "generation_retry_count",
    ]
    assert fake_wandb.run.finished_with == 0
