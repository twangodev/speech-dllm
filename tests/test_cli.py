import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from typer.testing import CliRunner

from speech_dllm.cli import app
from speech_dllm.evaluation import (
    ArtifactStatus,
    BlindedListeningTestExport,
    EvaluationCase,
    GenerationArtifact,
    ReferencePacingReport,
    ReferencePacingSummary,
    SpeechEvaluationAcceptancePolicy,
    SpeechEvaluationSummary,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def test_manifest_validate_accepts_speech_evaluation_jsonl(tmp_path: Path) -> None:
    prompt_audio = tmp_path / "prompt.wav"
    prompt_audio.write_bytes(b"prompt")
    manifest_path = tmp_path / "evaluation.jsonl"
    content = (
        json.dumps(
            {
                "case_id": "case-1",
                "prompt_audio_path": prompt_audio.name,
                "prompt_text": "Prompt text.",
                "target_text": "Target text.",
            },
            sort_keys=True,
        )
        + "\n"
    )
    manifest_path.write_text(content, encoding="utf-8")

    result = CliRunner().invoke(app, ["manifest", "validate", str(manifest_path)])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload == {
        "manifest_type": "speech_evaluation",
        "records": 1,
        "sha256": hashlib.sha256(content.encode()).hexdigest(),
        "path": str(manifest_path.resolve()),
    }


def test_gate_reference_pacing_command_accepts_reference_matched_report(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "reference-pacing.json"
    ReferencePacingReport(
        records=(),
        summary=ReferencePacingSummary(
            evaluation_directory=tmp_path / "evaluation",
            manifest_digest="manifest",
            generation_seed=7,
            sample_count=10,
            reference_sample_count=10,
            mean_generated_characters_per_second=9.5,
            mean_prompt_characters_per_second=9.0,
            mean_reference_characters_per_second=9.5,
            prompt_generation_rate_correlation=0.6,
            prompt_reference_rate_correlation=0.6,
            reference_generation_rate_correlation=0.9,
            mean_absolute_relative_duration_error=0.1,
            mean_generated_to_reference_duration_ratio=1.0,
            p05_generated_to_reference_duration_ratio=0.8,
            p50_generated_to_reference_duration_ratio=1.0,
            p95_generated_to_reference_duration_ratio=1.2,
        ),
    ).write(report_path)

    result = CliRunner().invoke(app, ["gate-reference-pacing", str(report_path)])

    assert result.exit_code == 0, result.output
    assert '"passed": true' in result.output


def test_gate_reference_pacing_command_reports_missing_control_audio(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "reference-pacing.json"
    ReferencePacingReport(
        records=(),
        summary=ReferencePacingSummary(
            evaluation_directory=tmp_path / "evaluation",
            manifest_digest="manifest",
            generation_seed=7,
            sample_count=10,
            reference_sample_count=0,
            mean_generated_characters_per_second=9.5,
            mean_prompt_characters_per_second=9.0,
            mean_reference_characters_per_second=None,
            prompt_generation_rate_correlation=0.6,
            prompt_reference_rate_correlation=None,
            reference_generation_rate_correlation=None,
            mean_absolute_relative_duration_error=None,
            mean_generated_to_reference_duration_ratio=None,
            p05_generated_to_reference_duration_ratio=None,
            p50_generated_to_reference_duration_ratio=None,
            p95_generated_to_reference_duration_ratio=None,
        ),
    ).write(report_path)

    result = CliRunner().invoke(
        app,
        ["gate-reference-pacing", str(report_path), "--report-only"],
    )

    assert result.exit_code == 0, result.output
    assert '"passed": false' in result.output
    assert result.output.count('"skipped": true') == 6


def test_train_command_runs_synthetic_recipe(tmp_path: Path) -> None:
    run_directory = tmp_path / "cli-run"
    result = CliRunner().invoke(
        app,
        [
            "train",
            str(REPOSITORY_ROOT / "recipes/sanity/synthetic_masked_denoising.yaml"),
            "--run-dir",
            str(run_directory),
            "--max-steps",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "completed 1 updates" in result.output
    assert run_directory.is_dir()


def test_train_command_rejects_warm_start_for_synthetic_backend(tmp_path: Path) -> None:
    checkpoint_directory = tmp_path / "checkpoint"
    checkpoint_directory.mkdir()

    result = CliRunner().invoke(
        app,
        [
            "train",
            str(REPOSITORY_ROOT / "recipes/sanity/synthetic_masked_denoising.yaml"),
            "--initial-checkpoint",
            str(checkpoint_directory),
        ],
        terminal_width=200,
    )

    assert result.exit_code == 2
    assert "CosyVoice3 training adapter" in " ".join(result.output.split())


def test_sample_command_forwards_traceable_inputs(monkeypatch: Any, tmp_path: Path) -> None:
    checkpoint_directory = tmp_path / "step-00000001"
    checkpoint_directory.mkdir()
    prompt_audio = tmp_path / "prompt.wav"
    prompt_audio.write_bytes(b"prompt")
    output = tmp_path / "sample.wav"
    observed: dict[str, object] = {}

    def run_sample(resolved: Any, **kwargs: object) -> SimpleNamespace:
        observed["sampling_steps"] = resolved.recipe.sampling.steps
        observed.update(kwargs)
        artifact = GenerationArtifact(
            case=EvaluationCase(case_id="sample", target_utterance_id="sample"),
            status=ArtifactStatus.SUCCEEDED,
            recipe_digest="recipe",
            checkpoint_digest="checkpoint",
            predicted_length_frames=42,
        )
        return SimpleNamespace(
            audio_path=output,
            token_path=tmp_path / "sample.tokens.safetensors",
            trace_path=tmp_path / "sample.trace.safetensors",
            artifact_path=tmp_path / "sample.artifact.json",
            artifact=artifact,
            checkpoint_step=100_000,
        )

    monkeypatch.setattr("speech_dllm.cli.run_cosyvoice3_sample", run_sample)
    result = CliRunner().invoke(
        app,
        [
            "sample",
            str(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml"),
            "--checkpoint",
            str(checkpoint_directory),
            "--prompt-audio",
            str(prompt_audio),
            "--prompt-text",
            "Prompt transcript.",
            "--text",
            "Generated sentence.",
            "--output",
            str(output),
            "--sampling-steps",
            "8",
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed["checkpoint_directory"] == checkpoint_directory
    assert observed["prompt_text"] == "Prompt transcript."
    assert observed["target_text"] == "Generated sentence."
    assert observed["sampling_steps"] == 8
    assert '"checkpoint_step": 100000' in result.output


def test_analyze_adaptive_retry_command_uses_repeatable_budgets(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    evaluation_directory = tmp_path / "evaluation"
    evaluation_directory.mkdir()
    observed: dict[str, object] = {}

    class FakePolicy:
        def model_dump(self, **_: object) -> dict[str, object]:
            return {"requested_retry_fraction": 0.1, "corpus_word_error_rate": 0.02}

    def analyze(evaluation: Path, trace_report: Path, **kwargs: object) -> SimpleNamespace:
        observed["evaluation"] = evaluation
        observed["trace_report"] = trace_report
        observed.update(kwargs)
        return SimpleNamespace(
            evaluation_directory=evaluation_directory.resolve(),
            case_count=100,
            fold_count=3,
            policies=(FakePolicy(),),
        )

    monkeypatch.setattr("speech_dllm.cli.analyze_adaptive_retry", analyze)

    result = CliRunner().invoke(
        app,
        [
            "analyze-adaptive-retry",
            str(evaluation_directory),
            "--initial-seed",
            "1986",
            "--retry-seed",
            "0",
            "--retry-fraction",
            "0.05",
            "--retry-fraction",
            "0.10",
            "--fold-count",
            "3",
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed["evaluation"] == evaluation_directory
    assert observed["trace_report"] == evaluation_directory / "sampling-trace-analysis.json"
    assert observed["retry_fractions"] == (0.05, 0.10)
    assert observed["initial_seed"] == 1986
    assert observed["retry_seed"] == 0
    assert '"case_count": 100' in result.output


def test_build_keyed_benchmark_manifest_command(tmp_path: Path) -> None:
    data_directory = tmp_path / "data" / "zero_shot" / "en"
    waveform_directory = data_directory / "waveform"
    waveform_directory.mkdir(parents=True)
    (waveform_directory / "prompt.wav").write_bytes(b"prompt")
    (data_directory / "text").write_text("uttid_1 Target sentence.\n", encoding="utf-8")
    (data_directory / "prompt_text").write_text(
        "uttid_1 Prompt sentence.\n",
        encoding="utf-8",
    )
    (data_directory / "prompt_wav.scp").write_text(
        "uttid_1 waveform/prompt.wav\n",
        encoding="utf-8",
    )
    output = tmp_path / "manifests" / "ztts1-en.jsonl"

    result = CliRunner().invoke(
        app,
        [
            "manifest",
            "build-keyed-benchmark",
            str(data_directory),
            str(output),
            "--benchmark",
            "ztts1-eval",
            "--language",
            "en",
            "--case-id-prefix",
            "uttid_",
            "--expected-case-count",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert output.is_file()
    assert '"benchmark": "ztts1-eval"' in result.output
    assert '"cases": 1' in result.output


def test_evaluate_command_composes_resident_generator_and_seed_sweep(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    checkpoint_directory = tmp_path / "step-00100000"
    checkpoint_directory.mkdir()
    prompt_audio = tmp_path / "prompt.wav"
    prompt_audio.write_bytes(b"prompt")
    manifest_path = tmp_path / "cases.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "case_id": "case-1",
                "prompt_audio_path": str(prompt_audio),
                "prompt_text": "Prompt transcript.",
                "target_text": "Generated sentence.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output_directory = tmp_path / "evaluation"
    observed: dict[str, object] = {}

    class FakeSession:
        checkpoint_digest = "checkpoint-sha"
        checkpoint_step = 100_000

        def __init__(self, resolved: Any) -> None:
            self.resolved_recipe = resolved

    def load_session(resolved: Any, **kwargs: object) -> FakeSession:
        observed["session"] = kwargs
        observed["sampling_steps"] = resolved.recipe.sampling.steps
        return FakeSession(resolved)

    class FakeTranscriber:
        def __init__(self, model_directory: Path, **kwargs: object) -> None:
            observed["transcriber"] = (model_directory, kwargs)

        def scoring_profile(self, **kwargs: object) -> SimpleNamespace:
            observed["scoring_profile"] = kwargs
            return SimpleNamespace(digest="scoring-profile")

    class FakeRunner:
        def __init__(
            self,
            generator: Any,
            transcriber: Any,
            output: Path,
            **kwargs: object,
        ) -> None:
            observed["runner"] = (generator, transcriber, output, kwargs)

        def run(self, manifest: Any, *, seeds: tuple[int, ...]) -> SpeechEvaluationSummary:
            observed["seeds"] = seeds
            return SpeechEvaluationSummary(
                manifest_digest=manifest.digest,
                recipe_digest="recipe-sha",
                checkpoint_digest="checkpoint-sha",
                checkpoint_step=100_000,
                case_count=1,
                sample_count=2,
                seeds=seeds,
                reference_word_count=4,
                word_error_count=0,
                word_error_rate=0,
                mean_audio_duration_seconds=1.5,
                p50_audio_duration_seconds=1.5,
                p95_audio_duration_seconds=1.6,
                mean_target_words_per_second=2.0,
                p05_target_words_per_second=1.8,
                p50_target_words_per_second=2.0,
                p95_target_words_per_second=2.2,
                mean_target_characters_per_second=10.0,
                p05_target_characters_per_second=9.0,
                p50_target_characters_per_second=10.0,
                p95_target_characters_per_second=11.0,
                mean_token_rtf=0.15,
                p50_token_rtf=0.15,
                p95_token_rtf=0.16,
                mean_end_to_end_rtf=0.27,
                p50_end_to_end_rtf=0.27,
                p95_end_to_end_rtf=0.28,
            )

    monkeypatch.setattr("speech_dllm.cli.CosyVoice3InferenceSession.load", load_session)
    monkeypatch.setattr("speech_dllm.cli.WhisperLargeV3Transcriber", FakeTranscriber)
    monkeypatch.setattr("speech_dllm.cli.SpeechComparisonRunner", FakeRunner)
    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml"),
            str(manifest_path),
            "--checkpoint",
            str(checkpoint_directory),
            "--output-directory",
            str(output_directory),
            "--sampling-steps",
            "8",
            "--seed",
            "7",
            "--seed",
            "11",
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed["sampling_steps"] == 8
    assert observed["seeds"] == (7, 11)
    assert observed["scoring_profile"] == {"batch_size": 8}
    assert '"sample_count": 2' in result.output


def test_evaluate_command_selects_native_autoregressive_generator(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    prompt_audio = tmp_path / "prompt.wav"
    prompt_audio.write_bytes(b"prompt")
    manifest_path = tmp_path / "cases.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "case_id": "case-1",
                "prompt_audio_path": str(prompt_audio),
                "prompt_text": "Prompt transcript.",
                "target_text": "Generated sentence.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    observed: dict[str, object] = {}

    class FakeGenerator:
        recipe_digest = "ar-recipe-sha"
        checkpoint_digest = "base-model-sha"
        checkpoint_step = None

    class FakeSimilarityScorer:
        model_digest = "speaker-model-sha"

    def load_generator(resolved: Any, **kwargs: object) -> FakeGenerator:
        observed["generator"] = (resolved, kwargs)
        return FakeGenerator()

    def load_similarity_scorer(**kwargs: object) -> FakeSimilarityScorer:
        observed["similarity_scorer"] = kwargs
        return FakeSimilarityScorer()

    class FakeTranscriber:
        def __init__(self, model_directory: Path, **kwargs: object) -> None:
            pass

        def scoring_profile(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(digest="scoring-profile")

    class FakeRunner:
        def __init__(self, generator: Any, *args: object, **kwargs: object) -> None:
            observed["runner_generator"] = generator

        def run(self, manifest: Any, *, seeds: tuple[int, ...]) -> SpeechEvaluationSummary:
            observed["ar_seeds"] = seeds
            return SpeechEvaluationSummary(
                manifest_digest=manifest.digest,
                recipe_digest="ar-recipe-sha",
                checkpoint_digest="base-model-sha",
                case_count=1,
                sample_count=1,
                seeds=seeds,
                reference_word_count=2,
                word_error_count=0,
                word_error_rate=0,
                mean_audio_duration_seconds=1.5,
                p50_audio_duration_seconds=1.5,
                p95_audio_duration_seconds=1.5,
                mean_target_words_per_second=2.0,
                p05_target_words_per_second=2.0,
                p50_target_words_per_second=2.0,
                p95_target_words_per_second=2.0,
                mean_target_characters_per_second=10.0,
                p05_target_characters_per_second=10.0,
                p50_target_characters_per_second=10.0,
                p95_target_characters_per_second=10.0,
                mean_end_to_end_rtf=0.27,
                p50_end_to_end_rtf=0.27,
                p95_end_to_end_rtf=0.27,
            )

    monkeypatch.setattr(
        "speech_dllm.cli.CosyVoice3AutoregressiveGenerator.load",
        load_generator,
    )
    monkeypatch.setattr(
        "speech_dllm.cli.SeedTtsWavLmSpeakerSimilarity.load",
        load_similarity_scorer,
    )
    monkeypatch.setattr("speech_dllm.cli.WhisperLargeV3Transcriber", FakeTranscriber)
    monkeypatch.setattr("speech_dllm.cli.SpeechComparisonRunner", FakeRunner)
    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            str(REPOSITORY_ROOT / "recipes/papers/delta_tts/prompt_ratio_length.yaml"),
            str(manifest_path),
            "--generation",
            "autoregressive",
            "--speaker-similarity",
            "--output-directory",
            str(tmp_path / "evaluation"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed["runner_generator"].recipe_digest == "ar-recipe-sha"
    assert observed["ar_seeds"] == (1986,)
    _, generator_arguments = observed["generator"]
    assert generator_arguments["device"] == "cuda"
    assert observed["similarity_scorer"]["device"] == "cuda"


def test_compare_evaluations_command_enforces_visible_policy(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    candidate.mkdir()
    baseline.mkdir()
    observed: dict[str, object] = {}

    class FakeVerdict:
        passed = False

        def model_dump(self, *, mode: str) -> dict[str, object]:
            assert mode == "json"
            return {"passed": self.passed}

    def compare(
        candidate_directory: Path,
        baseline_directory: Path,
        *,
        policy: SpeechEvaluationAcceptancePolicy,
        attest_legacy_scoring_match: bool,
    ) -> FakeVerdict:
        observed["directories"] = (candidate_directory, baseline_directory)
        observed["policy"] = policy
        observed["attest_legacy_scoring_match"] = attest_legacy_scoring_match
        return FakeVerdict()

    monkeypatch.setattr("speech_dllm.cli.compare_speech_evaluation_runs", compare)
    result = CliRunner().invoke(
        app,
        [
            "compare-evaluations",
            str(candidate),
            str(baseline),
            "--max-wer-regression-pp",
            "0.25",
            "--max-median-duration-ratio",
            "1.05",
        ],
    )

    assert result.exit_code == 1
    assert '"passed": false' in result.output
    policy = observed["policy"]
    assert isinstance(policy, SpeechEvaluationAcceptancePolicy)
    assert policy.maximum_word_error_rate_regression == 0.0025
    assert policy.maximum_median_duration_ratio == 1.05


def test_export_listening_test_command_forwards_blinding_configuration(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    candidate.mkdir()
    baseline.mkdir()
    output = tmp_path / "listening"
    observed: dict[str, object] = {}

    def export(*args: object, **kwargs: object) -> BlindedListeningTestExport:
        observed["args"] = args
        observed["kwargs"] = kwargs
        return BlindedListeningTestExport(
            output_directory=output,
            tasks_path=output / "tasks.jsonl",
            answer_key_path=output / "answer-key.jsonl",
            interface_path=output / "index.html",
            task_count=10,
            generation_seed=7,
            randomization_seed=42,
        )

    monkeypatch.setattr("speech_dllm.cli.export_blinded_listening_test", export)
    result = CliRunner().invoke(
        app,
        [
            "export-listening-test",
            str(candidate),
            str(baseline),
            str(output),
            "--candidate-label",
            "delta",
            "--baseline-label",
            "cosyvoice-ar",
            "--generation-seed",
            "7",
            "--randomization-seed",
            "42",
            "--maximum-cases",
            "10",
        ],
    )

    assert result.exit_code == 0, result.output
    assert observed["kwargs"] == {
        "candidate_label": "delta",
        "baseline_label": "cosyvoice-ar",
        "generation_seed": 7,
        "randomization_seed": 42,
        "maximum_cases": 10,
    }
    assert '"task_count": 10' in result.output
