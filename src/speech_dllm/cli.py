from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table

from speech_dllm import __version__
from speech_dllm.backends.cosyvoice3 import (
    COSYVOICE3_AUTOREGRESSIVE_SEED,
    TOKENIZER_FILENAME,
    CosyVoice3AutoregressiveGenerator,
    CosyVoice3BatchSpeechTokenizer,
    CosyVoice3EvaluationGenerator,
    CosyVoice3InferenceSession,
    CosyVoice3ModelSnapshot,
    CosyVoice3TokenCachePreparer,
    CosyVoiceSourceCheckout,
    TokenCachePreparationProgress,
    cosyvoice3_token_cache_fingerprint,
    parse_hugging_face_checkpoint,
    run_cosyvoice3_sample,
    run_cosyvoice3_training,
)
from speech_dllm.backends.recipe_validation import RegisteredBackendRecipeValidator
from speech_dllm.backends.synthetic import run_synthetic_experiment
from speech_dllm.data.corpora import (
    LIBRITTS_TRAINING_SPLITS,
    LIBRITTS_VALIDATION_SPLITS,
    LibriTtsAudioLocator,
    LibriTtsCorpus,
)
from speech_dllm.data.speech_manifest import CorpusManifest, write_manifest_parquet
from speech_dllm.data.speech_token_cache import TokenCacheReader
from speech_dllm.evaluation import (
    SEED_TTS_ENGLISH_CASE_COUNT,
    SEED_TTS_EVAL_REVISION,
    AdaptiveAttemptControlRunner,
    BlindedListeningTestExport,
    KeyedSpeechBenchmark,
    KeyedSpeechEvaluationSet,
    ReferenceAudioSource,
    ReferencePacingAcceptancePolicy,
    ReferencePacingReport,
    SeedTtsEvaluationSet,
    SeedTtsWavLmSpeakerSimilarity,
    SpeechComparisonRunner,
    SpeechEvaluationAcceptancePolicy,
    SpeechEvaluationManifest,
    SpeechEvaluationRescorer,
    SpeechEvaluationSummary,
    SpeechScoringProvenance,
    WandbSpeechEvaluationObserver,
    WhisperLargeV3Transcriber,
    analyze_adaptive_retry,
    analyze_sampling_traces,
    assess_reference_pacing,
    bootstrap_paired_speech_evaluations,
    compare_speech_evaluation_runs,
    export_benchmark_audio,
    export_blinded_listening_test,
    score_reference_pacing,
)
from speech_dllm.experiments.recipe_loading import load_recipe, with_sampling_steps
from speech_dllm.length import fit_learned_residual_length, paired_length_examples
from speech_dllm.runtime import (
    DiskSpaceCheck,
    ExecutableCheck,
    GitCheckoutCheck,
    NvidiaSmiCheck,
    PathAccessCheck,
    PythonVersionCheck,
    RuntimeDoctor,
    TorchCudaCheck,
)
from speech_dllm.training import (
    publish_affine_checkpoint_combination,
    publish_uniform_checkpoint_average,
)

app = typer.Typer(
    name="speech-dllm",
    help="Train and evaluate diffusion language models over discrete speech tokens.",
    no_args_is_help=True,
)
recipe_app = typer.Typer(help="Resolve and inspect typed experiment recipes.")
manifest_app = typer.Typer(help="Validate canonical speech-corpus manifests.")
token_cache_app = typer.Typer(help="Prepare and inspect immutable speech-token caches.")
app.add_typer(recipe_app, name="recipe")
app.add_typer(manifest_app, name="manifest")
app.add_typer(token_cache_app, name="token-cache")

console = Console()
DEFAULT_DATA_ROOT = Path("/home/jding/speech-dllm-data")
DEFAULT_COSYVOICE_ROOT = DEFAULT_DATA_ROOT / "upstreams" / "CosyVoice"
DEFAULT_COSYVOICE_MODEL_ROOT = DEFAULT_DATA_ROOT / "models" / "Fun-CosyVoice3-0.5B-2512"
DEFAULT_WHISPER_MODEL_ROOT = DEFAULT_DATA_ROOT / "models" / "whisper-large-v3"
DEFAULT_SEED_TTS_ROOT = DEFAULT_DATA_ROOT / "datasets" / "seed-tts-eval"
DEFAULT_SEED_TTS_MANIFEST = DEFAULT_DATA_ROOT / "manifests" / "seed-tts-en.jsonl"
DEFAULT_SEED_TTS_EVALUATOR_ROOT = DEFAULT_DATA_ROOT / "upstreams" / "seed-tts-eval"
DEFAULT_S3PRL_ROOT = DEFAULT_DATA_ROOT / "upstreams" / "s3prl"
DEFAULT_WAVLM_SV_CHECKPOINT = (
    DEFAULT_DATA_ROOT / "models" / "wavlm-large-sv" / "wavlm_large_finetune.pth"
)
DEFAULT_S3PRL_WAVLM_CHECKPOINT = DEFAULT_DATA_ROOT / "models" / "wavlm-large-sv" / "wavlm_large.pt"
DEFAULT_LIBRITTS_ROOT = DEFAULT_DATA_ROOT / "datasets" / "libritts" / "LibriTTS"
DEFAULT_LIBRITTS_MANIFEST = DEFAULT_DATA_ROOT / "manifests" / "libritts.parquet"
DEFAULT_TOKEN_CACHE_ROOT = DEFAULT_DATA_ROOT / "token-cache"
DEFAULT_TOKEN_WORKSPACE_ROOT = DEFAULT_DATA_ROOT / "staging" / "token-extraction"
DEFAULT_LENGTH_ESTIMATOR = (
    DEFAULT_DATA_ROOT / "length-estimators" / "cosyvoice3-libritts-residual-v1.json"
)
COSYVOICE_REVISION = "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc"


class SpeechGenerationMode(str, Enum):
    DIFFUSION = "diffusion"
    AUTOREGRESSIVE = "autoregressive"


def version_callback(value: bool) -> None:
    if value:
        console.print(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option("--version", callback=version_callback, is_eager=True),
    ] = None,
) -> None:
    """Select a command; importing the CLI never loads a model backend."""


@app.command()
def doctor(
    data_root: Annotated[
        Path,
        typer.Option(help="External root for datasets, model caches, runs, and upstreams."),
    ] = DEFAULT_DATA_ROOT,
    cosyvoice_root: Annotated[
        Path,
        typer.Option(help="Pinned external CosyVoice source checkout."),
    ] = DEFAULT_COSYVOICE_ROOT,
    require_cuda: Annotated[
        bool,
        typer.Option("--require-cuda/--allow-cpu", help="Whether missing CUDA is fatal."),
    ] = True,
) -> None:
    report = RuntimeDoctor(
        (
            PythonVersionCheck(),
            PathAccessCheck(data_root, "data root", require_file=False),
            DiskSpaceCheck(data_root),
            ExecutableCheck("git"),
            ExecutableCheck("ffmpeg", required=False),
            NvidiaSmiCheck(),
            TorchCudaCheck(require_cuda=require_cuda),
            GitCheckoutCheck(cosyvoice_root, COSYVOICE_REVISION),
        )
    ).run()

    table = Table(title="speech-dllm runtime qualification")
    table.add_column("status")
    table.add_column("check")
    table.add_column("result")
    for result in report.results:
        style = {"pass": "green", "warn": "yellow", "skip": "cyan", "fail": "red"}[
            result.status.value
        ]
        table.add_row(f"[{style}]{result.status.value.upper()}[/]", result.name, result.summary)
    console.print(table)
    if not report.passed:
        raise typer.Exit(1)


@recipe_app.command("resolve")
def resolve_recipe(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    resolved = load_recipe(path, validators=(RegisteredBackendRecipeValidator(),))
    console.print(f"recipe sha256: [bold]{resolved.digest}[/]")
    console.print(Syntax(resolved.canonical_json, "json", word_wrap=True))


@manifest_app.command("validate")
def validate_manifest(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        manifest = CorpusManifest.from_parquet(path)
        record_count = len(manifest)
        manifest_type = "training_corpus"
    elif suffix == ".jsonl":
        manifest = SpeechEvaluationManifest.from_jsonl(path)
        record_count = len(manifest.cases)
        manifest_type = "speech_evaluation"
    else:
        raise typer.BadParameter(
            "manifest must be canonical Parquet training data or JSONL evaluation data",
            param_hint="path",
        )
    summary = {
        "manifest_type": manifest_type,
        "records": record_count,
        "sha256": manifest.digest,
        "path": str(path.resolve()),
    }
    console.print_json(json.dumps(summary))


@manifest_app.command("build-libritts")
def build_libritts_manifest(
    corpus_root: Annotated[
        Path,
        typer.Option(help="Extracted official LibriTTS/ directory."),
    ] = DEFAULT_LIBRITTS_ROOT,
    output: Annotated[
        Path,
        typer.Option(help="Canonical Parquet manifest to create atomically."),
    ] = DEFAULT_LIBRITTS_MANIFEST,
    splits: Annotated[
        list[str] | None,
        typer.Option("--split", help="Split to include; repeat for multiple splits."),
    ] = None,
) -> None:
    """Build a portable content-addressed manifest from extracted LibriTTS."""

    selected_splits = tuple(splits or (*LIBRITTS_TRAINING_SPLITS, *LIBRITTS_VALIDATION_SPLITS))
    manifest = LibriTtsCorpus(corpus_root).build_manifest(selected_splits)
    write_manifest_parquet(manifest, output)
    console.print_json(
        json.dumps(
            {
                "path": str(output.resolve()),
                "records": len(manifest),
                "sha256": manifest.digest,
                "splits": selected_splits,
            }
        )
    )


@manifest_app.command("build-seed-tts")
def build_seed_tts_manifest(
    dataset_root: Annotated[
        Path,
        typer.Option(help="Pinned extracted Seed-TTS evaluation dataset."),
    ] = DEFAULT_SEED_TTS_ROOT,
    output: Annotated[
        Path,
        typer.Option(help="Immutable speech-evaluation JSONL manifest."),
    ] = DEFAULT_SEED_TTS_MANIFEST,
    expected_case_count: Annotated[
        int,
        typer.Option(min=1, help="Exact case count required before materialization."),
    ] = SEED_TTS_ENGLISH_CASE_COUNT,
    source_revision: Annotated[
        str,
        typer.Option(help="Immutable source dataset revision recorded in provenance."),
    ] = SEED_TTS_EVAL_REVISION,
) -> None:
    """Qualify and materialize the English Seed-TTS objective test set."""

    result = SeedTtsEvaluationSet(
        dataset_root,
        expected_case_count=expected_case_count,
        source_revision=source_revision,
    ).materialize(output)
    console.print_json(
        json.dumps(
            {
                "path": str(result.manifest.source_path),
                "provenance": str(result.provenance_path),
                "cases": len(result.manifest.cases),
                "manifest_sha256": result.manifest.digest,
                "dataset_sha256": result.dataset_digest,
                "prompt_audio_count": result.prompt_audio_count,
                "reference_audio_count": result.reference_audio_count,
                "source_revision": source_revision,
            }
        )
    )


@manifest_app.command("build-keyed-benchmark")
def build_keyed_benchmark_manifest(
    data_directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Directory containing text, prompt_text, and prompt_wav.scp.",
        ),
    ],
    output: Annotated[
        Path,
        typer.Argument(help="Immutable speech-evaluation JSONL manifest to create."),
    ],
    benchmark: Annotated[
        KeyedSpeechBenchmark,
        typer.Option(help="Pinned official benchmark contract and provenance."),
    ],
    path_root: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            readable=True,
            help="Root for relative SCP audio paths; ancestors are searched when omitted.",
        ),
    ] = None,
    language: Annotated[
        str | None,
        typer.Option(help="Language identifier persisted with every evaluation case."),
    ] = None,
    case_id_prefix: Annotated[
        str | None,
        typer.Option(help="Include only keyed cases whose IDs start with this prefix."),
    ] = None,
    expected_case_count: Annotated[
        int | None,
        typer.Option(min=1, help="Exact case count required before materialization."),
    ] = None,
) -> None:
    """Materialize the shared CV3-Eval and ZTTS1-Eval keyed data contract."""

    result = KeyedSpeechEvaluationSet(
        data_directory,
        benchmark=benchmark,
        path_root=path_root,
        language=language,
        case_id_prefix=case_id_prefix,
        expected_case_count=expected_case_count,
    ).materialize(output)
    console.print_json(
        json.dumps(
            {
                "benchmark": benchmark.value,
                "cases": len(result.manifest.cases),
                "dataset_sha256": result.dataset_digest,
                "manifest_sha256": result.manifest.digest,
                "path": str(result.manifest.source_path),
                "prompt_audio_count": result.prompt_audio_count,
                "provenance": str(result.provenance_path),
                "reference_audio_count": result.reference_audio_count,
                "source_revision": benchmark.revision,
            }
        )
    )


@token_cache_app.command("prepare-cosyvoice3")
def prepare_cosyvoice3_token_cache(
    recipe_path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="CosyVoice recipe."),
    ],
    corpus_root: Annotated[
        Path,
        typer.Option(help="Extracted official LibriTTS/ directory."),
    ] = DEFAULT_LIBRITTS_ROOT,
    source_directory: Annotated[
        Path,
        typer.Option(help="Pinned CosyVoice source checkout."),
    ] = DEFAULT_COSYVOICE_ROOT,
    model_directory: Annotated[
        Path,
        typer.Option(help="Pinned local CosyVoice3 snapshot."),
    ] = DEFAULT_COSYVOICE_MODEL_ROOT,
    workspace_root: Annotated[
        Path,
        typer.Option(help="Durable resumable token-extraction staging root."),
    ] = DEFAULT_TOKEN_WORKSPACE_ROOT,
    batch_size: Annotated[int, typer.Option(min=1, help="ONNX tokenizer batch size.")] = 32,
    feature_workers: Annotated[
        int,
        typer.Option(min=1, help="Parallel CPU audio/feature workers."),
    ] = 8,
    device_id: Annotated[int, typer.Option(min=0, help="CUDA device used by ONNX Runtime.")] = 0,
    max_utterances: Annotated[
        int | None,
        typer.Option(min=1, help="Stop after this many new entries for a resumable smoke run."),
    ] = None,
) -> None:
    """Resume extraction and publish the exact cache selected by a recipe."""

    resolved = load_recipe(recipe_path, validators=(RegisteredBackendRecipeValidator(),))
    recipe = resolved.recipe
    if recipe.backend.name != "cosyvoice3":
        raise typer.BadParameter("token preparation requires backend.name='cosyvoice3'")
    if recipe.data.manifest is None or recipe.data.token_cache_root is None:
        raise typer.BadParameter("recipe must define data.manifest and data.token_cache_root")
    if recipe.backend.upstream_revision is None:
        raise typer.BadParameter("recipe must pin backend.upstream_revision")
    if recipe.backend.checkpoint is None:
        raise typer.BadParameter("recipe must pin backend.checkpoint")
    CosyVoiceSourceCheckout(source_directory, recipe.backend.upstream_revision).qualify()
    _, checkpoint_revision = parse_hugging_face_checkpoint(recipe.backend.checkpoint)
    CosyVoice3ModelSnapshot(model_directory, checkpoint_revision).qualify()
    manifest = CorpusManifest.from_parquet(recipe.data.manifest)
    tokenizer_checkpoint = model_directory / TOKENIZER_FILENAME
    fingerprint = cosyvoice3_token_cache_fingerprint(
        manifest,
        tokenizer_checkpoint=tokenizer_checkpoint,
        backend_revision=recipe.backend.upstream_revision,
    )
    last_report = -1

    def report(progress: TokenCachePreparationProgress) -> None:
        nonlocal last_report
        if progress.completed == progress.total or progress.completed - last_report >= 1000:
            console.print(
                f"tokenized {progress.completed}/{progress.total} ({progress.remaining} remaining)"
            )
            last_report = progress.completed

    result = CosyVoice3TokenCachePreparer(
        manifest=manifest,
        audio_locator=LibriTtsAudioLocator(corpus_root),
        extractor=CosyVoice3BatchSpeechTokenizer(
            tokenizer_checkpoint,
            device_id=device_id,
            feature_workers=feature_workers,
        ),
        fingerprint=fingerprint,
        cache_root=recipe.data.token_cache_root,
        workspace_root=workspace_root,
        batch_size=batch_size,
        progress=report,
    ).prepare(max_utterances=max_utterances)
    console.print_json(
        json.dumps(
            {
                "ready": result.ready,
                "completed": result.completed,
                "total": result.total,
                "extracted_this_run": result.extracted_this_run,
                "fingerprint_sha256": result.fingerprint.digest,
                "cache_directory": (
                    str(result.cache_directory.resolve())
                    if result.cache_directory is not None
                    else None
                ),
                "workspace": str(result.workspace_path.resolve()),
            }
        )
    )


@app.command("fit-length-estimator")
def fit_length_estimator(
    recipe_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="CosyVoice recipe defining the corpus and prompt-pairing seed.",
        ),
    ],
    output_path: Annotated[
        Path,
        typer.Option(help="Portable learned-length artifact to publish."),
    ] = DEFAULT_LENGTH_ESTIMATOR,
    model_directory: Annotated[
        Path,
        typer.Option(help="Pinned local CosyVoice3 snapshot containing the tokenizer."),
    ] = DEFAULT_COSYVOICE_MODEL_ROOT,
) -> None:
    """Fit a deterministic prompt-conditioned duration correction on cached tokens."""

    resolved = load_recipe(recipe_path, validators=(RegisteredBackendRecipeValidator(),))
    recipe = resolved.recipe
    if recipe.backend.name != "cosyvoice3":
        raise typer.BadParameter("length fitting currently requires backend.name='cosyvoice3'")
    if recipe.data.manifest is None or recipe.data.token_cache_root is None:
        raise typer.BadParameter("recipe must define data.manifest and data.token_cache_root")
    if not recipe.data.train_splits or not recipe.data.validation_splits:
        raise typer.BadParameter("recipe must define non-empty train_splits and validation_splits")
    if recipe.backend.upstream_revision is None:
        raise typer.BadParameter("recipe must pin backend.upstream_revision")
    if recipe.backend.checkpoint is None:
        raise typer.BadParameter("recipe must pin backend.checkpoint")

    _, checkpoint_revision = parse_hugging_face_checkpoint(recipe.backend.checkpoint)
    CosyVoice3ModelSnapshot(model_directory, checkpoint_revision).qualify()
    manifest = CorpusManifest.from_parquet(recipe.data.manifest)
    fingerprint = cosyvoice3_token_cache_fingerprint(
        manifest,
        tokenizer_checkpoint=model_directory / TOKENIZER_FILENAME,
        backend_revision=recipe.backend.upstream_revision,
    )
    token_cache = TokenCacheReader(
        Path(recipe.data.token_cache_root) / fingerprint.digest,
        expected_fingerprint=fingerprint,
    )
    artifact = fit_learned_residual_length(
        paired_length_examples(
            manifest,
            token_cache,
            splits=recipe.data.train_splits,
            prompt_pairing_seed=recipe.experiment.seed,
        ),
        paired_length_examples(
            manifest,
            token_cache,
            splits=recipe.data.validation_splits,
            prompt_pairing_seed=recipe.experiment.seed,
        ),
        manifest_sha256=manifest.digest,
        token_cache_sha256=token_cache.fingerprint.digest,
        prompt_pairing_seed=recipe.experiment.seed,
        training_splits=recipe.data.train_splits,
        validation_splits=recipe.data.validation_splits,
    )
    artifact_sha256 = artifact.publish(output_path)
    console.print_json(
        json.dumps(
            {
                "artifact_path": str(output_path.resolve()),
                "artifact_sha256": artifact_sha256,
                "training": artifact.training.model_dump(mode="json"),
            }
        )
    )


@app.command("average-checkpoints")
def average_checkpoints(
    checkpoint_directories: Annotated[
        list[Path],
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Two or more immutable training checkpoints from one trajectory.",
        ),
    ],
    output_root: Annotated[
        Path,
        typer.Option(help="New checkpoint-store root for the derived average."),
    ],
    name: Annotated[
        str,
        typer.Option(help="Immutable checkpoint directory name inside the output root."),
    ] = "uniform-average",
    component: Annotated[
        str,
        typer.Option(help="Checkpoint component whose tensors are averaged."),
    ] = "adaptation",
) -> None:
    """Publish a provenance-carrying uniform parameter average."""

    result = publish_uniform_checkpoint_average(
        checkpoint_directories,
        output_root=output_root,
        name=name,
        component_name=component,
    )
    console.print_json(
        json.dumps(
            {
                "checkpoint_directory": str(result.checkpoint_directory),
                "component": result.component_name,
                "sources": [
                    {
                        "checkpoint_directory": str(source.checkpoint_directory),
                        "payload_sha256": source.payload_sha256,
                        "global_step": source.global_step,
                        "weight": source.weight,
                    }
                    for source in result.sources
                ],
            }
        )
    )


@app.command("combine-checkpoints")
def combine_checkpoints(
    checkpoint_directories: Annotated[
        list[Path],
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Two or more immutable training checkpoints with compatible tensors.",
        ),
    ],
    weights: Annotated[
        list[float],
        typer.Option(
            "--weight",
            help="Affine source weight; repeat in checkpoint argument order.",
        ),
    ],
    output_root: Annotated[
        Path,
        typer.Option(help="New checkpoint-store root for the derived combination."),
    ],
    name: Annotated[
        str,
        typer.Option(help="Immutable checkpoint directory name inside the output root."),
    ] = "affine-combination",
    component: Annotated[
        str,
        typer.Option(help="Checkpoint component whose tensors are combined."),
    ] = "adaptation",
) -> None:
    """Publish a provenance-carrying affine parameter combination."""

    result = publish_affine_checkpoint_combination(
        checkpoint_directories,
        weights,
        output_root=output_root,
        name=name,
        component_name=component,
    )
    console.print_json(
        json.dumps(
            {
                "checkpoint_directory": str(result.checkpoint_directory),
                "component": result.component_name,
                "sources": [
                    {
                        "checkpoint_directory": str(source.checkpoint_directory),
                        "payload_sha256": source.payload_sha256,
                        "global_step": source.global_step,
                        "weight": source.weight,
                    }
                    for source in result.sources
                ],
            }
        )
    )


@app.command()
def train(
    recipe_path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Experiment recipe."),
    ],
    run_directory: Annotated[
        Path | None,
        typer.Option("--run-directory", "--run-dir", help="New immutable run directory."),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option(min=1, help="Override recipe max_steps for smoke and overfit runs."),
    ] = None,
    device: Annotated[
        str,
        typer.Option(help="PyTorch device used by the synthetic experiment runner."),
    ] = "cpu",
    source_directory: Annotated[
        Path,
        typer.Option(help="Pinned CosyVoice source checkout."),
    ] = DEFAULT_COSYVOICE_ROOT,
    model_directory: Annotated[
        Path,
        typer.Option(help="Local pinned upstream model directory."),
    ] = DEFAULT_COSYVOICE_MODEL_ROOT,
    token_cache_directory: Annotated[
        Path | None,
        typer.Option(help="Exact immutable token-cache directory, not its catalog root."),
    ] = None,
    initial_checkpoint: Annotated[
        Path | None,
        typer.Option(
            "--initial-checkpoint",
            exists=True,
            file_okay=False,
            readable=True,
            help=(
                "Warm-start trainable adaptation and data cursor; optimizer, scheduler, "
                "and diffusion RNG start fresh."
            ),
        ),
    ] = None,
) -> None:
    """Execute a typed recipe through its registered experiment composition root."""

    resolved = load_recipe(
        recipe_path,
        validators=(RegisteredBackendRecipeValidator(),),
    )
    selected_run_directory = run_directory or _default_run_directory(
        resolved.recipe.experiment.name
    )
    if resolved.recipe.backend.name == "synthetic":
        if initial_checkpoint is not None:
            raise typer.BadParameter(
                "--initial-checkpoint is supported only by the CosyVoice3 training adapter",
                param_hint="--initial-checkpoint",
            )
        result = run_synthetic_experiment(
            resolved,
            run_directory=selected_run_directory,
            repository_root=_repository_root(),
            device=device,
            max_steps=max_steps,
        )
        console.print(
            f"completed [bold]{result.final_state.global_step}[/] updates; "
            f"reconstruction accuracy [bold]{result.reconstruction_accuracy:.4f}[/]"
        )
        console.print(f"run directory: {result.run_directory.resolve()}")
        return

    if resolved.recipe.backend.name == "cosyvoice3":
        if token_cache_directory is None:
            recipe = resolved.recipe
            if (
                recipe.data.manifest is None
                or recipe.data.token_cache_root is None
                or recipe.backend.upstream_revision is None
            ):
                raise typer.BadParameter(
                    "CosyVoice recipe must define manifest, token_cache_root, and upstream_revision"
                )
            manifest = CorpusManifest.from_parquet(recipe.data.manifest)
            fingerprint = cosyvoice3_token_cache_fingerprint(
                manifest,
                tokenizer_checkpoint=model_directory / TOKENIZER_FILENAME,
                backend_revision=recipe.backend.upstream_revision,
            )
            token_cache_directory = Path(recipe.data.token_cache_root) / fingerprint.digest
        result = run_cosyvoice3_training(
            resolved,
            run_directory=selected_run_directory,
            repository_root=_repository_root(),
            source_directory=source_directory,
            model_directory=model_directory,
            token_cache_directory=token_cache_directory,
            max_steps=max_steps,
            initial_checkpoint_directory=initial_checkpoint,
        )
        console.print(f"completed [bold]{result.final_state.global_step}[/] updates")
        console.print(f"run directory: {result.run_directory.resolve()}")
        return

    raise typer.BadParameter(
        f"backend {resolved.recipe.backend.name!r} is planned but has no training adapter",
        param_hint="recipe_path",
    )


@app.command()
def sample(
    recipe_path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Experiment recipe."),
    ],
    checkpoint_directory: Annotated[
        Path,
        typer.Option(
            "--checkpoint",
            exists=True,
            file_okay=False,
            readable=True,
            help="Immutable training checkpoint directory.",
        ),
    ],
    prompt_audio: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Reference speaker audio.",
        ),
    ],
    prompt_text: Annotated[str, typer.Option(help="Exact transcript of the prompt audio.")],
    text: Annotated[str, typer.Option(help="Text to synthesize.")],
    output: Annotated[
        Path,
        typer.Option(help="New WAV path; related evidence uses the same filename stem."),
    ] = Path("scratch/cosyvoice3-sample.wav"),
    target_frames: Annotated[
        int | None,
        typer.Option(min=1, help="Override target token frames for oracle diagnostics."),
    ] = None,
    seed: Annotated[
        int | None, typer.Option(help="Sampling seed; defaults to recipe seed.")
    ] = None,
    sampling_steps: Annotated[
        int | None,
        typer.Option(min=1, help="Override diffusion steps and sample recipe identity."),
    ] = None,
    device: Annotated[str, typer.Option(help="PyTorch inference device.")] = "cuda",
    source_directory: Annotated[
        Path,
        typer.Option(help="Pinned CosyVoice source checkout."),
    ] = DEFAULT_COSYVOICE_ROOT,
    model_directory: Annotated[
        Path,
        typer.Option(help="Pinned local CosyVoice3 snapshot."),
    ] = DEFAULT_COSYVOICE_MODEL_ROOT,
) -> None:
    """Generate one traceable sample from a trained diffusion checkpoint."""

    resolved = load_recipe(recipe_path, validators=(RegisteredBackendRecipeValidator(),))
    if sampling_steps is not None:
        resolved = with_sampling_steps(resolved, sampling_steps)
    result = run_cosyvoice3_sample(
        resolved,
        checkpoint_directory=checkpoint_directory,
        prompt_audio_path=prompt_audio,
        prompt_text=prompt_text,
        target_text=text,
        output_audio_path=output,
        source_directory=source_directory,
        model_directory=model_directory,
        device=device,
        seed=seed,
        target_frames=target_frames,
    )
    console.print_json(
        json.dumps(
            {
                "audio": str(result.audio_path),
                "tokens": str(result.token_path),
                "trace": str(result.trace_path) if result.trace_path is not None else None,
                "artifact": str(result.artifact_path),
                "checkpoint_step": result.checkpoint_step,
                "predicted_length_frames": result.artifact.predicted_length_frames,
                "metrics": dict(result.artifact.metrics),
            }
        )
    )


@app.command("evaluate")
def evaluate_speech(
    recipe_path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True, help="Experiment recipe."),
    ],
    manifest_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Prompt-conditioned evaluation cases in JSONL format.",
        ),
    ],
    checkpoint_directory: Annotated[
        Path | None,
        typer.Option(
            "--checkpoint",
            exists=True,
            file_okay=False,
            readable=True,
            help="Immutable diffusion checkpoint directory.",
        ),
    ] = None,
    output_directory: Annotated[
        Path,
        typer.Option(help="Resumable local evaluation evidence directory."),
    ] = Path("scratch/cosyvoice3-evaluation"),
    seeds: Annotated[
        list[int] | None,
        typer.Option("--seed", min=0, help="Sampling seed; repeat to estimate variability."),
    ] = None,
    sampling_steps: Annotated[
        int | None,
        typer.Option(min=1, help="Override diffusion steps and evaluation recipe identity."),
    ] = None,
    generation: Annotated[
        SpeechGenerationMode,
        typer.Option(help="Speech-token generator to evaluate."),
    ] = SpeechGenerationMode.DIFFUSION,
    transcription_batch_size: Annotated[
        int,
        typer.Option(min=1, help="Whisper transcription batch size."),
    ] = 8,
    whisper_fp16: Annotated[
        bool,
        typer.Option(
            "--whisper-fp16/--whisper-fp32",
            help="Use faster FP16 ASR or paper-compatible FP32 ASR.",
        ),
    ] = False,
    wandb_enabled: Annotated[
        bool,
        typer.Option("--wandb/--no-wandb", help="Mirror aggregate evaluation metrics to W&B."),
    ] = False,
    wandb_audio: Annotated[
        bool,
        typer.Option(
            "--wandb-audio/--no-wandb-audio",
            help="Publish sample text and audio in addition to aggregate metrics.",
        ),
    ] = False,
    speaker_similarity: Annotated[
        bool,
        typer.Option(
            "--speaker-similarity/--no-speaker-similarity",
            help="Score prompt/generated pairs with the official Seed-TTS WavLM model.",
        ),
    ] = False,
    device: Annotated[str, typer.Option(help="PyTorch generation device.")] = "cuda",
    asr_device: Annotated[str, typer.Option(help="PyTorch Whisper device.")] = "cuda",
    speaker_similarity_device: Annotated[
        str,
        typer.Option(help="PyTorch device for WavLM speaker similarity."),
    ] = "cuda",
    source_directory: Annotated[
        Path,
        typer.Option(help="Pinned CosyVoice source checkout."),
    ] = DEFAULT_COSYVOICE_ROOT,
    model_directory: Annotated[
        Path,
        typer.Option(help="Pinned local CosyVoice3 snapshot."),
    ] = DEFAULT_COSYVOICE_MODEL_ROOT,
    whisper_model_directory: Annotated[
        Path,
        typer.Option(help="Pinned local Whisper-large-v3 snapshot."),
    ] = DEFAULT_WHISPER_MODEL_ROOT,
    speaker_verification_checkpoint: Annotated[
        Path,
        typer.Option(help="Official WavLM-large speaker-verification checkpoint."),
    ] = DEFAULT_WAVLM_SV_CHECKPOINT,
    s3prl_wavlm_checkpoint: Annotated[
        Path,
        typer.Option(help="Pinned s3prl WavLM architecture checkpoint."),
    ] = DEFAULT_S3PRL_WAVLM_CHECKPOINT,
    seed_tts_evaluator_directory: Annotated[
        Path,
        typer.Option(help="Pinned official Seed-TTS evaluator checkout."),
    ] = DEFAULT_SEED_TTS_EVALUATOR_ROOT,
    s3prl_directory: Annotated[
        Path,
        typer.Option(help="Pinned s3prl checkout used to instantiate WavLM."),
    ] = DEFAULT_S3PRL_ROOT,
) -> None:
    """Generate and score a resumable case-by-seed speech comparison."""

    import torch

    if wandb_audio and not wandb_enabled:
        raise typer.BadParameter("--wandb-audio requires --wandb", param_hint="wandb_audio")
    resolved = load_recipe(recipe_path, validators=(RegisteredBackendRecipeValidator(),))
    if generation is SpeechGenerationMode.DIFFUSION:
        if checkpoint_directory is None:
            raise typer.BadParameter(
                "--checkpoint is required for diffusion generation",
                param_hint="checkpoint_directory",
            )
        if sampling_steps is not None:
            resolved = with_sampling_steps(resolved, sampling_steps)
        session = CosyVoice3InferenceSession.load(
            resolved,
            checkpoint_directory=checkpoint_directory,
            source_directory=source_directory,
            model_directory=model_directory,
            device=device,
        )
        generator = CosyVoice3EvaluationGenerator(session)
    else:
        if checkpoint_directory is not None:
            raise typer.BadParameter(
                "--checkpoint applies only to diffusion generation",
                param_hint="checkpoint_directory",
            )
        if sampling_steps is not None:
            raise typer.BadParameter(
                "--sampling-steps applies only to diffusion generation",
                param_hint="sampling_steps",
            )
        generator = CosyVoice3AutoregressiveGenerator.load(
            resolved,
            source_directory=source_directory,
            model_directory=model_directory,
            device=device,
        )
    manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)
    default_seed = (
        resolved.recipe.experiment.seed
        if generation is SpeechGenerationMode.DIFFUSION
        else COSYVOICE3_AUTOREGRESSIVE_SEED
    )
    selected_seeds = tuple(seeds or (default_seed,))
    transcriber = WhisperLargeV3Transcriber(
        whisper_model_directory,
        device=asr_device,
        dtype=torch.float16 if whisper_fp16 else torch.float32,
    )
    scoring_profile = transcriber.scoring_profile(
        batch_size=transcription_batch_size,
    )
    similarity_scorer = (
        SeedTtsWavLmSpeakerSimilarity.load(
            checkpoint_path=speaker_verification_checkpoint,
            s3prl_checkpoint_path=s3prl_wavlm_checkpoint,
            evaluator_source_directory=seed_tts_evaluator_directory,
            s3prl_source_directory=s3prl_directory,
            device=speaker_similarity_device,
        )
        if speaker_similarity
        else None
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    observer = (
        WandbSpeechEvaluationObserver.initialize(
            resolved,
            manifest_digest=manifest.digest,
            checkpoint_digest=generator.checkpoint_digest,
            checkpoint_step=generator.checkpoint_step,
            scoring_profile_digest=scoring_profile.digest,
            seeds=selected_seeds,
            output_directory=output_directory,
            include_sample_table=wandb_audio,
            generation_mode=generation.value,
            generation_recipe_digest=generator.recipe_digest,
        )
        if wandb_enabled
        else None
    )
    runner = SpeechComparisonRunner(
        generator,
        transcriber,
        output_directory,
        scoring_profile=scoring_profile,
        transcription_batch_size=transcription_batch_size,
        speaker_similarity_scorer=similarity_scorer,
        observers=(observer,) if observer is not None else (),
    )
    try:
        summary = runner.run(manifest, seeds=selected_seeds)
    except BaseException:
        if observer is not None:
            observer.finish(exit_code=1)
        raise
    if observer is not None:
        observer.finish()
    console.print_json(json.dumps(summary.model_dump(mode="json")))


@app.command("rescore-evaluation")
def rescore_evaluation(
    source_directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Completed speech evaluation whose immutable WAVs will be rescored.",
        ),
    ],
    output_directory: Annotated[
        Path,
        typer.Option(help="New resumable scoring projection; never overwrites the source run."),
    ],
    verification_pass_count: Annotated[
        int,
        typer.Option(
            "--verification-passes",
            min=2,
            help="Identical batch-one passes required before accepting each transcript.",
        ),
    ] = 2,
    asr_device: Annotated[str, typer.Option(help="PyTorch Whisper device.")] = "cuda",
    whisper_model_directory: Annotated[
        Path,
        typer.Option(help="Pinned local Whisper-large-v3 snapshot."),
    ] = DEFAULT_WHISPER_MODEL_ROOT,
) -> None:
    """Rescore existing audio with verified FP32 batch-one Whisper inference."""

    import torch

    transcriber = WhisperLargeV3Transcriber(
        whisper_model_directory,
        device=asr_device,
        dtype=torch.float32,
    )
    scoring_profile = transcriber.scoring_profile(
        batch_size=1,
        verification_pass_count=verification_pass_count,
    )
    report = SpeechEvaluationRescorer(
        transcriber,
        scoring_profile,
        output_directory,
    ).run(source_directory)
    console.print_json(json.dumps(report.model_dump(mode="json")))


@app.command("score-adaptive-attempt-control")
def score_adaptive_attempt_control(
    evaluation_directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Completed single-seed adaptive speech evaluation.",
        ),
    ],
    manifest_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Exact speech-evaluation manifest used by the source run.",
        ),
    ],
    output_directory: Annotated[
        Path | None,
        typer.Option(help="Resumable control evidence directory; defaults inside the source run."),
    ] = None,
    attest_legacy_source_scoring_match: Annotated[
        bool,
        typer.Option(
            "--attest-legacy-source-scoring-match",
            help=(
                "Attest that these scorer settings exactly match the legacy source run, "
                "which did not persist ASR provenance."
            ),
        ),
    ] = False,
    transcription_batch_size: Annotated[
        int,
        typer.Option(min=1, help="Whisper batch size for changed attempt-zero audio."),
    ] = 8,
    whisper_fp16: Annotated[
        bool,
        typer.Option(
            "--whisper-fp16/--whisper-fp32",
            help="Use FP16 or paper-compatible FP32 ASR for changed controls.",
        ),
    ] = False,
    asr_device: Annotated[str, typer.Option(help="PyTorch Whisper device.")] = "cuda",
    speaker_similarity_device: Annotated[
        str,
        typer.Option(help="PyTorch device for source-matched WavLM scoring."),
    ] = "cuda",
    whisper_model_directory: Annotated[
        Path,
        typer.Option(help="Pinned local Whisper-large-v3 snapshot."),
    ] = DEFAULT_WHISPER_MODEL_ROOT,
    speaker_verification_checkpoint: Annotated[
        Path,
        typer.Option(help="Official WavLM-large speaker-verification checkpoint."),
    ] = DEFAULT_WAVLM_SV_CHECKPOINT,
    s3prl_wavlm_checkpoint: Annotated[
        Path,
        typer.Option(help="Pinned s3prl WavLM architecture checkpoint."),
    ] = DEFAULT_S3PRL_WAVLM_CHECKPOINT,
    seed_tts_evaluator_directory: Annotated[
        Path,
        typer.Option(help="Pinned official Seed-TTS evaluator checkout."),
    ] = DEFAULT_SEED_TTS_EVALUATOR_ROOT,
    s3prl_directory: Annotated[
        Path,
        typer.Option(help="Pinned s3prl checkout used to instantiate WavLM."),
    ] = DEFAULT_S3PRL_ROOT,
) -> None:
    """Score an exact attempt-zero control without regenerating source speech."""

    if not attest_legacy_source_scoring_match:
        raise typer.BadParameter(
            "explicit attestation is required for a legacy run without ASR provenance",
            param_hint="attest_legacy_source_scoring_match",
        )

    import torch

    source_summary_path = evaluation_directory / "summary.json"
    source_summary = SpeechEvaluationSummary.model_validate_json(
        source_summary_path.read_text(encoding="utf-8")
    )
    similarity_scorer = (
        SeedTtsWavLmSpeakerSimilarity.load(
            checkpoint_path=speaker_verification_checkpoint,
            s3prl_checkpoint_path=s3prl_wavlm_checkpoint,
            evaluator_source_directory=seed_tts_evaluator_directory,
            s3prl_source_directory=s3prl_directory,
            device=speaker_similarity_device,
        )
        if source_summary.speaker_similarity_model_digest is not None
        else None
    )
    provenance = SpeechScoringProvenance.declared_legacy_whisper(
        whisper_model_directory,
        use_fp16=whisper_fp16,
        source_match_attested=attest_legacy_source_scoring_match,
        speaker_similarity_model_digest=(
            similarity_scorer.model_digest if similarity_scorer is not None else None
        ),
    )
    transcriber = WhisperLargeV3Transcriber(
        whisper_model_directory,
        device=asr_device,
        dtype=torch.float16 if whisper_fp16 else torch.float32,
    )
    report = AdaptiveAttemptControlRunner(
        transcriber,
        output_directory or evaluation_directory / "attempt-000-control",
        scoring_provenance=provenance,
        transcription_batch_size=transcription_batch_size,
        speaker_similarity_scorer=similarity_scorer,
    ).run(
        evaluation_directory,
        SpeechEvaluationManifest.from_jsonl(manifest_path),
    )
    console.print_json(json.dumps(report.summary.model_dump(mode="json")))


@app.command("compare-evaluations")
def compare_evaluations(
    candidate_directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Candidate evaluation directory containing paired records.",
        ),
    ],
    baseline_directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Matched baseline evaluation directory.",
        ),
    ],
    maximum_wer_regression_percentage_points: Annotated[
        float,
        typer.Option(
            "--max-wer-regression-pp",
            min=0,
            help="Largest acceptable absolute WER regression in percentage points.",
        ),
    ] = 0.5,
    minimum_speaker_similarity_delta: Annotated[
        float,
        typer.Option(
            "--min-speaker-similarity-delta",
            help="Largest acceptable mean speaker-similarity reduction.",
        ),
    ] = -0.02,
    minimum_median_duration_ratio: Annotated[
        float,
        typer.Option(
            "--min-median-duration-ratio",
            min=0.01,
            help="Fast-side pacing floor relative to the baseline.",
        ),
    ] = 0.80,
    maximum_median_duration_ratio: Annotated[
        float,
        typer.Option(
            "--max-median-duration-ratio",
            min=0.01,
            help="Slow-side median pacing ceiling.",
        ),
    ] = 1.10,
    maximum_p95_duration_ratio: Annotated[
        float,
        typer.Option(
            "--max-p95-duration-ratio",
            min=0.01,
            help="Slow-tail p95 pacing ceiling.",
        ),
    ] = 1.35,
    report_only: Annotated[
        bool,
        typer.Option(help="Report failed checks without returning a nonzero exit code."),
    ] = False,
    attest_legacy_scoring_match: Annotated[
        bool,
        typer.Option(
            help="Declare that provenance-free runs used identical ASR scoring settings."
        ),
    ] = False,
) -> None:
    """Gate quality gains on matched speech pacing instead of WER alone."""

    policy = SpeechEvaluationAcceptancePolicy(
        maximum_word_error_rate_regression=(maximum_wer_regression_percentage_points / 100),
        minimum_speaker_similarity_delta=minimum_speaker_similarity_delta,
        minimum_median_duration_ratio=minimum_median_duration_ratio,
        maximum_median_duration_ratio=maximum_median_duration_ratio,
        maximum_p95_duration_ratio=maximum_p95_duration_ratio,
    )
    verdict = compare_speech_evaluation_runs(
        candidate_directory,
        baseline_directory,
        policy=policy,
        attest_legacy_scoring_match=attest_legacy_scoring_match,
    )
    console.print_json(json.dumps(verdict.model_dump(mode="json")))
    if not verdict.passed and not report_only:
        raise typer.Exit(1)


@app.command("bootstrap-evaluations")
def bootstrap_evaluations(
    candidate_directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Candidate evaluation directory containing paired records.",
        ),
    ],
    baseline_directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Matched baseline evaluation directory.",
        ),
    ],
    bootstrap_replicates: Annotated[
        int,
        typer.Option("--replicates", min=1, help="Number of case-clustered resamples."),
    ] = 50_000,
    bootstrap_seed: Annotated[
        int,
        typer.Option(min=0, help="Deterministic bootstrap sampling seed."),
    ] = 42,
    attest_legacy_scoring_match: Annotated[
        bool,
        typer.Option(
            help="Declare that provenance-free runs used identical ASR scoring settings."
        ),
    ] = False,
) -> None:
    """Estimate paired uncertainty while keeping every seed of each case together."""

    report = bootstrap_paired_speech_evaluations(
        candidate_directory,
        baseline_directory,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
        attest_legacy_scoring_match=attest_legacy_scoring_match,
    )
    console.print_json(json.dumps(report.model_dump(mode="json")))


@app.command("export-benchmark-audio")
def export_benchmark_audio_command(
    evaluation_directory: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
            readable=True,
            help="Completed speech evaluation directory.",
        ),
    ],
    manifest_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
            readable=True,
            help="Exact evaluation manifest used by the run.",
        ),
    ],
    output_directory: Annotated[
        Path,
        typer.Argument(help="TTSDS2-compatible audio directory to materialize."),
    ],
    generation_seed: Annotated[
        int | None,
        typer.Option(min=0, help="Generation seed; inferred when the run has only one."),
    ] = None,
    reference_source: Annotated[
        ReferenceAudioSource,
        typer.Option(help="Real-speech distribution: prompt audio or paired target audio."),
    ] = ReferenceAudioSource.PROMPT,
) -> None:
    """Export synthesized and real WAV directories for upstream prosody scorers."""

    export = export_benchmark_audio(
        evaluation_directory,
        manifest_path,
        output_directory,
        generation_seed=generation_seed,
        reference_source=reference_source,
    )
    console.print_json(json.dumps(export.model_dump(mode="json")))


@app.command("export-listening-test")
def export_listening_test_command(
    candidate_directory: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, readable=True),
    ],
    baseline_directory: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, readable=True),
    ],
    output_directory: Annotated[
        Path,
        typer.Argument(help="Directory for the blinded interface, audio, and answer key."),
    ],
    candidate_label: Annotated[
        str,
        typer.Option(help="Private candidate identity written only to the answer key."),
    ],
    baseline_label: Annotated[
        str,
        typer.Option(help="Private baseline identity written only to the answer key."),
    ],
    generation_seed: Annotated[
        int | None,
        typer.Option(min=0, help="Generation seed; inferred when each run has only one."),
    ] = None,
    randomization_seed: Annotated[
        int,
        typer.Option(min=0, help="Deterministic task ordering and A/B assignment seed."),
    ] = 1986,
    maximum_cases: Annotated[
        int | None,
        typer.Option(min=1, help="Optional deterministic subset size for a listening session."),
    ] = None,
) -> None:
    """Create a matched Controlled Voice-style local A/B listening test."""

    export: BlindedListeningTestExport = export_blinded_listening_test(
        candidate_directory,
        baseline_directory,
        output_directory,
        candidate_label=candidate_label,
        baseline_label=baseline_label,
        generation_seed=generation_seed,
        randomization_seed=randomization_seed,
        maximum_cases=maximum_cases,
    )
    console.print_json(json.dumps(export.model_dump(mode="json")))


@app.command("score-reference-pacing")
def score_reference_pacing_command(
    evaluation_directory: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, readable=True),
    ],
    manifest_path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True),
    ],
    generation_seed: Annotated[
        int | None,
        typer.Option(min=0, help="Generation seed; inferred when the run has only one."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(help="Report path; defaults inside the evaluation directory."),
    ] = None,
) -> None:
    """Score prompt-rate preservation and paired target-duration fidelity."""

    report = score_reference_pacing(
        evaluation_directory,
        manifest_path,
        generation_seed=generation_seed,
        output_path=output,
    )
    console.print_json(json.dumps(report.summary.model_dump(mode="json")))


@app.command("analyze-sampling-traces")
def analyze_sampling_traces_command(
    evaluation_directory: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, readable=True),
    ],
    generation_seed: Annotated[
        int | None,
        typer.Option(min=0, help="Optional generation seed; defaults to every sample."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(help="Report path; defaults inside the evaluation directory."),
    ] = None,
) -> None:
    """Analyze confidence ordering and token collapse in sampling traces."""

    report = analyze_sampling_traces(
        evaluation_directory,
        generation_seed=generation_seed,
        output_path=output,
    )
    console.print_json(json.dumps(report.summary.model_dump(mode="json")))


@app.command("analyze-adaptive-retry")
def analyze_adaptive_retry_command(
    evaluation_directory: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, readable=True),
    ],
    initial_seed: Annotated[
        int,
        typer.Option("--initial-seed", min=0, help="Seed generated before risk is known."),
    ],
    retry_seed: Annotated[
        int,
        typer.Option("--retry-seed", min=0, help="Candidate seed charged only after retry."),
    ],
    retry_fractions: Annotated[
        list[float] | None,
        typer.Option(
            "--retry-fraction",
            min=0,
            max=1,
            help="Target retry budget; repeat to produce a Pareto curve.",
        ),
    ] = None,
    sampling_trace_report: Annotated[
        Path | None,
        typer.Option(
            "--trace-report",
            exists=True,
            dir_okay=False,
            readable=True,
            help="Sampling analysis; defaults inside the evaluation directory.",
        ),
    ] = None,
    fold_count: Annotated[
        int,
        typer.Option(min=2, help="Stable cross-validation fold count."),
    ] = 5,
    output: Annotated[
        Path | None,
        typer.Option(help="Report path; defaults inside the evaluation directory."),
    ] = None,
) -> None:
    """Calibrate retry thresholds and evaluate held-out quality/cost tradeoffs."""

    trace_report = (
        evaluation_directory / "sampling-trace-analysis.json"
        if sampling_trace_report is None
        else sampling_trace_report
    )
    fractions = tuple(retry_fractions or (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0))
    report = analyze_adaptive_retry(
        evaluation_directory,
        trace_report,
        initial_seed=initial_seed,
        retry_seed=retry_seed,
        retry_fractions=fractions,
        fold_count=fold_count,
        output_path=output,
    )
    console.print_json(
        json.dumps(
            {
                "evaluation_directory": str(report.evaluation_directory),
                "case_count": report.case_count,
                "fold_count": report.fold_count,
                "policies": [
                    policy.model_dump(mode="json", exclude={"folds", "selections"})
                    for policy in report.policies
                ],
            }
        )
    )


@app.command("gate-reference-pacing")
def gate_reference_pacing_command(
    report_path: Annotated[
        Path,
        typer.Argument(exists=True, dir_okay=False, readable=True),
    ],
    minimum_p05_duration_ratio: Annotated[
        float,
        typer.Option("--min-p05-duration-ratio", min=0.01),
    ] = 0.50,
    minimum_median_duration_ratio: Annotated[
        float,
        typer.Option("--min-median-duration-ratio", min=0.01),
    ] = 0.80,
    maximum_median_duration_ratio: Annotated[
        float,
        typer.Option("--max-median-duration-ratio", min=0.01),
    ] = 1.20,
    maximum_p95_duration_ratio: Annotated[
        float,
        typer.Option("--max-p95-duration-ratio", min=0.01),
    ] = 1.50,
    maximum_mean_absolute_relative_duration_error: Annotated[
        float,
        typer.Option("--max-mean-relative-duration-error", min=0),
    ] = 0.30,
    minimum_reference_rate_correlation: Annotated[
        float,
        typer.Option("--min-reference-rate-correlation", min=-1, max=1),
    ] = 0.50,
    report_only: Annotated[
        bool,
        typer.Option(help="Report failed checks without returning a nonzero exit code."),
    ] = False,
) -> None:
    """Gate both rushed and slow speech against controlled reference audio."""

    report = ReferencePacingReport.read(report_path)
    policy = ReferencePacingAcceptancePolicy(
        minimum_p05_duration_ratio=minimum_p05_duration_ratio,
        minimum_median_duration_ratio=minimum_median_duration_ratio,
        maximum_median_duration_ratio=maximum_median_duration_ratio,
        maximum_p95_duration_ratio=maximum_p95_duration_ratio,
        maximum_mean_absolute_relative_duration_error=(
            maximum_mean_absolute_relative_duration_error
        ),
        minimum_reference_rate_correlation=minimum_reference_rate_correlation,
    )
    verdict = assess_reference_pacing(report.summary, policy=policy)
    console.print_json(json.dumps(verdict.model_dump(mode="json")))
    if not verdict.passed and not report_only:
        raise typer.Exit(1)


def _repository_root() -> Path:
    root = Path(__file__).resolve().parents[2]
    if not (root / "uv.lock").is_file():
        raise RuntimeError(f"Cannot locate repository uv.lock from {__file__}")
    return root


def _default_run_directory(experiment_name: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return DEFAULT_DATA_ROOT / "runs" / f"{experiment_name}-{timestamp}"
