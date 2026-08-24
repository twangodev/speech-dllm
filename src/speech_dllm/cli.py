from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table

from speech_dllm import __version__
from speech_dllm.backends.cosyvoice3 import run_cosyvoice3_training
from speech_dllm.backends.recipe_validation import RegisteredBackendRecipeValidator
from speech_dllm.backends.synthetic import run_synthetic_experiment
from speech_dllm.data.speech_manifest import CorpusManifest
from speech_dllm.experiments.recipe_loading import load_recipe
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

app = typer.Typer(
    name="speech-dllm",
    help="Train and evaluate diffusion language models over discrete speech tokens.",
    no_args_is_help=True,
)
recipe_app = typer.Typer(help="Resolve and inspect typed experiment recipes.")
manifest_app = typer.Typer(help="Validate canonical speech-corpus manifests.")
app.add_typer(recipe_app, name="recipe")
app.add_typer(manifest_app, name="manifest")

console = Console()
DEFAULT_DATA_ROOT = Path("/home/jding/speech-dllm-data")
DEFAULT_COSYVOICE_ROOT = DEFAULT_DATA_ROOT / "upstreams" / "CosyVoice"
COSYVOICE_REVISION = "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc"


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
    manifest = CorpusManifest.from_parquet(path)
    summary = {
        "records": len(manifest),
        "sha256": manifest.digest,
        "path": str(path.resolve()),
    }
    console.print_json(json.dumps(summary))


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
        Path | None,
        typer.Option(help="Local pinned upstream model directory."),
    ] = None,
    token_cache_directory: Annotated[
        Path | None,
        typer.Option(help="Exact immutable token-cache directory, not its catalog root."),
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
        if model_directory is None or token_cache_directory is None:
            raise typer.BadParameter(
                "CosyVoice training requires --model-directory and --token-cache-directory",
                param_hint="recipe_path",
            )
        result = run_cosyvoice3_training(
            resolved,
            run_directory=selected_run_directory,
            repository_root=_repository_root(),
            source_directory=source_directory,
            model_directory=model_directory,
            token_cache_directory=token_cache_directory,
            max_steps=max_steps,
        )
        console.print(f"completed [bold]{result.final_state.global_step}[/] updates")
        console.print(f"run directory: {result.run_directory.resolve()}")
        return

    raise typer.BadParameter(
        f"backend {resolved.recipe.backend.name!r} is planned but has no training adapter",
        param_hint="recipe_path",
    )


def _repository_root() -> Path:
    root = Path(__file__).resolve().parents[2]
    if not (root / "uv.lock").is_file():
        raise RuntimeError(f"Cannot locate repository uv.lock from {__file__}")
    return root


def _default_run_directory(experiment_name: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return DEFAULT_DATA_ROOT / "runs" / f"{experiment_name}-{timestamp}"
