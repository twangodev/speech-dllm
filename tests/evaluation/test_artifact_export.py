from __future__ import annotations

import json
from pathlib import Path

from speech_dllm.evaluation import (
    ReferenceAudioSource,
    SpeechEvaluationManifest,
    SpeechEvaluationRecord,
    export_benchmark_audio,
    export_blinded_listening_test,
)


def _write_manifest(tmp_path: Path, case_ids: tuple[str, ...]) -> Path:
    rows: list[str] = []
    for case_id in case_ids:
        prompt = tmp_path / f"{case_id}-prompt.wav"
        reference = tmp_path / f"{case_id}-reference.wav"
        prompt.write_bytes(f"{case_id}-prompt".encode())
        reference.write_bytes(f"{case_id}-reference".encode())
        rows.append(
            json.dumps(
                {
                    "case_id": case_id,
                    "prompt_audio_path": str(prompt),
                    "prompt_text": "Prompt.",
                    "reference_audio_path": str(reference),
                    "target_text": f"Target for {case_id}.",
                }
            )
        )
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return manifest_path


def _write_run(
    root: Path,
    manifest: SpeechEvaluationManifest,
    *,
    seed: int,
    audio_prefix: str,
) -> None:
    records_directory = root / "records"
    records_directory.mkdir(parents=True)
    for case in manifest.cases:
        sample_id = f"{case.case_id}--seed-{seed}"
        audio_path = root / f"{sample_id}.wav"
        artifact_path = root / f"{sample_id}.artifact.json"
        audio_path.write_bytes(f"{audio_prefix}-{case.case_id}".encode())
        artifact_path.write_text("{}", encoding="utf-8")
        SpeechEvaluationRecord(
            sample_id=sample_id,
            case_id=case.case_id,
            seed=seed,
            manifest_digest=manifest.digest,
            recipe_digest="recipe",
            checkpoint_digest=audio_prefix,
            target_text=case.target_text,
            hypothesis=case.target_text,
            audio_path=audio_path,
            artifact_path=artifact_path,
            substitutions=0,
            deletions=0,
            insertions=0,
            reference_word_count=3,
            word_error_rate=0,
            end_to_end_rtf=0.1,
        ).write(records_directory / f"{sample_id}.json")


def test_benchmark_audio_export_materializes_ttsds_directories(tmp_path: Path) -> None:
    manifest_path = _write_manifest(tmp_path, ("case-a", "case-b"))
    manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)
    run_directory = tmp_path / "run"
    _write_run(run_directory, manifest, seed=7, audio_prefix="candidate")

    export = export_benchmark_audio(
        run_directory,
        manifest_path,
        tmp_path / "prosody-export",
        generation_seed=7,
        reference_source=ReferenceAudioSource.TARGET,
    )

    assert export.sample_count == 2
    assert len(tuple(export.synthesized_directory.glob("*.wav"))) == 2
    assert len(tuple(export.reference_directory.glob("*.wav"))) == 2
    assert len(export.wav_scp_path.read_text(encoding="utf-8").splitlines()) == 2


def test_blinded_listening_export_hides_system_orientation(tmp_path: Path) -> None:
    manifest_path = _write_manifest(tmp_path, ("case-a", "case-b"))
    manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)
    candidate = tmp_path / "candidate"
    baseline = tmp_path / "baseline"
    _write_run(candidate, manifest, seed=7, audio_prefix="candidate-system")
    _write_run(baseline, manifest, seed=7, audio_prefix="baseline-system")

    export = export_blinded_listening_test(
        candidate,
        baseline,
        tmp_path / "listening-test",
        candidate_label="delta",
        baseline_label="cosyvoice-ar",
        generation_seed=7,
        randomization_seed=42,
    )

    public_tasks = export.tasks_path.read_text(encoding="utf-8")
    answer_key = export.answer_key_path.read_text(encoding="utf-8")
    assert export.task_count == 2
    assert "delta" not in public_tasks
    assert "cosyvoice-ar" not in public_tasks
    assert "delta" in answer_key
    assert "cosyvoice-ar" in answer_key
    assert "pacing" in export.interface_path.read_text(encoding="utf-8")
