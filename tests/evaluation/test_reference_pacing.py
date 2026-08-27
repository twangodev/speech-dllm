from __future__ import annotations

import json
import wave
from pathlib import Path

from speech_dllm.evaluation import (
    SpeechEvaluationManifest,
    SpeechEvaluationRecord,
    score_reference_pacing,
)


def _write_silence(path: Path, duration_seconds: float) -> None:
    sample_rate = 8_000
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(b"\0\0" * int(duration_seconds * sample_rate))


def test_reference_pacing_scores_prompt_and_target_rate_fidelity(tmp_path: Path) -> None:
    manifest_rows: list[str] = []
    durations = ((1.0, 2.0, 2.0, "aaaa"), (1.0, 1.0, 1.0, "aaaaaaaa"))
    for index, (prompt_duration, reference_duration, _, prompt_text) in enumerate(
        durations,
        start=1,
    ):
        case_id = f"case-{index}"
        prompt = tmp_path / f"{case_id}-prompt.wav"
        reference = tmp_path / f"{case_id}-reference.wav"
        _write_silence(prompt, prompt_duration)
        _write_silence(reference, reference_duration)
        manifest_rows.append(
            json.dumps(
                {
                    "case_id": case_id,
                    "prompt_audio_path": str(prompt),
                    "prompt_text": prompt_text,
                    "reference_audio_path": str(reference),
                    "target_text": "abcdefgh",
                }
            )
        )
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")
    manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)
    run_directory = tmp_path / "run"
    records_directory = run_directory / "records"
    records_directory.mkdir(parents=True)
    for case, (_, _, generated_duration, _) in zip(
        manifest.cases,
        durations,
        strict=True,
    ):
        audio_path = run_directory / f"{case.case_id}.wav"
        artifact_path = run_directory / f"{case.case_id}.artifact.json"
        audio_path.write_bytes(b"generated")
        artifact_path.write_text("{}", encoding="utf-8")
        record = SpeechEvaluationRecord(
            sample_id=f"{case.case_id}--seed-7",
            case_id=case.case_id,
            seed=7,
            manifest_digest=manifest.digest,
            recipe_digest="recipe",
            checkpoint_digest="checkpoint",
            target_text=case.target_text,
            hypothesis=case.target_text,
            audio_path=audio_path,
            artifact_path=artifact_path,
            substitutions=0,
            deletions=0,
            insertions=0,
            reference_word_count=1,
            word_error_rate=0,
            audio_duration_seconds=generated_duration,
            target_words_per_second=1 / generated_duration,
            target_characters_per_second=8 / generated_duration,
            end_to_end_rtf=0.1,
        )
        record.write(records_directory / f"{record.sample_id}.json")

    report = score_reference_pacing(run_directory, manifest_path, generation_seed=7)

    assert report.summary.reference_sample_count == 2
    assert report.summary.mean_absolute_relative_duration_error == 0
    assert report.summary.p50_generated_to_reference_duration_ratio == 1
    assert report.summary.prompt_generation_rate_correlation == 1
    assert report.summary.prompt_reference_rate_correlation == 1
    assert report.summary.reference_generation_rate_correlation == 1
    assert (run_directory / "reference-pacing-seed-7.json").is_file()
