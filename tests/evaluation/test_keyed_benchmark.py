from __future__ import annotations

import json
from pathlib import Path

import pytest

from speech_dllm.evaluation import KeyedSpeechBenchmark, KeyedSpeechEvaluationSet


def _write_keyed(path: Path, records: tuple[tuple[str, str], ...]) -> None:
    path.write_text("".join(f"{key} {value}\n" for key, value in records), encoding="utf-8")


def test_keyed_benchmark_materializes_cv3_continuation_with_references(
    tmp_path: Path,
) -> None:
    data_directory = tmp_path / "data" / "subjective_continue" / "speed"
    waveform_directory = data_directory / "waveform"
    waveform_directory.mkdir(parents=True)
    prompt = waveform_directory / "prompt.wav"
    reference = waveform_directory / "groundtruth.wav"
    prompt.write_bytes(b"prompt")
    reference.write_bytes(b"reference")
    _write_keyed(data_directory / "text", (("en_1", "Target continuation."),))
    _write_keyed(data_directory / "prompt_text", (("en_1", "Prompt opening."),))
    _write_keyed(
        data_directory / "prompt_wav.scp",
        (("en_1", "data/subjective_continue/speed/waveform/prompt.wav"),),
    )
    _write_keyed(
        data_directory / "gt_wav.scp",
        (("en_1", "data/subjective_continue/speed/waveform/groundtruth.wav"),),
    )
    output = tmp_path / "manifests" / "cv3-speed.jsonl"

    materialization = KeyedSpeechEvaluationSet(
        data_directory,
        benchmark=KeyedSpeechBenchmark.CV3_EVAL,
        language="en",
        expected_case_count=1,
    ).materialize(output)

    case = materialization.manifest.cases[0]
    assert case.prompt_audio_path == prompt.resolve()
    assert case.reference_audio_path == reference.resolve()
    assert case.language == "en"
    assert materialization.prompt_audio_count == 1
    assert materialization.reference_audio_count == 1
    provenance = json.loads(materialization.provenance_path.read_text(encoding="utf-8"))
    assert provenance["source_revision"] == KeyedSpeechBenchmark.CV3_EVAL.revision


def test_keyed_benchmark_supports_ztts_without_target_references(tmp_path: Path) -> None:
    data_directory = tmp_path / "zero_shot" / "en"
    waveform_directory = data_directory / "waveform"
    waveform_directory.mkdir(parents=True)
    prompt = waveform_directory / "prompt.wav"
    prompt.write_bytes(b"prompt")
    _write_keyed(data_directory / "text", (("uttid_1", "Target."),))
    _write_keyed(data_directory / "prompt_text", (("uttid_1", "Prompt."),))
    _write_keyed(data_directory / "prompt_wav.scp", (("uttid_1", "waveform/prompt.wav"),))

    cases = KeyedSpeechEvaluationSet(
        data_directory,
        benchmark=KeyedSpeechBenchmark.ZTTS1_EVAL,
    ).cases()

    assert cases[0].prompt_audio_path == prompt.resolve()
    assert cases[0].reference_audio_path is None


def test_keyed_benchmark_filters_mixed_language_directory_by_case_prefix(
    tmp_path: Path,
) -> None:
    data_directory = tmp_path / "speed"
    data_directory.mkdir()
    en_prompt = data_directory / "en.wav"
    zh_prompt = data_directory / "zh.wav"
    en_prompt.write_bytes(b"english")
    zh_prompt.write_bytes(b"chinese")
    _write_keyed(
        data_directory / "text",
        (("en_1", "English target."), ("zh_1", "Chinese target.")),
    )
    _write_keyed(
        data_directory / "prompt_text",
        (("en_1", "English prompt."), ("zh_1", "Chinese prompt.")),
    )
    _write_keyed(
        data_directory / "prompt_wav.scp",
        (("en_1", "en.wav"), ("zh_1", "zh.wav")),
    )

    cases = KeyedSpeechEvaluationSet(
        data_directory,
        benchmark=KeyedSpeechBenchmark.CV3_EVAL,
        language="en",
        case_id_prefix="en_",
        expected_case_count=1,
    ).cases()

    assert [case.case_id for case in cases] == ["en_1"]


def test_keyed_benchmark_rejects_mismatched_keys(tmp_path: Path) -> None:
    data_directory = tmp_path / "data"
    data_directory.mkdir()
    _write_keyed(data_directory / "text", (("case-1", "Target."),))
    _write_keyed(data_directory / "prompt_text", (("case-2", "Prompt."),))
    _write_keyed(data_directory / "prompt_wav.scp", (("case-1", "prompt.wav"),))

    with pytest.raises(ValueError, match="prompt_texts keys do not match"):
        KeyedSpeechEvaluationSet(
            data_directory,
            benchmark=KeyedSpeechBenchmark.CV3_EVAL,
        ).cases()
