"""Exports for upstream prosody scorers and blinded human comparisons."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import random
import shutil
import tempfile
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from speech_dllm.evaluation.evaluation_run import SpeechEvaluationRun
from speech_dllm.evaluation.speech_manifest import SpeechEvaluationManifest


class ReferenceAudioSource(str, Enum):
    PROMPT = "prompt"
    TARGET = "target"


class BenchmarkAudioExport(BaseModel):
    """TTSDS2-compatible synthesized and real-speech directories."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    output_directory: Path
    synthesized_directory: Path
    reference_directory: Path
    wav_scp_path: Path
    reference_wav_scp_path: Path
    manifest_digest: str = Field(min_length=1)
    generation_seed: int = Field(ge=0)
    sample_count: int = Field(gt=0)
    reference_source: ReferenceAudioSource


class BlindedListeningTestExport(BaseModel):
    """Neutral audio names, public tasks, and a private orientation key."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    output_directory: Path
    tasks_path: Path
    answer_key_path: Path
    interface_path: Path
    task_count: int = Field(gt=0)
    generation_seed: int = Field(ge=0)
    randomization_seed: int = Field(ge=0)


def export_benchmark_audio(
    evaluation_directory: str | Path,
    manifest_path: str | Path,
    output_directory: str | Path,
    *,
    generation_seed: int | None = None,
    reference_source: ReferenceAudioSource = ReferenceAudioSource.PROMPT,
) -> BenchmarkAudioExport:
    """Export one generation seed as the directory contract used by TTSDS2."""

    run = SpeechEvaluationRun.load(evaluation_directory)
    manifest = SpeechEvaluationManifest.from_jsonl(manifest_path)
    if run.manifest_digest != manifest.digest:
        raise ValueError("evaluation records and benchmark manifest digests do not match")
    records = run.records_for_seed(generation_seed)
    cases = {case.case_id: case for case in manifest.cases}
    if {record.case_id for record in records} != cases.keys():
        raise ValueError("evaluation records do not cover every benchmark manifest case")

    destination = Path(output_directory).expanduser().resolve()
    synthesized_directory = destination / "wavs"
    reference_directory = destination / "reference_wavs"
    synthesized_directory.mkdir(parents=True, exist_ok=True)
    reference_directory.mkdir(parents=True, exist_ok=True)
    synthesized_scp: list[str] = []
    reference_scp: list[str] = []
    for record in records:
        case = cases[record.case_id]
        reference_path = (
            case.prompt_audio_path
            if reference_source is ReferenceAudioSource.PROMPT
            else case.reference_audio_path
        )
        if reference_path is None:
            raise ValueError(
                f"target reference audio is unavailable for benchmark case {case.case_id!r}"
            )
        synthesized_path = synthesized_directory / f"{case.case_id}.wav"
        exported_reference_path = reference_directory / f"{case.case_id}.wav"
        _link_or_copy_immutable(record.audio_path, synthesized_path)
        _link_or_copy_immutable(reference_path, exported_reference_path)
        synthesized_scp.append(f"{case.case_id} {synthesized_path}\n")
        reference_scp.append(f"{case.case_id} {exported_reference_path}\n")

    wav_scp_path = destination / "wav.scp"
    reference_wav_scp_path = destination / "reference_wav.scp"
    _write_if_absent_or_identical(wav_scp_path, "".join(synthesized_scp))
    _write_if_absent_or_identical(reference_wav_scp_path, "".join(reference_scp))
    selected_seed = records[0].seed
    export = BenchmarkAudioExport(
        output_directory=destination,
        synthesized_directory=synthesized_directory,
        reference_directory=reference_directory,
        wav_scp_path=wav_scp_path,
        reference_wav_scp_path=reference_wav_scp_path,
        manifest_digest=manifest.digest,
        generation_seed=selected_seed,
        sample_count=len(records),
        reference_source=reference_source,
    )
    _write_if_absent_or_identical(
        destination / "export.json",
        json.dumps(export.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
    )
    return export


def export_blinded_listening_test(
    candidate_directory: str | Path,
    baseline_directory: str | Path,
    output_directory: str | Path,
    *,
    candidate_label: str,
    baseline_label: str,
    generation_seed: int | None = None,
    randomization_seed: int = 1986,
    maximum_cases: int | None = None,
) -> BlindedListeningTestExport:
    """Create a deterministic matched A/B test without public system identities."""

    if not candidate_label.strip() or not baseline_label.strip():
        raise ValueError("candidate and baseline labels cannot be blank")
    if candidate_label == baseline_label:
        raise ValueError("candidate and baseline labels must differ")
    if maximum_cases is not None and maximum_cases <= 0:
        raise ValueError("maximum_cases must be positive")
    candidate_run = SpeechEvaluationRun.load(candidate_directory)
    baseline_run = SpeechEvaluationRun.load(baseline_directory)
    if candidate_run.manifest_digest != baseline_run.manifest_digest:
        raise ValueError("candidate and baseline do not share an evaluation manifest")
    candidate_records = candidate_run.records_for_seed(generation_seed)
    selected_seed = candidate_records[0].seed
    baseline_records = baseline_run.records_for_seed(selected_seed)
    candidate_by_case = {record.case_id: record for record in candidate_records}
    baseline_by_case = {record.case_id: record for record in baseline_records}
    if candidate_by_case.keys() != baseline_by_case.keys():
        raise ValueError("candidate and baseline do not contain identical cases")
    for case_id in candidate_by_case:
        if candidate_by_case[case_id].target_text != baseline_by_case[case_id].target_text:
            raise ValueError(f"candidate and baseline target text differs for {case_id!r}")

    randomizer = random.Random(randomization_seed)
    case_ids = sorted(candidate_by_case)
    randomizer.shuffle(case_ids)
    if maximum_cases is not None:
        case_ids = case_ids[:maximum_cases]
    destination = Path(output_directory).expanduser().resolve()
    audio_directory = destination / "audio"
    audio_directory.mkdir(parents=True, exist_ok=True)
    public_tasks: list[dict[str, object]] = []
    answer_key: list[dict[str, object]] = []
    for index, case_id in enumerate(case_ids, start=1):
        task_id = f"task-{index:04d}"
        candidate_record = candidate_by_case[case_id]
        baseline_record = baseline_by_case[case_id]
        candidate_is_a = bool(randomizer.getrandbits(1))
        record_a, record_b = (
            (candidate_record, baseline_record)
            if candidate_is_a
            else (baseline_record, candidate_record)
        )
        label_a, label_b = (
            (candidate_label, baseline_label)
            if candidate_is_a
            else (baseline_label, candidate_label)
        )
        audio_a = audio_directory / f"{task_id}-a.wav"
        audio_b = audio_directory / f"{task_id}-b.wav"
        _link_or_copy_immutable(record_a.audio_path, audio_a)
        _link_or_copy_immutable(record_b.audio_path, audio_b)
        public_tasks.append(
            {
                "audio_a": audio_a.relative_to(destination).as_posix(),
                "audio_b": audio_b.relative_to(destination).as_posix(),
                "dimensions": ["overall", "pacing", "naturalness", "prosody"],
                "target_text": candidate_record.target_text,
                "task_id": task_id,
            }
        )
        answer_key.append(
            {
                "case_id": case_id,
                "generation_seed": selected_seed,
                "sample_a": record_a.sample_id,
                "sample_b": record_b.sample_id,
                "system_a": label_a,
                "system_b": label_b,
                "task_id": task_id,
            }
        )

    tasks_path = destination / "tasks.jsonl"
    answer_key_path = destination / "answer-key.jsonl"
    interface_path = destination / "index.html"
    _write_if_absent_or_identical(tasks_path, _json_lines(public_tasks))
    _write_if_absent_or_identical(answer_key_path, _json_lines(answer_key))
    _write_if_absent_or_identical(interface_path, _listening_test_html(public_tasks))
    export = BlindedListeningTestExport(
        output_directory=destination,
        tasks_path=tasks_path,
        answer_key_path=answer_key_path,
        interface_path=interface_path,
        task_count=len(public_tasks),
        generation_seed=selected_seed,
        randomization_seed=randomization_seed,
    )
    _write_if_absent_or_identical(
        destination / "export.json",
        json.dumps(export.model_dump(mode="json"), sort_keys=True, indent=2) + "\n",
    )
    return export


def _link_or_copy_immutable(source: Path, destination: Path) -> None:
    resolved_source = source.expanduser().resolve()
    if not resolved_source.is_file():
        raise FileNotFoundError(f"export source audio is missing: {resolved_source}")
    if resolved_source.suffix.lower() != ".wav":
        raise ValueError(f"benchmark exports require WAV audio: {resolved_source}")
    if destination.exists():
        if _sha256_file(destination) != _sha256_file(resolved_source):
            raise FileExistsError(f"refusing to replace different export audio: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(resolved_source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(resolved_source, destination)


def _json_lines(rows: list[dict[str, object]]) -> str:
    return "".join(
        f"{json.dumps(row, sort_keys=True, separators=(',', ':'), ensure_ascii=False)}\n"
        for row in rows
    )


def _listening_test_html(tasks: list[dict[str, object]]) -> str:
    encoded_tasks = json.dumps(tasks, ensure_ascii=False).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blinded TTS comparison</title>
<style>
body{{font:16px system-ui;max-width:760px;margin:40px auto;padding:0 20px}}
audio{{width:100%}}fieldset{{margin:16px 0}}button{{padding:10px 16px}}
</style>
<h1>Blinded TTS comparison</h1>
<p id="progress"></p><p id="text"></p>
<h2>A</h2><audio id="audio-a" controls></audio>
<h2>B</h2><audio id="audio-b" controls></audio>
<form id="ratings"></form><button id="next" type="button">Next</button>
<script>
const tasks={encoded_tasks};let index=0;const responses=[];
const dimensions=["overall","pacing","naturalness","prosody"];
const choices=[["A","A"],["tie","Tie"],["B","B"]];
const progress=document.querySelector("#progress"),text=document.querySelector("#text");
const ratings=document.querySelector("#ratings"),next=document.querySelector("#next");
function render(){{const task=tasks[index];progress.textContent=`${{index+1}} / ${{tasks.length}}`;
text.textContent=task.target_text;document.querySelector("#audio-a").src=task.audio_a;
document.querySelector("#audio-b").src=task.audio_b;
ratings.innerHTML=dimensions.map(d=>`<fieldset><legend>${{d}}</legend>${{
choices.map(([v,l])=>`<label><input required type="radio" name="${{d}}"
value="${{v}}"> ${{l}}</label>`).join(" ")}}</fieldset>`).join("");}}
next.onclick=()=>{{const data=new FormData(ratings);
if([...data.keys()].length!==dimensions.length){{ratings.reportValidity();return;}}
responses.push({{task_id:tasks[index].task_id,...Object.fromEntries(data)}});index++;
if(index<tasks.length){{render();return;}}
const blob=new Blob([JSON.stringify(responses,null,2)],{{type:"application/json"}});
const link=document.createElement("a");link.href=URL.createObjectURL(blob);
link.download="responses.json";link.click();next.disabled=true;}};
render();
</script>
</html>
"""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_if_absent_or_identical(path: Path, content: str) -> None:
    if path.is_file():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"refusing to replace different immutable evidence: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
