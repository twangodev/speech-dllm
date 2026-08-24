"""Qualification of a Hugging Face local-dir snapshot at an exact revision."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from speech_dllm.experiments.provenance import sha256_file

COSYVOICE3_RUNTIME_FILES = (
    "cosyvoice3.yaml",
    "campplus.onnx",
    "speech_tokenizer_v3.onnx",
    "speech_tokenizer_v3.batch.onnx",
    "llm.pt",
    "flow.pt",
    "hift.pt",
    "CosyVoice-BlankEN/config.json",
    "CosyVoice-BlankEN/model.safetensors",
    "CosyVoice-BlankEN/tokenizer_config.json",
    "CosyVoice-BlankEN/merges.txt",
    "CosyVoice-BlankEN/vocab.json",
)


class ModelSnapshotQualificationError(RuntimeError):
    """The local model is partial or does not attest the requested revision."""


@dataclass(frozen=True, slots=True)
class CosyVoice3ModelSnapshot:
    root: Path
    expected_revision: str

    def qualify(self) -> None:
        if not self.root.is_dir():
            raise ModelSnapshotQualificationError(
                f"CosyVoice3 model snapshot is missing: {self.root}"
            )
        failures: list[str] = []
        for relative_name in COSYVOICE3_RUNTIME_FILES:
            artifact = self.root / relative_name
            if not artifact.is_file() or artifact.stat().st_size == 0:
                failures.append(f"missing artifact {relative_name}")
                continue
            metadata = (
                self.root / ".cache" / "huggingface" / "download" / f"{relative_name}.metadata"
            )
            try:
                recorded_revision = metadata.read_text(encoding="utf-8").splitlines()[0]
            except (FileNotFoundError, IndexError):
                failures.append(f"missing Hugging Face revision metadata for {relative_name}")
                continue
            if recorded_revision != self.expected_revision:
                failures.append(
                    f"{relative_name} records revision {recorded_revision}, "
                    f"expected {self.expected_revision}"
                )
        if failures:
            details = "\n".join(f"- {failure}" for failure in failures)
            raise ModelSnapshotQualificationError(
                f"CosyVoice3 model snapshot failed qualification:\n{details}"
            )

    def file_sha256(self, relative_name: str) -> str:
        path = self.root / relative_name
        if not path.is_file():
            raise FileNotFoundError(f"CosyVoice3 snapshot artifact is missing: {path}")
        return sha256_file(path)


def parse_hugging_face_checkpoint(reference: str) -> tuple[str, str]:
    repository_id, separator, revision = reference.rpartition("@")
    if not separator or not repository_id or not revision:
        raise ValueError(
            "backend.checkpoint must use an immutable Hugging Face 'repository@revision' reference"
        )
    return repository_id, revision
