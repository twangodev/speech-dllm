from __future__ import annotations

from pathlib import Path

import pytest

from speech_dllm.backends.cosyvoice3.model_snapshot import (
    COSYVOICE3_RUNTIME_FILES,
    CosyVoice3ModelSnapshot,
    ModelSnapshotQualificationError,
    parse_hugging_face_checkpoint,
)


def test_model_snapshot_requires_every_file_at_the_exact_revision(tmp_path: Path) -> None:
    revision = "a" * 40
    snapshot = CosyVoice3ModelSnapshot(tmp_path, revision)
    for relative_name in COSYVOICE3_RUNTIME_FILES:
        artifact = tmp_path / relative_name
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(relative_name.encode())
        metadata = tmp_path / ".cache" / "huggingface" / "download" / f"{relative_name}.metadata"
        metadata.parent.mkdir(parents=True, exist_ok=True)
        metadata.write_text(f"{revision}\netag\n", encoding="utf-8")

    snapshot.qualify()

    assert snapshot.file_sha256("llm.pt")


def test_model_snapshot_reports_partial_and_mixed_revisions(tmp_path: Path) -> None:
    relative_name = COSYVOICE3_RUNTIME_FILES[0]
    artifact = tmp_path / relative_name
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("artifact", encoding="utf-8")
    metadata = tmp_path / ".cache" / "huggingface" / "download" / f"{relative_name}.metadata"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(f"{'b' * 40}\n", encoding="utf-8")

    with pytest.raises(ModelSnapshotQualificationError, match="failed qualification"):
        CosyVoice3ModelSnapshot(tmp_path, "a" * 40).qualify()


def test_checkpoint_reference_must_pin_a_revision() -> None:
    assert parse_hugging_face_checkpoint("owner/model@revision") == ("owner/model", "revision")
    with pytest.raises(ValueError, match="repository@revision"):
        parse_hugging_face_checkpoint("owner/model")
