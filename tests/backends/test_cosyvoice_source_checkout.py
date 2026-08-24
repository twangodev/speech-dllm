import subprocess
from pathlib import Path

import pytest

from speech_dllm.backends.cosyvoice3.source_checkout import (
    CosyVoiceSourceCheckout,
    UpstreamRevisionMismatch,
)


def test_missing_checkout_is_rejected(tmp_path: Path) -> None:
    checkout = CosyVoiceSourceCheckout(tmp_path / "missing", "revision")

    with pytest.raises((FileNotFoundError, subprocess.CalledProcessError)):
        checkout.qualify()


def test_revision_mismatch_has_domain_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkout = CosyVoiceSourceCheckout(tmp_path, "expected")
    monkeypatch.setattr(CosyVoiceSourceCheckout, "_git", lambda self, *arguments: "actual")

    with pytest.raises(UpstreamRevisionMismatch, match="expected"):
        checkout.qualify()
