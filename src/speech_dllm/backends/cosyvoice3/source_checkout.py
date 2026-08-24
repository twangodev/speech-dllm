from __future__ import annotations

import importlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


class UpstreamRevisionMismatch(RuntimeError):
    """The local upstream checkout does not match the experiment's pinned source."""


@dataclass(frozen=True)
class CosyVoiceSourceCheckout:
    root: Path
    expected_revision: str
    allow_dirty: bool = False

    def qualify(self) -> None:
        actual_revision = self._git("rev-parse", "HEAD")
        if actual_revision != self.expected_revision:
            raise UpstreamRevisionMismatch(
                f"CosyVoice checkout is {actual_revision}, expected {self.expected_revision}"
            )

        dirty_paths = self._git("status", "--short")
        if dirty_paths and not self.allow_dirty:
            raise UpstreamRevisionMismatch(
                "CosyVoice checkout has uncommitted changes; set allow_dirty only for development"
            )

        package = self.root / "cosyvoice"
        if not package.is_dir():
            raise FileNotFoundError(f"CosyVoice package not found at {package}")

    def import_package(self) -> ModuleType:
        self.qualify()
        source_root = str(self.root.resolve())
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        return importlib.import_module("cosyvoice")

    def _git(self, *arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments],
            cwd=self.root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
