from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from speech_dllm.runtime.disk_guard import DiskSpaceError, DiskSpacePolicy


def test_disk_policy_uses_larger_of_absolute_and_fractional_reserve(tmp_path: Path) -> None:
    policy = DiskSpacePolicy(minimum_free_bytes=100, minimum_free_fraction=0.10)

    snapshot = policy.inspect(
        tmp_path / "future" / "artifact",
        planned_write_bytes=50,
        usage_reader=lambda _: shutil.disk_usage(tmp_path).__class__(2_000, 1_600, 400),
    )

    assert snapshot.path == tmp_path
    assert snapshot.required_free_bytes == 200
    assert snapshot.free_after_write_bytes == 350
    assert snapshot.has_capacity


def test_disk_policy_blocks_write_that_consumes_reserve(tmp_path: Path) -> None:
    policy = DiskSpacePolicy(minimum_free_bytes=300, minimum_free_fraction=0.10)

    with pytest.raises(DiskSpaceError, match="write blocked"):
        policy.require_capacity(
            tmp_path,
            planned_write_bytes=150,
            usage_reader=lambda _: shutil.disk_usage(tmp_path).__class__(2_000, 1_600, 400),
        )
