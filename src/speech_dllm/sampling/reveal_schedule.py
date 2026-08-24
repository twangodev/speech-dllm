"""Schedules that determine how quickly unknown speech tokens become fixed."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi
from typing import Protocol


class RevealSchedule(Protocol):
    """Return the cumulative fraction revealed after a completed iteration."""

    def revealed_fraction(self, completed_steps: int, total_steps: int) -> float: ...


@dataclass(frozen=True, slots=True)
class LinearRevealSchedule:
    def revealed_fraction(self, completed_steps: int, total_steps: int) -> float:
        progress = _validated_progress(completed_steps, total_steps)
        return progress


@dataclass(frozen=True, slots=True)
class CosineRevealSchedule:
    """Defer more token decisions than a linear schedule early in sampling."""

    def revealed_fraction(self, completed_steps: int, total_steps: int) -> float:
        progress = _validated_progress(completed_steps, total_steps)
        return 1 - cos(progress * pi / 2)


@dataclass(frozen=True, slots=True)
class TimeShiftedRevealSchedule:
    """Rational time shift used by DELTA-TTS to defer difficult positions."""

    shift: float = 0.3

    def __post_init__(self) -> None:
        if self.shift <= 0:
            raise ValueError("shift must be positive")

    def revealed_fraction(self, completed_steps: int, total_steps: int) -> float:
        progress = _validated_progress(completed_steps, total_steps)
        if completed_steps == total_steps:
            return 1.0
        return (self.shift * progress) / (1 + (self.shift - 1) * progress)


def _validated_progress(completed_steps: int, total_steps: int) -> float:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if not 0 <= completed_steps <= total_steps:
        raise ValueError("completed_steps must lie in [0, total_steps]")
    return completed_steps / total_steps
