"""Detection of maximal repeated-frame spans eligible for targeted resampling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from speech_dllm.domain import CleanSpeechTokenLattice, GeneratedSpeechTokenLattice
from speech_dllm.domain.token_position_mask import TokenPositionMask


@dataclass(frozen=True, slots=True)
class IdenticalFrameSpan:
    """One maximal half-open run of identical complete-codebook frames."""

    batch_index: int
    start_frame: int
    stop_frame: int

    def __post_init__(self) -> None:
        for name, value in (
            ("batch_index", self.batch_index),
            ("start_frame", self.start_frame),
            ("stop_frame", self.stop_frame),
        ):
            _require_integer(value, name)
        if self.batch_index < 0 or self.start_frame < 0:
            raise ValueError("span indices cannot be negative")
        if self.stop_frame <= self.start_frame:
            raise ValueError("stop_frame must be greater than start_frame")

    @property
    def frame_count(self) -> int:
        return self.stop_frame - self.start_frame


@dataclass(frozen=True, slots=True)
class RepeatSpanRepairPlan:
    """Detected spans and their frame- and token-level repair selections."""

    spans: tuple[IdenticalFrameSpan, ...]
    frame_positions: Tensor
    token_positions: TokenPositionMask

    def __post_init__(self) -> None:
        if self.frame_positions.dtype is not torch.bool or self.frame_positions.ndim != 2:
            raise ValueError("frame_positions must be boolean with shape [batch, time]")
        expected_tokens = self.frame_positions.unsqueeze(-1).expand_as(self.token_positions.values)
        if not torch.equal(self.token_positions.values, expected_tokens):
            raise ValueError("token_positions must select every codebook in each repair frame")
        observed_order = tuple(
            (span.batch_index, span.start_frame, span.stop_frame) for span in self.spans
        )
        if observed_order != tuple(sorted(observed_order)):
            raise ValueError("repair spans must be ordered by batch and frame")

    @property
    def is_empty(self) -> bool:
        return not self.spans

    @property
    def remasked_frame_counts(self) -> Tensor:
        return self.frame_positions.sum(dim=1)

    @property
    def remasked_token_counts(self) -> Tensor:
        return self.token_positions.count()


@dataclass(frozen=True, slots=True)
class MaximalIdenticalFrameRunDetector:
    """Find repeated frames, treating any invalid boundary as a hard span break."""

    minimum_run_frames: int = 3

    def __post_init__(self) -> None:
        _require_integer(self.minimum_run_frames, "minimum_run_frames")
        if self.minimum_run_frames < 2:
            raise ValueError("minimum_run_frames must be at least two")

    def detect(
        self,
        candidate: CleanSpeechTokenLattice | GeneratedSpeechTokenLattice,
    ) -> RepeatSpanRepairPlan:
        lattice = (
            candidate.lattice if isinstance(candidate, GeneratedSpeechTokenLattice) else candidate
        )
        adjacent_valid = lattice.valid_positions[:, :-1] & lattice.valid_positions[:, 1:]
        adjacent_equal = torch.all(lattice.tokens[:, :-1] == lattice.tokens[:, 1:], dim=-1)
        equal_valid_edges = (adjacent_valid & adjacent_equal).detach().cpu().tolist()

        frame_positions = torch.zeros_like(lattice.valid_positions)
        spans: list[IdenticalFrameSpan] = []
        for batch_index, edges in enumerate(equal_valid_edges):
            for start_frame, stop_frame in _maximal_runs(edges):
                span = IdenticalFrameSpan(batch_index, start_frame, stop_frame)
                if span.frame_count < self.minimum_run_frames:
                    continue
                spans.append(span)
                frame_positions[batch_index, start_frame:stop_frame] = True

        return RepeatSpanRepairPlan(
            spans=tuple(spans),
            frame_positions=frame_positions,
            token_positions=TokenPositionMask.from_time_mask(
                frame_positions,
                lattice.layout.codebook_count,
            ),
        )


def _maximal_runs(equal_adjacent_edges: list[bool]) -> tuple[tuple[int, int], ...]:
    runs: list[tuple[int, int]] = []
    start_frame: int | None = None
    for edge_index, is_equal in enumerate(equal_adjacent_edges):
        if is_equal and start_frame is None:
            start_frame = edge_index
        elif not is_equal and start_frame is not None:
            runs.append((start_frame, edge_index + 1))
            start_frame = None
    if start_frame is not None:
        runs.append((start_frame, len(equal_adjacent_edges) + 1))
    return tuple(runs)


def _require_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
