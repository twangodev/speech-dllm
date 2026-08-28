from __future__ import annotations

from fractions import Fraction

import pytest
import torch

from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CodebookRole,
    CodebookSpec,
    GeneratedSpeechTokenLattice,
    SpeechTokenLayout,
)
from speech_dllm.sampling import (
    IdenticalFrameSpan,
    MaximalIdenticalFrameRunDetector,
)


def test_detector_finds_ordered_maximal_runs_and_selects_complete_frames() -> None:
    lattice = _lattice(
        [[[1], [1], [1], [2], [3], [3], [3], [3], [4]]],
        [[True] * 9],
    )

    plan = MaximalIdenticalFrameRunDetector(minimum_run_frames=3).detect(
        GeneratedSpeechTokenLattice(lattice)
    )

    assert plan.spans == (
        IdenticalFrameSpan(0, 0, 3),
        IdenticalFrameSpan(0, 4, 8),
    )
    assert plan.frame_positions.tolist() == [
        [True, True, True, False, True, True, True, True, False]
    ]
    assert plan.token_positions.values.tolist() == plan.frame_positions.unsqueeze(-1).tolist()
    assert plan.remasked_frame_counts.tolist() == [7]
    assert plan.remasked_token_counts.tolist() == [7]


def test_detector_preserves_an_anchor_at_the_start_of_each_repeat_run() -> None:
    lattice = _lattice(
        [[[1], [1], [1], [2], [3], [3], [3], [3], [4]]],
        [[True] * 9],
    )

    plan = MaximalIdenticalFrameRunDetector(
        minimum_run_frames=3,
        preserved_prefix_frames=1,
    ).detect(lattice)

    assert plan.spans == (
        IdenticalFrameSpan(0, 0, 3),
        IdenticalFrameSpan(0, 4, 8),
    )
    assert plan.preserved_prefix_frames == 1
    assert plan.frame_positions.tolist() == [
        [False, True, True, False, False, True, True, True, False]
    ]
    assert plan.remasked_frame_counts.tolist() == [5]


def test_detector_requires_equality_across_every_codebook() -> None:
    tokens = torch.ones((1, 5, 16), dtype=torch.int64)
    tokens[:, 3, 7] = 2
    lattice = _lattice_tensor(tokens, torch.ones((1, 5), dtype=torch.bool))

    plan = MaximalIdenticalFrameRunDetector().detect(lattice)

    assert plan.spans == (IdenticalFrameSpan(0, 0, 3),)
    assert torch.all(plan.token_positions.values[:, :3])
    assert not torch.any(plan.token_positions.values[:, 3:])


def test_invalid_frames_break_runs_and_padding_is_never_selected() -> None:
    lattice = _lattice(
        [[[4], [4], [4], [4], [4], [4], [4]]],
        [[True, True, False, True, True, True, False]],
    )

    plan = MaximalIdenticalFrameRunDetector().detect(lattice)

    assert plan.spans == (IdenticalFrameSpan(0, 3, 6),)
    assert plan.frame_positions.tolist() == [[False, False, False, True, True, True, False]]


def test_detector_handles_batches_without_mutating_candidate_tokens() -> None:
    lattice = _lattice(
        [
            [[1], [2], [3], [4]],
            [[5], [5], [5], [6]],
        ],
        [[True] * 4, [True] * 4],
    )
    original_tokens = lattice.tokens.clone()

    plan = MaximalIdenticalFrameRunDetector().detect(lattice)

    assert plan.spans == (IdenticalFrameSpan(1, 0, 3),)
    assert plan.remasked_frame_counts.tolist() == [0, 3]
    assert torch.equal(lattice.tokens, original_tokens)


@pytest.mark.parametrize("minimum_run_frames", (True, 1, 1.5))
def test_detector_requires_an_integer_run_of_at_least_two(
    minimum_run_frames: object,
) -> None:
    error_type = TypeError if isinstance(minimum_run_frames, (bool, float)) else ValueError
    with pytest.raises(error_type):
        MaximalIdenticalFrameRunDetector(minimum_run_frames)  # type: ignore[arg-type]


@pytest.mark.parametrize("preserved_prefix_frames", (True, -1, 3, 1.5))
def test_detector_requires_a_bounded_integer_preserved_prefix(
    preserved_prefix_frames: object,
) -> None:
    error_type = TypeError if isinstance(preserved_prefix_frames, (bool, float)) else ValueError
    with pytest.raises(error_type):
        MaximalIdenticalFrameRunDetector(
            minimum_run_frames=3,
            preserved_prefix_frames=preserved_prefix_frames,  # type: ignore[arg-type]
        )


def _lattice(
    tokens: list[list[list[int]]],
    valid_positions: list[list[bool]],
) -> CleanSpeechTokenLattice:
    return _lattice_tensor(
        torch.tensor(tokens, dtype=torch.int64),
        torch.tensor(valid_positions, dtype=torch.bool),
    )


def _lattice_tensor(tokens: torch.Tensor, valid_positions: torch.Tensor) -> CleanSpeechTokenLattice:
    codebooks = tuple(
        CodebookSpec(
            name=f"codebook-{index}",
            role=CodebookRole.SEMANTIC if index == 0 else CodebookRole.ACOUSTIC,
            vocabulary_size=8,
            mask_token_id=8,
        )
        for index in range(tokens.shape[2])
    )
    return CleanSpeechTokenLattice(
        tokens=tokens,
        valid_positions=valid_positions,
        layout=SpeechTokenLayout(codebooks, frame_rate_hz=Fraction(25, 1)),
    )
