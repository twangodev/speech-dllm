"""Sparse hard-negative mining for locally collapsed token predictions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from speech_dllm.domain.denoising import CleanTokenDistribution
from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice
from speech_dllm.domain.token_position_mask import TokenPositionMask


@dataclass(frozen=True, slots=True)
class PredictedTokenRunSelection:
    """Wrong repeated predictions selected for a contrastive hard negative."""

    positions: TokenPositionMask
    negative_token_ids: Tensor

    def __post_init__(self) -> None:
        if self.negative_token_ids.dtype is not torch.int64:
            raise TypeError("negative token IDs must use torch.int64")
        if self.negative_token_ids.shape != self.positions.shape:
            raise ValueError("negative token IDs must match selected positions")
        if self.negative_token_ids.device != self.positions.values.device:
            raise ValueError("negative token IDs and selected positions must share a device")


def select_wrong_predicted_token_runs(
    prediction: CleanTokenDistribution,
    target: CleanSpeechTokenLattice,
    prediction_positions: TokenPositionMask,
    *,
    minimum_run_length: int,
) -> PredictedTokenRunSelection:
    """Select wrong semantic argmax runs ending at masked prediction positions."""

    if (
        isinstance(minimum_run_length, bool)
        or not isinstance(minimum_run_length, int)
        or minimum_run_length < 2
    ):
        raise ValueError("minimum_run_length must be an integer of at least two")
    if prediction.layout != target.layout:
        raise ValueError("prediction and target layouts must match")
    if prediction_positions.shape != target.tokens.shape:
        raise ValueError("prediction positions must match target tokens")
    if prediction_positions.values.device != target.tokens.device:
        raise ValueError("prediction positions and target tokens must share a device")
    if prediction.batch_size != target.batch_size:
        raise ValueError("prediction and target batch sizes must match")
    if prediction.maximum_frame_count != target.maximum_frame_count:
        raise ValueError("prediction and target frame counts must match")
    if any(logits.device != target.tokens.device for logits in prediction.logits):
        raise ValueError("prediction logits and target tokens must share a device")

    predicted_token_ids = torch.stack(
        tuple(logits.detach().argmax(dim=-1) for logits in prediction.logits),
        dim=-1,
    )
    selected_runs = torch.zeros_like(prediction_positions.values)
    semantic_indices = target.layout.semantic_codebook_indices
    if not semantic_indices:
        raise ValueError("predicted-run objectives require a semantic codebook")

    valid_selected = prediction_positions.values & target.valid_token_positions.values
    for codebook_index in semantic_indices:
        predicted = predicted_token_ids[..., codebook_index]
        run_end = valid_selected[..., codebook_index].clone()
        for offset in range(1, minimum_run_length):
            matches_prior = torch.zeros_like(run_end)
            matches_prior[:, offset:] = valid_selected[:, :-offset, codebook_index] & (
                predicted[:, offset:] == predicted[:, :-offset]
            )
            run_end &= matches_prior
        selected_runs[..., codebook_index] = run_end & (
            predicted != target.tokens[..., codebook_index]
        )

    return PredictedTokenRunSelection(
        positions=TokenPositionMask(selected_runs),
        negative_token_ids=predicted_token_ids,
    )
