"""Clean-token proposal policies for iterative denoising."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Generator, Tensor

from speech_dllm.domain.denoising import CleanTokenDistribution, DenoisingState


@dataclass(frozen=True, slots=True)
class ProposedTokens:
    """Sampled clean IDs and their probabilities, both shaped ``[B,T,Q]``."""

    token_ids: Tensor
    token_probabilities: Tensor

    def __post_init__(self) -> None:
        if self.token_ids.dtype not in (torch.int32, torch.int64) or self.token_ids.ndim != 3:
            raise ValueError("token_ids must be integer with shape [batch, time, codebook]")
        if not self.token_probabilities.is_floating_point():
            raise TypeError("token_probabilities must be floating point")
        if self.token_probabilities.shape != self.token_ids.shape:
            raise ValueError("token_probabilities must match token_ids")
        if self.token_probabilities.device != self.token_ids.device:
            raise ValueError("Proposed token IDs and probabilities must share a device")


class TokenProposal(Protocol):
    """Propose a clean token at every lattice position."""

    def propose(
        self,
        prediction: CleanTokenDistribution,
        state: DenoisingState,
        *,
        generator: Generator | None = None,
    ) -> ProposedTokens: ...


@dataclass(frozen=True, slots=True)
class CategoricalTokenProposal:
    """Sample directly from the full clean-token categorical distribution."""

    temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

    def propose(
        self,
        prediction: CleanTokenDistribution,
        state: DenoisingState,
        *,
        generator: Generator | None = None,
    ) -> ProposedTokens:
        _validate_prediction_state(prediction, state)
        token_ids: list[Tensor] = []
        probabilities: list[Tensor] = []
        for logits in prediction.logits:
            distribution = torch.softmax(logits.float() / self.temperature, dim=-1)
            sampled = torch.multinomial(
                distribution.flatten(end_dim=1),
                num_samples=1,
                generator=generator,
            ).view(logits.shape[:2])
            token_ids.append(sampled)
            probabilities.append(distribution.gather(-1, sampled.unsqueeze(-1)).squeeze(-1))
        return ProposedTokens(
            token_ids=torch.stack(token_ids, dim=-1),
            token_probabilities=torch.stack(probabilities, dim=-1),
        )


@dataclass(frozen=True, slots=True)
class NucleusTokenProposal:
    """Sample from the smallest high-probability prefix whose mass reaches ``top_p``."""

    top_p: float = 0.8
    top_k: int | None = None
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must lie in (0, 1]")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive when provided")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")

    def propose(
        self,
        prediction: CleanTokenDistribution,
        state: DenoisingState,
        *,
        generator: Generator | None = None,
    ) -> ProposedTokens:
        _validate_prediction_state(prediction, state)
        token_ids: list[Tensor] = []
        probabilities: list[Tensor] = []
        for logits in prediction.logits:
            full_distribution = torch.softmax(logits.float() / self.temperature, dim=-1)
            sorted_probabilities, sorted_ids = full_distribution.sort(dim=-1, descending=True)
            cumulative_before = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities
            retained = cumulative_before < self.top_p
            if self.top_k is not None:
                ranks = torch.arange(
                    sorted_probabilities.shape[-1],
                    device=sorted_probabilities.device,
                )
                retained = retained & (ranks < self.top_k)
            nucleus = sorted_probabilities * retained
            nucleus = nucleus / nucleus.sum(dim=-1, keepdim=True)
            sampled_rank = torch.multinomial(
                nucleus.flatten(end_dim=1),
                num_samples=1,
                generator=generator,
            ).view(logits.shape[:2])
            sampled = sorted_ids.gather(-1, sampled_rank.unsqueeze(-1)).squeeze(-1)
            token_ids.append(sampled)
            probabilities.append(full_distribution.gather(-1, sampled.unsqueeze(-1)).squeeze(-1))
        return ProposedTokens(
            token_ids=torch.stack(token_ids, dim=-1),
            token_probabilities=torch.stack(probabilities, dim=-1),
        )


def _validate_prediction_state(
    prediction: CleanTokenDistribution,
    state: DenoisingState,
) -> None:
    noisy = state.noisy_tokens
    if prediction.layout != noisy.layout:
        raise ValueError("Prediction and denoising-state layouts differ")
    if prediction.batch_size != noisy.batch_size:
        raise ValueError("Prediction and denoising-state batch sizes differ")
    if prediction.maximum_frame_count != noisy.tokens.shape[1]:
        raise ValueError("Prediction and denoising-state time axes differ")
    if any(logits.device != noisy.tokens.device for logits in prediction.logits):
        raise ValueError("Prediction and denoising state must share a device")
    if any(not bool(torch.all(torch.isfinite(logits)).item()) for logits in prediction.logits):
        raise ValueError("Clean-token logits must be finite")
