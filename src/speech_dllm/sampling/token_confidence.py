"""Independent confidence rankings for proposed clean speech tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from speech_dllm.domain.denoising import CleanTokenDistribution, DenoisingState
from speech_dllm.sampling.token_proposal import ProposedTokens


class TokenConfidence(Protocol):
    """Score proposals so larger values represent more confident decisions."""

    def score(
        self,
        prediction: CleanTokenDistribution,
        proposal: ProposedTokens,
        state: DenoisingState,
    ) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class SampledTokenProbabilityConfidence:
    """Rank positions by the model probability of the sampled token."""

    def score(
        self,
        prediction: CleanTokenDistribution,
        proposal: ProposedTokens,
        state: DenoisingState,
    ) -> Tensor:
        _validate_inputs(prediction, proposal, state)
        return proposal.token_probabilities


@dataclass(frozen=True, slots=True)
class ProbabilityMarginConfidence:
    """Rank positions by the probability gap between the two most likely tokens."""

    def score(
        self,
        prediction: CleanTokenDistribution,
        proposal: ProposedTokens,
        state: DenoisingState,
    ) -> Tensor:
        _validate_inputs(prediction, proposal, state)
        margins: list[Tensor] = []
        for logits in prediction.logits:
            probabilities = torch.softmax(logits.float(), dim=-1)
            top_two = probabilities.topk(k=2, dim=-1).values
            margins.append(top_two[..., 0] - top_two[..., 1])
        return torch.stack(margins, dim=-1)


@dataclass(frozen=True, slots=True)
class NormalizedEntropyConfidence:
    """Rank positions by one minus normalized categorical entropy."""

    def score(
        self,
        prediction: CleanTokenDistribution,
        proposal: ProposedTokens,
        state: DenoisingState,
    ) -> Tensor:
        _validate_inputs(prediction, proposal, state)
        confidences: list[Tensor] = []
        for logits in prediction.logits:
            log_probabilities = torch.log_softmax(logits.float(), dim=-1)
            probabilities = log_probabilities.exp()
            entropy = -(probabilities * log_probabilities).sum(dim=-1)
            maximum_entropy = torch.log(
                torch.as_tensor(
                    logits.shape[-1],
                    device=logits.device,
                    dtype=log_probabilities.dtype,
                )
            )
            confidences.append(1 - entropy / maximum_entropy)
        return torch.stack(confidences, dim=-1)


@dataclass(frozen=True, slots=True)
class PositionContrastiveConfidence:
    """Prefer tokens whose probability is unusually high at their proposed position.

    The score is the sigmoid of pointwise mutual information between a proposed
    token and its frame. Tokens that are probable everywhere in an utterance are
    delayed relative to position-specific alternatives, which makes this policy
    resistant to shared-token attractors without changing token proposals.
    """

    def score(
        self,
        prediction: CleanTokenDistribution,
        proposal: ProposedTokens,
        state: DenoisingState,
    ) -> Tensor:
        _validate_inputs(prediction, proposal, state)
        valid_frames = state.noisy_tokens.valid_positions
        valid_frame_counts = valid_frames.sum(dim=1, keepdim=True).clamp_min(1)
        confidences: list[Tensor] = []
        for codebook_index, logits in enumerate(prediction.logits):
            probabilities = torch.softmax(logits.float(), dim=-1)
            valid_probabilities = probabilities * valid_frames.unsqueeze(-1)
            token_marginals = valid_probabilities.sum(dim=1) / valid_frame_counts
            proposed_ids = proposal.token_ids[..., codebook_index]
            local_probability = probabilities.gather(
                -1,
                proposed_ids.unsqueeze(-1),
            ).squeeze(-1)
            marginal_probability = token_marginals.gather(1, proposed_ids)
            confidences.append(
                local_probability / (local_probability + marginal_probability).clamp_min(1e-12)
            )
        return torch.stack(confidences, dim=-1)


def _validate_inputs(
    prediction: CleanTokenDistribution,
    proposal: ProposedTokens,
    state: DenoisingState,
) -> None:
    expected_shape = (
        prediction.batch_size,
        prediction.maximum_frame_count,
        prediction.layout.codebook_count,
    )
    if proposal.token_ids.shape != expected_shape:
        raise ValueError("Proposals do not match the clean-token distribution")
    if proposal.token_ids.device != prediction.logits[0].device:
        raise ValueError("Proposals and clean-token distribution must share a device")
    noisy_tokens = state.noisy_tokens
    if noisy_tokens.layout != prediction.layout:
        raise ValueError("State and clean-token distribution layouts differ")
    if noisy_tokens.tokens.shape != expected_shape:
        raise ValueError("State does not match the clean-token distribution")
    if noisy_tokens.tokens.device != prediction.logits[0].device:
        raise ValueError("State and clean-token distribution must share a device")
