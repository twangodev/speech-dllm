"""Independent confidence rankings for proposed clean speech tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from speech_dllm.domain.denoising import CleanTokenDistribution
from speech_dllm.sampling.token_proposal import ProposedTokens


class TokenConfidence(Protocol):
    """Score proposals so larger values represent more confident decisions."""

    def score(
        self,
        prediction: CleanTokenDistribution,
        proposal: ProposedTokens,
    ) -> Tensor: ...


@dataclass(frozen=True, slots=True)
class SampledTokenProbabilityConfidence:
    """Rank positions by the model probability of the sampled token."""

    def score(
        self,
        prediction: CleanTokenDistribution,
        proposal: ProposedTokens,
    ) -> Tensor:
        _validate_proposal(prediction, proposal)
        return proposal.token_probabilities


@dataclass(frozen=True, slots=True)
class ProbabilityMarginConfidence:
    """Rank positions by the probability gap between the two most likely tokens."""

    def score(
        self,
        prediction: CleanTokenDistribution,
        proposal: ProposedTokens,
    ) -> Tensor:
        _validate_proposal(prediction, proposal)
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
    ) -> Tensor:
        _validate_proposal(prediction, proposal)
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


def _validate_proposal(
    prediction: CleanTokenDistribution,
    proposal: ProposedTokens,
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
