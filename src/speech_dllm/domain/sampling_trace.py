"""Immutable diagnostics emitted by iterative masked-token sampling."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice
from speech_dllm.domain.tensor_types import NoiseLevelTensor, SpeechTokenTensor, TokenPositionTensor


@dataclass(frozen=True, slots=True)
class SamplingStepTrace:
    """Compact state transition diagnostics for one denoising iteration."""

    iteration: int
    unknown_before: Tensor
    unknown_after: Tensor
    committed_positions: TokenPositionTensor
    confidence: Tensor
    tokens_after: SpeechTokenTensor
    noise_levels_after: NoiseLevelTensor


@dataclass(frozen=True, slots=True)
class SamplingTrace:
    """The ordered denoising transitions for one sampler invocation."""

    steps: tuple[SamplingStepTrace, ...]


@dataclass(frozen=True, slots=True)
class SamplingResult:
    """A completed lattice and optional sampler diagnostics."""

    tokens: CleanSpeechTokenLattice
    trace: SamplingTrace | None
