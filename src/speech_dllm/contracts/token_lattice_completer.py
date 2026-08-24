"""Contract for expanding semantic tokens into a complete codec lattice."""

from __future__ import annotations

from typing import Protocol, TypeVar

from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice

ConditioningT = TypeVar("ConditioningT", contravariant=True)


class TokenLatticeCompleter(Protocol[ConditioningT]):
    """Fill codebooks that were intentionally excluded from diffusion."""

    def complete_lattice(
        self,
        partial_tokens: CleanSpeechTokenLattice,
        conditioning: ConditioningT,
    ) -> CleanSpeechTokenLattice: ...
