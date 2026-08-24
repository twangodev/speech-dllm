"""Contract for expanding semantic tokens into a complete codec lattice."""

from __future__ import annotations

from typing import Protocol, TypeVar

from speech_dllm.domain.speech_token_layout import SpeechTokenLayout
from speech_dllm.domain.token_generation_stages import (
    CodecCompleteSpeechTokenLattice,
    GeneratedSpeechTokenLattice,
)

ConditioningT = TypeVar("ConditioningT", contravariant=True)


class TokenLatticeCompleter(Protocol[ConditioningT]):
    """Fill codebooks that were intentionally excluded from diffusion."""

    @property
    def generated_layout(self) -> SpeechTokenLayout: ...

    @property
    def codec_layout(self) -> SpeechTokenLayout: ...

    def complete_lattice(
        self,
        generated_tokens: GeneratedSpeechTokenLattice,
        conditioning: ConditioningT,
    ) -> CodecCompleteSpeechTokenLattice: ...
