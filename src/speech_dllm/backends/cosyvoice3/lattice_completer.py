from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from speech_dllm.domain.speech_token_layout import SpeechTokenLayout
from speech_dllm.domain.token_generation_stages import (
    CodecCompleteSpeechTokenLattice,
    GeneratedSpeechTokenLattice,
)


@dataclass(frozen=True, slots=True)
class IdentityLatticeCompleter:
    """Narrow the Q1 CosyVoice output into the renderer-complete stage."""

    generated_layout: SpeechTokenLayout
    codec_layout: SpeechTokenLayout

    def __post_init__(self) -> None:
        if self.generated_layout != self.codec_layout:
            raise ValueError("Identity completion requires identical generated and codec layouts")

    def complete_lattice(
        self,
        generated_tokens: GeneratedSpeechTokenLattice,
        conditioning: Any,
    ) -> CodecCompleteSpeechTokenLattice:
        del conditioning
        if generated_tokens.layout != self.generated_layout:
            raise ValueError("Generated tokens do not match the declared input layout")
        return CodecCompleteSpeechTokenLattice(generated_tokens.lattice)
