from __future__ import annotations

from dataclasses import dataclass

from speech_dllm.domain import CleanSpeechTokenLattice, SpeechTokenLayout


@dataclass(frozen=True, slots=True)
class IdentityTargetProjector:
    """Use all CosyVoice semantic codec tokens as denoising targets."""

    codec_layout: SpeechTokenLayout
    generated_layout: SpeechTokenLayout

    def __post_init__(self) -> None:
        if self.codec_layout != self.generated_layout:
            raise ValueError("Identity projection requires identical codec and generated layouts")

    def project_training_target(
        self,
        codec_tokens: CleanSpeechTokenLattice,
    ) -> CleanSpeechTokenLattice:
        if codec_tokens.layout != self.codec_layout:
            raise ValueError("Codec tokens do not match the declared input layout")
        return codec_tokens
