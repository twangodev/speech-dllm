"""Typed aggregate for composing a complete speech-generation backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from speech_dllm.contracts import (
    ConditioningEncoder,
    SpeechCodec,
    SpeechDenoiser,
    TokenLatticeCompleter,
    TokenLatticeProjector,
    WaveformRenderer,
)
from speech_dllm.domain import BackendCapabilities, SpeechTokenLayout

RawConditioningT = TypeVar("RawConditioningT", contravariant=True)
DenoiserConditioningT = TypeVar("DenoiserConditioningT")
CompletionConditioningT = TypeVar("CompletionConditioningT", contravariant=True)
RenderConditioningT = TypeVar("RenderConditioningT", contravariant=True)


@dataclass(frozen=True, slots=True)
class SpeechGenerationBackend(
    Generic[
        RawConditioningT,
        DenoiserConditioningT,
        CompletionConditioningT,
        RenderConditioningT,
    ]
):
    """Components and layouts required for codec-to-waveform experiments."""

    conditioning_encoder: ConditioningEncoder[RawConditioningT, DenoiserConditioningT]
    speech_codec: SpeechCodec
    target_projector: TokenLatticeProjector
    denoiser: SpeechDenoiser[DenoiserConditioningT]
    lattice_completer: TokenLatticeCompleter[CompletionConditioningT]
    waveform_renderer: WaveformRenderer[RenderConditioningT]
    generated_layout: SpeechTokenLayout
    codec_layout: SpeechTokenLayout
    capabilities: BackendCapabilities

    def __post_init__(self) -> None:
        self.capabilities.validate_layout(self.generated_layout)
        if self.target_projector.generated_layout != self.generated_layout:
            raise ValueError("Target projector output does not match the generated layout")
        if self.target_projector.codec_layout != self.codec_layout:
            raise ValueError("Target projector input does not match the codec layout")
        if self.lattice_completer.generated_layout != self.generated_layout:
            raise ValueError("Lattice completer input does not match the generated layout")
        if self.lattice_completer.codec_layout != self.codec_layout:
            raise ValueError("Lattice completer output does not match the codec layout")

    @property
    def layout(self) -> SpeechTokenLayout:
        """Compatibility alias for the lattice directly modeled by diffusion."""

        return self.generated_layout
