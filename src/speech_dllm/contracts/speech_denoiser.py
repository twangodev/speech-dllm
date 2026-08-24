"""Contract implemented by CosyVoice, Qwen, and toy denoisers."""

from __future__ import annotations

from typing import Protocol, TypeVar

from speech_dllm.domain.denoising import CleanTokenDistribution, DenoisingState

ConditioningT = TypeVar("ConditioningT", contravariant=True)


class SpeechDenoiser(Protocol[ConditioningT]):
    """Predict clean token distributions at every lattice position."""

    def predict_clean_tokens(
        self,
        state: DenoisingState,
        conditioning: ConditioningT,
    ) -> CleanTokenDistribution: ...
