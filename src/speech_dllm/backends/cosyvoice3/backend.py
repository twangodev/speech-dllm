from __future__ import annotations

from collections.abc import Sequence

from speech_dllm.backends.base import SpeechGenerationBackend
from speech_dllm.backends.cosyvoice3.conditioning import (
    CosyVoice3Conditioning,
    CosyVoice3RenderConditioning,
)
from speech_dllm.backends.cosyvoice3.conditioning_encoder import CosyVoice3ConditioningInput


class CosyVoice3Backend(
    SpeechGenerationBackend[
        Sequence[CosyVoice3ConditioningInput],
        CosyVoice3Conditioning,
        CosyVoice3RenderConditioning,
        CosyVoice3RenderConditioning,
    ]
):
    """Typed CosyVoice specialization of the generic backend aggregate."""
