"""Pinned integrations with upstream TTS systems."""

from speech_dllm.backends.base import SpeechGenerationBackend
from speech_dllm.backends.recipe_validation import RegisteredBackendRecipeValidator

__all__ = ["RegisteredBackendRecipeValidator", "SpeechGenerationBackend"]
