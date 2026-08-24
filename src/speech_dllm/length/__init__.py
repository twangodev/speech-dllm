"""Explicit policies for deciding the number of target codec frames."""

from speech_dllm.length.oracle_target_length import OracleTargetLength
from speech_dllm.length.prompt_text_ratio_length import (
    PromptTextRatioLength,
    WeightedCharacterCount,
)

__all__ = ["OracleTargetLength", "PromptTextRatioLength", "WeightedCharacterCount"]
