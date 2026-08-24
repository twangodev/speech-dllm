from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from speech_dllm.backends.cosyvoice3.conditioning import CosyVoice3Conditioning

TextTokenizer = Callable[[str], Sequence[int]]


@dataclass(frozen=True, slots=True)
class CosyVoice3ConditioningInput:
    instruction: str
    prompt_text: str
    target_text: str
    prompt_speech_tokens: Tensor

    def __post_init__(self) -> None:
        if not self.instruction.strip() or not self.target_text.strip():
            raise ValueError("instruction and target text must not be empty")
        if self.prompt_speech_tokens.ndim != 1:
            raise ValueError("prompt_speech_tokens must be one unpadded token sequence")


@dataclass(frozen=True, slots=True)
class CosyVoice3ConditioningEncoder:
    tokenize_text: TextTokenizer

    def encode_conditioning(
        self,
        raw: Sequence[CosyVoice3ConditioningInput],
    ) -> CosyVoice3Conditioning:
        if not raw:
            raise ValueError("conditioning batch must not be empty")
        instructions = tuple(self._tokenize(item.instruction) for item in raw)
        texts = tuple(
            torch.cat((self._tokenize(item.prompt_text), self._tokenize(item.target_text)))
            if item.prompt_text
            else self._tokenize(item.target_text)
            for item in raw
        )
        prompts = tuple(item.prompt_speech_tokens.to(torch.int64) for item in raw)
        return CosyVoice3Conditioning(
            instruction_tokens=pad_sequence(list(instructions), batch_first=True),
            instruction_lengths=self._lengths(instructions),
            text_tokens=pad_sequence(list(texts), batch_first=True),
            text_lengths=self._lengths(texts),
            prompt_speech_tokens=pad_sequence(list(prompts), batch_first=True),
            prompt_speech_lengths=self._lengths(prompts),
        )

    def _tokenize(self, text: str) -> Tensor:
        token_ids = tuple(self.tokenize_text(text))
        if not token_ids:
            raise ValueError("CosyVoice text tokenizer returned an empty sequence")
        return torch.tensor(token_ids, dtype=torch.int64)

    @staticmethod
    def _lengths(sequences: Sequence[Tensor]) -> Tensor:
        return torch.tensor([sequence.numel() for sequence in sequences], dtype=torch.int64)
