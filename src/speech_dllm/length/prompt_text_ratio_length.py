from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class WeightedCharacterCount:
    alphanumeric_weight: float = 1.0
    punctuation_weight: float = 0.5
    whitespace_weight: float = 0.25
    other_weight: float = 1.0

    def __call__(self, text: str) -> float:
        total = 0.0
        for character in text:
            category = unicodedata.category(character)
            if character.isspace():
                total += self.whitespace_weight
            elif category.startswith(("L", "N")):
                total += self.alphanumeric_weight
            elif category.startswith("P"):
                total += self.punctuation_weight
            else:
                total += self.other_weight
        return total


@dataclass(frozen=True)
class PromptTextRatioLength:
    character_count: WeightedCharacterCount = WeightedCharacterCount()
    minimum_frames: int = 1
    maximum_frames: int | None = None

    def estimate(
        self,
        prompt_frame_lengths: Tensor,
        prompt_text: tuple[str, ...],
        target_text: tuple[str, ...],
    ) -> Tensor:
        if prompt_frame_lengths.ndim != 1:
            raise ValueError("prompt_frame_lengths must be rank-one")
        if len(prompt_text) != len(target_text) or len(prompt_text) != len(prompt_frame_lengths):
            raise ValueError("prompt lengths, prompt text, and target text need equal batch size")

        estimates: list[int] = []
        for prompt_frames, prompt, target in zip(
            prompt_frame_lengths.tolist(), prompt_text, target_text, strict=True
        ):
            prompt_units = self.character_count(prompt)
            target_units = self.character_count(target)
            if prompt_frames < 1 or prompt_units <= 0 or target_units <= 0:
                raise ValueError("prompt frames and weighted text lengths must be positive")
            estimate = max(
                self.minimum_frames,
                math.ceil(prompt_frames * target_units / prompt_units),
            )
            if self.maximum_frames is not None:
                estimate = min(estimate, self.maximum_frames)
            estimates.append(estimate)

        return torch.tensor(estimates, dtype=torch.int64, device=prompt_frame_lengths.device)
