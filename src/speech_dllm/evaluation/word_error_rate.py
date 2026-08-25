"""Seed-TTS-compatible English word-error accounting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WordErrorRate:
    reference: str
    hypothesis: str
    normalized_reference: str
    normalized_hypothesis: str
    substitutions: int
    deletions: int
    insertions: int
    reference_word_count: int

    def __post_init__(self) -> None:
        if (
            min(
                self.substitutions,
                self.deletions,
                self.insertions,
                self.reference_word_count,
            )
            < 0
        ):
            raise ValueError("word-error counts cannot be negative")
        if self.reference_word_count == 0:
            raise ValueError("word-error rate requires a non-empty reference")

    @property
    def value(self) -> float:
        return (self.substitutions + self.deletions + self.insertions) / self.reference_word_count


def seed_tts_english_word_error_rate(reference: str, hypothesis: str) -> WordErrorRate:
    """Match the official Seed-TTS English case and punctuation normalization."""

    from jiwer import process_words

    normalized_reference = _normalize_seed_tts_english(reference)
    normalized_hypothesis = _normalize_seed_tts_english(hypothesis)
    result = process_words(normalized_reference, normalized_hypothesis)
    return WordErrorRate(
        reference=reference,
        hypothesis=hypothesis,
        normalized_reference=normalized_reference,
        normalized_hypothesis=normalized_hypothesis,
        substitutions=result.substitutions,
        deletions=result.deletions,
        insertions=result.insertions,
        reference_word_count=result.hits + result.substitutions + result.deletions,
    )


def _normalize_seed_tts_english(text: str) -> str:
    import string

    from zhon.hanzi import punctuation as hanzi_punctuation

    punctuation_without_apostrophe = (hanzi_punctuation + string.punctuation).replace("'", "")
    return text.translate(str.maketrans("", "", punctuation_without_apostrophe)).lower()
