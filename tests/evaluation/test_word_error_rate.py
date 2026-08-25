from speech_dllm.evaluation.word_error_rate import seed_tts_english_word_error_rate


def test_seed_tts_english_wer_ignores_case_and_punctuation() -> None:
    score = seed_tts_english_word_error_rate(
        "The morning light\N{FULLWIDTH COMMA} filled the quiet room.",
        "the morning light, filled the quiet room",
    )

    assert score.value == 0
    assert score.substitutions == 0
    assert score.deletions == 0
    assert score.insertions == 0


def test_seed_tts_english_wer_preserves_apostrophes_and_error_types() -> None:
    score = seed_tts_english_word_error_rate(
        "The morning light filled the quiet room.",
        "But the morning filled the quiet room.",
    )

    assert score.value == 2 / 7
    assert score.substitutions + score.deletions + score.insertions == 2


def test_seed_tts_english_wer_counts_normalized_reference_words() -> None:
    score = seed_tts_english_word_error_rate("one   two", "one two")

    assert score.reference_word_count == 2
    assert score.value == 0
