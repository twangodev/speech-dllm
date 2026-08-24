import torch

from speech_dllm.backends.cosyvoice3.conditioning_encoder import (
    CosyVoice3ConditioningEncoder,
    CosyVoice3ConditioningInput,
)


def test_conditioning_encoder_pads_backend_specific_segments() -> None:
    encoder = CosyVoice3ConditioningEncoder(lambda text: [ord(character) for character in text])

    encoded = encoder.encode_conditioning(
        (
            CosyVoice3ConditioningInput("i", "p", "target", torch.tensor([1, 2])),
            CosyVoice3ConditioningInput("inst", "", "go", torch.tensor([3])),
        )
    )

    assert encoded.instruction_lengths.tolist() == [1, 4]
    assert encoded.text_lengths.tolist() == [7, 2]
    assert encoded.prompt_speech_lengths.tolist() == [2, 1]


def test_prompt_and_target_text_are_tokenized_before_concatenation() -> None:
    seen: list[str] = []

    def tokenizer(text: str) -> list[int]:
        seen.append(text)
        return [len(text)]

    encoder = CosyVoice3ConditioningEncoder(tokenizer)

    encoded = encoder.encode_conditioning(
        (CosyVoice3ConditioningInput("instruction", "prompt", "target", torch.tensor([1])),)
    )

    assert seen == ["instruction", "prompt", "target"]
    assert encoded.text_tokens.tolist() == [[6, 6]]
