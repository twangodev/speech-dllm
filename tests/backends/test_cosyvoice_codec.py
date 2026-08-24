import torch

from speech_dllm.backends.cosyvoice3.speech_codec import CosyVoice3SpeechCodec


def test_codec_normalizes_native_tokens_to_one_codebook_lattice() -> None:
    def native_encoder(
        waveforms: torch.Tensor,
        lengths: torch.Tensor,
        sample_rate_hz: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert sample_rate_hz == 16_000
        return torch.tensor([[1, 2, 0], [3, 4, 5]]), torch.tensor([2, 3])

    codec = CosyVoice3SpeechCodec(native_encoder)

    lattice = codec.encode(torch.randn(2, 100), torch.tensor([100, 80]), 16_000)

    assert lattice.tokens.shape == (2, 3, 1)
    assert lattice.valid_positions.tolist() == [[True, True, False], [True, True, True]]
