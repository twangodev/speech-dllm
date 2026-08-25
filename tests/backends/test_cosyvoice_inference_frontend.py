from fractions import Fraction

import torch

from speech_dllm.backends.cosyvoice3.conditioning_encoder import CosyVoice3ConditioningEncoder
from speech_dllm.backends.cosyvoice3.inference_frontend import (
    CosyVoice3InferenceFrontend,
    CosyVoice3InferenceInput,
)
from speech_dllm.domain import (
    CleanSpeechTokenLattice,
    CodebookRole,
    CodebookSpec,
    SpeechTokenLayout,
)


class FourTokenCodec:
    def encode(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: torch.Tensor,
        sample_rate_hz: int,
    ) -> CleanSpeechTokenLattice:
        assert waveforms.shape[0] == waveform_lengths.shape[0]
        assert sample_rate_hz == 24_000
        layout = SpeechTokenLayout(
            codebooks=(CodebookSpec("semantic", CodebookRole.SEMANTIC, 16, mask_token_id=17),),
            frame_rate_hz=Fraction(25, 1),
        )
        tokens = torch.tensor([[[1], [2], [3], [4]]] * waveforms.shape[0])
        return CleanSpeechTokenLattice(
            tokens=tokens,
            valid_positions=torch.ones(waveforms.shape[0], 4, dtype=torch.bool),
            layout=layout,
        )


def test_inference_frontend_aligns_tokens_features_and_text_conditioning() -> None:
    frontend = CosyVoice3InferenceFrontend(
        conditioning_encoder=CosyVoice3ConditioningEncoder(
            lambda text: [ord(character) for character in text]
        ),
        speech_codec=FourTokenCodec(),
        prompt_feature_extractor=lambda waveform, sample_rate: torch.ones(7, 80),
        speaker_embedding_extractor=lambda waveform, sample_rate: torch.tensor([0.5, 0.25]),
        device=torch.device("cpu"),
    )

    prepared = frontend.prepare(
        (
            CosyVoice3InferenceInput(
                instruction="instruction",
                prompt_text="prompt",
                target_text="target",
                prompt_waveform=torch.ones(24_000),
            ),
            CosyVoice3InferenceInput(
                instruction="instruction",
                prompt_text="longer prompt",
                target_text="target two",
                prompt_waveform=torch.ones(12_000),
            ),
        ),
        sample_rate_hz=24_000,
    )

    assert prepared.prompt_frame_lengths.tolist() == [3, 3]
    assert prepared.denoiser.prompt_speech_tokens.tolist() == [[1, 2, 3], [1, 2, 3]]
    assert prepared.renderer.prompt_feature_lengths.tolist() == [6, 6]
    assert prepared.renderer.prompt_features.shape == (2, 6, 80)
    assert prepared.renderer.speaker_embeddings.tolist() == [[0.5, 0.25], [0.5, 0.25]]
    assert prepared.denoiser.text_lengths.tolist() == [12, 23]
