"""Prepare CosyVoice denoiser and renderer conditioning from prompt audio."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from speech_dllm.backends.cosyvoice3.conditioning import (
    CosyVoice3Conditioning,
    CosyVoice3RenderConditioning,
)
from speech_dllm.backends.cosyvoice3.conditioning_encoder import (
    CosyVoice3ConditioningInput,
)
from speech_dllm.contracts import ConditioningEncoder, SpeechCodec

PromptFeatureExtractor = Callable[[Tensor, int], Tensor]
SpeakerEmbeddingExtractor = Callable[[Tensor, int], Tensor]


@dataclass(frozen=True, slots=True)
class CosyVoice3InferenceInput:
    instruction: str
    prompt_text: str
    target_text: str
    prompt_waveform: Tensor

    def __post_init__(self) -> None:
        if (
            not self.instruction.strip()
            or not self.prompt_text.strip()
            or not self.target_text.strip()
        ):
            raise ValueError("instruction, prompt text, and target text must not be empty")
        if self.prompt_waveform.ndim != 1 or not self.prompt_waveform.is_floating_point():
            raise ValueError("prompt_waveform must be one floating-point audio channel")
        if self.prompt_waveform.numel() == 0:
            raise ValueError("prompt_waveform must not be empty")


@dataclass(frozen=True, slots=True)
class CosyVoice3PreparedConditioning:
    denoiser: CosyVoice3Conditioning
    renderer: CosyVoice3RenderConditioning
    prompt_frame_lengths: Tensor

    def __post_init__(self) -> None:
        if self.prompt_frame_lengths.dtype not in (torch.int32, torch.int64):
            raise TypeError("prompt_frame_lengths must use an integer dtype")
        if self.prompt_frame_lengths.shape != (self.denoiser.batch_size,):
            raise ValueError("prompt_frame_lengths must contain one value per batch item")


@dataclass(frozen=True, slots=True)
class CosyVoice3InferenceFrontend:
    """Build every prompt-dependent input without invoking CosyVoice's text normalizers."""

    conditioning_encoder: ConditioningEncoder[
        Sequence[CosyVoice3ConditioningInput], CosyVoice3Conditioning
    ]
    speech_codec: SpeechCodec
    prompt_feature_extractor: PromptFeatureExtractor
    speaker_embedding_extractor: SpeakerEmbeddingExtractor
    device: torch.device

    def prepare(
        self,
        inputs: Sequence[CosyVoice3InferenceInput],
        *,
        sample_rate_hz: int,
    ) -> CosyVoice3PreparedConditioning:
        if not inputs:
            raise ValueError("CosyVoice inference inputs must not be empty")
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")

        prompt_waveforms = tuple(item.prompt_waveform.detach().cpu() for item in inputs)
        waveform_lengths = torch.tensor(
            [waveform.numel() for waveform in prompt_waveforms],
            dtype=torch.int64,
        )
        codec_tokens = self.speech_codec.encode(
            pad_sequence(list(prompt_waveforms), batch_first=True),
            waveform_lengths,
            sample_rate_hz,
        )

        aligned_tokens: list[Tensor] = []
        aligned_features: list[Tensor] = []
        speaker_embeddings: list[Tensor] = []
        for batch_index, waveform in enumerate(prompt_waveforms):
            feature = self.prompt_feature_extractor(waveform, sample_rate_hz)
            embedding = self.speaker_embedding_extractor(waveform, sample_rate_hz)
            if feature.ndim != 2 or not feature.is_floating_point():
                raise ValueError("prompt feature extractor must return floating [time, mel]")
            if embedding.ndim != 1 or not embedding.is_floating_point():
                raise ValueError("speaker extractor must return one floating embedding vector")

            codec_length = int(codec_tokens.valid_positions[batch_index].sum().item())
            aligned_token_length = min(feature.shape[0] // 2, codec_length)
            if aligned_token_length < 1:
                raise ValueError("prompt audio produced no aligned CosyVoice frames")
            aligned_tokens.append(
                codec_tokens.tokens[batch_index, :aligned_token_length, 0].to(torch.int64)
            )
            aligned_features.append(feature[: 2 * aligned_token_length])
            speaker_embeddings.append(embedding)

        token_lengths = torch.tensor(
            [tokens.shape[0] for tokens in aligned_tokens],
            dtype=torch.int64,
            device=self.device,
        )
        feature_lengths = torch.tensor(
            [features.shape[0] for features in aligned_features],
            dtype=torch.int64,
            device=self.device,
        )
        denoiser = self.conditioning_encoder.encode_conditioning(
            tuple(
                CosyVoice3ConditioningInput(
                    instruction=item.instruction,
                    prompt_text=item.prompt_text,
                    target_text=item.target_text,
                    prompt_speech_tokens=aligned_tokens[index],
                )
                for index, item in enumerate(inputs)
            )
        ).to(self.device)
        renderer = CosyVoice3RenderConditioning(
            prompt_speech_tokens=pad_sequence(aligned_tokens, batch_first=True).to(self.device),
            prompt_speech_lengths=token_lengths,
            prompt_features=pad_sequence(aligned_features, batch_first=True).to(self.device),
            prompt_feature_lengths=feature_lengths,
            speaker_embeddings=torch.stack(speaker_embeddings).to(self.device),
        )
        return CosyVoice3PreparedConditioning(
            denoiser=denoiser,
            renderer=renderer,
            prompt_frame_lengths=token_lengths,
        )
