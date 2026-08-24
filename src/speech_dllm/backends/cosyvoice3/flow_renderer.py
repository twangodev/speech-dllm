from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from speech_dllm.backends.cosyvoice3.conditioning import CosyVoice3RenderConditioning
from speech_dllm.backends.cosyvoice3.token_layout import COSYVOICE3_LAYOUT
from speech_dllm.domain.token_generation_stages import CodecCompleteSpeechTokenLattice


@dataclass(frozen=True, slots=True)
class CosyVoice3FlowRenderer:
    native_model: Any

    @torch.inference_mode()
    def render(
        self,
        tokens: CodecCompleteSpeechTokenLattice,
        conditioning: CosyVoice3RenderConditioning,
    ) -> tuple[Tensor, Tensor]:
        if tokens.layout != COSYVOICE3_LAYOUT:
            raise ValueError("CosyVoice3FlowRenderer requires the complete semantic layout")
        lattice = tokens.lattice
        if lattice.batch_size != conditioning.prompt_speech_tokens.shape[0]:
            raise ValueError("tokens and renderer conditioning need equal batch size")

        waveforms: list[Tensor] = []
        for batch_index in range(lattice.batch_size):
            generation_id = f"speech-dllm-{uuid.uuid4()}"
            self.native_model.hift_cache_dict[generation_id] = None
            try:
                target_length = int(lattice.valid_positions[batch_index].sum().item())
                prompt_token_length = int(conditioning.prompt_speech_lengths[batch_index].item())
                prompt_feature_length = int(conditioning.prompt_feature_lengths[batch_index].item())
                waveform = self.native_model.token2wav(
                    token=lattice.tokens[batch_index, :target_length, 0].unsqueeze(0),
                    prompt_token=conditioning.prompt_speech_tokens[
                        batch_index, :prompt_token_length
                    ].unsqueeze(0),
                    prompt_feat=conditioning.prompt_features[
                        batch_index, :prompt_feature_length
                    ].unsqueeze(0),
                    embedding=conditioning.speaker_embeddings[batch_index].unsqueeze(0),
                    token_offset=0,
                    uuid=generation_id,
                    finalize=True,
                ).flatten()
                waveforms.append(waveform)
            finally:
                self.native_model.hift_cache_dict.pop(generation_id, None)

        lengths = torch.tensor(
            [waveform.numel() for waveform in waveforms],
            dtype=torch.int64,
            device=waveforms[0].device,
        )
        return pad_sequence(waveforms, batch_first=True), lengths
