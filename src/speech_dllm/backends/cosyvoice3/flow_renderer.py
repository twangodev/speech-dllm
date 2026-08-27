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

MAXIMUM_RENDER_SEED = 2**63 - 1


@dataclass(frozen=True, slots=True)
class CosyVoice3FlowRenderer:
    native_model: Any

    @torch.inference_mode()
    def render(
        self,
        tokens: CodecCompleteSpeechTokenLattice,
        conditioning: CosyVoice3RenderConditioning,
        *,
        seed: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        _validate_render_seed(seed)
        if tokens.layout != COSYVOICE3_LAYOUT:
            raise ValueError("CosyVoice3FlowRenderer requires the complete semantic layout")
        lattice = tokens.lattice
        if lattice.batch_size != conditioning.prompt_speech_tokens.shape[0]:
            raise ValueError("tokens and renderer conditioning need equal batch size")

        cuda_devices = _render_cuda_devices(tokens, conditioning)
        with torch.random.fork_rng(devices=cuda_devices):
            if seed is not None:
                _seed_forked_generators(seed, cuda_devices)
            return self._render_batch(tokens, conditioning)

    def _render_batch(
        self,
        tokens: CodecCompleteSpeechTokenLattice,
        conditioning: CosyVoice3RenderConditioning,
    ) -> tuple[Tensor, Tensor]:
        lattice = tokens.lattice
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


def _render_cuda_devices(
    tokens: CodecCompleteSpeechTokenLattice,
    conditioning: CosyVoice3RenderConditioning,
) -> list[int]:
    tensors = (
        tokens.lattice.tokens,
        conditioning.prompt_speech_tokens,
        conditioning.prompt_speech_lengths,
        conditioning.prompt_features,
        conditioning.prompt_feature_lengths,
        conditioning.speaker_embeddings,
    )
    return sorted({tensor.device.index for tensor in tensors if tensor.device.type == "cuda"})


def _seed_forked_generators(seed: int, cuda_devices: list[int]) -> None:
    cpu_generator = torch.Generator(device="cpu").manual_seed(seed)
    torch.random.set_rng_state(cpu_generator.get_state())
    for device_index in cuda_devices:
        with torch.cuda.device(device_index):
            torch.cuda.manual_seed(seed)


def _validate_render_seed(seed: object) -> None:
    if seed is None:
        return
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("render seed must be an integer or None")
    if not 0 <= seed <= MAXIMUM_RENDER_SEED:
        raise ValueError(f"render seed must lie in [0, {MAXIMUM_RENDER_SEED}]")
