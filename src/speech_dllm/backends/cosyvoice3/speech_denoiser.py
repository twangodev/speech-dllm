from __future__ import annotations

from typing import Protocol, cast

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from speech_dllm.backends.cosyvoice3.conditioning import CosyVoice3Conditioning
from speech_dllm.backends.cosyvoice3.token_layout import COSYVOICE3_LAYOUT
from speech_dllm.domain.denoising import CleanTokenDistribution, DenoisingState
from speech_dllm.modeling.attention_layout import BidirectionalAttention
from speech_dllm.modeling.mask_embedding import TrainableMaskEmbedding


class _QwenOutput(Protocol):
    hidden_states: tuple[Tensor, ...]


class _QwenCausalLanguageModel(Protocol):
    def get_input_embeddings(self) -> nn.Embedding: ...

    def __call__(
        self,
        *,
        inputs_embeds: Tensor,
        attention_mask: Tensor,
        use_cache: bool,
        output_hidden_states: bool,
        return_dict: bool,
    ) -> _QwenOutput: ...


class _QwenEncoder(Protocol):
    model: _QwenCausalLanguageModel


class _NativeCosyVoice3LanguageModel(Protocol):
    speech_embedding: nn.Embedding | TrainableMaskEmbedding
    llm_decoder: nn.Linear
    llm: _QwenEncoder
    sos: int
    eos_token: int
    task_id: int


class CosyVoice3Denoiser(nn.Module):
    """Runs the pinned CosyVoice Qwen backbone over a masked target token sequence."""

    def __init__(
        self,
        native_language_model: nn.Module,
        *,
        attention: BidirectionalAttention | None = None,
    ) -> None:
        super().__init__()
        self.native_language_model = native_language_model
        self.attention = attention or BidirectionalAttention()
        self.predicted_layout = COSYVOICE3_LAYOUT
        self._validate_native_model()

    def forward(
        self,
        state: DenoisingState,
        conditioning: CosyVoice3Conditioning,
    ) -> CleanTokenDistribution:
        return self.predict_clean_tokens(state, conditioning)

    def predict_clean_tokens(
        self,
        state: DenoisingState,
        conditioning: CosyVoice3Conditioning,
    ) -> CleanTokenDistribution:
        if state.noisy_tokens.layout != self.predicted_layout:
            raise ValueError("CosyVoice3Denoiser requires the CosyVoice3 semantic layout")
        if state.noisy_tokens.batch_size != conditioning.batch_size:
            raise ValueError("tokens and conditioning need equal batch size")

        sequences, prefix_lengths, target_lengths = self._assemble_sequences(
            state.noisy_tokens.tokens[..., 0],
            state.noisy_tokens.valid_positions,
            conditioning,
        )
        padded_sequences = pad_sequence(sequences, batch_first=True)
        attended_tail_lengths = target_lengths + 1
        attention_mask = self.attention.additive_mask(
            prefix_lengths,
            attended_tail_lengths,
            dtype=padded_sequences.dtype,
            maximum_sequence_length=padded_sequences.shape[1],
        )
        outputs = self._qwen_causal_lm()(
            inputs_embeds=padded_sequences,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states[-1]
        target_logits = self._shifted_target_logits(hidden_states, prefix_lengths, target_lengths)
        return CleanTokenDistribution(
            logits=(target_logits[..., : self.predicted_layout.codebooks[0].vocabulary_size],),
            layout=self.predicted_layout,
        )

    def _assemble_sequences(
        self,
        noisy_target_tokens: Tensor,
        valid_target_frames: Tensor,
        conditioning: CosyVoice3Conditioning,
    ) -> tuple[list[Tensor], Tensor, Tensor]:
        native = self._native_model()
        text_embedding = self._qwen_causal_lm().get_input_embeddings()
        speech_embedding = native.speech_embedding
        sequences: list[Tensor] = []
        prefix_lengths: list[int] = []
        target_lengths = valid_target_frames.sum(dim=1).to(torch.int64)
        sos_embedding = speech_embedding(noisy_target_tokens.new_tensor([native.sos]))
        eos_embedding = speech_embedding(noisy_target_tokens.new_tensor([native.eos_token]))
        task_embedding = speech_embedding(noisy_target_tokens.new_tensor([native.task_id]))

        for batch_index in range(noisy_target_tokens.shape[0]):
            instruction_length = int(conditioning.instruction_lengths[batch_index].item())
            text_length = int(conditioning.text_lengths[batch_index].item())
            prompt_length = int(conditioning.prompt_speech_lengths[batch_index].item())
            target_length = int(target_lengths[batch_index].item())
            prefix = torch.cat(
                (
                    sos_embedding,
                    text_embedding(
                        conditioning.instruction_tokens[batch_index, :instruction_length]
                    ),
                    text_embedding(conditioning.text_tokens[batch_index, :text_length]),
                    task_embedding,
                    speech_embedding(
                        conditioning.prompt_speech_tokens[batch_index, :prompt_length]
                    ),
                ),
                dim=0,
            )
            target = speech_embedding(noisy_target_tokens[batch_index, :target_length])
            sequences.append(torch.cat((prefix, target, eos_embedding), dim=0))
            prefix_lengths.append(prefix.shape[0])

        return (
            sequences,
            torch.tensor(prefix_lengths, dtype=torch.int64, device=noisy_target_tokens.device),
            target_lengths,
        )

    def _shifted_target_logits(
        self,
        hidden_states: Tensor,
        prefix_lengths: Tensor,
        target_lengths: Tensor,
    ) -> Tensor:
        batch_logits: list[Tensor] = []
        maximum_target_length = int(target_lengths.max().item())
        for batch_index in range(hidden_states.shape[0]):
            prediction_start = int(prefix_lengths[batch_index].item()) - 1
            target_length = int(target_lengths[batch_index].item())
            shifted_hidden = hidden_states[
                batch_index,
                prediction_start : prediction_start + target_length,
            ]
            logits = self._native_model().llm_decoder(shifted_hidden)
            if target_length < maximum_target_length:
                logits = torch.nn.functional.pad(
                    logits,
                    (0, 0, 0, maximum_target_length - target_length),
                )
            batch_logits.append(logits)
        return torch.stack(batch_logits)

    def _native_model(self) -> _NativeCosyVoice3LanguageModel:
        return cast(_NativeCosyVoice3LanguageModel, self.native_language_model)

    def _qwen_causal_lm(self) -> _QwenCausalLanguageModel:
        return self._native_model().llm.model

    def _validate_native_model(self) -> None:
        native = self.native_language_model
        required = ("speech_embedding", "llm_decoder", "llm", "sos", "eos_token", "task_id")
        missing = tuple(name for name in required if not hasattr(native, name))
        if missing:
            raise TypeError(f"native CosyVoice language model is missing {missing}")
        speech_embedding = getattr(native, "speech_embedding", None)
        if not isinstance(speech_embedding, (nn.Embedding, TrainableMaskEmbedding)):
            raise TypeError(
                "native CosyVoice speech_embedding must be an embedding with a trainable mask"
            )
        if speech_embedding.num_embeddings <= COSYVOICE3_LAYOUT.codebooks[0].mask_token_id:
            raise ValueError("native speech embedding has no reserved DELTA mask-token row")
