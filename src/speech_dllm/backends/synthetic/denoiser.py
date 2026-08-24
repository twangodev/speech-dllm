"""Small conditional Transformer implementing the production denoiser contract."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from speech_dllm.backends.synthetic.grammar import SyntheticGrammarConditioning
from speech_dllm.domain import CleanTokenDistribution, DenoisingState, SpeechTokenLayout


@dataclass(frozen=True, slots=True)
class SyntheticDenoiserArchitecture:
    maximum_sequence_length: int
    hidden_size: int
    layer_count: int
    attention_head_count: int
    feed_forward_multiplier: int = 4
    dropout: float = 0.0


class SyntheticTokenDenoiser(nn.Module):
    """Bidirectional masked-token predictor with explicit time conditioning."""

    def __init__(
        self,
        *,
        layout: SpeechTokenLayout,
        architecture: SyntheticDenoiserArchitecture,
    ) -> None:
        super().__init__()
        if layout.codebook_count != 1:
            raise ValueError("SyntheticTokenDenoiser supports one codebook")
        if architecture.maximum_sequence_length <= 0:
            raise ValueError("maximum_sequence_length must be positive")
        self.layout = layout
        self.architecture = architecture
        vocabulary_size = layout.codebooks[0].vocabulary_size

        self.token_embedding = nn.Embedding(vocabulary_size + 1, architecture.hidden_size)
        self.position_embedding = nn.Embedding(
            architecture.maximum_sequence_length,
            architecture.hidden_size,
        )
        self.conditioning_embedding = nn.Embedding(vocabulary_size, architecture.hidden_size)
        self.noise_level_projection = nn.Sequential(
            nn.Linear(1, architecture.hidden_size),
            nn.SiLU(),
            nn.Linear(architecture.hidden_size, architecture.hidden_size),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=architecture.hidden_size,
            nhead=architecture.attention_head_count,
            dim_feedforward=architecture.hidden_size * architecture.feed_forward_multiplier,
            dropout=architecture.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=architecture.layer_count,
            norm=nn.LayerNorm(architecture.hidden_size),
            enable_nested_tensor=False,
        )
        self.clean_token_head = nn.Linear(architecture.hidden_size, vocabulary_size)

    def predict_clean_tokens(
        self,
        state: DenoisingState,
        conditioning: SyntheticGrammarConditioning,
    ) -> CleanTokenDistribution:
        tokens = state.noisy_tokens.tokens
        if state.noisy_tokens.layout != self.layout:
            raise ValueError("Denoising state uses a different token layout")
        if tokens.shape[1] > self.architecture.maximum_sequence_length:
            raise ValueError("Token sequence exceeds the configured positional embedding")
        if conditioning.grammar_ids.shape != (tokens.shape[0],):
            raise ValueError("Conditioning must contain one grammar ID per example")
        if conditioning.grammar_ids.device != tokens.device:
            raise ValueError("Conditioning and tokens must share a device")

        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden_states = self.token_embedding(tokens[..., 0])
        hidden_states = hidden_states + self.position_embedding(positions)[None, :, :]
        hidden_states = (
            hidden_states + self.conditioning_embedding(conditioning.grammar_ids)[:, None, :]
        )
        hidden_states = (
            hidden_states
            + self.noise_level_projection(
                state.noise_levels.to(dtype=hidden_states.dtype).unsqueeze(-1)
            )[:, None, :]
        )
        hidden_states = self.encoder(
            hidden_states,
            src_key_padding_mask=~state.noisy_tokens.valid_positions,
        )
        logits: Tensor = self.clean_token_head(hidden_states)
        return CleanTokenDistribution(logits=(logits,), layout=self.layout)
