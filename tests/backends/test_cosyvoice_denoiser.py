from types import SimpleNamespace

import torch
from torch import nn

from speech_dllm.backends.cosyvoice3 import COSYVOICE3_LAYOUT
from speech_dllm.backends.cosyvoice3.conditioning import CosyVoice3Conditioning
from speech_dllm.backends.cosyvoice3.speech_denoiser import CosyVoice3Denoiser
from speech_dllm.domain.denoising import DenoisingState
from speech_dllm.domain.speech_token_lattice import CleanSpeechTokenLattice
from speech_dllm.domain.token_position_mask import TokenPositionMask


class FakeQwenCausalLanguageModel(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(128, hidden_size)
        self.last_attention_mask: torch.Tensor | None = None
        self.last_inputs_embeds: torch.Tensor | None = None

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embedding

    def forward(
        self,
        *,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs: object,
    ) -> SimpleNamespace:
        self.last_attention_mask = attention_mask
        self.last_inputs_embeds = inputs_embeds
        return SimpleNamespace(hidden_states=(inputs_embeds,))


class FakeCosyVoiceLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        hidden_size = 4
        self.sos = 6561
        self.eos_token = 6562
        self.task_id = 6563
        self.speech_embedding = nn.Embedding(6761, hidden_size)
        self.llm = SimpleNamespace(model=FakeQwenCausalLanguageModel(hidden_size))
        self.llm_decoder = nn.Linear(hidden_size, 6761, bias=False)


def test_denoiser_returns_only_clean_semantic_logits() -> None:
    native = FakeCosyVoiceLanguageModel()
    denoiser = CosyVoice3Denoiser(native)
    clean = CleanSpeechTokenLattice(
        tokens=torch.tensor([[[1], [2], [3]]]),
        valid_positions=torch.tensor([[True, True, True]]),
        layout=COSYVOICE3_LAYOUT,
    )
    noisy = clean.corrupt(TokenPositionMask(torch.tensor([[[True], [False], [True]]])))
    state = DenoisingState(noisy, torch.tensor([0.5]))
    conditioning = CosyVoice3Conditioning(
        instruction_tokens=torch.tensor([[10, 0]]),
        instruction_lengths=torch.tensor([1]),
        text_tokens=torch.tensor([[20, 21]]),
        text_lengths=torch.tensor([2]),
        prompt_speech_tokens=torch.tensor([[4, 5]]),
        prompt_speech_lengths=torch.tensor([2]),
    )

    prediction = denoiser.predict_clean_tokens(state, conditioning)

    assert prediction.logits[0].shape == (1, 3, 6561)
    assert native.llm.model.last_attention_mask is not None
    assert native.llm.model.last_attention_mask.shape == (1, 1, 11, 11)
    assert torch.all(native.llm.model.last_attention_mask == 0)
    assert native.llm.model.last_inputs_embeds is not None
    torch.testing.assert_close(
        native.llm.model.last_inputs_embeds[0, -1],
        native.speech_embedding.weight[native.eos_token],
    )
