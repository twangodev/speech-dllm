import torch
from torch import nn

from speech_dllm.modeling.mask_embedding import initialize_mask_embedding_from_token_mean


def test_mask_embedding_is_initialized_from_clean_vocabulary() -> None:
    embedding = nn.Embedding(6, 3)
    with torch.no_grad():
        embedding.weight.copy_(torch.arange(18).reshape(6, 3))

    initialize_mask_embedding_from_token_mean(
        embedding,
        vocabulary_size=4,
        mask_token_id=5,
    )

    torch.testing.assert_close(embedding.weight[5], embedding.weight[:4].mean(dim=0))
