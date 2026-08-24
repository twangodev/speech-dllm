import pytest
import torch
from torch import nn

from speech_dllm.modeling.mask_embedding import TrainableMaskEmbedding


def test_mask_embedding_is_initialized_from_clean_vocabulary_and_only_it_trains() -> None:
    embedding = nn.Embedding(6, 3)
    with torch.no_grad():
        embedding.weight.copy_(torch.arange(18).reshape(6, 3))
    pretrained_weight = embedding.weight.detach().clone()

    adapted = TrainableMaskEmbedding(
        embedding,
        vocabulary_size=4,
        mask_token_id=5,
    )

    torch.testing.assert_close(adapted.mask_embedding, embedding.weight[:4].mean(dim=0))
    assert not adapted.pretrained_embedding.weight.requires_grad
    assert adapted.mask_embedding.requires_grad

    optimizer = torch.optim.SGD(adapted.parameters(), lr=0.1)
    adapted(torch.tensor([0, 5, 2, 5])).sum().backward()
    optimizer.step()

    assert adapted.pretrained_embedding.weight.grad is None
    torch.testing.assert_close(adapted.pretrained_embedding.weight, pretrained_weight)
    assert not torch.equal(adapted.mask_embedding, pretrained_weight[:4].mean(dim=0))
    torch.testing.assert_close(adapted.weight[5], adapted.mask_embedding)


def test_mask_token_must_be_distinct_from_the_clean_vocabulary() -> None:
    embedding = nn.Embedding(6, 3)

    with pytest.raises(ValueError, match="outside the clean-token vocabulary"):
        TrainableMaskEmbedding(embedding, vocabulary_size=4, mask_token_id=3)
