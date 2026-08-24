from __future__ import annotations

import torch
from torch import nn


@torch.no_grad()
def initialize_mask_embedding_from_token_mean(
    embedding: nn.Embedding,
    *,
    vocabulary_size: int,
    mask_token_id: int,
) -> None:
    if not 0 < vocabulary_size <= embedding.num_embeddings:
        raise ValueError("vocabulary_size must select existing embeddings")
    if not 0 <= mask_token_id < embedding.num_embeddings:
        raise ValueError("mask_token_id must select an existing embedding")
    embedding.weight[mask_token_id].copy_(embedding.weight[:vocabulary_size].mean(dim=0))
