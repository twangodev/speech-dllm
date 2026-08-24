from __future__ import annotations

import torch
from torch import Tensor, nn


class TrainableMaskEmbedding(nn.Module):
    """Keep a pretrained token table frozen while learning one distinct mask vector."""

    def __init__(
        self,
        pretrained_embedding: nn.Embedding,
        *,
        vocabulary_size: int,
        mask_token_id: int,
    ) -> None:
        super().__init__()
        if not 0 < vocabulary_size <= pretrained_embedding.num_embeddings:
            raise ValueError("vocabulary_size must select existing embeddings")
        if not 0 <= mask_token_id < pretrained_embedding.num_embeddings:
            raise ValueError("mask_token_id must select an existing embedding")
        if mask_token_id < vocabulary_size:
            raise ValueError("mask_token_id must be outside the clean-token vocabulary")

        pretrained_embedding.requires_grad_(False)
        self.pretrained_embedding = pretrained_embedding
        self.mask_token_id = mask_token_id
        self.mask_embedding = nn.Parameter(
            pretrained_embedding.weight[:vocabulary_size].detach().mean(dim=0).clone()
        )

    @property
    def num_embeddings(self) -> int:
        return self.pretrained_embedding.num_embeddings

    @property
    def embedding_dim(self) -> int:
        return self.pretrained_embedding.embedding_dim

    @property
    def weight(self) -> Tensor:
        """Materialize a drop-in embedding table with the learned mask row."""

        pretrained_weight = self.pretrained_embedding.weight
        return torch.cat(
            (
                pretrained_weight[: self.mask_token_id],
                self.mask_embedding.unsqueeze(0),
                pretrained_weight[self.mask_token_id + 1 :],
            ),
            dim=0,
        )

    def forward(self, token_ids: Tensor) -> Tensor:
        pretrained = self.pretrained_embedding(token_ids)
        return torch.where(
            token_ids.eq(self.mask_token_id).unsqueeze(-1),
            self.mask_embedding,
            pretrained,
        )
