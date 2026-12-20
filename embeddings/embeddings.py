import torch
import torch.nn as nn


class TokenAndPositionEmbedding(nn.Module):

    def __init__(self, vocab_size, d_model, context_length):
        super().__init__()

        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model
        )

        self.position_embedding = nn.Embedding(
            num_embeddings=context_length,
            embedding_dim=d_model
        )

    def forward(self, token_ids):

        batch_size, seq_length = token_ids.shape

        # Token embeddings
        token_embeddings = self.token_embedding(token_ids)

        # Position IDs: 0, 1, 2, ..., seq_length - 1
        positions = torch.arange(
            seq_length,
            device=token_ids.device
        )

        # Positional embeddings
        position_embeddings = self.position_embedding(positions)

        # Combine both embeddings
        x = token_embeddings + position_embeddings

        return x