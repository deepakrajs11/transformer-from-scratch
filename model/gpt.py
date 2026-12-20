import torch
import torch.nn as nn

from embeddings.embeddings import TokenAndPositionEmbedding
from layers.transformer_block import TransformerBlock


class GPTModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        context_length,
        num_heads,
        hidden_dim,
        num_layers
    ):

        super().__init__()

        # Token + Position Embeddings
        self.embedding = TokenAndPositionEmbedding(
            vocab_size,
            d_model,
            context_length
        )

        # Transformer Blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(
                d_model,
                num_heads,
                hidden_dim
            )
            for _ in range(num_layers)
        ])

        # Final Layer Normalization
        self.final_layer_norm = nn.LayerNorm(d_model)

        # Convert representations into vocabulary logits
        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids):

        # Step 1: Embeddings
        x = self.embedding(token_ids)

        # Step 2: Transformer Blocks
        for block in self.transformer_blocks:
            x = block(x)

        # Step 3: Final LayerNorm
        x = self.final_layer_norm(x)

        # Step 4: Vocabulary logits
        logits = self.output_layer(x)

        return logits