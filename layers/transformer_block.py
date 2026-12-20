import torch
import torch.nn as nn

from attention.multi_head_attention import MultiHeadAttention
from layers.feed_forward import FeedForward


class TransformerBlock(nn.Module):

    def __init__(self, d_model, num_heads, hidden_dim):

        super().__init__()

        self.attention = MultiHeadAttention(
            d_model,
            num_heads
        )

        self.feed_forward = FeedForward(
            d_model,
            hidden_dim
        )

        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)

    def forward(self, x):

        # Multi-Head Attention + Residual + LayerNorm
        attention_output, attention_weights = self.attention(x)

        x = self.layer_norm1(x + attention_output)

        # Feed Forward + Residual + LayerNorm
        ffn_output = self.feed_forward(x)

        x = self.layer_norm2(x + ffn_output)

        return x