import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads):
        super().__init__()

        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Q, K, V projections
        self.W_query = nn.Linear(d_model, d_model)
        self.W_key = nn.Linear(d_model, d_model)
        self.W_value = nn.Linear(d_model, d_model)

        # Final output projection
        self.W_output = nn.Linear(d_model, d_model)

    def forward(self, x):

        batch_size, seq_length, _ = x.shape

        # Step 1: Generate Q, K, V
        Q = self.W_query(x)
        K = self.W_key(x)
        V = self.W_value(x)

        # Step 2: Split into multiple heads
        Q = Q.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        )

        K = K.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        )

        V = V.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        )

        # Step 3: Move heads dimension before sequence dimension
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Step 4: Calculate attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # Step 5: Scale attention scores
        scores = scores / math.sqrt(self.head_dim)

        # Step 6: Apply causal mask
        mask = torch.tril(
            torch.ones(seq_length, seq_length, device=x.device)
        )

        scores = scores.masked_fill(
            mask == 0,
            float('-inf')
        )

        # Step 7: Apply softmax
        attention_weights = torch.softmax(scores, dim=-1)

        # Step 8: Weighted sum of Value vectors
        context = torch.matmul(attention_weights, V)

        # Step 9: Combine all heads
        context = context.transpose(1, 2).contiguous()

        context = context.view(
            batch_size, seq_length, self.d_model
        )

        # Step 10: Final output projection
        output = self.W_output(context)

        return output, attention_weights