import torch
import torch.nn as nn
import math


class SelfAttention(nn.Module):

    def __init__(self, d_model):
        super().__init__()

        self.W_query = nn.Linear(d_model, d_model)
        self.W_key = nn.Linear(d_model, d_model)
        self.W_value = nn.Linear(d_model, d_model)

        self.d_k = d_model

    def forward(self, x):

        Q = self.W_query(x)
        K = self.W_key(x)
        V = self.W_value(x)

        # Step 1: Calculate attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1))

        # Step 2: Scale attention scores
        scaled_scores = scores / math.sqrt(self.d_k)

        # Step 3: Create causal mask
        seq_length = x.size(1)

        mask = torch.tril(
            torch.ones(seq_length, seq_length, device=x.device)
        )

        # Step 4: Mask future positions
        masked_scores = scaled_scores.masked_fill(
            mask == 0,
            float('-inf')
        )

        # Step 5: Apply softmax
        attention_weights = torch.softmax(
            masked_scores,
            dim=-1
        )

        # Step 6: Weighted sum of Value vectors
        output = torch.matmul(attention_weights, V)

        return output, attention_weights