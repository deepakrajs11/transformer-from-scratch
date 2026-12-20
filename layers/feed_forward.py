import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, d_model, hidden_dim):
        super().__init__()

        self.linear1 = nn.Linear(d_model, hidden_dim)
        self.gelu = nn.GELU()
        self.linear2 = nn.Linear(hidden_dim, d_model)

    def forward(self, x):

        x = self.linear1(x)

        x = self.gelu(x)

        x = self.linear2(x)

        return x