import torch

from layers.feed_forward import FeedForward

d_model = 128
hidden_dim = 512

ffn = FeedForward(d_model, hidden_dim)

x = torch.randn(2, 10, 128)

output = ffn(x)

print("Input:", x.shape)
print("Output:", output.shape)