import torch

from layers.transformer_block import TransformerBlock

d_model = 128
num_heads = 4
hidden_dim = 512

block = TransformerBlock(
    d_model,
    num_heads,
    hidden_dim
)

x = torch.randn(2, 10, 128)

output = block(x)

print("Input:", x.shape)
print("Output:", output.shape)