import torch

from embeddings.embeddings import TokenAndPositionEmbedding
from attention.scaled_dot_product import SelfAttention

vocab_size = 17
d_model = 128
context_length = 128

embedding_layer = TokenAndPositionEmbedding(
    vocab_size, d_model, context_length
)

token_ids = torch.randint(0, vocab_size, (2, 10))

x = embedding_layer(token_ids)

attention = SelfAttention(d_model)

output, attention_weights = attention(x)

print("Input:", x.shape)
print("Attention weights:", attention_weights.shape)
print("Attention output:", output.shape)

print("\nFirst token output:")
print(output[0, 0])

print("\nAttention weight sums:")
print(attention_weights[0].sum(dim=-1))