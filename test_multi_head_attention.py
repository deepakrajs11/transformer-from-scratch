import torch

from embeddings.embeddings import TokenAndPositionEmbedding
from attention.multi_head_attention import MultiHeadAttention

vocab_size = 17
d_model = 128
context_length = 128
num_heads = 4

embedding_layer = TokenAndPositionEmbedding(
    vocab_size, d_model, context_length
)

token_ids = torch.randint(0, vocab_size, (2, 10))

x = embedding_layer(token_ids)

attention = MultiHeadAttention(d_model, num_heads)

output, attention_weights = attention(x)

print("Input:", x.shape)
print("Attention weights:", attention_weights.shape)
print("Attention output:", output.shape)

print("\nAttention weight sums for first sequence:")
print(attention_weights[0].sum(dim=-1))