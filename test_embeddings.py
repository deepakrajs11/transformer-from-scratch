import torch

from embeddings.embeddings import TokenAndPositionEmbedding

vocab_size = 17
d_model = 128
context_length = 128

embedding_layer = TokenAndPositionEmbedding(
    vocab_size=vocab_size,
    d_model=d_model,
    context_length=context_length
)

# Simulate a batch of 2 sequences, each containing 10 tokens
token_ids = torch.randint(0, vocab_size, (2, 10))

output = embedding_layer(token_ids)

print("Input shape:", token_ids.shape)
print("Output shape:", output.shape)
print("First token embedding:", output[0, 0])