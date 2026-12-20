import torch

from model.gpt import GPTModel

vocab_size = 17
d_model = 128
context_length = 128
num_heads = 4
hidden_dim = 512
num_layers = 4

model = GPTModel(
    vocab_size=vocab_size,
    d_model=d_model,
    context_length=context_length,
    num_heads=num_heads,
    hidden_dim=hidden_dim,
    num_layers=num_layers
)

token_ids = torch.randint(0, vocab_size, (2, 10))

logits = model(token_ids)

print("Input:", token_ids.shape)
print("Logits:", logits.shape)

print("\nNext-token logits for the final position:")
print(logits[0, -1])

print("\nTotal parameters:", sum(p.numel() for p in model.parameters()))