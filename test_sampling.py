import torch

probabilities = torch.tensor([[0.1, 0.2, 0.7]])

for i in range(5):

    sample = torch.multinomial(
        probabilities,
        num_samples=1
    )

    print(sample.item())