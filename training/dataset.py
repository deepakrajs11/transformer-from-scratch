import torch
from torch.utils.data import Dataset


class GPTDataset(Dataset):

    def __init__(self, tokens, context_length):

        self.tokens = tokens
        self.context_length = context_length

    def __len__(self):

        return len(self.tokens) - self.context_length

    def __getitem__(self, index):

        input_tokens = self.tokens[
            index : index + self.context_length
        ]

        target_tokens = self.tokens[
            index + 1 : index + self.context_length + 1
        ]

        return (
            torch.tensor(input_tokens, dtype=torch.long),
            torch.tensor(target_tokens, dtype=torch.long)
        )