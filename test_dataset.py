from torch.utils.data import DataLoader

from tokenizer.tokenizer import CharacterTokenizer
from training.dataset import GPTDataset

# Step 1: Read training text
with open("data/tinystories.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Step 2: Initialize tokenizer
tokenizer = CharacterTokenizer(text)

# Step 3: Encode entire text
tokens = tokenizer.encode(text)

# Configuration
context_length = 32
batch_size = 16

# Step 4: Split tokens into training and validation
split_index = int(0.7 * len(tokens))

train_tokens = tokens[:split_index]
val_tokens = tokens[split_index:]

# Step 5: Create datasets
train_dataset = GPTDataset(train_tokens, context_length)
val_dataset = GPTDataset(val_tokens, context_length)

# Step 6: Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)

# Step 7: Get one batch
train_inputs, train_targets = next(iter(train_loader))
val_inputs, val_targets = next(iter(val_loader))

# Step 8: Display results
print("Total tokens:", len(tokens))
print("Training tokens:", len(train_tokens))
print("Validation tokens:", len(val_tokens))

print("\nTraining examples:", len(train_dataset))
print("Validation examples:", len(val_dataset))

print("\nTraining input shape:", train_inputs.shape)
print("Training target shape:", train_targets.shape)

print("\nValidation input shape:", val_inputs.shape)
print("Validation target shape:", val_targets.shape)