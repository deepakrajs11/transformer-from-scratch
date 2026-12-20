import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tokenizer.tokenizer import CharacterTokenizer
from training.dataset import GPTDataset
from model.gpt import GPTModel


# -------------------------------
# 1. Configuration
# -------------------------------

batch_size = 16
context_length = 64
d_model = 64
num_heads = 4
hidden_dim = 256
num_layers = 2

learning_rate = 0.0003
num_epochs = 30
patience = 5

best_val_loss = float("inf")
epochs_without_improvement = 0

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)


# -------------------------------
# 2. Load and tokenize text
# -------------------------------

with open("data/tinystories.txt", "r", encoding="utf-8") as file:
    text = file.read()

tokenizer = CharacterTokenizer(text)

tokens = tokenizer.encode(text)

vocab_size = len(tokenizer.vocab)


# -------------------------------
# 3. Split training and validation data
# -------------------------------

split_index = int(0.7 * len(tokens))

train_tokens = tokens[:split_index]
val_tokens = tokens[split_index:]

train_dataset = GPTDataset(train_tokens, context_length)
val_dataset = GPTDataset(val_tokens, context_length)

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


# -------------------------------
# 4. Initialize GPT model
# -------------------------------

model = GPTModel(
    vocab_size=vocab_size,
    d_model=d_model,
    context_length=context_length,
    num_heads=num_heads,
    hidden_dim=hidden_dim,
    num_layers=num_layers
).to(device)


# -------------------------------
# 5. Loss function and optimizer
# -------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# -------------------------------
# 6. Validation function
# -------------------------------

def evaluate(model, dataloader):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for inputs, targets in dataloader:

            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)

            # [B, T, V] -> [B*T, V]
            logits = logits.reshape(-1, vocab_size)

            # [B, T] -> [B*T]
            targets = targets.reshape(-1)

            loss = criterion(logits, targets)

            total_loss += loss.item() * inputs.size(0)

    average_loss = total_loss / len(dataloader.dataset)

    return average_loss


# -------------------------------
# 7. Training loop with early stopping
# -------------------------------

for epoch in range(num_epochs):

    model.train()

    total_train_loss = 0.0

    for inputs, targets in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        logits = model(inputs)

        logits = logits.reshape(-1, vocab_size)
        targets = targets.reshape(-1)

        loss = criterion(logits, targets)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item() * inputs.size(0)

    average_train_loss = (
        total_train_loss / len(train_loader.dataset)
    )

    validation_loss = evaluate(model, val_loader)

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] "
        f"| Train Loss: {average_train_loss:.4f} "
        f"| Validation Loss: {validation_loss:.4f}"
    )

    # Check whether validation loss improved

    if validation_loss < best_val_loss:

        best_val_loss = validation_loss
        epochs_without_improvement = 0

        # Save the best model

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "vocab_size": vocab_size,
                "d_model": d_model,
                "context_length": context_length,
                "num_heads": num_heads,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers
            },
            "checkpoints/gpt_model.pth"
        )

        print("Best model checkpoint saved!")

    else:

        epochs_without_improvement += 1

        print(
            f"No improvement: "
            f"{epochs_without_improvement}/{patience}"
        )

    # Early stopping condition

    if epochs_without_improvement >= patience:

        print("\nEarly stopping triggered!")
        break


print("\nTraining completed.")
print(f"Best validation loss: {best_val_loss:.4f}")
print("Best model saved to checkpoints/gpt_model.pth")


# -------------------------------
# 8. Save trained model
# -------------------------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "d_model": d_model,
        "context_length": context_length,
        "num_heads": num_heads,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers
    },
    "checkpoints/gpt_model.pth"
)

print("\nModel saved to checkpoints/gpt_model.pth")