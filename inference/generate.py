import torch
import torch.nn.functional as F

from tokenizer.tokenizer import CharacterTokenizer
from model.gpt import GPTModel


# --------------------------------
# 1. Configuration
# --------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------
# 2. Load original training text
# --------------------------------

with open("data/tinystories.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Reconstruct the same tokenizer used during training
tokenizer = CharacterTokenizer(text)


# --------------------------------
# 3. Load trained checkpoint
# --------------------------------

checkpoint = torch.load(
    "checkpoints/gpt_model.pth",
    map_location=device,
    weights_only=True
)

model = GPTModel(
    vocab_size=checkpoint["vocab_size"],
    d_model=checkpoint["d_model"],
    context_length=checkpoint["context_length"],
    num_heads=checkpoint["num_heads"],
    hidden_dim=checkpoint["hidden_dim"],
    num_layers=checkpoint["num_layers"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()


# --------------------------------
# 4. Text generation function
# --------------------------------

def generate_text(
    model,
    prompt,
    max_new_tokens=100,
    temperature=1.5
):

    # Convert prompt into token IDs
    token_ids = tokenizer.encode(prompt)

    # Convert to tensor and add batch dimension
    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    # Generate one token at a time
    with torch.no_grad():

        for _ in range(max_new_tokens):

            # Keep only the latest context_length tokens
            input_context = input_ids[:, -checkpoint["context_length"]:]

            # Get model predictions
            logits = model(input_context)

            # Select predictions for the last position
            next_token_logits = logits[:, -1, :]

            # Apply temperature
            next_token_logits = next_token_logits / temperature

            # Convert logits into probabilities
            probabilities = F.softmax(
                next_token_logits,
                dim=-1
            )

            # Sample the next token
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Append predicted token
            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

    # Convert generated token IDs back into text
    generated_text = tokenizer.decode(
        input_ids[0].tolist()
    )

    return generated_text


# --------------------------------
# 5. Generate text
# --------------------------------

prompt = "Once upon a time"
print("Initial random state:", torch.random.get_rng_state()[:10])
generated = generate_text(
    model=model,
    prompt=prompt,
    max_new_tokens=100,
    temperature=2.0
)

print("\nGenerated text:\n")
print(generated)