# Mini GPT — Transformer from Scratch

A small decoder-only GPT (Generative Pre-trained Transformer) implemented from scratch using PyTorch.

The goal of this project is to understand the internal working of GPT models by implementing the core Transformer architecture, training pipeline, and autoregressive text generation.

## Project Overview

This project implements a character-level language model that learns patterns from a text corpus and generates new text one character at a time.

### Architecture

The model follows a decoder-only Transformer architecture.

```text
Input Text
    |
    v
Character Tokenizer
    |
    v
Token IDs
    |
    v
Token + Positional Embeddings
    |
    v
Transformer Block 1
    |
    v
Transformer Block 2
    |
    v
Final Layer Normalization
    |
    v
Linear Output Projection
    |
    v
Logits (Vocabulary Probabilities)
    |
    v
Next Character Prediction
    |
    v
Autoregressive Text Generation
```

## Technologies Used

- Python
- PyTorch
- Hugging Face Datasets
- NumPy

## Project Structure

```text
transformer-from-scratch/
│
├── data/
│   ├── input.txt
│   └── tinystories.txt
│
├── tokenizer/
│   ├── __init__.py
│   └── tokenizer.py
│
├── embeddings/
│   ├── __init__.py
│   └── embeddings.py
│
├── attention/
│   ├── __init__.py
│   ├── scaled_dot_product.py
│   └── multi_head_attention.py
│
├── layers/
│   ├── __init__.py
│   ├── feed_forward.py
│   └── transformer_block.py
│
├── model/
│   ├── __init__.py
│   └── gpt.py
│
├── training/
│   ├── __init__.py
│   ├── dataset.py
│   └── train.py
│
├── inference/
│   └── generate.py
│
├── checkpoints/
│   └── gpt_model.pth
│
├── download_dataset.py
├── requirements.txt
└── README.md
```

## Core Components

### 1. Character Tokenizer

Implements a character-level tokenizer.

Responsibilities:
- Build vocabulary from the training corpus.
- Assign a unique integer ID to each character.
- Convert text into token IDs.
- Decode token IDs back into text.

### 2. Token and Positional Embeddings

Converts token IDs into dense vector representations.

Two trainable embedding layers are used:

- Token Embedding: Represents individual characters.
- Positional Embedding: Represents character positions in the sequence.

Both embeddings are added together before entering the Transformer blocks.

### 3. Causal Self-Attention

Implements scaled dot-product self-attention.

The causal mask prevents the model from accessing future tokens.

Attention formula:

Attention(Q,K,V) = softmax(QKᵀ / √dₖ)V

### 4. Multi-Head Attention

Uses multiple attention heads to learn different relationships between tokens.

Current configuration:
- Number of heads: 4
- Embedding dimension: 64
- Dimension per head: 16

### 5. Feed-Forward Network

Each Transformer block contains a feed-forward network.

Architecture:

```text
Input
  |
  v
Linear (64 → 256)
  |
  v
GELU Activation
  |
  v
Linear (256 → 64)
  |
  v
Output
```

### 6. Transformer Block

Each block contains:

- Multi-Head Causal Self-Attention
- Residual Connections
- Layer Normalization
- Feed-Forward Network

### 7. GPT Model

Combines all the components into a decoder-only Transformer.

The final linear layer projects hidden representations into vocabulary-sized logits.

These logits are used to predict the next character.

## Dataset

The project uses the TinyStories dataset from Hugging Face.

Dataset:
https://huggingface.co/datasets/roneneldan/TinyStories

The current download script retrieves the first 1,000 stories from the training split and combines them into:

```text
data/tinystories.txt
```

The model uses a character-level vocabulary constructed from this corpus.

## Training Configuration

| Parameter | Value |
|---|---:|
| Batch Size | 16 |
| Context Length | 64 |
| Embedding Dimension | 64 |
| Attention Heads | 4 |
| Head Dimension | 16 |
| Feed-Forward Hidden Dimension | 256 |
| Transformer Blocks | 2 |
| Learning Rate | 0.0003 |
| Optimizer | AdamW |
| Loss Function | Cross Entropy |
| Maximum Epochs | 30 |
| Early Stopping Patience | 5 |
| Train/Validation Split | 70/30 |

### Training Process

1. Load the training corpus.
2. Build the character vocabulary.
3. Encode text into token IDs.
4. Split tokens into training and validation sets.
5. Create input-target sequence pairs.
6. Initialize the GPT model.
7. Perform forward propagation.
8. Calculate cross-entropy loss.
9. Perform backpropagation.
10. Update model parameters using AdamW.
11. Evaluate validation loss.
12. Save the best-performing checkpoint.

### Early Stopping

Early stopping monitors validation loss.

Whenever validation loss improves, the model checkpoint is saved.

If validation loss does not improve for five consecutive epochs, training stops.

This helps prevent unnecessary training and reduces overfitting.

## Installation

Clone the repository:

```bash
git clone <your-repository-url>

cd transformer-from-scratch
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Download Dataset

Run:

```bash
python download_dataset.py
```

This downloads the selected TinyStories samples and creates:

```text
data/tinystories.txt
```

## Train the Model

From the project root:

```bash
python -m training.train
```

The training process saves the best model checkpoint to:

```text
checkpoints/gpt_model.pth
```

## Generate Text

After training, run:

```bash
python -m inference.generate
```

The generation process:

1. Loads the saved checkpoint.
2. Reconstructs the character tokenizer.
3. Encodes the input prompt.
4. Predicts the next character.
5. Samples from the probability distribution.
6. Appends the predicted character.
7. Repeats until the requested generation length is reached.

### Temperature Sampling

Temperature controls the randomness of generation.

| Temperature | Behaviour |
|---|---|
| 0.2 | More predictable |
| 0.8 | Balanced generation |
| 1.0 | Original probability distribution |
| 1.5 | More random |
| 2.0 | Highly random |

## Learning Objectives

This project explores the fundamental concepts behind GPT models:

- Character-level tokenization
- Trainable token embeddings
- Positional embeddings
- Query, Key, and Value projections
- Scaled dot-product attention
- Causal masking
- Multi-head attention
- Residual connections
- Layer normalization
- Feed-forward networks
- Transformer architecture
- Autograd and backpropagation
- Cross-entropy loss
- AdamW optimization
- Training and validation
- Overfitting and early stopping
- Autoregressive text generation
- Temperature-based sampling

## Future Improvements

- Implement learning-rate scheduling.
- Add dropout regularization.
- Experiment with larger training datasets.
- Implement pre-LayerNorm Transformer blocks.
- Add top-k and top-p sampling.
- Implement checkpoint-based training resumption.
- Optimize training using GPU acceleration.
- Experiment with subword tokenization (BPE).
- Compare model performance across different configurations.

## Current Status

Core decoder-only Transformer architecture implemented.

Training pipeline and autoregressive text generation implemented.

Currently experimenting with larger datasets, model capacity, and generalization.