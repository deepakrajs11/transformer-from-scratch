initial model configuration

| Parameter | Value | Meaning |
|---|---:|---|
| Vocabulary size | 5,000 | Maximum number of tokens |
| Context length | 128 | Maximum input sequence length |
| Model dimension | 128 | Embedding dimension |
| Attention heads | 4 | Number of parallel heads |
| Head dimension | 32 | 128 / 4 |
| Transformer blocks | 4 | Number of stacked blocks |
| FFN hidden dimension | 512 | Intermediate FFN dimension |
| Dropout | 0.1 | Regularization |
| Batch size | 16 | Training sequences per batch |

Our architecture will be:
Input Text
    |
    v
Tokenizer
    |
    v
Token IDs
    |
    v
Token Embedding
    +
Positional Embedding
    |
    v
Transformer Block 1
    |
    v
Transformer Block 2
    |
    v
Transformer Block 3
    |
    v
Transformer Block 4
    |
    v
Final Layer Normalization
    |
    v
Linear Output Layer
    |
    v
Next Token Probabilities

Each Transformer block contains:
Input
  |
  v
Multi-Head Self-Attention
  |
  v
Residual Connection + LayerNorm
  |
  v
Feed-Forward Network
  |
  v
Residual Connection + LayerNorm
  |
  v
Output