# Lesson 4: A tiny decoder-only Transformer

For each token position, self-attention creates query, key, and value vectors.
It compares queries to keys, scales the scores by the square root of the head
dimension, applies softmax, and uses the resulting weights to mix values:

`Attention(Q,K,V) = softmax(QK^T / sqrt(d)) V`

Multi-head attention repeats this operation in parallel. A causal mask hides
future positions so that the model can only use the current and earlier
tokens. Transformer blocks add residual connections, layer normalization, and
a feed-forward network. Token and positional embeddings provide the initial
representations.

The implementation is split across `model/attention.py`,
`model/feedforward.py`, `model/transformer.py`, and `model/gpt.py`. The model
predicts a distribution over the next token at each position.

**Analogy:** attention is a set of readers deciding which earlier notes matter
for the next word; the causal mask keeps them from reading ahead.

**Practice:** change the batch size and sequence length in a test and trace the
resulting `(batch, sequence, vocabulary)` logits shape.
