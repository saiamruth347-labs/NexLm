# LLM engineering concepts: a practical reference

Each section gives a plain-language idea, an analogy, a small example with
expected output, a NexLM connection, and a practice task. Formulas are included
where they are useful.

## Text and representations

### Tokens and tokenization

**Simple idea / analogy:** Tokenization breaks text into pieces a model can
process, like cutting a sentence into tiles before arranging it.

**Formula:** A tokenizer maps text to token IDs: `text -> [id_1, ..., id_n]`.

**Example:**

```python
print(list("NexLM"))
```

Output: `['N', 'e', 'x', 'L', 'M']`. This character example is not how the
SmolLM2 BPE tokenizer splits the name.

**NexLM / exercise:** NexLM has a 511-token custom BPE vocabulary and reuses
SmolLM2's downloaded tokenizer. Compare their token counts for one sentence.

### Embeddings

**Simple idea / analogy:** An embedding turns a token ID into a learned list of
numbers, like giving each word a coordinate card.

**Formula:** For token ID `i`, the embedding lookup is `e_i = E[i]`.

**Example:**

```python
table = {"cat": [1.0, 0.0], "dog": [0.8, 0.2]}
print(table["cat"])
```

Output: `[1.0, 0.0]`.

**NexLM / exercise:** The Transformer starts with token embeddings plus
position information. Inspect the embedding layer shape in
`model/attention.py`; change the example to add a third token.

## Attention and Transformers

### Attention mechanism

**Simple idea / analogy:** Attention lets a token look back at useful notes
before choosing what to write next.

**Formula:** `Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V`.

**Example:**

```python
import math

scores = [1 / math.sqrt(2), 0]
weights = [math.exp(score) for score in scores]
weights = [value / sum(weights) for value in weights]
answer = weights[0] * 10 + weights[1] * 20
print(round(answer, 2))
```

Output: `13.3`.

**NexLM / exercise:** NexLM's self-attention masks future positions. Change
the values to `[0, 1]` and calculate the weighted result.

### Query, Key, and Value

**Simple idea / analogy:** A query is a search request, keys are labels on
available notes, and values are the note contents.

**Formula:** `Q = XW_Q`, `K = XW_K`, and `V = XW_V`.

**Example:**

```python
query, key, value = [1, 0], [0, 1], [4, 9]
print(len(query), len(key), len(value))
```

Output: `2 2 2`.

**NexLM / exercise:** SmolLM2 LoRA targets `q_proj` and `v_proj`. Find those
module names in the model inspection output and note which projection is not
selected.

### Multi-head attention

**Simple idea / analogy:** Multiple heads are several readers that inspect the
same text for different relationships.

**Formula:** Each head computes attention independently; their outputs are
concatenated and projected.

**Example:**

```python
vector = [1, 2, 3, 4]
heads = [vector[:2], vector[2:]]
print(heads)
```

Output: `[[1, 2], [3, 4]]`.

**NexLM / exercise:** NexLM's tiny model uses multiple attention heads. Change
the vector and split it into four heads of equal width.

### Transformer architecture

**Simple idea / analogy:** A Transformer block is a repeated workshop: gather
context with attention, transform features with an MLP, and pass information
through residual paths.

**Formula:** A decoder-only model repeatedly applies masked attention and
feed-forward transformations before projecting to vocabulary logits.

**Example:**

```python
parts = ["token_embedding", "position", "causal_attention", "mlp", "lm_head"]
print(" -> ".join(parts))
```

Output: `token_embedding -> position -> causal_attention -> mlp -> lm_head`.

**NexLM / exercise:** Follow one input tensor through `model/gpt.py` and write
down its shape after each block.

## Learning and adaptation

### Pretraining

**Simple idea / analogy:** Pretraining is broad practice predicting the next
piece of text, like learning language patterns by repeatedly completing a
sentence.

**Formula:** Given tokens `x_1 ... x_t`, train the model to predict
`x_2 ... x_(t+1)`.

**Example:**

```python
tokens = ["Nex", "LM", "learns"]
print(list(zip(tokens[:-1], tokens[1:])))
```

Output: `[('Nex', 'LM'), ('LM', 'learns')]`.

**NexLM / exercise:** TinyGPT pretraining uses shifted input/target windows.
Change the token list and write its next-token pairs.

### Supervised fine-tuning

**Simple idea / analogy:** Fine-tuning is coaching a pretrained model with
examples of prompts and preferred responses.

**Formula:** Minimize cross-entropy on target response tokens while ignoring
prompt and padding positions.

**Example:**

```python
messages = [
    {"role": "user", "content": "What is 2 + 2?"},
    {"role": "assistant", "content": "4"},
]
print(messages[-1]["role"], messages[-1]["content"])
```

Output: `assistant 4`.

**NexLM / exercise:** The supervised encoder uses the local chat template and
labels only the final assistant answer. Inspect `labels` for one dataset row.

### LoRA rank and alpha

**Simple idea / analogy:** LoRA adds a small adjustable side path beside
frozen model weights; rank controls its width and alpha scales its effect.

**Formula:** `W_effective = W + (alpha / r) * B * A`.

**Example:**

```python
rank, alpha = 4, 8
print(alpha / rank)
```

Output: `2.0`.

**NexLM / exercise:** The smoke adapter used rank 4/alpha 8; the unlaunched
expanded configuration proposes rank 8/alpha 16. Compare their scaling and
estimate why rank changes parameter count.

### Frozen and trainable parameters

**Simple idea / analogy:** Frozen parameters are a reference book that is not
rewritten; trainable parameters are the small set of notes being edited.

**Formula:** Trainable percentage is
`100 * trainable_parameters / total_parameters`.

**Example:**

```python
print(f"{100 * 230_400 / 134_745_408:.3f}%")
```

Output: `0.171%`.

**NexLM / exercise:** The five-step run measured 230,400 trainable LoRA
parameters. Verify that every trainable name contains `lora_` and targets
`q_proj` or `v_proj`.

### Batch size

**Simple idea / analogy:** Batch size is how many examples are examined
together before gradients are accumulated.

**Formula:** Effective batch with accumulation is
`micro_batch_size * accumulation_steps`.

**Example:**

```python
print(1 * 4)
```

Output: `4`.

**NexLM / exercise:** The LoRA configuration processes one example at a time
and accumulates four micro-batches. Trace how many examples contribute to one
update.

### Gradient accumulation

**Simple idea / analogy:** Accumulation adds several small work slips before
submitting one combined update.

**Formula:** `g = (g_1 + ... + g_k) / k` for `k` equally weighted
micro-batches.

**Example:**

```python
losses = [2.0, 4.0, 3.0, 1.0]
print(sum(losses) / len(losses))
```

Output: `2.5`.

**NexLM / exercise:** Change the number of micro-batches while keeping the
effective batch size fixed, then explain the memory tradeoff.

### Optimizer steps

**Simple idea / analogy:** An optimizer step is one committed parameter
update, regardless of how many micro-batches built its gradient.

**Formula:** Steps per epoch are approximately
`ceil(training_examples / effective_batch_size)`.

**Example:**

```python
import math

print(math.ceil(400 / 4) * 3)
```

Output: `300`.

**NexLM / exercise:** The proposed advanced run has 100 updates per epoch.
Check the total for three epochs and compare it with the five-step smoke test.

### Epochs

**Simple idea / analogy:** An epoch is one complete pass through every
training example, like one full review of a workbook.

**Formula:** `epochs = complete passes through the training split`.

**Example:**

```python
examples, epochs = 400, 3
print(examples * epochs)
```

Output: `1200` example presentations.

**NexLM / exercise:** Explain why 1,200 presentations are not necessarily
1,200 optimizer steps when gradient accumulation is four.

## Loss, validation, and checkpoints

### Cross-entropy loss

**Simple idea / analogy:** Cross-entropy penalizes the model when it gives the
correct next token a low probability.

**Formula:** For target probability `p`, `loss = -log(p)`.

**Example:**

```python
import math

print(round(-math.log(0.8), 4))
```

Output: `0.2231`.

**NexLM / exercise:** NexLM calculates loss only for assistant target tokens.
Compare how the penalty changes when the target probability is 0.4.

### Validation loss

**Simple idea / analogy:** Validation is a practice quiz that is not used to
change the model weights.

**Formula:** Average cross-entropy over held-out validation target tokens.

**Example:**

```python
losses = [1.0, 2.0, 3.0]
print(sum(losses) / len(losses))
```

Output: `2.0`.

**NexLM / exercise:** Compare base validation loss 4.3252 to the historical
five-step result 4.2634, and explain why this alone does not prove better
answers.

### Perplexity

**Simple idea / analogy:** Perplexity summarizes how uncertain a model is
about the next token, like an average branching factor.

**Formula:** `perplexity = exp(cross_entropy_loss)`.

**Example:**

```python
import math

print(round(math.exp(4.2633507967), 2))
```

Output: `71.05`.

**NexLM / exercise:** Compute perplexity for loss 4.3252 and compare tokenizers
before comparing perplexity across different models.

### Overfitting and underfitting

**Simple idea / analogy:** Overfitting is memorizing practice questions;
underfitting is not learning enough to answer even the basic ones.

**Signal:** Training loss falling while validation loss rises suggests
overfitting. Both losses staying high can indicate underfitting.

**Example:**

```python
training, validation = [4.0, 2.0], [4.1, 4.8]
print(training[-1] < training[0] and validation[-1] > validation[0])
```

Output: `True`.

**NexLM / exercise:** Plot the training and validation losses after each epoch
and decide whether another epoch is justified.

### Checkpoint saving and resuming

**Simple idea / analogy:** A checkpoint is a bookmark that records where a
training run stopped and enough state to continue consistently.

**Useful state:** Adapter/model weights, optimizer, scheduler, RNG, data order,
epoch, optimizer step, and dataset identity.

**Example:**

```python
checkpoint = {"step": 20, "epoch": 1, "optimizer_state": "saved"}
print(checkpoint["step"], checkpoint["epoch"])
```

Output: `20 1`.

**NexLM / exercise:** TinyGPT already supports resume. The prepared advanced
LoRA runner saves every ten updates and validates after each epoch. Inspect a
saved `progress.json` after a future approved run.

## Data, evaluation, and tools

### Dataset engineering

**Simple idea / analogy:** Dataset engineering is designing a balanced,
well-labeled workbook and keeping exam questions out of the practice pages.

**Checks:** Category coverage, valid answers, exact/near duplicates, split
leakage, token lengths, and target preservation.

**Example:**

```python
counts = {"train": 400, "validation": 51, "test": 49}
print(sum(counts.values()))
```

Output: `500`.

**NexLM / exercise:** Review `data/advanced/quality-report.json` and explain
why the 156+67 regression prompts are outside the training split.

### Model evaluation

**Simple idea / analogy:** Evaluation is a fair exam: models receive the same
questions and rules, and results are scored with declared criteria.

**Measurements:** Exact-match and arithmetic correctness can be objective;
clarity, relevance, and helpfulness require human judgment.

**Example:**

```python
expected, actual = "223", "223"
print(expected == actual)
```

Output: `True`.

**NexLM / exercise:** The three-model comparison script uses sequential model
loading and identical decoding. Review its actual response file before making
a quality claim.

### Tool-assisted language models

**Simple idea / analogy:** A tool-using assistant is a coordinator that asks a
reliable specialist to do a bounded job, then explains the returned result.

**Flow:** User request -> validated tool call -> deterministic result ->
assistant response.

**Example:**

```python
from finetuning.calculator import calculate

print(calculate("20% of 150"))
```

Output: `30`.

**NexLM / exercise:** The calculator uses restricted AST parsing, not
`eval()`. Keep its answer labeled as a tool result, separate from the model's
independent arithmetic accuracy.

## Data and deployment concepts

### Artificial intelligence

Artificial intelligence (AI) is the field of building computer systems that
perform tasks such as language processing, perception, or decision support.
A local assistant answering a question is one practical AI application; its
output can still be wrong and does not imply human-like understanding.

### Machine learning

Machine learning uses examples and an objective to adjust a model so it
captures useful patterns. For example, training updates neural-network
weights to reduce measured prediction loss; performance must be checked on
separate data because learned patterns may not generalize.

### Deep learning

Deep learning is machine learning that uses neural networks with multiple
learned layers. A vision model may build simple edges into richer image
features across layers; extra depth costs computation and does not guarantee
accurate results.

### Data science

Data science combines domain questions, data preparation, analysis, and
modeling to produce evidence that supports a decision. For example, a team
might clean sales records, compare seasonal patterns, and validate a demand
forecast; biased, incomplete, or poorly collected data can make its
conclusions misleading.

### Data analytics

Data analytics examines data to describe patterns and help answer practical
questions, often with summaries, comparisons, or visualizations. A store can
group weekly sales by product to find changes; an observed association alone
does not establish cause, and missing data can distort a result.

### Python programming

Python is a general-purpose programming language used for scripts, data work,
and machine learning. For example, `sum([2, 3])` returns 5; Python packages
and runtime behavior vary by environment, and untrusted input should not be
executed as code.

### QLoRA

QLoRA combines a frozen, quantized base model with trainable LoRA adapters to
reduce memory use during fine-tuning. A typical setup loads base weights in
4-bit form and computes adapter updates at a supported higher precision;
hardware, kernels, and quantization choices affect compatibility and quality.

### Retrieval-augmented generation

Retrieval-augmented generation (RAG) retrieves relevant passages from a
knowledge collection and supplies them as context to a language model. A
local assistant can return a reviewed definition with its source; retrieval
may miss evidence or find a poor match, so similarity alone is not proof and
unsupported answers should be withheld.

### AI hallucinations

An AI hallucination is a fluent-sounding response that is false or
unsupported by evidence. A made-up citation is one example; checking
sources, using bounded deterministic tools, and expressing uncertainty can
reduce risk but cannot guarantee correctness.

### Quantization

Quantization represents model values with fewer bits than a higher-precision
representation to reduce storage or memory requirements. A quantized model
may be easier to run on limited hardware; speed and quality depend on the
method and runtime, and reduced precision can change outputs.

### Model inference

Inference is using a trained model to produce outputs for new inputs, such
as generating text one token at a time. NexLM runs SmolLM2 locally on CPU;
inference uses memory and compute, and generated text can be incomplete or
incorrect even when it reads fluently.
