# Lesson 5: Pretraining and evaluation

Next-token training uses inputs and targets that are shifted by one token. For
example, the input `abcd` has target `bcde`. The model is optimized with
cross-entropy loss. Text is split into training and validation partitions
before sequence windows are created, so no window crosses the partition
boundary.

The default educational configuration is a small CPU model. A smoke run uses
context length 32, embedding size 64, four heads, two layers, batch size 2,
and 20 steps. It trains, records validation loss and perplexity, saves model
weights/config/tokenizer, reloads the checkpoint, and generates a short sample.
The tiny model is an educational example, not a substitute for Llama or
ChatGPT.

```powershell
ollama stop llama3:latest
.\venv\Scripts\python.exe -m training.pretrain --smoke-test
.\venv\Scripts\python.exe -m training.evaluate
```

Only stop the Ollama model when you are ready to free its memory for training.
The Ollama server itself does not need to be stopped.

The original 20-step checkpoint has model weights and configuration but no
optimizer state. It was left unchanged; an independent seeded run used the same
architecture, saved a resumable checkpoint at 100 steps, and continued to 500.
The TinyGPT vocabulary is 45 characters. The separately trained BPE tokenizer
has 511 entries; it was not used by this character-level GPT.

| Total steps | Train loss | Validation loss | Perplexity | Cumulative time |
|---:|---:|---:|---:|---:|
| 100 | 2.9882 | 2.9023 | 18.216 | 6.03 s |
| 500 | 2.5429 | 2.6148 | 13.665 | 16.60 s |

Separate training and validation graphs, prompts, and resource samples are
saved in `results/tinygpt-extended/step-100/` and
`results/tinygpt-extended/step-500/`. The generated text is still rough
character sequences, not useful assistant output.

**Analogy:** training is practicing with examples; validation is a separate
quiz used to check whether the model learned patterns beyond its practice set.

**Practice:** compare training and validation loss, then change the context
length or number of smoke-test steps and run again.
