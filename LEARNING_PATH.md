# NexLM learning path

The order below builds understanding from using a local model to training a
small one. Completed steps have been executed in this workspace; later items
remain separate milestones.

## Completed

1. **Local LLM inference and Python integration** — Ollama's local tags,
   generation, chat, streaming, and running-model APIs; prompt and temperature
   settings.
2. **Numerical foundations** — arrays, tensor shapes, matrix operations,
   weights, biases, activations, loss, gradient descent, and backpropagation.
3. **A learning neural network** — fit `y = 2x + 1`; compare its learned
   parameters and loss curve.
4. **Embeddings and tokenization** — use a character tokenizer, handle unknown
   characters, and train a local BPE tokenizer.
5. **Transformer components** — token/position embeddings, causal
   multi-head attention, feed-forward blocks, residual connections, and
   next-token logits.
6. **TinyGPT pretraining** — run the 20-step CPU smoke test, then train a
   separate reproducible run to 100 and resume it to 500 steps. The original
   checkpoint remains unchanged. Validation loss fell from 2.9023 at 100
   steps to 2.6148 at 500, though generated samples remain rough characters.
7. **Pretrained-model baseline** — download SmolLM2-135M-Instruct, verify its
   chat template and query/value projections, prepare 100 instruction
   examples, and record CPU baseline responses for all ten held-out questions.

## Completed experiments and next work

8. **LoRA smoke fine-tuning** — completed five CPU optimizer steps with rank-4
   q/v adapters. Validation loss was 4.2634 (perplexity 71.05); the safetensors
   adapter is in `adapters/SmolLM2-135M-Instruct-lora-r4`. This was a smoke
   test, not meaningful task-specific fine-tuning.
9. **Inference diagnosis** — checked template formatting, recent-turn history,
   attention masks, EOS, response decoding, and adapter load. Fresh deterministic
   base/LoRA tests produced the same answers: both returned 123 for standalone
   156+67, but 223 after a 100-apples story, and both gave a long irrelevant
   response to 2+3. This points to base-model arithmetic/instruction-following
   limits, not an inference-path or LoRA-specific regression.
10. **Dataset engineering** — completed a separate 500-example dataset with
    100 examples each for AI/ML, Python/CS, and arithmetic; 75 each for
    instruction following and multi-turn context; and 50 reasoning examples.
    The split is 400/51/49. All 100 arithmetic answers were verified, exact
    and near-duplicate checks passed, and the tokenizer analysis selected 128
    tokens (maximum observed length 101) without truncating assistant targets.
    The original 100-example dataset is unchanged.
11. **Twenty-step LoRA experiment** — attempted with the requested separate
    adapter/output paths, then safely skipped before model loading because
    only 1.47 GiB was available against the unchanged 5 GiB gate. No optimizer
    steps ran and no adapter was created. The result is recorded in
    `results/smollm2/lora-epoch1.json`.
12. **Three-model evaluation** — a separate historical comparison covers base,
    five-step, and twenty-step models. The new fair base-versus-advanced-LoRA
    comparison uses the full 49-example test split and 51-example validation
    split; its guarded standalone command is in Phase 4 below.
13. **Advanced LoRA fine-tuning** — completed 300 CPU optimizer steps over
    three epochs with rank 8, 400 training examples, 51 validation examples,
    and 49 held-out test examples. Best validation loss was 2.3496; the
    adapter and report remain at their existing paths.
14. **Local deployment** — Streamlit and FastAPI are intentionally deferred.

## Phase 4: hybrid AI intelligence

The local SmolLM2 terminal interface now separates three inference modes:
`base` uses only the pretrained model, `lora` uses only the advanced adapter,
and `hybrid` routes supported math to the safe calculator, relevant concept
questions to the local knowledge base, and other requests to the selected
model. `/model base|lora` switches the underlying model; `/mode
base|lora|hybrid` changes routing; `/reset` clears conversation history.
Model switching unloads the current model before loading the next one.

### New ideas in plain language

- **Tool calling:** the application, not the small language model, recognizes
  supported arithmetic and calls a restricted calculator. For example,
  `What is 47 plus 58?` returns the computed number `105`. Unsupported
  mathematical forms are declined instead of guessed.
- **Request routing:** a router is like a switchboard. It chooses the
  calculator, a knowledge search, or the language model based on deterministic
  rules and retrieved evidence. Model-only modes bypass the tools.
- **RAG (retrieval-augmented generation):** before answering a relevant
  knowledge question, NexLM searches a small offline set of reviewed entries
  and adds the best passages to the model's prompt. The terminal prints the
  local source references. This is lexical search; it does not download a
  large embedding model.
- **Hallucinations:** a language model can produce a fluent but unsupported
  answer. RAG can help ground a response, but retrieval may miss evidence and
  a cited passage does not prove that the generated text is correct. If no
  useful source is found, the model is instructed to express uncertainty and
  no citation is printed.
- **Fair evaluation:** exact wording, arithmetic numeric correctness, and
  numeric-only response formatting are separate measurements. Semantic
  correctness is marked for human review, not guessed by an automatic exact
  match. Calculator and retrieval answers are kept out of raw model scores.

The base-versus-advanced-LoRA comparator uses the same 49 test examples, 51
validation examples, system prompt, local chat template, greedy generation
settings, CPU/FP32 setup, and validation-loss procedure. It loads the two
models sequentially, records split hashes, and audits repeated templates and
potential cross-split prompt overlap. The new report is separate from the
preserved `results/smollm2/advanced-test-evaluation.json`. The model
comparison itself should be run from a separate CMD window only when the RAM
gate is met:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.compare_advanced_models
```

Start interactive hybrid chat with:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.inference --mode hybrid --model lora --temperature 0 --max-new-tokens 128
```

For example, enter `What is 47 plus 58?`, then `Explain LoRA simply`, then
`/reset` or `/exit`. You can switch to base-model-only mode with `/mode base`
and back to hybrid with `/mode hybrid`.

Run the automated checks without loading a language model:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m pytest
```

Calculator regression results are written separately, using the existing ten
arithmetic test examples only as held-out checks and never as training data:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.evaluate_calculator
```

The comparison command writes `results/smollm2/advanced-base-vs-lora-comparison.json`
only after it successfully finishes; it does not overwrite the existing
evaluation report. A live model comparison remains dependent on local RAM and
is not implied by running the offline automated tests.

The host was reported to have 15.7 GiB physical RAM. During the earlier
20-step preflight, available memory was 1.47 GiB, then 2.66 GiB after dataset
preparation; both were below that training run's 5 GiB requirement. The
five-step smoke test peaked at
1.14 GiB process RSS and had 6.96 GiB minimum available RAM; its measurements
are historical, not predictions for today's load.

## Useful commands

From the NexLM project folder:

```powershell
.\venv\Scripts\python.exe -m local_llm.chat
.\venv\Scripts\python.exe foundations/01_numpy_basics.py
.\venv\Scripts\python.exe foundations/05_neural_network.py
.\venv\Scripts\python.exe -m tokenizer.train_bpe
.\venv\Scripts\python.exe -m training.pretrain --smoke-test
.\venv\Scripts\python.exe -m training.evaluate
.\venv\Scripts\python.exe -m training.extended_pretrain --steps 100
.\venv\Scripts\python.exe -m training.extended_pretrain --steps 500 --resume .\checkpoints\tinygpt-extended\step-100.pt
.\venv\Scripts\python.exe -m finetuning.prepare_instructions
.\venv\Scripts\python.exe -m finetuning.download_model
.\venv\Scripts\python.exe -m finetuning.baseline
.\venv\Scripts\python.exe -m finetuning.train_lora
.\venv\Scripts\python.exe -m finetuning.inference --model base --temperature 0
.\venv\Scripts\python.exe -m finetuning.diagnose_inference
.\venv\Scripts\python.exe -m finetuning.prepare_advanced_dataset
.\venv\Scripts\python.exe -m finetuning.train_advanced_lora
.\venv\Scripts\python.exe -m pytest
```

Try the calculator in Python without loading a language model:

```powershell
.\venv\Scripts\python.exe -c "from finetuning.calculator import calculate; print(calculate('20% of 150'))"
```

After closing unused applications, rerun the approved 20-step experiment from
PowerShell in the project directory:

```powershell
Set-Location C:\Users\saiam\NexLM
.\venv\Scripts\python.exe -m finetuning.train_lora --optimizer-steps 20 --adapter-dir .\adapters\SmolLM2-135M-Instruct-lora-epoch1 --output-path .\results\smollm2\lora-epoch1.json
```

This preserves the five-step adapter. Do not start the expanded dataset run
until you approve it; its plan-only command is:

```powershell
.\venv\Scripts\python.exe -m finetuning.train_advanced_lora
```

The `--train` flag is required to launch that separate 300-step run.
