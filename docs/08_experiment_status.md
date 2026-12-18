# Day 2 experiment status

## System checks

The local Python 3.13.1 virtual environment and downloaded
`HuggingFaceTB/SmolLM2-135M-Instruct` files were reused. No dependencies or
models were reinstalled. The host reports 15.7 GiB physical RAM; available RAM
varied during this task, with 1.47 GiB at the 20-step training preflight and
2.03 GiB at the final resource sample. The C: drive had about 119.62 GiB free.
An earlier CPU sample reported 100% load and identified an Intel Core
i5-12450H, differing from the i5-12500H in the supplied system description.
No active Python model process was found. The `ollama` command was unavailable
on PATH. No process was terminated.

## Existing baseline and five-step results

The existing baseline validation loss is 4.3252 (perplexity 75.58). The
preserved five-step rank-4 adapter has validation loss 4.2634 (perplexity
71.05), with 230,400 trainable parameters (0.171%) and 16.10 seconds of
measured training time. On the prior ten held-out prompts, seven baseline and
adapter responses were identical and three differed; the changed outputs did
not consistently improve. Fresh deterministic arithmetic diagnostics also
showed failures shared by the base and five-step adapter. These observations do
not establish a general quality improvement.

The stored base-versus-five-step response comparison is
`results/smollm2/comparison.json`; the separate deterministic arithmetic and
context tests are `results/smollm2/fresh-diagnostics.json`. Earlier per-run
generation speeds are not a controlled latency comparison.

## Approved 20-step LoRA experiment

The requested run was actually invoked with 20 optimizer steps, a fresh
adapter destination, the original training and validation files, and the
existing CPU/FP32/rank-4 configuration. The preflight measured 1.47 GiB
available RAM versus the unchanged 5.0 GiB requirement. The run returned
`skipped_insufficient_memory` before loading the model; zero optimizer steps
ran, and no new adapter was saved. The five-step adapter remains untouched.
The actual JSON result is `results/smollm2/lora-epoch1.json`.

The five-step run measured 16.10 seconds for five optimizer steps with
sequence length 128. A linear estimate for 20 steps is approximately 64.4
seconds of training/probe work, plus model load and validation. This is not a
measured 20-step result.

## Three-model comparison

`finetuning/compare_three_models.py` is prepared to generate fresh responses
from the base, five-step, and 20-step models sequentially with the same held-out
questions, system prompt, local chat template, and greedy decoding. It includes
the preserved arithmetic/context regressions and representative examples from
all six new categories. It requires a completed 20-step result and adapter,
and will check the inference RAM gate before loading any model. It has not been
run because the 20-step adapter does not exist.

After the 20-step run succeeds, invoke:

```powershell
.\venv\Scripts\python.exe -m finetuning.compare_three_models
```

The saved report will include actual responses and latencies. Exact-reference
match and arithmetic correctness are objective, limited measurements; broader
answer quality and relevance still need human review.

## Expanded dataset training proposal (not launched)

The prepared dataset contains 400 training, 51 validation, and 49 test
examples. `finetuning/train_advanced_lora.py` saves resumable LoRA, optimizer,
linear-scheduler, RNG, data-order, and progress state every ten optimizer
steps and at each epoch. It validates after every epoch, keeps the best
validation adapter, clips gradients, checks non-finite values and available
RAM, and responds to Ctrl+C at an optimizer-step boundary.

The generated plan selects sequence length 128 and proposes rank 8, alpha 16,
dropout 0.05, CPU FP32, four CPU threads, batch size 1, gradient accumulation
4, learning rate 0.0002, three epochs, and 300 optimizer steps. The measured
five-step time and the new/old dataset mean token lengths give an estimate of
987.1 seconds (about 16.5 minutes), excluding model load, validation, and
checkpoint I/O. The previous run peaked at 1.14 GiB process RSS and had 6.96
GiB minimum available system RAM; these are historical references, not a
guarantee. The 5 GiB pre-load and post-load gates remain in place.

The plan is saved at `results/smollm2/advanced-training-plan.json`. Running
`python -m finetuning.train_advanced_lora` only prints the plan; training
requires explicit approval and `--train`. It was not launched.

## Manual 20-step results and advanced-run handoff

The later manual 20-step LoRA run completed successfully. Its adapter is
`adapters/SmolLM2-135M-Instruct-lora-epoch1-manual`; the three-model report is
`results/smollm2/three-model-comparison-manual.json`. These artifacts are kept
unchanged. The comparison reports validation losses `4.4004` (base), `4.3478`
(five-step), and `4.0237` (20-step), with perplexities `81.48`, `77.31`, and
`55.91`.

The original comparison's arithmetic score required an output containing only
the exact numeric string. It did not credit correct calculations inside
explanations. The offline re-analysis separates numerical correctness from
numeric-only format compliance and retains exact-reference matching as a
lexical metric, not a complete answer-quality score. It writes a new additive
report without changing the original:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.compare_three_models --analyze-existing results\smollm2\three-model-comparison-manual.json --analysis-output results\smollm2\three-model-comparison-manual-analysis.json
```

The three saved validation losses were evaluated with the same
`data/validation.jsonl`, 128-token maximum sequence length, and
per-example-mean causal-LM loss function. Their different values are
model-dependent; the evaluation procedure and data are consistent.

All three models used a 64-token generation cap. The base, five-step, and
20-step outputs reached that cap on 14/20, 13/20, and 11/20 responses,
respectively. The original report did not save EOS/stop reasons, so these are
cap hits and possible truncations rather than a definitive truncation count.
Several capped responses end mid-sentence. New three-model comparisons use a
128-token cap and record whether generation stopped at EOS or at the cap.

The prepared advanced files contain 400 training, 51 validation, and 49 test
examples; the quality report verifies 500 rows, 100 arithmetic targets,
zero duplicates/leaks, and no truncated assistant targets at sequence length
128. Training masks prompt and padding labels with `-100`. The resumable run
uses CPU FP32, rank 8/alpha 16 LoRA on `q_proj` and `v_proj`, batch size 1,
gradient accumulation 4, three epochs, 100 optimizer steps per epoch, and
300 total steps. Checkpoints retain adapter, optimizer, scheduler, CPU RNG,
sample order, and progress. The saved plan's dataset hash matches the current
train and validation files. Its recorded 1.51 GiB available RAM is below the
unchanged 5 GiB start gate; training was not started here.

Run the training in a separate Windows CMD window, not in VS Code:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.train_advanced_lora --train
```

To resume, point `--resume` to an existing checkpoint directory. For example,
replace `step-0120` with the checkpoint step you want to continue from:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.train_advanced_lora --train --resume checkpoints\smollm2-advanced\step-0120
```

After training completes, evaluate the adapter against only the held-out
advanced test split (and the same advanced validation split for loss):

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.evaluate_lora --adapter-dir adapters\SmolLM2-135M-Instruct-lora-r8-advanced --test-path data\advanced\test.jsonl --validation-path data\advanced\validation.jsonl --output-path results\smollm2\advanced-test-evaluation.json --max-new-tokens 128 --no-baseline
```

## Latest advanced-run and hybrid-inference status

The advanced rank-8 LoRA training has since completed successfully: 300
optimizer steps, three epochs, 400 training examples, 51 validation examples,
and 49 test examples. Best validation loss was 2.3496 (perplexity 10.48); the
training duration was 1044.27 seconds. The adapter at
`adapters/SmolLM2-135M-Instruct-lora-r8-advanced`, checkpoints, and existing
`results/smollm2/advanced-test-evaluation.json` are preserved.

The saved advanced evaluation measured 0/10 arithmetic answers correct and
0/49 exact reference matches. Its average generation speed was 13.96
tokens/second, mean latency 0.88 seconds, and no response was truncated.
These are adapter-only results; the base model has not yet been evaluated
against the same complete advanced test/validation splits.

The reproducible base-versus-advanced-adapter comparison now has a separate
entry point. It evaluates both models sequentially with the same 49 test
examples, 51 validation examples, shared system prompt and chat template,
greedy 128-token generation, and validation-loss procedure. It writes a new
comparison file and leaves the existing adapter-only evaluation untouched.
Run it in a standalone CMD window when the RAM gate passes:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.compare_advanced_models
```

The comparator checks for at least 1.5 GiB available before each load and
requires at least 0.75 GiB remaining after loading. The live comparison has
not been run; automated tests do not load either language model.

The dataset audit found repeated prompt templates in each split: 52 of 192
training templates (260 examples), 7 of 36 validation templates (22 examples),
and 6 of 30 test templates (25 examples). Eighteen template signatures are
shared across splits. It found no exact cross-split prompts and no repeated
normalized arithmetic expressions across splits. Forty-three cross-split
prompt pairs met the 0.92 lexical-similarity review threshold. These are
potential review flags, not proof of semantic leakage; paraphrases may also be
missed. The existing quality report's zero near-duplicates uses its separate
full-example/expression criteria.

Calculator regression checks are separate from raw model evaluation. The
offline calculator report uses only the ten held-out arithmetic examples and
does not use them for training:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.evaluate_calculator
```

The hybrid terminal uses deterministic math parsing, lexical retrieval over
reviewed entries in `data/knowledge_base.jsonl`, and model fallback for other
requests. It prints retrieved local references and keeps calculator outcomes
out of model-only scores. See `docs/09_calculator_and_tool_use.md` for the
chat command and routing details.
