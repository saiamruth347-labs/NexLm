# NexLM

NexLM is a local learning workspace for connecting Python to Ollama and studying
how language models work. The first milestone uses the already-installed
`llama3:latest` model through Ollama's local HTTP API.

## Implemented milestones

- `system_check.py` reports the Python executable, CPU, RAM, disk space, and
  installed Ollama models.
- `local_llm/client.py` provides reusable generation, chat, streaming, model
  listing, and running-model listing methods.
- `local_llm/chat.py` runs a streaming, multi-turn terminal chat. `/clear`
  resets its history and `/exit` quits.
- `local_llm/benchmark.py` measures a real request and saves Ollama-reported
  timing/token metrics plus system CPU and available RAM measurements to
  `results/benchmark.json` when run.
- `local_llm/prompt_experiment.py` compares temperatures 0.2, 0.7, and 1.5.
- `foundations/` contains ten runnable numerical and neural-network lessons.
- `tokenizer/` contains a from-scratch character tokenizer and a local-corpus
  BPE training script.
- `model/` and `training/` contain TinyGPT plus its smoke-test and resumable
  100-to-500-step training workflows.
- `finetuning/` contains the approved SmolLM2 download, guarded LoRA training,
  sequential model evaluation, advanced dataset preparation, resumable training,
  interactive chat, a restricted arithmetic calculator, request routing, and
  local lexical retrieval.

The five-step LoRA smoke test completed and its adapter is saved. Fresh
deterministic arithmetic tests returned identical base/LoRA responses,
including an incorrect standalone sum, identifying a base-model capability
limit rather than an inference regression. The approved 20-step experiment was
attempted but safely skipped before model loading because only 1.47 GiB of RAM
was available (5 GiB is required). The later advanced rank-8 run completed
300 optimizer steps over three epochs using 400 training, 51 validation, and
49 test examples; its best validation loss was 2.3496. The advanced adapter
and evaluation report are preserved. Dashboard and API-server deployment have
not been started.

## Project layout

```text
NexLM/
├── foundations/     # Ten runnable math and neural-network lessons
├── local_llm/       # Ollama client, chat, benchmark, and prompt experiment
├── tokenizer/       # Character tokenizer and local BPE trainer
├── model/           # Decoder-only Transformer components
├── training/        # TinyGPT pretraining, resume, evaluation, monitoring
├── finetuning/      # SmolLM2 baseline, JSONL prep, PEFT LoRA scripts
├── data/            # Original corpus plus separate 100- and 500-example data
├── tests/           # Client, tokenizer, model, and dataset tests
├── docs/            # Concept lessons in learning order
├── checkpoints/     # Created by successful training scripts
├── models/          # Downloaded base model; ignored by Git
└── results/         # Benchmark, loss graphs, and inference reports
```

## Windows setup

The existing `venv` is reused. Create it only if it does not exist:

```powershell
python --version
if (-not (Test-Path .\venv\Scripts\python.exe)) { python -m venv venv }
.\venv\Scripts\python.exe -m pip check
```

For a new or incomplete environment only, install the core requirements with
`.\venv\Scripts\python.exe -m pip install -r requirements-core.txt`. Skip
installation when the existing environment is working.

Keep the Ollama server running in a separate terminal. If it is not already
running, start it with:

```powershell
ollama serve
```

Check the environment and local model:

```powershell
.\venv\Scripts\python.exe system_check.py
```

Start the chat:

```powershell
.\venv\Scripts\python.exe -m local_llm.chat
```

Chat options can be set on the command line, for example:

```powershell
.\venv\Scripts\python.exe -m local_llm.chat --temperature 0.2 --max-tokens 64 --system-prompt "Explain concepts for a beginner."
```

Use `--help` to see all options, including model, context length, top-k, and
top-p.

The earlier entry point also works:

```powershell
.\venv\Scripts\python.exe chat.py
```

Run the local client tests without contacting Ollama:

```powershell
.\venv\Scripts\python.exe -m pytest
```

## Training foundations and TinyGPT

This workspace already has CPU-only PyTorch and the training dependencies.
For a new environment, install only missing packages:

```powershell
.\venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements-training.txt
```

Study the lessons in `docs/01_llm_foundations.md` through
`docs/05_pretraining.md`. Run the foundation examples individually as needed.
Before training, unload Llama 3 to free memory, then run only the short smoke
test:

```powershell
ollama stop llama3:latest
.\venv\Scripts\python.exe -m training.pretrain --smoke-test
.\venv\Scripts\python.exe -m training.evaluate
```

The smoke test writes its checkpoint, config, tokenizer, and loss plot only
when run. It does not download a pretrained model or launch another server.

The original 20-step TinyGPT checkpoint was not changed. Because it lacks
optimizer state, a separate seed-42 run trained to 100 steps and resumed to
500. Its detailed metrics and separate loss graphs are under
`results/tinygpt-extended/`. The checkpoint's character vocabulary has 45
entries; the distinct BPE tokenizer has 511.

| Total steps | Train loss | Validation loss | Perplexity | Cumulative time |
|---:|---:|---:|---:|---:|
| 100 | 2.9882 | 2.9023 | 18.216 | 6.03 s |
| 500 | 2.5429 | 2.6148 | 13.665 | 16.60 s |

At 500 steps, the training process peaked at 319 MB RSS, system available RAM
bottomed at 2.28 GB, and sampled system CPU averaged 76.6% (peak 97.2%). The
model's sample text is still rough character output.

## SmolLM2 baseline and guarded LoRA

The approved `HuggingFaceTB/SmolLM2-135M-Instruct` model is downloaded under
the Git-ignored `models/` folder. Python 3.13.1 compatibility was verified with
CPU-only PyTorch 2.15.0, Transformers 5.27.0, PEFT 0.22.0, Accelerate 1.16.0,
Datasets 5.2.0, and Safetensors 0.8.0. No CUDA or bitsandbytes was installed.

The original model was run on CPU against all ten held-out questions before
fine-tuning. Actual validation loss was 4.3252 (perplexity 75.579); the ten
greedy responses produced 640 tokens in 44.213 seconds (14.48 tokens/second).
The baseline JSON contains the individual prompts and responses. Some answers
are incorrect, so no quality improvement is claimed.

The 100 original examples cover Python, AI, machine learning, deep learning,
data science, and Transformers; they are split into 80 training, 10 validation,
and 10 held-out test rows. The preparation script verifies duplicates and
near-duplicates across split boundaries.

LoRA uses the official chat template, masks prompt and padding positions from
cross-entropy, freezes the base model, and targets verified `q_proj`/`v_proj`
modules. Its update is `W_effective = W + (alpha / r) * B * A`; the prepared
settings are rank 4, alpha 8, dropout 0.05, batch 1, sequence length 128,
gradient accumulation 4, learning rate 0.0002, and FP32 CPU execution. The
five-step smoke test completed with the configured 5 GB safeguards. It trained
230,400 LoRA parameters (0.171% of the adapted model) for 16.10 seconds. The
fixed-probe loss decreased from 3.8219 initially to 3.7195 after step 5;
validation loss was 4.2634 (perplexity 71.05), versus the base model's 4.3252
(75.58). Peak process RSS was 1.14 GB and minimum available system RAM was
6.96 GB. These five steps are only a smoke test, not evidence of useful
fine-tuning.

### Memory diagnosis and safeguards

The 15.7 GB system has fluctuated between 2.15 and 3.12 GB available RAM during
diagnosis (80.1% to 86.3% used in those samples). In one memory sample, the
14 GB pagefile used 1.05 GB (7.52%), with a 5.06 GB recorded peak; committed
memory was 23.97 of 29.70 GB. Thus, the pagefile is enabled and is not full.
Windows Memory Compression used about 2.0 GB in the process snapshot. VS Code
processes together reported about 2.62 GB working set (shared pages may be
counted more than once), including Copilot runtime. Two VS Code-launched Git
status helpers each used about 254 MB while scanning
the `C:\Users\saiam` repository root. Chrome, ChatGPT Classic, and WSL were
also present. No model-serving, Ollama, or active Python training process was
found during the earlier diagnosis. The completed LoRA smoke test later began
with 7.79 GB available, fell to 6.96 GB at its minimum, and peaked at 1.14 GB
process RSS.

For more headroom, save work and close unused applications normally: unused
VS Code windows (which also stop Copilot/Git helpers), Chrome if not needed,
ChatGPT Classic if not needed, and WSL only after its workloads are safely
shut down. Do not close Windows Memory Compression or Microsoft Defender.
Nothing was terminated automatically.

The implementation keeps the base model on CPU, disables the training KV
cache, encodes one example at a time instead of retaining dataset tensors,
uses inference mode for loss evaluation, discards logits promptly, and
collects Python garbage after a run. It retains the 5 GB entry/post-load gate
and aborts an active run below a separate 1 GB critical-memory floor or on
non-finite loss/gradients. Gradient checkpointing is not enabled: its benefit
has not been measured for this model and CPU workload. LoRA freezes the
134,515,008-parameter base; from the local 30-layer config, rank-4 adapters on
`q_proj` (576→576) and `v_proj` (576→192) have 230,400 trainable parameters
(about 0.171% of the adapted model); the completed PEFT run verified this
trainable parameter count.

The smoke-run report at `results/smollm2/lora-smoke.json` records initial
fixed-example loss 3.8219, batch losses 4.0151, 4.3886, 4.0302, 4.0754, and
3.9107, and probe losses after each update 3.7961, 3.7765, 3.7579, 3.7394,
and 3.7195. Validation loss was 4.2634 and perplexity 71.05. Five updates are
only a smoke test; answer quality needs separate review.

The completed five-step adapter is preserved at
`adapters/SmolLM2-135M-Instruct-lora-r4`. To repeat the smoke test without
overwriting it, use a separate output directory:

```powershell
.\venv\Scripts\python.exe -m finetuning.train_lora --adapter-dir .\adapters\SmolLM2-135M-Instruct-lora-r4-retest --output-path .\results\smollm2\lora-retest.json
```

The existing 5 GB pre-load/post-load memory gates remain enabled.

After a successful adapter run, compare it to the saved baseline using the
same held-out questions and generation settings:

```powershell
.\venv\Scripts\python.exe -m finetuning.evaluate_lora
```

The 20-step epoch was attempted with a separate adapter and result path. It
stopped at the existing 5 GiB pre-load guard and did not load SmolLM2, create an
adapter, or run an optimizer step. The actual skip record is
`results/smollm2/lora-epoch1.json`. To retry after closing unused applications
and confirming at least 5 GiB available:

```powershell
Set-Location C:\Users\saiam\NexLM
.\venv\Scripts\python.exe -m finetuning.train_lora --optimizer-steps 20 --adapter-dir .\adapters\SmolLM2-135M-Instruct-lora-epoch1 --output-path .\results\smollm2\lora-epoch1.json
```

The 500-example dataset is separate from the original files. Build or verify
its splits and report with:

```powershell
.\venv\Scripts\python.exe -m finetuning.prepare_advanced_dataset
```

The report selects sequence length 128 based on the actual maximum of 101
tokens. It verified 100 arithmetic answers, found no exact or near duplicates
at the documented threshold, and verified that all assistant targets fit.

The separate advanced rank-8 LoRA run has completed; do not repeat training
to use the adapter. Its saved metadata records 300 optimizer steps, three
epochs, 400 training examples, 51 validation examples, 49 test examples,
1044.27 seconds, and best validation loss 2.3496. The adapter is
`adapters/SmolLM2-135M-Instruct-lora-r8-advanced`; its training report is
`results/smollm2/advanced-training.json`.

The trainer remains available for a deliberately approved future experiment.
Its default command only prints a plan; `--train` would start a new run:

```powershell
.\venv\Scripts\python.exe -m finetuning.train_advanced_lora
.\venv\Scripts\python.exe -m finetuning.train_advanced_lora --train
```

The first command writes its configuration and duration estimate to
`results/smollm2/advanced-training-plan.json`. The second command should only
be run for a new training experiment, with the existing 5 GiB safety gate.
To resume a future run, pass one of its checkpoint directories, for example:

```powershell
.\venv\Scripts\python.exe -m finetuning.train_advanced_lora --train --resume .\checkpoints\smollm2-advanced\step-0010
```

The restricted calculator is integrated into hybrid chat. It uses AST
parsing, supports arithmetic, percentages, and common natural-language
operations, and rejects calls, names, excessive exponents, and oversized
results:

```powershell
.\venv\Scripts\python.exe -c "from finetuning.calculator import calculate; print(calculate('20% of 150'))"
```

Its output is tool-computed and must not be presented as arithmetic learned by
the language model. The actual 20-step attempt and dataset details are recorded
in `docs/08_experiment_status.md` and `docs/07_dataset_engineering.md`.

Interactive CPU inference (the `lora` option requires a successfully saved
adapter; choose `base` to use only the pretrained model):

```powershell
.\venv\Scripts\python.exe -m finetuning.inference --model base --temperature 0 --max-new-tokens 64 --system-prompt "Explain concepts clearly."
.\venv\Scripts\python.exe -m finetuning.inference --model lora --temperature 0.7 --max-new-tokens 128 --system-prompt "You are a helpful AI tutor."
```

Enter `/exit` or `/quit` to end the conversation. The script keeps recent
turns within the configured context limit and prints latency and token speed.

To reproduce the fresh base-versus-LoRA arithmetic diagnosis, without loading
both model copies at once:

```powershell
.\venv\Scripts\python.exe -m finetuning.diagnose_inference
```

The actual deterministic comparison is saved to
`results/smollm2/fresh-diagnostics.json`. Both models answered the standalone
`156+67` prompt with `156 + 67 = 123.`; after a 100-apples story, both gave
`156 + 67 = 223`. Both also mishandled the concise `2+3` instruction. This
points to the small base model's arithmetic/format-following limitation, not
the LoRA adapter or interactive decoding path.

## Settings and experiments

`GenerationSettings` defaults to temperature `0.7`, context length `2048`, and
at most `128` generated tokens. Optional `top_k` and `top_p` values can also be
provided. To compare temperatures interactively, run:

```powershell
.\venv\Scripts\python.exe -m local_llm.prompt_experiment
```

This sends three real prompts to your local model; it does not create simulated
responses.

Run a real benchmark and save its measurements:

```powershell
.\venv\Scripts\python.exe -m local_llm.benchmark
```

## Learning order

Follow [LEARNING_PATH.md](./LEARNING_PATH.md) and the lessons in `docs/`.

Ollama calls use `127.0.0.1`; this project does not send prompts to a cloud API.

## Phase 4: hybrid local assistant

The SmolLM2 terminal inference program now supports three modes:

- `base`: original pretrained model only.
- `lora`: the advanced rank-8 adapter only.
- `hybrid`: calculator requests go to a restricted arithmetic parser, relevant
  knowledge questions retrieve from `data/knowledge_base.jsonl`, and other
  requests go to the selected model. Use `/mode base|lora|hybrid` to change
  behavior and `/model base|lora` to switch the loaded model. The program
  unloads the current model before loading another and retains the RAM gates.

The calculator recognizes explicit arithmetic and common requests such as
`What is 15 percent of 240?`, `subtract 19 from 80`, and
`(12 + 8) * 3`. It evaluates only approved arithmetic AST nodes; it never
executes user-provided Python. Unsupported math is declined rather than sent
to the language model. Calculator outputs are labeled as tool results and
must not be counted as model-only arithmetic accuracy.

### Retrieval, routing, and uncertainty

Retrieval-augmented generation (RAG) searches the small, offline, reviewed
knowledge file using lexical term overlap. The best passages are added to the
model's prompt and their local document references are printed with the
answer. This runs on CPU and downloads no embedding model. Retrieval can miss
relevant text or find incomplete evidence, so the assistant is instructed to
say when context is insufficient. A hallucination is a fluent answer that is
unsupported or false; citations only identify passages actually retrieved and
do not prove that the generated answer is correct.

The request router is an application decision, not a model-generated tool
call: hybrid mode checks math intent first, abstains on unsupported math,
retrieves relevant local knowledge next, and otherwise falls back to the
language model with an uncertainty instruction. Model-only modes bypass both
tools. Each answer reports its mode and route, and model generation reports
latency and tokens per second.

Try a deterministic calculator request or start the interactive hybrid chat
from a standalone Windows CMD window:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -c "from finetuning.calculator import parse_math_request, calculate; expression = parse_math_request('What is 15 percent of 240?'); print(calculate(expression))"
venv\Scripts\python.exe -m finetuning.inference --mode hybrid --model lora --temperature 0 --max-new-tokens 128
```

In chat, try `What is 47 plus 58?`, `Explain LoRA in simple terms`, `/reset`,
`/model base`, and `/exit`. To use only the base model, start with
`--mode base --model base`; to use the advanced adapter without tools, use
`--mode lora --model lora`.

### Fair advanced base-versus-LoRA evaluation

The reproducible comparator evaluates the original base model and the
advanced adapter sequentially on the same 49 test examples and 51 validation
examples. Both use the shared system prompt, the local tokenizer's chat
template, greedy generation (128 new-token limit), CPU FP32 inference, and the
same per-example validation-loss procedure. It writes a new
`results/smollm2/advanced-base-vs-lora-comparison.json`; the existing
`advanced-test-evaluation.json` is not overwritten. The report separates
exact wording, arithmetic numeric correctness, numeric-only formatting, and
human semantic review. Calculator/RAG outcomes are explicitly reported
separately and do not inflate raw model metrics. A dataset audit reports
repeated prompt templates and cross-split lexical/template overlaps as
potential leakage flags, not as proof of semantic equivalence.

The comparator checks available RAM before each model load and checks again
after loading. Run it from a separate CMD window (not the VS Code terminal)
only when the machine has enough available RAM; it exits before loading a
model if its inference gate is not met:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.compare_advanced_models
```

Run the offline automated tests without loading either language model:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m pytest
```

Calculator regression scoring is a separate offline report over only the ten
arithmetic rows in the advanced test split; those examples are not used for
training:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.evaluate_calculator
```

It writes `results/smollm2/advanced-calculator-regression-evaluation.json`
with tool-assisted numeric accuracy and numeric-only format metrics, while
marking language-model results as not run. The actual held-out calculator
regression result was 10/10 numerically correct, 10/10 numeric-only responses,
and 10/10 exact string matches; this is a calculator result, not a model score.

Semantic correctness still requires human review. The comparator and the
hybrid tools do not change, retrain, or overwrite existing model adapters,
checkpoints, or evaluation reports.
