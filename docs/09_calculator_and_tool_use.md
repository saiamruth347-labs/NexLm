# Safe calculator tool and routing

```powershell
.\venv\Scripts\python.exe -c "from finetuning.calculator import calculate; print(calculate('20% of 150'))"
```

Expected output:

```text
30
```

Supported syntax includes addition, subtraction, multiplication, division,
modulo, powers (`**` or `^`), parentheses, negative numbers, and percentages
such as `15%` or `20% of 150`. The deterministic natural-language parser also
recognizes requests such as:

```python
from finetuning.calculator import calculate, parse_math_request

for question in (
    "What is 15 percent of 240?",
    "Subtract 19 from 80",
    "(12 + 8) * 3",
):
    expression = parse_math_request(question)
    if expression is None:
        print("Unsupported math request")
    else:
        print(calculate(expression))
```

The parser recognizes only a small, explicit set of numeric expressions and
operator phrases. It does not call `eval()` or `exec()`; Python's expression
AST is traversed while allowing only numeric constants, approved arithmetic
operators, and unary signs. Calls, names, attributes, collections, and
unsupported requests are rejected. Expression length, AST node count,
nesting, exponent magnitude, integer bit size, and result magnitude are
bounded. Division by zero and invalid input remain explicit errors.

In hybrid chat, math intent is detected independently of the language model.
Supported requests are returned as direct calculator results. Unsupported
mathematical forms are declined rather than passed to the model to guess.
The output identifies the calculator route, so tool-computed correctness is
never presented as the model's own arithmetic score.

Focused tests cover arithmetic, precedence, percentages, powers, parentheses,
negative values, natural-language operations, invalid syntax, division by
zero, oversized values, and attempts to invoke Python functions. Model-only
and tool-assisted evaluation must remain separate.

The assistant also has a lightweight local retrieval system. Its reviewed
JSONL index is ranked with BM25-style lexical scoring, topic phrases, stop
words, and conservative technical-term typo correction. Low-relevance and
duplicate passages are excluded; a high-confidence curated passage is returned
directly with its local source reference. Unsupported technical questions
receive an uncertainty response instead of a model-generated guess. Experiment
metrics are excluded from ordinary factual retrieval and included only when a
question explicitly names NexLM and asks about its run, training, or results.

`local_llm/router.py` contains assistant routing independently of terminal
input/output. A future API can reuse `RequestRouter.route(request, mode,
generate)` with its own generation callback; the router does not load a model
or print to a terminal. The current CLI retains only the latest exchange and
includes it in model context only for an explicit follow-up.

Run hybrid chat from the project directory:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.inference --mode hybrid --model lora --temperature 0 --max-new-tokens 128
```

Use `/mode base|lora|hybrid`, `/model base|lora`, `/reset`, and `/exit` during
the conversation. Only one language model is loaded at a time, and the
existing CPU and RAM checks remain in force.

Run the reproducible hybrid routing and retrieval evaluation without loading
a model:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m local_llm.evaluate_hybrid
```

To include actual local CPU inference and score its general-conversation
response against the declared phrase check, save a separate report:

```cmd
venv\Scripts\python.exe -m local_llm.evaluate_hybrid --with-model --model lora --output results\hybrid-evaluation-with-model.json
```

The existing available-RAM and post-load safeguards still apply. The report
records calculator and route correctness, retrieved topics and citation
validity, response checks, latency, and sampled memory; model-only arithmetic
is not mixed with calculator accuracy.

The calculator's ten arithmetic regression cases are evaluated in a separate
report, with no model loaded and no training data changed:

```cmd
cd /d C:\Users\saiam\NexLM
venv\Scripts\python.exe -m finetuning.evaluate_calculator
```

The measured held-out regression result was 10/10 numerically correct,
10/10 numeric-only responses, and 10/10 exact string matches. These tool
results are deliberately not combined with the model's arithmetic score.
