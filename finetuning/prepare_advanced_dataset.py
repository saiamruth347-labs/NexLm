"""Build and validate a separate 500-example NexLM instruction dataset."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from fractions import Fraction
from pathlib import Path
from statistics import mean
from typing import Any

from transformers import AutoTokenizer

from finetuning.baseline import MODEL_DIR
from finetuning.data_utils import (
    SYSTEM_PROMPT,
    encode_supervised_example,
    read_jsonl,
)


SEED = 42
SIMILARITY_THRESHOLD = 0.92
AI_CONCEPTS = [
    ("tokenization", "Tokenization divides text into model-readable units; one unit may be a word, part of a word, or punctuation.", "It turns a prompt into token IDs that an embedding table can map to vectors.", "A token is not always a word, and different tokenizers can split the same text differently."),
    ("embedding", "An embedding is a learned vector that represents a token or another input item.", "It supplies numeric features that later model layers can transform using context.", "Nearby vectors are not guaranteed to express a human-interpretable relationship."),
    ("self-attention", "Self-attention lets each position combine information from other allowed positions in the same sequence.", "It helps a language model use relevant earlier words when predicting the next token.", "Full attention cost grows roughly quadratically with sequence length."),
    ("query, key, and value", "A query represents what a position is looking for, a key represents what another position offers, and a value carries its information.", "The model compares queries with keys, then uses the resulting weights to mix values.", "These names describe learned vectors, not database records or literal questions."),
    ("multi-head attention", "Multi-head attention runs several attention operations in parallel and combines their outputs.", "Different heads can learn different patterns, such as local syntax or longer-range references.", "More heads add computation and do not guarantee that each head learns a useful distinct pattern."),
    ("causal masking", "A causal mask prevents a decoder position from attending to tokens that come later in the sequence.", "It lets training predict the next token without revealing future target text.", "A causal mask controls information flow; it does not ensure the answer is true."),
    ("positional information", "Positional information tells a Transformer where tokens occur in a sequence.", "It helps distinguish word order, such as who acted on whom.", "A position scheme has a finite context or extrapolation behavior that should be checked."),
    ("pretraining", "Pretraining learns broad patterns from a large corpus, commonly by predicting missing or next tokens.", "It creates the reusable base model that can later be adapted to a narrower task.", "Pretraining data can contain errors, biases, or information that should not be reproduced."),
    ("supervised fine-tuning", "Supervised fine-tuning updates a pretrained model using examples paired with desired responses.", "It can teach response formats and task behaviors using labeled examples.", "A small or repetitive dataset can overfit without improving general capability."),
    ("LoRA", "LoRA adapts selected model layers with trainable low-rank matrices while freezing the original weights.", "It reduces the number of trainable parameters and stores a compact adapter.", "LoRA quality depends on data, target modules, rank, and training settings; it is not guaranteed to help."),
    ("LoRA rank", "LoRA rank controls the inner dimension of its low-rank update matrices.", "A larger rank gives the adapter more capacity and usually adds trainable parameters.", "Increasing rank also raises memory and compute and can overfit a small dataset."),
    ("learning rate", "The learning rate scales each optimizer update to model parameters.", "It controls how large a step the optimizer takes while reducing training loss.", "A rate that is too high can destabilize training, while one that is too low can make progress slow."),
    ("cross-entropy loss", "Cross-entropy loss penalizes a model when it assigns low probability to the correct target token.", "It gives a numeric training signal for next-token prediction.", "Lower training loss alone does not prove that held-out answers are more useful."),
    ("validation set", "A validation set contains examples withheld from gradient updates and model fitting decisions.", "It helps compare checkpoints and detect when training stops generalizing.", "Repeatedly tuning against validation results can indirectly overfit that set."),
    ("test set", "A test set is held back for a final estimate after design choices are complete.", "It provides a less biased check on examples not used for training or tuning.", "Reusing test results to change the system weakens the test's independence."),
    ("perplexity", "Perplexity is the exponential of average token cross-entropy loss.", "It summarizes how surprised a language model is by a token sequence.", "Perplexity depends on tokenizer and evaluation data, and does not directly measure answer quality."),
    ("overfitting", "Overfitting occurs when a model fits training examples but performs worse on unseen examples.", "A widening gap between training and validation loss can reveal it.", "A single metric or a tiny validation set may hide overfitting."),
    ("gradient accumulation", "Gradient accumulation adds gradients from multiple small batches before one optimizer update.", "It simulates a larger effective batch when memory cannot hold that batch at once.", "It increases work per optimizer step and does not make each micro-batch cheaper."),
    ("checkpoint", "A training checkpoint stores enough model and optimizer state to resume or inspect a run.", "It can preserve weights, optimizer state, scheduler state, step count, and random-number state.", "A weights-only file is not necessarily sufficient for an exact resume."),
    ("retrieval-augmented generation", "Retrieval-augmented generation supplies retrieved source passages to a model alongside a query.", "It can ground a response in a selected document collection.", "Retrieval can return irrelevant or incomplete sources, so citations and answers still need checking."),
    ("quantization", "Quantization represents model values with fewer bits than the original representation.", "It can reduce model storage and sometimes speed up inference on supported hardware.", "Quality and speed depend on the quantization method and runtime; lower precision is not always faster."),
    ("inference", "Inference is using a fixed model to produce outputs rather than updating its parameters.", "It is the generation step used when a local assistant answers a prompt.", "A fluent inference result can still be incorrect or unsupported."),
    ("hallucination", "A hallucination is a plausible-sounding model output that is unsupported or false.", "It motivates verification with trusted sources or deterministic tools.", "Fluency and confidence are not reliable evidence that a claim is correct."),
    ("system prompt", "A system prompt provides high-level instructions that shape how an assistant should respond.", "It can establish the assistant's role, tone, and output constraints before the user turn.", "It cannot guarantee behavior, and conflicting instructions or context can still affect outputs."),
    ("data leakage", "Data leakage happens when information from held-out evaluation examples influences training or model selection.", "Keeping related examples in the same split makes evaluation more realistic.", "Near-duplicate prompts can leak information even when their wording differs."),
]

PYTHON_CONCEPTS = [
    ("Python lists", "A list is an ordered, mutable collection that can hold references to Python objects.", "Use `items.append(value)` to add one item at the end of a list.", "Mutating a list while iterating over it can skip or unexpectedly revisit elements."),
    ("Python tuples", "A tuple is an ordered, immutable sequence.", "Use `(width, height)` to keep a fixed pair of dimensions together.", "A tuple can contain mutable objects, so immutability is not automatically deep."),
    ("Python dictionaries", "A dictionary maps hashable keys to values and preserves insertion order in modern Python.", "Use `profile.get('name')` when a missing key should return `None` instead of raising `KeyError`.", "A missing key and a key mapped to `None` may need to be distinguished explicitly."),
    ("Python sets", "A set stores unique hashable values and supports membership and set operations.", "Use `seen = set()` to efficiently track identifiers already processed.", "Sets do not provide a meaningful positional order for program logic."),
    ("Python generators", "A generator yields values lazily instead of storing every result at once.", "Use `(line.strip() for line in file)` to process file lines on demand.", "A generator is usually exhausted after one pass and may need to be recreated."),
    ("Python iterators", "An iterator produces values one at a time through `__next__` and signals completion with `StopIteration`.", "Call `iter(sequence)` to obtain an iterator over a sequence.", "An iterator may be stateful and cannot always be restarted."),
    ("Python context managers", "A context manager arranges setup and cleanup around a `with` block.", "Use `with open(path, encoding='utf-8') as file:` so the file closes when the block exits.", "Cleanup code should not accidentally suppress exceptions that callers need to see."),
    ("Python exceptions", "Exceptions report errors or unusual conditions that interrupt normal control flow.", "Catch a specific exception such as `ValueError` when the program can recover from it.", "A broad catch can hide programming errors and make failures look successful."),
    ("Python type hints", "Type hints document expected types and support editor and static-checker feedback.", "Annotate a function as `def area(width: float, height: float) -> float:`.", "Hints are not automatically enforced at runtime by Python."),
    ("Python dataclasses", "A dataclass generates common methods for a class primarily used to hold named fields.", "Use `@dataclass` above a small record class with annotated attributes.", "Mutable defaults need factories such as `field(default_factory=list)`."),
    ("Python pathlib", "`pathlib.Path` represents filesystem paths with object-oriented path operations.", "Use `Path('data') / 'train.jsonl'` to join path components.", "A path object does not guarantee that the target exists or is accessible."),
    ("Python JSON Lines", "JSON Lines stores one independent JSON value on each line of a text file.", "Read each non-empty line with `json.loads(line)` to process records incrementally.", "Validate each record; a syntactically valid line can still have an invalid schema."),
    ("Python list comprehensions", "A list comprehension builds a list from an expression and optional filter over an iterable.", "Use `[name.upper() for name in names]` for a short, readable transformation.", "Nested or side-effect-heavy comprehensions are often clearer as ordinary loops."),
    ("Python decorators", "A decorator wraps or transforms a function or class when it is defined.", "Use `@property` to expose a method through attribute-style access.", "Decorators can obscure call behavior, so preserve metadata and document important effects."),
    ("Python recursion", "Recursion solves a problem by calling a function on smaller subproblems until a base case is reached.", "A tree traversal can recursively visit each child node.", "Missing or unreachable base cases can cause `RecursionError`."),
    ("Python modules", "A module is a Python file whose definitions can be imported by other code.", "Put reusable functions in a module and import only the needed public names.", "Importing a module executes its top-level statements."),
    ("Python virtual environments", "A virtual environment isolates installed packages for one project.", "Activate the project environment or call its Python executable directly.", "An environment does not automatically make dependency versions reproducible; record them."),
    ("Python unit tests", "A unit test checks a small piece of behavior using controlled inputs and expected results.", "Use `assert parse('3') == 3` to verify one simple parser case.", "Tests that mirror implementation details may pass while user-visible behavior is broken."),
    ("Python regular expressions", "A regular expression describes a text pattern for matching, searching, or substitution.", "Use `re.fullmatch(r'\\d+', value)` when the entire string must contain digits.", "Complex patterns can be hard to maintain and may have unexpectedly expensive matching."),
    ("Python sorting", "Python's `sorted` returns a new sorted list, while `list.sort` changes a list in place.", "Use `sorted(records, key=lambda row: row['date'])` to sort by a field.", "Define a stable and meaningful key when some values are missing or incomparable."),
    ("Python file encodings", "A text encoding maps bytes to characters, with UTF-8 commonly used for interoperable text.", "Open text files with `encoding='utf-8'` when that is the file's declared encoding.", "Choosing the wrong encoding can corrupt text; do not silently discard decode errors."),
    ("Python function defaults", "Default argument expressions are evaluated once when the function is defined.", "Use `items=None` and create a new list inside the function instead of defaulting to `[]`.", "A mutable default can accidentally share state between calls."),
    ("Python f-strings", "An f-string evaluates expressions inside braces and inserts their text into a string.", "Use `f'Hello, {name}!'` to include a variable in a message.", "Do not place untrusted text in a format string that is itself treated as code."),
    ("Python `enumerate`", "`enumerate` yields an index and item while iterating over an iterable.", "Use `for index, value in enumerate(values, start=1):` for one-based display numbers.", "Avoid maintaining a separate counter when the iterable already supplies positions."),
    ("Python `zip`", "`zip` pairs items from multiple iterables as they are consumed.", "Use `for name, score in zip(names, scores):` to process aligned values.", "By default, iteration stops at the shortest input, so check lengths when truncation is invalid."),
]

INSTRUCTION_TASKS = [
    ("Convert the exact word 'NexLM' to uppercase.", "NEXLM"),
    ("Reverse the exact string 'vector'.", "rotcev"),
    ("Extract the domain from 'student@example.org'.", "example.org"),
    ("Count the letters in the word 'notebook'.", "8"),
    ("Put these words in alphabetical order: pear, apple, plum.", "apple, pear, plum"),
    ("Write a friendly greeting addressed to Maya.", "Hello, Maya!"),
    ("Give the opposite of the word 'opaque'.", "transparent"),
    ("Replace the underscore with a space in 'local_model'.", "local model"),
    ("Format the values red and blue as 'first: value; second: value'.", "first: red; second: blue"),
    ("Make a lowercase filename from 'Data Report' using an underscore.", "data_report"),
    ("Select the earliest time: 09:30, 08:15, 11:00.", "08:15"),
    ("Select the item that is not a tree: oak, pine, chair.", "chair"),
    ("Name a Python built-in mapping type.", "dict"),
    ("Write a two-word label for learning from examples.", "machine learning"),
    ("Copy these two punctuation marks exactly: ?!", "?!"),
]

CONVERSATION_CONTEXTS = [
    ("a bicycle repair", "A bicycle chain transfers motion from the pedals to the rear wheel.", "AI"),
    ("a garden", "Regular watering helps plants, but the amount depends on the species and soil.", "Python"),
    ("a weekend trip", "A useful packing list depends on weather, length, and planned activities.", "AI"),
    ("a library visit", "Libraries lend materials and often provide quiet study space.", "Python"),
    ("a favorite meal", "A recipe lists ingredients and steps for preparing a dish.", "AI"),
    ("a music lesson", "Practicing a short passage slowly can help build accuracy.", "Python"),
    ("a houseplant", "Leaves can show signs of stress, but their appearance alone may not identify one cause.", "AI"),
    ("a bus journey", "Checking the route and schedule can help plan a public-transit trip.", "Python"),
    ("a board game", "Players follow a shared set of rules to determine legal moves and outcomes.", "AI"),
    ("a rainy afternoon", "A waterproof layer can help keep clothing dry outdoors.", "Python"),
    ("a science museum", "Exhibits can make scientific ideas easier to explore interactively.", "AI"),
    ("a cooking class", "Preparing ingredients before cooking can make a recipe easier to follow.", "Python"),
    ("a pet rabbit", "Rabbits need suitable food, space, and regular care.", "AI"),
    ("a school project", "A project plan can divide a large task into smaller steps.", "Python"),
    ("a photograph", "Lighting and composition affect how a photograph appears.", "AI"),
]

REASONING_GROUPS = [
    [
        ("A report must be drafted before it is reviewed, and review must finish before publication. What must happen first?", "The report must be drafted first."),
        ("Given that review follows drafting and publication follows review, which step cannot be first?", "Publication cannot be first."),
        ("Drafting precedes review; review precedes publication. What is the only valid order?", "Drafting, review, then publication."),
        ("If publication is complete under these rules, which earlier steps must already have happened?", "Drafting and review must already be complete."),
        ("Can review happen after publication under the stated constraints?", "No. Review must happen before publication."),
    ],
    [
        ("Every approved file has a signed form. This file is approved. What follows?", "This file has a signed form."),
        ("A signed form is required for approval. A file has no signed form. Can it be approved?", "No, it cannot be approved under that rule."),
        ("The rule says approval implies a signed form. Does a signed form alone prove approval?", "No. The rule does not say that every signed file is approved."),
        ("If a file is approved, which condition must hold?", "It must have a signed form."),
        ("A file is not approved. Can we infer whether its form is signed?", "No. The rule does not establish that."),
    ],
    [
        ("All cedar items are wooden. This box is made of cedar. What can be concluded?", "The box is wooden."),
        ("Some wooden items are painted, but this box is cedar. Can we infer that it is painted?", "No. The facts do not say whether this box is painted."),
        ("If every cedar item is wooden, can a cedar item be non-wooden under these facts?", "No."),
        ("The box is cedar and all cedar items are wooden. Which property is supported?", "It is wooden."),
        ("Do the facts establish that every wooden item is cedar?", "No. They only say that cedar items are wooden."),
    ],
    [
        ("A red card is left of a blue card, and the blue card is left of a green card. Which card is farthest right?", "The green card."),
        ("With red before blue and blue before green, can green be left of red?", "No."),
        ("What order satisfies red before blue before green?", "Red, blue, green."),
        ("Which card must be between red and green?", "The blue card."),
        ("Can blue be first while both ordering rules hold?", "No. Red must be before blue."),
    ],
    [
        ("A code change is tested only after it is saved. The change has not been saved. Has it been tested under this rule?", "No."),
        ("Testing requires saving first. If testing has begun, what must be true?", "The change has been saved."),
        ("Does saving a change prove it was tested?", "No. The rule only says testing follows saving."),
        ("Which must come before testing: saving or review?", "Saving must come before testing; review is not specified."),
        ("Can testing happen before saving in this workflow?", "No."),
    ],
    [
        ("A map shows a road closure beside the museum. Does that prove the museum itself is closed?", "No. A nearby road closure does not prove the museum is closed."),
        ("Attendance rose after a new poster was placed. Is the poster proven to have caused the rise?", "No. The timing alone does not prove causation."),
        ("Two measurements changed together. What can we conclude about cause from that fact alone?", "We cannot establish causation from correlation alone."),
        ("A shop sold more umbrellas on a rainy day. Is rain a plausible explanation?", "Yes, it is plausible, but the observation alone does not prove it."),
        ("A single observation conflicts with a general trend. Is the trend necessarily false?", "No. One observation does not necessarily invalidate the trend."),
    ],
    [
        ("A note says the meeting is either online or in room 12, but does not choose one. What is known?", "The meeting is online or in room 12; the note does not identify which."),
        ("The record omits the delivery date. Can we determine the date from the record?", "No."),
        ("A source gives no author. What should a careful summary say about authorship?", "It should say that the author is not specified."),
        ("The available facts do not identify the winner. Should you guess?", "No. State that the winner is unknown from the available facts."),
        ("A label lists ingredients but no quantities. Can an exact recipe be reconstructed?", "No. The quantities are not provided."),
    ],
    [
        ("A container must hold at most one item, and it currently holds one. May another be added without removing the first?", "No. Another item would exceed the one-item limit."),
        ("A password rule requires at least one digit. Does 'River7' satisfy that rule?", "Yes. It contains the digit 7."),
        ("A checklist requires both a signature and a date. It has a signature but no date. Is it complete?", "No. The date is also required."),
        ("A task is complete only when both review and approval are recorded. Review is recorded but approval is not. Is it complete?", "No."),
        ("A box must be labeled before shipping. It is being shipped without a label. Which rule is violated?", "The label-before-shipping requirement."),
    ],
    [
        ("A route allows either the bridge or the tunnel, but the bridge is closed. Which route remains available?", "The tunnel."),
        ("Only blue or green folders can be selected. The blue folder is unavailable. What color can be selected?", "Green."),
        ("A device supports USB-C or Bluetooth, and Bluetooth is disabled. Which listed option can still work?", "USB-C."),
        ("Choose a weekday from Monday or Tuesday; Monday is excluded. Which choice remains?", "Tuesday."),
        ("A package can go by rail or road, but rail service is suspended. Which listed method remains?", "Road."),
    ],
    [
        ("A source reports that a machine stopped once, but gives no cause. What is the most accurate conclusion?", "The machine stopped; the cause is not given."),
        ("A user says an app is slow on one device. Does that establish that all users see the same issue?", "No. The report only describes one device."),
        ("A sample contains only volunteers. Can it automatically represent every resident?", "No. Volunteer samples may not represent the whole population."),
        ("A result is rounded to the nearest whole number. Should its displayed value be treated as exact?", "No. It is a rounded value."),
        ("A test passed on one computer. Does that prove it passes on every operating system?", "No. Other environments still need testing."),
    ],
]


def _row(category: str, instruction: str, output: str, **fields: Any) -> dict[str, Any]:
    return {
        "category": category,
        "instruction": instruction,
        "input": "",
        "output": output,
        **fields,
    }


def _concept_examples(category: str, concepts: list[tuple[str, ...]]) -> list[dict[str, Any]]:
    examples = []
    for group_index, (name, definition, application, caution) in enumerate(concepts):
        examples.extend(
            [
                _row(category, f"Explain {name} in plain language for a beginner.", definition, _group=group_index),
                _row(category, f"What practical role can {name} play in a project?", application, _group=group_index),
                _row(category, f"Why might a new engineer need to understand {name}?", f"Understanding {name} helps an engineer make informed design and debugging choices. {definition}", _group=group_index),
                _row(category, f"Give one limitation or caution related to {name}.", caution, _group=group_index),
            ]
        )
    return examples


def _arithmetic_examples() -> list[dict[str, Any]]:
    examples = []
    prompts = (
        "Compute {expression}. Reply with only the number.",
        "Evaluate {expression} and give the exact result.",
        "Find the value of {expression}. Do not add an explanation.",
        "Calculate {expression}; return the result as a number.",
        "Work out {expression} and state only the answer.",
    )
    operations: list[tuple[str, Fraction]] = []
    operations.extend(
        (f"{127 + index * 31} + {58 + index * 17}", Fraction(127 + index * 31 + 58 + index * 17))
        for index in range(20)
    )
    operations.extend(
        (f"{700 + index * 23} - {101 + index * 6}", Fraction(700 + index * 23 - 101 - index * 6))
        for index in range(20)
    )
    operations.extend(
        (f"{7 + index} * {13 + index % 7}", Fraction((7 + index) * (13 + index % 7)))
        for index in range(20)
    )
    operations.extend(
        (f"{(3 + index) * (12 + index)} / {3 + index}", Fraction(12 + index))
        for index in range(20)
    )
    rates = (5, 10, Fraction(25, 2), 15, 20, 25, 30, 40, 50, 75)
    for index, rate in enumerate(rates * 2):
        rate = Fraction(rate)
        rate_text = (
            str(rate.numerator)
            if rate.denominator == 1
            else str(float(rate))
        )
        base = 80 + index * 16
        operations.append(
            (f"{rate_text}% of {base}", rate / 100 * base)
        )

    for index, (expression, expected) in enumerate(operations):
        if expected.denominator == 1:
            answer = str(expected.numerator)
        else:
            answer = str(float(expected))
        actual = Fraction(answer)
        if actual != expected:
            raise ValueError(f"Mathematical verification failed for {expression}.")
        examples.append(
            _row(
                "arithmetic",
                prompts[index % len(prompts)].format(expression=expression),
                answer,
                _math_expected=str(expected),
                _math_expression=expression,
            )
        )
    return examples


def _instruction_examples() -> list[dict[str, Any]]:
    format_rules = (
        ("Return only the requested result.", "only"),
        ("Give one short sentence containing the result.", "sentence"),
        ("Return valid JSON with one string property named answer.", "json"),
        ("Put the result on a single bullet point.", "bullet"),
        ("Answer in no more than eight words.", "short"),
    )
    examples = []
    for group_index, (task, result) in enumerate(INSTRUCTION_TASKS):
        for rule, style in format_rules:
            if style == "only" or style == "short":
                output = result
            elif style == "sentence":
                output = f"The result is {result}."
            elif style == "json":
                output = json.dumps({"answer": result}, ensure_ascii=False)
            else:
                output = f"- {result}"
            examples.append(
                _row(
                    "instruction_following",
                    f"{task} {rule}",
                    output,
                    _group=group_index,
                )
            )
    return examples


def _conversation_examples(facts: list[tuple[str, str]]) -> list[dict[str, Any]]:
    examples = []
    for group_index, (old_topic, old_reply, new_category) in enumerate(
        CONVERSATION_CONTEXTS
    ):
        for fact_index in range(5):
            question, answer = facts[(group_index * 5 + fact_index) % len(facts)]
            switch = (
                "Changing subjects, "
                if fact_index % 2 == 0
                else "Set that aside for a moment. "
            )
            examples.append(
                {
                    "category": "conversation_context",
                    "_group": group_index,
                    "messages": [
                        {"role": "user", "content": f"Can we talk about {old_topic}?"},
                        {"role": "assistant", "content": old_reply},
                        {
                            "role": "user",
                            "content": f"{switch}{question}",
                        },
                        {"role": "assistant", "content": answer},
                    ],
                }
            )
    return examples


def _reasoning_examples() -> list[dict[str, Any]]:
    examples = []
    for group_index, group in enumerate(REASONING_GROUPS):
        for instruction, answer in group:
            examples.append(
                _row(
                    "reasoning",
                    instruction,
                    answer,
                    _group=group_index,
                )
            )
    return examples


def _normalize(value: str) -> str:
    return re.sub(r"\W+", " ", value.casefold()).strip()


def _example_text(example: dict[str, Any]) -> str:
    if "messages" in example:
        return " ".join(message["content"] for message in example["messages"])
    return f"{example['instruction']} {example['input']} {example['output']}"


def _messages_for_tokenizer(example: dict[str, Any]) -> list[dict[str, str]]:
    if "messages" in example:
        messages = list(example["messages"])
        if not messages or messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        return messages
    user_text = example["instruction"]
    if example.get("input"):
        user_text = f"{user_text}\n\nContext:\n{example['input']}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": example["output"]},
    ]


def _token_count(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
) -> int:
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    token_ids = getattr(encoded, "input_ids", encoded)
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return len(token_ids)


def _split_grouped(
    examples: list[dict[str, Any]],
    split_sizes: tuple[int, int, int],
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        groups[example["_group"]].append(example)
    group_ids = list(groups)
    random.Random(seed).shuffle(group_ids)
    train_groups, validation_groups, test_groups = split_sizes
    if sum(split_sizes) != len(group_ids):
        raise ValueError("Group split sizes do not cover the source groups.")
    assigned = (
        ("train", group_ids[:train_groups]),
        ("validation", group_ids[train_groups : train_groups + validation_groups]),
        ("test", group_ids[train_groups + validation_groups :]),
    )
    result = {name: [] for name in ("train", "validation", "test")}
    for name, ids in assigned:
        result[name] = [row for group_id in ids for row in groups[group_id]]
    return result


def build_splits(seed: int = SEED) -> dict[str, list[dict[str, Any]]]:
    ai = _concept_examples("ai_ml", AI_CONCEPTS)
    python = _concept_examples("python_cs", PYTHON_CONCEPTS)
    arithmetic = _arithmetic_examples()
    instruction = _instruction_examples()
    facts = [
        (f"Explain {name} simply.", definition)
        for name, definition, _application, _caution in AI_CONCEPTS[:25]
    ]
    facts += [
        (f"What does {name} do?", definition)
        for name, definition, _example, _caution in PYTHON_CONCEPTS[:25]
    ]
    conversation = _conversation_examples(facts)
    reasoning = _reasoning_examples()

    category_groups = {
        "ai_ml": _split_grouped(ai, (20, 2, 3), seed + 1),
        "python_cs": _split_grouped(python, (20, 2, 3), seed + 2),
        "instruction_following": _split_grouped(instruction, (12, 2, 1), seed + 3),
        "conversation_context": _split_grouped(conversation, (12, 2, 1), seed + 4),
        "reasoning": _split_grouped(reasoning, (8, 1, 1), seed + 5),
    }
    arithmetic_rows = list(arithmetic)
    random.Random(seed + 6).shuffle(arithmetic_rows)
    category_groups["arithmetic"] = {
        "train": arithmetic_rows[:80],
        "validation": arithmetic_rows[80:90],
        "test": arithmetic_rows[90:],
    }

    splits = {name: [] for name in ("train", "validation", "test")}
    for category_split in category_groups.values():
        for split_name, rows in category_split.items():
            splits[split_name].extend(rows)
    for rows in splits.values():
        random.Random(seed).shuffle(rows)
    return splits


def _check_duplicates(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    seen: dict[str, str] = {}
    duplicate_count = 0
    rows = []
    for split_name, examples in splits.items():
        for example in examples:
            normalized = _normalize(_example_text(example))
            if normalized in seen:
                duplicate_count += 1
            else:
                seen[normalized] = split_name
            rows.append(
                (
                    split_name,
                    example["category"],
                    normalized,
                    example.get("_math_expression"),
                )
            )

    near_duplicate_pairs = 0
    cross_split_near_duplicates = 0
    ordered = sorted(rows, key=lambda item: len(item[2]))
    for index, left_row in enumerate(ordered):
        left_split, left_category, left, left_expression = left_row
        for right_row in ordered[index + 1 :]:
            right_split, right_category, right, right_expression = right_row
            if left_category == right_category == "arithmetic":
                if left_expression and left_expression == right_expression:
                    near_duplicate_pairs += 1
                    if left_split != right_split:
                        cross_split_near_duplicates += 1
                continue
            if len(right) and len(left) / len(right) < SIMILARITY_THRESHOLD:
                continue
            similarity = SequenceMatcher(None, left, right, autojunk=False).ratio()
            if similarity >= SIMILARITY_THRESHOLD:
                near_duplicate_pairs += 1
                if left_split != right_split:
                    cross_split_near_duplicates += 1
    return {
        "exact_duplicates": duplicate_count,
        "near_duplicate_pairs_at_threshold": near_duplicate_pairs,
        "near_duplicate_similarity_threshold": SIMILARITY_THRESHOLD,
        "cross_split_near_duplicate_pairs": cross_split_near_duplicates,
        "method_note": (
            "Arithmetic examples are compared by exact normalized expression; "
            "text similarity is used for other examples."
        ),
    }


def _analyze_lengths(
    splits: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
) -> tuple[int, dict[str, Any]]:
    rows = []
    for split_name, examples in splits.items():
        for example in examples:
            messages = _messages_for_tokenizer(example)
            prompt_length = _token_count(
                tokenizer,
                messages[:-1],
                add_generation_prompt=True,
            )
            full_length = _token_count(
                tokenizer,
                messages,
                add_generation_prompt=False,
            )
            target_length = full_length - prompt_length
            if target_length < 1:
                raise ValueError("An example has no assistant target tokens.")
            rows.append(
                {
                    "split": split_name,
                    "category": example["category"],
                    "full_length": full_length,
                    "prompt_length": prompt_length,
                    "target_length": target_length,
                }
            )

    previous_examples = read_jsonl(Path("data/train.jsonl"))
    previous_lengths = []
    for example in previous_examples:
        messages = _messages_for_tokenizer(example)
        previous_lengths.append(
            _token_count(
                tokenizer,
                messages,
                add_generation_prompt=False,
            )
        )

    maximum = max(row["full_length"] for row in rows)
    sequence_length = 128 if maximum <= 128 else 256
    if any(row["target_length"] >= sequence_length for row in rows):
        raise ValueError("At least one assistant answer exceeds the sequence limit.")
    truncated = [
        row for row in rows if row["full_length"] > sequence_length
    ]
    distribution = {
        "minimum_tokens": min(row["full_length"] for row in rows),
        "mean_tokens": round(mean(row["full_length"] for row in rows), 2),
        "maximum_tokens": maximum,
        "previous_dataset_count": len(previous_lengths),
        "previous_dataset_mean_tokens": round(mean(previous_lengths), 2),
        "previous_dataset_maximum_tokens": max(previous_lengths),
        "examples_over_128_tokens": sum(
            row["full_length"] > 128 for row in rows
        ),
        "sequence_length_selected": sequence_length,
        "truncated_prompt_count": len(truncated),
        "truncated_assistant_targets": 0,
        "all_assistant_targets_fit": True,
        "by_split": {},
    }
    for split_name in ("train", "validation", "test"):
        lengths = [row["full_length"] for row in rows if row["split"] == split_name]
        distribution["by_split"][split_name] = {
            "count": len(lengths),
            "minimum_tokens": min(lengths),
            "mean_tokens": round(mean(lengths), 2),
            "maximum_tokens": max(lengths),
        }
    return sequence_length, distribution


def prepare_dataset(
    output_dir: Path = Path("data/advanced"),
    seed: int = SEED,
) -> dict[str, Any]:
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Local tokenizer directory is missing: {MODEL_DIR}")
    splits = build_splits(seed)
    counts = {name: len(rows) for name, rows in splits.items()}
    if counts != {"train": 400, "validation": 51, "test": 49}:
        raise ValueError(f"Unexpected split sizes: {counts}")
    total = sum(counts.values())
    category_counts = {
        split_name: dict(
            sorted(Counter(row["category"] for row in rows).items())
        )
        for split_name, rows in splits.items()
    }
    if sum(Counter(category for rows in splits.values() for category in (row["category"] for row in rows)).values()) != 500:
        raise ValueError("The prepared data does not contain 500 examples.")

    math_rows = [
        row
        for rows in splits.values()
        for row in rows
        if "_math_expected" in row
    ]
    math_failures = [
        row["_math_expression"]
        for row in math_rows
        if Fraction(row["output"]) != Fraction(row["_math_expected"])
    ]
    if len(math_rows) != 100 or math_failures:
        raise ValueError(f"Mathematical verification failed: {math_failures}")

    duplicate_report = _check_duplicates(splits)
    if duplicate_report["exact_duplicates"] or duplicate_report["cross_split_near_duplicate_pairs"]:
        raise ValueError(f"Dataset duplication/leakage check failed: {duplicate_report}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    sequence_length, sequence_report = _analyze_lengths(splits, tokenizer)
    category_split_names = {
        "training": "train",
        "validation": "validation",
        "testing": "test",
    }
    written_splits = {}
    for split_name, rows in splits.items():
        clean_rows = [
            {key: value for key, value in row.items() if not key.startswith("_")}
            for row in rows
        ]
        path = output_dir / f"{split_name}.jsonl"
        path.write_text(
            "".join(
                json.dumps(row, ensure_ascii=False) + "\n"
                for row in clean_rows
            ),
            encoding="utf-8",
        )
        written_splits[split_name] = read_jsonl(path)

    invalid_examples = []
    for split_name, examples in written_splits.items():
        for index, example in enumerate(examples):
            try:
                encode_supervised_example(
                    tokenizer,
                    example,
                    sequence_length,
                )
            except ValueError as error:
                invalid_examples.append(
                    f"{split_name}[{index}]: {error}"
                )
    if invalid_examples:
        raise ValueError(f"Dataset has invalid training rows: {invalid_examples}")

    report = {
        "seed": seed,
        "total_examples": total,
        "split_counts": counts,
        "category_distribution": category_counts,
        "duplicate_analysis": duplicate_report,
        "sequence_analysis": sequence_report,
        "mathematical_verification": {
            "checked_arithmetic_examples": len(math_rows),
            "passed": not math_failures,
            "failures": math_failures,
        },
        "invalid_example_count": len(invalid_examples),
        "split_strategy": (
            "Concept/task groups stay in a single split; arithmetic examples "
            "are individually shuffled with a fixed seed."
        ),
        "system_prompt": SYSTEM_PROMPT,
        "sequence_length_for_training": sequence_length,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    regression_examples = [
        _row(
            "arithmetic_regression",
            "156 + 67. Calculate exactly. Reply with only the integer.",
            "223",
        ),
        _row(
            "arithmetic_regression",
            "What is 2 + 3? Reply with only the integer.",
            "5",
        ),
        {
            "category": "conversation_regression",
            "messages": [
                {"role": "user", "content": "Tell me a short story about 100 apples."},
                {"role": "assistant", "content": "A farmer picked 100 apples and shared them with neighbors."},
                {
                    "role": "user",
                    "content": "Now solve 156 + 67 exactly. Ignore the story and reply with only the integer.",
                },
                {"role": "assistant", "content": "223"},
            ],
        },
        {
            "category": "greeting_regression",
            "messages": [
                {"role": "user", "content": "Hello!"},
                {"role": "assistant", "content": "Hello! How can I help you today?"},
            ],
        },
    ]
    (output_dir / "diagnostic-regressions.jsonl").write_text(
        "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in regression_examples
        ),
        encoding="utf-8",
    )
    report_path = output_dir / "quality-report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/advanced"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(prepare_dataset(args.output_dir, args.seed), indent=2))


if __name__ == "__main__":
    main()
