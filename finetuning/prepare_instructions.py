"""Create a deterministic, deduplicated 80/10/10 instruction dataset."""

import argparse
import json
import random
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


EXAMPLES = [
    ("When would you choose a tuple instead of a list in Python?", "Choose a tuple for a fixed collection of values; its immutability communicates that the sequence should not change."),
    ("Why is dictionary lookup usually faster than scanning a list?", "A dictionary uses a hash table to locate a key directly on average, while a list scan may inspect every item."),
    ("What does a context manager do when opening a file?", "It arranges cleanup when the block exits, so a file opened with `with` is closed even if an exception occurs."),
    ("How should a Python function handle an invalid input value?", "Raise a specific exception such as `ValueError` and include a message that explains which value was invalid."),
    ("What is a generator useful for when processing a large file?", "A generator yields records one at a time, avoiding the memory cost of keeping the entire file's results in a list."),
    ("Why use `enumerate` in a loop over a sequence?", "`enumerate` supplies each item together with its index, avoiding a separate counter that can become inconsistent."),
    ("What bug can a mutable default argument cause?", "The same list or dictionary is reused across calls, so mutations from one call can unexpectedly affect later calls."),
    ("How does a shallow copy differ from a deep copy?", "A shallow copy creates a new outer container but keeps references to nested objects; a deep copy recursively copies nested objects."),
    ("When is a list comprehension clearer than a loop?", "Use one for a short transformation or filter that fits in a readable expression; use a loop when the logic needs several steps."),
    ("What benefit do Python type annotations provide?", "Annotations document expected input and output types and let editors and static checkers detect some mistakes before execution."),
    ("What does a virtual environment isolate?", "It keeps one project's installed Python packages separate from packages used by other projects."),
    ("How can a traceback help debug a Python exception?", "Read it from the final error message upward to find the failing line and the call path that led there."),
    ("Why does a Python module check `if __name__ == '__main__'`?", "That guard runs command-line behavior only when the file is executed directly, not when another module imports it."),
    ("What must an object implement to act as an iterator?", "It must provide `__iter__` and `__next__`, with `__next__` raising `StopIteration` when values are exhausted."),
    ("What is a keyword-only function parameter?", "It is a parameter that callers must provide by name, which can make calls clearer and prevent positional mix-ups."),
    ("What makes a useful unit test for a parsing function?", "Use a small known input, assert the exact parsed result, and include an edge case such as empty or malformed input."),
    ("What is the role of `__init__.py` in a Python package?", "It marks a directory as a package for traditional imports and can expose a deliberately small public interface."),
    ("Why should an HTTP request specify a timeout?", "A timeout bounds how long the program waits for a stalled server instead of hanging indefinitely."),
    ("When is a `dataclass` a good fit?", "Use a dataclass for a record-like object whose main purpose is to store named fields with generated initialization and comparison behavior."),
    ("How does an f-string insert a value into text?", "Put an expression inside braces in a string prefixed with `f`, such as `f'items: {count}'`."),
    ("How are artificial intelligence and machine learning related?", "Artificial intelligence is the broader goal of machine-like intelligent behavior; machine learning is one way to achieve it from data."),
    ("What distinguishes narrow AI from a general-purpose intelligence?", "Narrow AI is designed for a bounded task, while general-purpose intelligence would flexibly handle many kinds of tasks."),
    ("Why do language models represent tokens with embeddings?", "Embeddings map token IDs to learned numeric vectors that let a model calculate relationships and context."),
    ("What changes between model training and inference?", "Training updates parameters from examples; inference keeps parameters fixed and uses them to produce outputs."),
    ("What does it mean when a language model hallucinates?", "It produces a plausible-sounding claim that is unsupported or incorrect, so important facts need verification."),
    ("How can a prompt make a model's task clearer?", "State the goal, provide relevant context, specify the desired format, and describe constraints without contradictory instructions."),
    ("How does retrieval-augmented generation use a document collection?", "It retrieves relevant passages and supplies them as context so generation can be grounded in those sources."),
    ("Why can local inference help with sensitive prompts?", "A model running on a local machine can avoid sending prompt content to a remote inference service, though local storage and access still need protection."),
    ("Which measurements help compare two inference runs?", "Record prompt and output token counts, elapsed time, tokens per second, model settings, and the hardware used."),
    ("What effect does temperature have on token selection?", "Lower temperature concentrates probability on higher-scoring tokens; higher temperature makes less likely choices more probable."),
    ("How can biased training examples affect an AI system?", "The model may reproduce or amplify patterns in those examples, so data and outputs should be checked across affected groups."),
    ("What does multimodal AI mean?", "A multimodal system can process or produce more than one data type, such as text together with images or audio."),
    ("Why keep a validation set separate from training examples?", "It estimates performance on examples not used for gradient updates and helps reveal overfitting."),
    ("What is a guardrail in an AI application?", "A guardrail is a check around inputs or outputs that enforces application rules and routes unsafe or invalid cases appropriately."),
    ("Why should a person review high-impact model decisions?", "Human review provides context, accountability, and a way to challenge errors that an automated model may miss."),
    ("What does a context limit constrain in a language model?", "It limits how many tokens the model can consider in one input sequence, including any prompt and supplied history."),
    ("How does supervised learning differ from clustering?", "Supervised learning uses examples with target labels; clustering groups examples by similarity without supplied labels."),
    ("What is data leakage in a predictive modeling workflow?", "Leakage occurs when training uses information that would not be available at prediction time, leading to overly optimistic evaluation."),
    ("How can you recognize overfitting?", "Training performance keeps improving while validation performance stalls or worsens, showing the model is memorizing training-specific patterns."),
    ("What is the purpose of regularization?", "Regularization discourages overly complex solutions so a model is less likely to fit noise in its training examples."),
    ("Why scale numeric features before fitting some models?", "Features on comparable scales can improve optimization and prevent large-unit values from dominating distance or gradient calculations."),
    ("What should be considered when classes are imbalanced?", "Accuracy can hide poor minority-class performance; inspect per-class recall, precision, and a confusion matrix."),
    ("When is recall more important than precision?", "Recall matters when missing a true positive is costly, such as failing to flag a potentially serious event."),
    ("What does cross-validation estimate?", "It estimates how a model may generalize by repeatedly fitting on some folds and evaluating on a held-out fold."),
    ("What is the basic gradient descent update?", "For parameter theta, the update is `theta = theta - learning_rate * gradient(loss, theta)`."),
    ("What can happen if a learning rate is too large?", "Updates may overshoot low-loss regions, making training unstable or causing the loss to increase."),
    ("How does early stopping reduce overfitting?", "It stops optimization when validation performance no longer improves, rather than continuing to fit the training set."),
    ("Why compare a complex model with a simple baseline?", "A baseline shows whether added complexity provides measurable value beyond a straightforward prediction rule."),
    ("How does one-hot encoding represent a category?", "It creates a vector with one active position for the category and zeros in the other category positions."),
    ("What is feature engineering?", "It is the process of creating or transforming input variables so they express useful information for a particular prediction task."),
    ("What is concept drift?", "Concept drift is a change over time in the relationship between input features and the target that can reduce model performance."),
    ("How is a hyperparameter different from a learned weight?", "A hyperparameter is selected before or around training, while a weight is adjusted by the training algorithm."),
    ("What computation does an artificial neuron perform?", "It combines inputs using weights and a bias, then usually applies a nonlinear activation to the result."),
    ("How do a neuron's weight and bias play different roles?", "Weights scale individual input contributions; the bias shifts the combined value before activation."),
    ("What does the ReLU activation return?", "ReLU returns `max(0, x)`, preserving positive inputs and setting negative inputs to zero."),
    ("Why does softmax often appear at a classifier's output?", "Softmax converts a vector of logits into nonnegative values that sum to one and can be interpreted as class probabilities."),
    ("What does backpropagation calculate?", "It applies the chain rule through a computation graph to calculate how each trainable parameter affects the loss."),
    ("What is a training batch?", "A batch is the subset of examples used to calculate one gradient update."),
    ("How is an epoch counted?", "One epoch is one complete pass through the training dataset, though updates may happen many times within it."),
    ("What does cross-entropy loss measure for classification?", "It penalizes a model when it assigns low probability to the correct target class."),
    ("Why are convolutional networks effective for many image tasks?", "Convolutions reuse local filters across image positions, capturing spatial patterns with fewer parameters than dense connections."),
    ("How does a recurrent neural network process a sequence?", "It updates a hidden state as it reads items in order, carrying a summary from earlier sequence positions."),
    ("What is dropout during training?", "Dropout randomly disables selected activations during training to discourage the network from relying too heavily on a small set of paths."),
    ("What does layer normalization normalize?", "It normalizes activations across the feature dimension for each example, helping stabilize neural network computation."),
    ("Why clip a neural network's gradients?", "Gradient clipping limits unusually large gradient magnitudes that could otherwise cause unstable parameter updates."),
    ("What is transfer learning?", "Transfer learning starts from a model that learned useful representations elsewhere and adapts it to a new task."),
    ("What causes vanishing gradients in a deep network?", "Repeated derivatives smaller than one can shrink gradients as they propagate backward, leaving early layers with tiny updates."),
    ("What does a residual connection add to a block?", "It adds the block input to its transformed output, providing a direct path for information and gradients."),
    ("Why is the median robust to extreme observations?", "The median depends on the middle rank rather than the magnitude of every value, so a few extreme values have limited influence."),
    ("How should missing numeric values be handled?", "First examine why values are missing, then choose a documented strategy such as imputation or exclusion that avoids leaking evaluation data."),
    ("What is exploratory data analysis used for?", "It summarizes distributions, relationships, missingness, and unusual observations before modeling decisions are made."),
    ("When should a dataset be split into training and test partitions?", "Split before fitting preprocessing or model choices, and keep the test set untouched until final evaluation."),
    ("What does `groupby` help do in pandas?", "It partitions rows by key values so each group can be aggregated or transformed independently."),
    ("Why does correlation not prove causation?", "Two variables can move together because of confounding, reverse effects, or coincidence rather than a direct causal relationship."),
    ("How can you encode a high-cardinality category carefully?", "Choose an encoding suited to the model and data size, and fit any target-based encoding only within training folds."),
    ("Why must preprocessing be fitted only on training data?", "Fitting transformations on validation or test data exposes information from those partitions to the training workflow."),
    ("What does a stratified split preserve?", "It approximately preserves class proportions in each partition, which is useful when classes are unevenly represented."),
    ("How can a CSV encoding problem be diagnosed?", "Inspect the file's documented encoding and decode errors; do not silently replace invalid bytes because that can corrupt values."),
    ("Why standardize measurement units before combining columns?", "Consistent units make comparisons meaningful and prevent accidental scale differences from distorting analysis."),
    ("Which plot can reveal a relationship between two numeric variables?", "A scatter plot shows paired observations and can reveal trends, clusters, and unusual points."),
    ("What is sampling bias?", "Sampling bias occurs when the selection process systematically excludes or overrepresents parts of the population."),
    ("How does a random seed help a data analysis?", "A fixed seed makes randomized operations reproducible, although software versions and hardware can still affect exact results."),
    ("Why choose an evaluation metric before comparing models?", "A predefined metric aligns comparison with the task's costs and prevents selecting whichever score looks favorable afterward."),
    ("What does data versioning make possible?", "It records which dataset revision produced an experiment so later results can be reproduced and audited."),
    ("What are query, key, and value vectors in attention?", "Queries express what a position seeks, keys describe what positions offer, and values carry the information that attention combines."),
    ("Why divide attention scores by the square root of the head dimension?", "Scaling keeps dot-product magnitudes from growing too large, which helps softmax gradients remain useful."),
    ("What does a causal attention mask prevent?", "It prevents each position in a decoder from attending to later tokens that it should predict rather than observe."),
    ("Why use multiple attention heads?", "Different heads can learn separate relationships or feature subspaces in the same sequence."),
    ("What information do positional embeddings add?", "They provide sequence-position information because attention alone does not inherently encode token order."),
    ("How does a residual path help a Transformer block?", "It lets the block add a learned transformation to its input, preserving a direct route for earlier representations."),
    ("What is the role of layer normalization in a Transformer?", "It normalizes each token's feature activations to help keep optimization numerically stable."),
    ("What makes a decoder-only language model causal?", "It uses masked self-attention and predicts later tokens from the current prefix without reading future targets."),
    ("How does an encoder-decoder Transformer differ from a decoder-only model?", "An encoder-decoder model builds source representations in an encoder and lets a decoder attend to them while generating outputs."),
    ("What does byte-pair encoding merge during tokenization?", "BPE repeatedly merges frequent adjacent token pieces to build a subword vocabulary."),
    ("What is a context window in a Transformer?", "It is the maximum sequence length the model can process in one forward context."),
    ("What are logits before a language model samples a token?", "Logits are unnormalized scores for vocabulary items; softmax or another sampling rule turns them into selection probabilities."),
    ("How are next-token targets formed for a training sequence?", "Shift the token sequence by one position so each input position is trained against the token that follows it."),
    ("How does temperature change softmax sampling?", "Dividing logits by temperature sharpens distributions below one and flattens them above one."),
    ("How do top-k and top-p sampling differ?", "Top-k keeps a fixed number of highest-scoring tokens; top-p keeps the smallest probability-ranked set whose cumulative mass reaches p."),
    ("What does a key-value cache store during autoregressive generation?", "It reuses earlier attention keys and values so each new token does not recompute the entire prefix."),
]


def _normalize(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()


def split_examples(seed: int = 42) -> dict[str, list[dict[str, str]]]:
    if len(EXAMPLES) != 100:
        raise ValueError(f"Expected 100 curated examples, found {len(EXAMPLES)}.")

    examples = [
        {"instruction": instruction, "input": "", "output": answer}
        for instruction, answer in EXAMPLES
    ]
    normalized_instructions = [_normalize(item["instruction"]) for item in examples]
    if len(normalized_instructions) != len(set(normalized_instructions)):
        raise ValueError("Duplicate instruction found in curated examples.")

    random.Random(seed).shuffle(examples)
    splits = {
        "train": examples[:80],
        "validation": examples[80:90],
        "test": examples[90:],
    }

    split_names = list(splits)
    for left_index, left_name in enumerate(split_names):
        for right_name in split_names[left_index + 1 :]:
            for left in splits[left_name]:
                for right in splits[right_name]:
                    left_text = _normalize(
                        f"{left['instruction']} {left['input']} {left['output']}"
                    )
                    right_text = _normalize(
                        f"{right['instruction']} {right['input']} {right['output']}"
                    )
                    similarity = SequenceMatcher(
                        None, left_text, right_text
                    ).ratio()
                    if similarity >= 0.9:
                        raise ValueError(
                            "Near-duplicate examples cross the "
                            f"{left_name}/{right_name} split boundary."
                        )
    return splits


def write_splits(
    output_dir: Path = Path("data"),
    seed: int = 42,
) -> dict[str, Path]:
    splits = split_examples(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split_name, examples in splits.items():
        path = output_dir / f"{split_name}.jsonl"
        path.write_text(
            "".join(
                json.dumps(example, ensure_ascii=False) + "\n"
                for example in examples
            ),
            encoding="utf-8",
        )
        paths[split_name] = path
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = write_splits(args.output_dir, args.seed)
    for split_name, path in paths.items():
        with path.open(encoding="utf-8") as file:
            count = sum(1 for _ in file)
        print(f"{split_name}: {count} examples -> {path}")


if __name__ == "__main__":
    main()
