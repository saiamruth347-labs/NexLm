"""Fair sequential CPU comparison of the base model and advanced LoRA adapter."""

import argparse
import gc
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel

from finetuning.baseline import (
    MIN_INFERENCE_RAM_GB,
    MODEL_ID,
    load_model_and_tokenizer,
)
from finetuning.data_utils import (
    SYSTEM_PROMPT,
    evaluate_loss,
    generate_response,
    read_jsonl,
)
from finetuning.evaluation_metrics import (
    expected_answer,
    score_response,
    summarize_scores,
)
from finetuning.resource_monitor import ResourceMonitor, memory_snapshot


TEST_PATH = Path("data/advanced/test.jsonl")
VALIDATION_PATH = Path("data/advanced/validation.jsonl")
ADAPTER_DIR = Path("adapters/SmolLM2-135M-Instruct-lora-r8-advanced")
OUTPUT_PATH = Path("results/smollm2/advanced-base-vs-lora-comparison.json")
MAX_LENGTH = 128
MAX_NEW_TOKENS = 128
POST_LOAD_RAM_GB = 0.75
SIMILARITY_REVIEW_THRESHOLD = 0.92
_NUMBER_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"


def _prompt_text(example: dict[str, Any]) -> str:
    if "messages" in example:
        return "\n".join(
            message["content"]
            for message in example["messages"]
            if message["role"] != "assistant"
        )
    return "\n".join(
        value for value in (example["instruction"], example["input"]) if value
    )


def _template_signature(example: dict[str, Any]) -> str:
    prompt = _prompt_text(example).casefold()
    prompt = re.sub(r"\d+(?:\.\d+)?", "<number>", prompt)
    prompt = re.sub(r"'[^']*'|\"[^\"]*\"", "<literal>", prompt)
    prompt = re.sub(
        r"(?i)\b(?:related to|explain|describe|define|what does|what is)\s+"
        r"[^?.;]+",
        "<topic>",
        prompt,
    )
    prompt = re.sub(
        r"(?i)\bwhat practical role can\s+[^?.;]+",
        "what practical role can <topic>",
        prompt,
    )
    prompt = re.sub(r"\s+", " ", prompt).strip()
    return prompt


def _arithmetic_signature(example: dict[str, Any]) -> str | None:
    prompt = _prompt_text(example).casefold()
    percentage = re.search(
        r"(\d+(?:\.\d+)?)\s*%\s*of\s*(" + _NUMBER_PATTERN + r")",
        prompt,
    )
    if percentage:
        return f"percent-of:{percentage.group(1)}:{percentage.group(2)}"
    expression = re.search(
        r"(" + _NUMBER_PATTERN + r")\s*(\*\*|[+*/^%-])\s*("
        + _NUMBER_PATTERN
        + r")",
        prompt,
    )
    if expression:
        return ":".join(expression.groups())
    return None


def _audit_dataset(
    splits: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    template_counts: dict[str, Counter[str]] = defaultdict(Counter)
    template_splits: dict[str, set[str]] = defaultdict(set)
    rows_by_split: dict[str, list[tuple[int, dict[str, Any], str]]] = {}
    for split_name, examples in splits.items():
        rows_by_split[split_name] = []
        for index, example in enumerate(examples):
            signature = _template_signature(example)
            template_counts[split_name][signature] += 1
            template_splits[signature].add(split_name)
            rows_by_split[split_name].append(
                (index, example, _prompt_text(example).casefold())
            )

    template_summary = {}
    for split_name, counts in template_counts.items():
        repeated = [count for count in counts.values() if count > 1]
        template_summary[split_name] = {
            "example_count": len(rows_by_split[split_name]),
            "unique_prompt_templates": len(counts),
            "templates_used_more_than_once": len(repeated),
            "examples_in_repeated_templates": sum(repeated),
            "most_repeated_template_counts": sorted(
                counts.values(), reverse=True
            )[:10],
        }

    exact_prompt_overlaps = 0
    cross_split_arithmetic_expression_overlaps = 0
    similar_prompt_pair_count = 0
    similar_prompt_pairs = []
    arithmetic_overlap_examples = []
    split_names = list(rows_by_split)
    for left_index, left_split in enumerate(split_names):
        for right_split in split_names[left_index + 1 :]:
            for left_row in rows_by_split[left_split]:
                for right_row in rows_by_split[right_split]:
                    left_text, right_text = left_row[2], right_row[2]
                    both_arithmetic = (
                        left_row[1].get("category") == "arithmetic"
                        and right_row[1].get("category") == "arithmetic"
                    )
                    if both_arithmetic:
                        left_expression = _arithmetic_signature(left_row[1])
                        right_expression = _arithmetic_signature(right_row[1])
                        if left_expression and left_expression == right_expression:
                            cross_split_arithmetic_expression_overlaps += 1
                            if len(arithmetic_overlap_examples) < 20:
                                arithmetic_overlap_examples.append(
                                    {
                                        "left": {
                                            "split": left_split,
                                            "index": left_row[0],
                                            "prompt_excerpt": left_text[:180],
                                        },
                                        "right": {
                                            "split": right_split,
                                            "index": right_row[0],
                                            "prompt_excerpt": right_text[:180],
                                        },
                                        "expression": left_expression,
                                    }
                                )
                    if left_text == right_text:
                        exact_prompt_overlaps += 1
                        similarity = 1.0
                    else:
                        if both_arithmetic:
                            continue
                        if not left_text or not right_text:
                            continue
                        shorter, longer = sorted(
                            (len(left_text), len(right_text))
                        )
                        if shorter / longer < SIMILARITY_REVIEW_THRESHOLD:
                            continue
                        similarity = SequenceMatcher(
                            None, left_text, right_text, autojunk=False
                        ).ratio()
                    if similarity >= SIMILARITY_REVIEW_THRESHOLD:
                        similar_prompt_pair_count += 1
                        if len(similar_prompt_pairs) < 20:
                            similar_prompt_pairs.append(
                                {
                                    "left": {
                                        "split": left_split,
                                        "index": left_row[0],
                                        "category": left_row[1].get("category"),
                                        "prompt_excerpt": left_text[:180],
                                    },
                                    "right": {
                                        "split": right_split,
                                        "index": right_row[0],
                                        "category": right_row[1].get("category"),
                                        "prompt_excerpt": right_text[:180],
                                    },
                                    "similarity": round(similarity, 4),
                                }
                            )

    shared_templates = [
        {
            "template_excerpt": signature[:180],
            "splits": sorted(template_splits[signature]),
        }
        for signature in template_splits
        if len(template_splits[signature]) > 1
    ]
    return {
        "template_repetition_by_split": template_summary,
        "template_signatures_shared_across_splits": len(shared_templates),
        "shared_template_examples": shared_templates[:20],
        "cross_split_prompt_pairs_at_or_above_review_threshold": (
            similar_prompt_pair_count
        ),
        "exact_cross_split_prompt_overlaps": exact_prompt_overlaps,
        "cross_split_arithmetic_expression_overlaps": (
            cross_split_arithmetic_expression_overlaps
        ),
        "arithmetic_expression_overlap_examples": arithmetic_overlap_examples,
        "cross_split_similar_prompt_examples": similar_prompt_pairs,
        "similarity_review_threshold": SIMILARITY_REVIEW_THRESHOLD,
        "interpretation": (
            "Repeated templates are reported separately from semantic leakage. "
            "Exact and high lexical-similarity prompt pairs are flags for human "
            "review, not proof of semantic equivalence; paraphrases can be missed. "
            "Arithmetic examples are checked by normalized expression instead "
            "of comparing their repeated instruction templates."
        ),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluate_model(
    name: str,
    adapter_dir: Path | None,
    test: list[dict[str, Any]],
    validation: list[dict[str, Any]],
) -> dict[str, Any]:
    gc.collect()
    before = memory_snapshot()
    if before["available_ram_gb"] < MIN_INFERENCE_RAM_GB:
        raise RuntimeError(
            f"Need {MIN_INFERENCE_RAM_GB:.1f} GB available RAM before loading "
            f"{name}; measured {before['available_ram_gb']:.2f} GB. "
            "No model was loaded."
        )

    monitor = ResourceMonitor()
    monitor.start()
    model = None
    tokenizer = None
    try:
        model, tokenizer, load_seconds = load_model_and_tokenizer()
        if adapter_dir is not None:
            model = PeftModel.from_pretrained(
                model,
                adapter_dir,
                is_trainable=False,
                local_files_only=True,
            )
        model.to("cpu")
        model.requires_grad_(False)
        model.eval()
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise RuntimeError(f"{name} unexpectedly has trainable parameters.")
        after_load = memory_snapshot()
        if after_load["available_ram_gb"] < POST_LOAD_RAM_GB:
            raise RuntimeError(
                f"Only {after_load['available_ram_gb']:.2f} GB remained after "
                f"loading {name}; evaluation stopped."
            )

        validation_loss = evaluate_loss(
            model, tokenizer, validation, max_length=MAX_LENGTH
        )
        responses = []
        for index, example in enumerate(test):
            generated = generate_response(
                model,
                tokenizer,
                example,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            score = score_response(example, generated["response"])
            responses.append(
                {
                    "index": index,
                    "category": example.get("category", "uncategorized"),
                    "expected": expected_answer(example),
                    **generated,
                    **score,
                    "semantic_correctness": "requires human review",
                }
            )
        resource_usage = monitor.stop()
        return {
            "model": name,
            "adapter_dir": str(adapter_dir) if adapter_dir else None,
            "model_load_seconds": load_seconds,
            "validation_loss": validation_loss,
            "validation_perplexity": math.exp(validation_loss),
            "objective_metrics": summarize_scores(responses),
            "semantic_review": {
                "status": "not automatically assessed",
                "reason": (
                    "Exact wording and numeric checks do not establish semantic "
                    "correctness; review each response against its prompt."
                ),
                "responses_pending_review": len(responses),
            },
            "resources_before": before,
            "resources_after_load": after_load,
            "resource_usage": resource_usage,
            "responses": responses,
        }
    finally:
        if monitor.thread.is_alive():
            monitor.stop()
        model = None
        tokenizer = None
        gc.collect()


def compare_advanced_models(
    test_path: Path = TEST_PATH,
    validation_path: Path = VALIDATION_PATH,
    adapter_dir: Path = ADAPTER_DIR,
    output_path: Path = OUTPUT_PATH,
) -> dict[str, Any]:
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Advanced LoRA adapter is missing: {adapter_dir}")
    test = read_jsonl(test_path)
    validation = read_jsonl(validation_path)
    if len(test) != 49 or len(validation) != 51:
        raise ValueError(
            "Expected the advanced held-out split sizes (49 test, 51 validation); "
            f"found {len(test)} and {len(validation)}."
        )

    torch.set_num_threads(4)
    started = time.perf_counter()
    results = {
        "base": _evaluate_model("base", None, test, validation),
        "advanced_lora": _evaluate_model(
            "advanced_lora", adapter_dir, test, validation
        ),
    }
    report = {
        "status": "completed",
        "model_id": MODEL_ID,
        "device": "cpu",
        "precision": "float32",
        "comparison_protocol": {
            "system_prompt": SYSTEM_PROMPT,
            "chat_template": "same local tokenizer chat template for both models",
            "generation": {
                "max_new_tokens": MAX_NEW_TOKENS,
                "do_sample": False,
                "temperature": 0.0,
            },
            "validation_loss": (
                "Same 51 examples, max sequence length 128, shared supervised "
                "chat-template encoder, and unweighted mean of per-example "
                "assistant-target causal-LM losses."
            ),
            "evaluation_order": "base then advanced LoRA; one model loaded at a time",
        },
        "datasets": {
            "test": {
                "path": str(test_path),
                "sha256": _sha256(test_path),
                "example_count": len(test),
            },
            "validation": {
                "path": str(validation_path),
                "sha256": _sha256(validation_path),
                "example_count": len(validation),
                "max_sequence_length": MAX_LENGTH,
                "loss_aggregation": "unweighted mean of per-example losses",
            },
            "repetition_and_leakage_audit": _audit_dataset(
                {
                    "train": read_jsonl(Path("data/advanced/train.jsonl")),
                    "validation": validation,
                    "test": test,
                }
            ),
        },
        "model_only_results": results,
        "tool_assisted_results": {
            "status": "not run",
            "note": (
                "Calculator and retrieval results are measured separately in "
                "hybrid chat; they are not included in raw model metrics."
            ),
        },
        "total_elapsed_seconds": time.perf_counter() - started,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--validation-path", type=Path, default=VALIDATION_PATH)
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    print(
        json.dumps(
            compare_advanced_models(
                args.test_path,
                args.validation_path,
                args.adapter_dir,
                args.output_path,
            ),
            indent=2,
        )
    )
