"""Compare saved baseline results with a trained adapter on identical prompts."""

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel

from finetuning.baseline import (
    MAX_LENGTH,
    MAX_NEW_TOKENS,
    MODEL_ID,
    load_model_and_tokenizer,
)
from finetuning.data_utils import evaluate_loss, generate_response, read_jsonl
from finetuning.evaluation_metrics import (
    expected_answer,
    score_response,
    summarize_scores,
)
from finetuning.resource_monitor import ResourceMonitor, memory_snapshot


MIN_EVALUATION_RAM_GB = 1.5
ADAPTER_DIR = Path("adapters/SmolLM2-135M-Instruct-lora-r4")


def compare_models(
    baseline_path: Path | None = Path("results/smollm2/baseline.json"),
    test_path: Path = Path("data/test.jsonl"),
    validation_path: Path = Path("data/validation.jsonl"),
    adapter_dir: Path = ADAPTER_DIR,
    output_path: Path = Path("results/smollm2/comparison.json"),
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> dict[str, Any]:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")
    if not adapter_dir.is_dir():
        raise FileNotFoundError(
            "No trained LoRA adapter is available. The five-step smoke test "
            "must finish successfully before comparison."
        )
    training = None
    if baseline_path is not None:
        training = json.loads(
            Path("results/smollm2/lora-smoke.json").read_text(encoding="utf-8")
        )
        if training.get("status") != "completed":
            raise ValueError("The recorded LoRA training run did not complete.")

    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8"))
        if baseline_path is not None
        else None
    )
    baseline_rows = baseline["test_results"] if baseline is not None else None
    test_examples = read_jsonl(test_path)
    if baseline_rows is not None:
        if len(baseline_rows) != len(test_examples):
            raise ValueError("Baseline and held-out test sets have different lengths.")
        for index, (baseline_row, example) in enumerate(
            zip(baseline_rows, test_examples)
        ):
            if baseline_row["instruction"] != example["instruction"]:
                raise ValueError(f"Baseline prompt order differs at test item {index}.")

    resources_before = memory_snapshot()
    if resources_before["available_ram_gb"] < MIN_EVALUATION_RAM_GB:
        raise RuntimeError(
            f"Evaluation requires {MIN_EVALUATION_RAM_GB:.1f} GB available RAM; "
            f"measured {resources_before['available_ram_gb']:.2f} GB."
        )
    torch.set_num_threads(4)
    monitor = ResourceMonitor()
    monitor.start()
    started = time.perf_counter()
    base_model = None
    model = None
    tokenizer = None
    resource_usage = None
    try:
        base_model, tokenizer, load_seconds = load_model_and_tokenizer()
        model = PeftModel.from_pretrained(
            base_model,
            adapter_dir,
            is_trainable=False,
            local_files_only=True,
        )
        model.to("cpu")
        model.eval()
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise RuntimeError(
                "The evaluation adapter unexpectedly has trainable parameters."
            )
        del base_model
        base_model = None

        validation_loss = evaluate_loss(
            model,
            tokenizer,
            read_jsonl(validation_path),
            max_length=MAX_LENGTH,
        )
        comparisons = []
        for index, example in enumerate(test_examples):
            tuned = generate_response(
                model,
                tokenizer,
                example,
                max_new_tokens=max_new_tokens,
            )
            baseline_row = baseline_rows[index] if baseline_rows is not None else None
            instruction = (
                example["instruction"]
                if "instruction" in example
                else example["messages"][-2]["content"]
            )
            comparisons.append(
                {
                    "index": index,
                    "category": example.get("category", "original_test"),
                    "instruction": instruction,
                    "expected": expected_answer(example),
                    "baseline_response": (
                        baseline_row["response"] if baseline_row else None
                    ),
                    "lora_response": tuned["response"],
                    "lora_generation_finish_reason": tuned["finish_reason"],
                    "lora_generation_truncated": tuned["generation_truncated"],
                    "baseline_generated_tokens": (
                        baseline_row["generated_tokens"] if baseline_row else None
                    ),
                    "lora_generated_tokens": tuned["generated_tokens"],
                    "baseline_latency_seconds": (
                        baseline_row["elapsed_seconds"] if baseline_row else None
                    ),
                    "lora_latency_seconds": tuned["elapsed_seconds"],
                    "baseline_tokens_per_second": (
                        baseline_row["tokens_per_second"] if baseline_row else None
                    ),
                    "lora_tokens_per_second": tuned["tokens_per_second"],
                    **{
                        f"lora_{key}": value
                        for key, value in score_response(
                            example,
                            tuned["response"],
                        ).items()
                    },
                }
            )

        baseline_latencies = (
            [row["baseline_latency_seconds"] for row in comparisons]
            if baseline is not None
            else []
        )
        lora_latencies = [row["lora_latency_seconds"] for row in comparisons]
        baseline_tokens = (
            sum(row["baseline_generated_tokens"] for row in comparisons)
            if baseline is not None
            else 0
        )
        lora_tokens = sum(row["lora_generated_tokens"] for row in comparisons)
        baseline_elapsed = sum(baseline_latencies) if baseline is not None else None
        lora_elapsed = sum(lora_latencies)
        trainable_parameters = (
            training["trainable_parameters"] if training is not None else None
        )
        total_parameters = (
            training["total_model_parameters"] if training is not None else None
        )
        summary = {
            "model_id": MODEL_ID,
            "generation_settings": {
                **(baseline["generation"] if baseline is not None else {}),
                "max_new_tokens": max_new_tokens,
                "temperature": 0.0,
                "chat_template": "model tokenizer's bundled template",
            },
            "baseline_validation_loss": (
                baseline["validation_loss"] if baseline is not None else None
            ),
            "baseline_validation_perplexity": (
                baseline.get(
                    "validation_perplexity",
                    math.exp(baseline["validation_loss"]),
                )
                if baseline is not None
                else None
            ),
            "lora_validation_loss": validation_loss,
            "lora_validation_perplexity": math.exp(validation_loss),
            "baseline_model_load_seconds": (
                baseline["model_load_seconds"] if baseline is not None else None
            ),
            "lora_model_load_seconds": load_seconds,
            "baseline_test_generation_elapsed_seconds": baseline_elapsed,
            "lora_test_generation_elapsed_seconds": lora_elapsed,
            "baseline_mean_latency_seconds": (
                statistics.mean(baseline_latencies) if baseline_latencies else None
            ),
            "lora_mean_latency_seconds": statistics.mean(lora_latencies),
            "baseline_test_tokens_per_second": (
                baseline_tokens / baseline_elapsed
                if baseline_elapsed
                else None
            ),
            "lora_test_tokens_per_second": (
                lora_tokens / lora_elapsed if lora_elapsed else None
            ),
            "trainable_parameters": trainable_parameters,
            "trainable_parameter_percent": (
                training["trainable_parameter_percent"]
                if training is not None
                else None
            ),
            "training_elapsed_seconds": (
                training["training_elapsed_seconds"]
                if training is not None
                else None
            ),
            "evaluation_elapsed_seconds": time.perf_counter() - started,
            "resources_before": resources_before,
            "baseline_resource_usage": (
                baseline["resource_usage"] if baseline is not None else None
            ),
            "quality_claim": (
                "Exact-reference match is lexical only. Numeric answer correctness "
                "and strict answer-format compliance are reported separately; "
                "semantic quality requires human review."
            ),
            "objective_metrics": summarize_scores(
                [
                    score_response(
                        {
                            "category": row.get("category"),
                            "output": row["expected"],
                        },
                        row["lora_response"],
                    )
                    for row in comparisons
                ]
            ),
            "truncated_response_count": sum(
                row["lora_generation_truncated"] for row in comparisons
            ),
            "test_results": comparisons,
        }
    finally:
        resource_usage = monitor.stop()
        model = None
        base_model = None
        tokenizer = None
        gc.collect()

    summary["resource_usage"] = resource_usage
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--test-path", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument(
        "--validation-path",
        type=Path,
        default=Path("data/validation.jsonl"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/smollm2/comparison.json"),
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Evaluate only the adapter; use for a held-out set without saved baseline outputs.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()
    result = compare_models(
        baseline_path=(
            None
            if args.no_baseline
            else Path("results/smollm2/baseline.json")
        ),
        test_path=args.test_path,
        validation_path=args.validation_path,
        adapter_dir=args.adapter_dir,
        output_path=args.output_path,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(result, indent=2))
