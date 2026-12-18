"""Run deterministic CPU baseline inference on the held-out test split."""

import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from finetuning.data_utils import evaluate_loss, generate_response, read_jsonl
from finetuning.resource_monitor import ResourceMonitor, memory_snapshot


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_DIR = Path("models/SmolLM2-135M-Instruct")
MAX_LENGTH = 128
MAX_NEW_TOKENS = 64
MIN_INFERENCE_RAM_GB = 1.5


def load_model_and_tokenizer() -> tuple[Any, Any, float]:
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Model is not downloaded. Run `python -m finetuning.download_model` first."
        )
    torch.set_num_threads(4)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        local_files_only=True,
    )
    model.to("cpu")
    model.eval()
    return model, tokenizer, time.perf_counter() - started


def run_baseline(
    test_path: Path = Path("data/test.jsonl"),
    validation_path: Path = Path("data/validation.jsonl"),
    output_path: Path = Path("results/smollm2/baseline.json"),
) -> dict[str, Any]:
    resources_before = memory_snapshot()
    if resources_before["available_ram_gb"] < MIN_INFERENCE_RAM_GB:
        skipped = {
            "status": "skipped_insufficient_memory",
            "model_id": MODEL_ID,
            "reason": (
                f"Baseline inference requires {MIN_INFERENCE_RAM_GB:.1f} GB "
                f"available RAM; measured {resources_before['available_ram_gb']:.2f} GB."
            ),
            "resources_before": resources_before,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(skipped, indent=2), encoding="utf-8")
        print(json.dumps(skipped, indent=2))
        return skipped

    test_examples = read_jsonl(test_path)
    validation_examples = read_jsonl(validation_path)
    monitor = ResourceMonitor()
    monitor.start()
    load_started = time.perf_counter()
    model, tokenizer, measured_load_time = load_model_and_tokenizer()
    load_time = max(measured_load_time, time.perf_counter() - load_started)
    current_ram = memory_snapshot()["available_ram_gb"]
    if current_ram < 0.75:
        resource_usage = monitor.stop()
        skipped = {
            "status": "skipped_memory_pressure_after_load",
            "model_id": MODEL_ID,
            "reason": (
                f"Available RAM fell to {current_ram:.2f} GB after model loading; "
                "inference was not started."
            ),
            "resources_before": resources_before,
            "resource_usage": resource_usage,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(skipped, indent=2), encoding="utf-8")
        print(json.dumps(skipped, indent=2))
        return skipped

    baseline_validation_loss = evaluate_loss(
        model, tokenizer, validation_examples, MAX_LENGTH
    )
    results = []
    for index, example in enumerate(test_examples):
        result = generate_response(
            model,
            tokenizer,
            example,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        results.append(
            {
                "index": index,
                "instruction": example["instruction"],
                "input": example["input"],
                "expected": example["output"],
                **result,
            }
        )

    metrics = {
        "model_id": MODEL_ID,
        "device": "cpu",
        "precision": "float32",
        "generation": {
            "max_length": MAX_LENGTH,
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False,
        },
        "model_load_seconds": load_time,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "q_proj_present": any(
            name.endswith("q_proj") for name, _ in model.named_modules()
        ),
        "v_proj_present": any(
            name.endswith("v_proj") for name, _ in model.named_modules()
        ),
        "target_module_paths": [
            name
            for name, _ in model.named_modules()
            if name.endswith(("q_proj", "v_proj"))
        ][:8],
        "validation_loss": baseline_validation_loss,
        "validation_perplexity": math.exp(baseline_validation_loss),
        "test_generated_tokens": sum(
            result["generated_tokens"] for result in results
        ),
        "test_generation_elapsed_seconds": sum(
            result["elapsed_seconds"] for result in results
        ),
        "test_tokens_per_second": (
            sum(result["generated_tokens"] for result in results)
            / sum(result["elapsed_seconds"] for result in results)
            if results
            else None
        ),
        "mean_per_example_tokens_per_second": statistics.mean(
            result["tokens_per_second"] for result in results
        ),
        "resources_before": resources_before,
        "resource_usage": monitor.stop(),
        "test_results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items() if key != "test_results"}, indent=2))
    return metrics


if __name__ == "__main__":
    run_baseline()
