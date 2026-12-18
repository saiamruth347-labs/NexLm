"""Compare the base model and two LoRA adapters on identical held-out prompts."""

import argparse
import gc
import hashlib
import json
import math
import time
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


FIVE_STEP_ADAPTER = Path("adapters/SmolLM2-135M-Instruct-lora-r4")
TWENTY_STEP_ADAPTER = Path(
    "adapters/SmolLM2-135M-Instruct-lora-epoch1-manual"
)
TWENTY_STEP_RESULTS = Path("results/smollm2/lora-epoch1-manual.json")
OUTPUT_PATH = Path("results/smollm2/three-model-comparison.json")
MAX_LENGTH = 128
MAX_NEW_TOKENS = 128
POST_LOAD_RAM_GB = 0.75
MANUAL_COMPARISON_PATH = Path(
    "results/smollm2/three-model-comparison-manual.json"
)
MANUAL_ANALYSIS_PATH = Path(
    "results/smollm2/three-model-comparison-manual-analysis.json"
)


def _evaluation_examples() -> list[dict[str, Any]]:
    standard = read_jsonl(Path("data/test.jsonl"))
    regressions = read_jsonl(
        Path("data/advanced/diagnostic-regressions.jsonl")
    )
    advanced_test = read_jsonl(Path("data/advanced/test.jsonl"))
    category_examples = {}
    for example in advanced_test:
        category_examples.setdefault(example["category"], example)
    if len(category_examples) != 6:
        raise ValueError("The advanced test set must cover all six categories.")
    return standard + regressions + list(category_examples.values())


def _evaluate_one(
    name: str,
    adapter_dir: Path | None,
    examples: list[dict[str, Any]],
    validation: list[dict[str, Any]],
) -> dict[str, Any]:
    gc.collect()
    before = memory_snapshot()
    if before["available_ram_gb"] < MIN_INFERENCE_RAM_GB:
        raise RuntimeError(
            f"Need {MIN_INFERENCE_RAM_GB:.1f} GB available RAM before loading "
            f"{name}; measured {before['available_ram_gb']:.2f} GB."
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
            model,
            tokenizer,
            validation,
            max_length=MAX_LENGTH,
        )
        responses = []
        for index, example in enumerate(examples):
            generated = generate_response(
                model,
                tokenizer,
                example,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            responses.append(
                {
                    "index": index,
                    "category": example.get("category", "original_test"),
                    "expected": expected_answer(example),
                    **generated,
                    **score_response(example, generated["response"]),
                }
            )
        objective_metrics = summarize_scores(responses)
        resource_usage = monitor.stop()
        return {
            "model": name,
            "adapter_dir": str(adapter_dir) if adapter_dir else None,
            "system_prompt": SYSTEM_PROMPT,
            "chat_template": "local SmolLM2 tokenizer template",
            "generation": {
                "max_new_tokens": MAX_NEW_TOKENS,
                "do_sample": False,
                "temperature": 0.0,
            },
            "model_load_seconds": load_seconds,
            "validation_loss": validation_loss,
            "validation_perplexity": math.exp(validation_loss),
            "objective_metrics": objective_metrics,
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


def compare_three_models(
    output_path: Path = OUTPUT_PATH,
) -> dict[str, Any]:
    training = json.loads(TWENTY_STEP_RESULTS.read_text(encoding="utf-8"))
    if training.get("status") != "completed":
        raise RuntimeError(
            "The 20-step adapter is unavailable; the experiment must complete "
            "before the three-model comparison can run."
        )
    adapters = {
        "base": None,
        "five_step_lora": FIVE_STEP_ADAPTER,
        "twenty_step_lora": TWENTY_STEP_ADAPTER,
    }
    for name, adapter_dir in adapters.items():
        if adapter_dir is not None and not adapter_dir.is_dir():
            raise FileNotFoundError(f"{name} adapter is missing: {adapter_dir}")

    examples = _evaluation_examples()
    validation_path = Path("data/validation.jsonl")
    validation = read_jsonl(validation_path)
    torch.set_num_threads(4)
    started = time.perf_counter()
    results = {
        name: _evaluate_one(name, adapter_dir, examples, validation)
        for name, adapter_dir in adapters.items()
    }
    report = {
        "model_id": MODEL_ID,
        "device": "cpu",
        "precision": "float32",
        "comparison_note": (
            "Each model was loaded and evaluated sequentially on the same "
            "20 prompts, system prompt, tokenizer chat template, and greedy "
            "generation settings. Validation loss uses the same held-out split, "
            "128-token sequence limit, and per-example mean loss for all models. "
            "Exact-reference match is only a lexical signal; arithmetic "
            "correctness, format compliance, truncation, and human review are "
            "reported separately."
        ),
        "validation_evaluation": {
            "dataset": str(validation_path),
            "dataset_sha256": hashlib.sha256(validation_path.read_bytes()).hexdigest(),
            "example_count": len(validation),
            "max_sequence_length": MAX_LENGTH,
            "loss_aggregation": "unweighted mean of per-example causal-LM losses",
        },
        "total_elapsed_seconds": time.perf_counter() - started,
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def analyze_saved_comparison(
    input_path: Path = MANUAL_COMPARISON_PATH,
    output_path: Path = MANUAL_ANALYSIS_PATH,
) -> dict[str, Any]:
    source = json.loads(input_path.read_text(encoding="utf-8"))
    analyzed_models = {}
    for model_name, model_result in source["results"].items():
        responses = []
        cap = model_result["generation"]["max_new_tokens"]
        capped_indices = []
        for row in model_result["responses"]:
            response = row["response"]
            score = score_response(
                {
                    "category": row.get("category"),
                    "output": row["expected"],
                },
                response,
            )
            responses.append(
                {
                    "index": row["index"],
                    "category": row.get("category"),
                    "expected": row["expected"],
                    "generated_tokens": row["generated_tokens"],
                    "at_generation_limit": row["generated_tokens"] >= cap,
                    **score,
                }
            )
            if row["generated_tokens"] >= cap:
                capped_indices.append(row["index"])
        analyzed_models[model_name] = {
            "validation_loss": model_result["validation_loss"],
            "validation_perplexity": model_result["validation_perplexity"],
            "objective_metrics": summarize_scores(responses),
            "generation_limit": cap,
            "responses_at_generation_limit": len(capped_indices),
            "response_count": len(responses),
            "generation_limit_indices": capped_indices,
            "historical_truncation_note": (
                "The saved report did not record EOS/stop reasons. A response "
                "at the token cap is a possible truncation; inspect its saved "
                "text before counting it as definitely truncated."
            ),
            "responses": responses,
        }

    losses = {
        name: row["validation_loss"] for name, row in analyzed_models.items()
    }
    analysis = {
        "source_report": str(input_path),
        "analysis_note": (
            "This is an additive offline analysis. It preserves the original "
            "comparison and scores numerical correctness separately from "
            "strict numeric-only format compliance. Exact reference matching "
            "does not assess semantic equivalence; correctness, relevance, "
            "clarity, and instruction-following still require human review."
        ),
        "validation_loss_consistency": {
            "consistent_procedure": True,
            "validation_losses": losses,
            "procedure": (
                "The comparison code evaluates the same data/validation.jsonl "
                "with evaluate_loss(max_length=128) for each model."
            ),
        },
        "results": analyzed_models,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    return analysis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyze-existing", type=Path)
    parser.add_argument("--analysis-output", type=Path, default=MANUAL_ANALYSIS_PATH)
    args = parser.parse_args()
    if args.analyze_existing is not None:
        result = analyze_saved_comparison(args.analyze_existing, args.analysis_output)
    else:
        result = compare_three_models()
    print(json.dumps(result, indent=2))
