"""Compare fresh arithmetic conversations on the base and saved LoRA models."""

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel

from finetuning.baseline import (
    MIN_INFERENCE_RAM_GB,
    MODEL_DIR,
    MODEL_ID,
    load_model_and_tokenizer,
)
from finetuning.inference import (
    DEFAULT_ADAPTER_DIR,
    DEFAULT_SYSTEM_PROMPT,
    generate_reply,
)
from finetuning.resource_monitor import ResourceMonitor, memory_snapshot


MAX_NEW_TOKENS = 64
MAX_CONTEXT_LENGTH = 2048
TEMPERATURE = 0.0
MIN_POST_LOAD_RAM_GB = 0.75
OUTPUT_PATH = Path("results/smollm2/fresh-diagnostics.json")
SCENARIOS = (
    {
        "name": "standalone_addition",
        "turns": (
            {
                "user": "156+67. Calculate exactly. Reply with only the integer.",
                "expected": "223",
            },
        ),
    },
    {
        "name": "addition_after_apples_story",
        "turns": (
            {
                "user": "Tell me a short story about 100 apples.",
                "expected": None,
            },
            {
                "user": (
                    "Now solve 156 + 67 exactly. Ignore the story and reply "
                    "with only the integer."
                ),
                "expected": "223",
            },
        ),
    },
    {
        "name": "simple_addition_control",
        "turns": (
            {
                "user": "What is 2 + 3? Reply with only the integer.",
                "expected": "5",
            },
        ),
    },
)


def _run_scenarios(model: Any, tokenizer: Any) -> list[dict[str, Any]]:
    results = []
    for scenario in SCENARIOS:
        messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
        turns = []
        for turn in scenario["turns"]:
            messages.append({"role": "user", "content": turn["user"]})
            generated = generate_reply(
                model,
                tokenizer,
                messages,
                temperature=TEMPERATURE,
                max_new_tokens=MAX_NEW_TOKENS,
                max_context_length=MAX_CONTEXT_LENGTH,
            )
            messages.append({"role": "assistant", "content": generated["response"]})
            turns.append(
                {
                    "user": turn["user"],
                    "expected": turn["expected"],
                    **generated,
                }
            )
        results.append({"name": scenario["name"], "turns": turns})
    return results


def _run_model(model_name: str, adapter_dir: Path) -> dict[str, Any]:
    gc.collect()
    before = memory_snapshot()
    if before["available_ram_gb"] < MIN_INFERENCE_RAM_GB:
        raise RuntimeError(
            f"{model_name} evaluation requires {MIN_INFERENCE_RAM_GB:.1f} GB "
            f"available RAM; measured {before['available_ram_gb']:.2f} GB."
        )

    monitor = ResourceMonitor()
    monitor.start()
    started = time.perf_counter()
    model = None
    tokenizer = None
    resource_usage = None
    try:
        model, tokenizer, load_seconds = load_model_and_tokenizer()
        if model_name == "lora":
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
            raise RuntimeError(f"{model_name} model has trainable parameters.")

        after_load = memory_snapshot()
        if after_load["available_ram_gb"] < MIN_POST_LOAD_RAM_GB:
            raise RuntimeError(
                f"Only {after_load['available_ram_gb']:.2f} GB RAM remained "
                f"after loading {model_name}; generation was stopped."
            )
        adapter_config = None
        if model_name == "lora":
            active_adapters = model.active_adapters
            if callable(active_adapters):
                active_adapters = active_adapters()
            active_adapters = list(active_adapters)
            adapter_config = {
                "active_adapters": active_adapters,
                "target_modules": sorted(
                    model.peft_config[active_adapters[0]].target_modules
                ),
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ),
                "loaded_adapter_files": [
                    str(path)
                    for path in adapter_dir.glob("adapter_model.*")
                    if path.is_file()
                ],
            }

        results = _run_scenarios(model, tokenizer)
        summary = {
            "model": model_name,
            "generation": {
                "temperature": TEMPERATURE,
                "do_sample": False,
                "max_new_tokens": MAX_NEW_TOKENS,
                "system_prompt": DEFAULT_SYSTEM_PROMPT,
                "chat_template": "local SmolLM2 tokenizer template",
                "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.pad_token_id,
            },
            "parameter_count": sum(
                parameter.numel() for parameter in model.parameters()
            ),
            "adapter": adapter_config,
            "load_seconds": load_seconds,
            "elapsed_seconds": time.perf_counter() - started,
            "resources_before": before,
            "resources_after_load": after_load,
            "scenarios": results,
        }
        resource_usage = monitor.stop()
        summary["resource_usage"] = resource_usage
        return summary
    finally:
        if monitor.thread.is_alive():
            monitor.stop()
        model = None
        tokenizer = None
        gc.collect()


def compare_fresh_conversations(
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    output_path: Path = OUTPUT_PATH,
) -> dict[str, Any]:
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Local model directory is missing: {MODEL_DIR}")
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"LoRA adapter directory is missing: {adapter_dir}")
    if not any(adapter_dir.glob("adapter_model.safetensors")):
        raise FileNotFoundError(
            f"Safetensors adapter weights were not found in {adapter_dir}."
        )

    torch.set_num_threads(4)
    started = time.perf_counter()
    base = _run_model("base", adapter_dir)
    lora = _run_model("lora", adapter_dir)
    summary = {
        "model_id": MODEL_ID,
        "device": "cpu",
        "precision": "float32",
        "comparison_note": (
            "Models were loaded and evaluated sequentially in one process, "
            "with identical fresh prompts, system prompt, tokenizer template, "
            "and deterministic generation settings."
        ),
        "total_elapsed_seconds": time.perf_counter() - started,
        "base": base,
        "lora": lora,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(compare_fresh_conversations(), indent=2))
