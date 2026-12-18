"""Run a guarded CPU LoRA training smoke test or a configured training run."""

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Optional

import torch
from peft import LoraConfig, TaskType, get_peft_model

from finetuning.baseline import MODEL_DIR, MODEL_ID, load_model_and_tokenizer
from finetuning.data_utils import (
    encode_supervised_example,
    evaluate_loss,
    read_jsonl,
)
from finetuning.resource_monitor import ResourceMonitor, memory_snapshot


MIN_TRAINING_RAM_GB = 5.0
CRITICAL_RAM_GB = 1.0
MAX_LENGTH = 128
GRADIENT_ACCUMULATION_STEPS = 4
OPTIMIZER_STEPS = 5
LEARNING_RATE = 0.0002
SEED = 42
ADAPTER_DIR = Path("adapters/SmolLM2-135M-Instruct-lora-r4")
OUTPUT_PATH = Path("results/smollm2/lora-smoke.json")


class _TrainingAbort(RuntimeError):
    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status


def memory_gate() -> dict[str, Any]:
    snapshot = memory_snapshot()
    return {
        **snapshot,
        "minimum_required_gb": MIN_TRAINING_RAM_GB,
        "eligible": snapshot["available_ram_gb"] >= MIN_TRAINING_RAM_GB,
    }


def _write_summary(path: Path, summary: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _probe_loss(model: Any, tokenizer: Any, example: dict[str, str]) -> float:
    was_training = model.training
    model.eval()
    encoded = encode_supervised_example(tokenizer, example, MAX_LENGTH)
    with torch.inference_mode():
        outputs = model(
            input_ids=encoded["input_ids"].unsqueeze(0),
            attention_mask=encoded["attention_mask"].unsqueeze(0),
            labels=encoded["labels"].unsqueeze(0),
        )
        loss = float(outputs.loss)
    del outputs, encoded
    if was_training:
        model.train()
    return loss


def run_lora_smoke(
    train_path: Path = Path("data/train.jsonl"),
    validation_path: Path = Path("data/validation.jsonl"),
    adapter_dir: Path = ADAPTER_DIR,
    output_path: Path = OUTPUT_PATH,
    optimizer_steps: int = OPTIMIZER_STEPS,
) -> dict[str, Any]:
    if optimizer_steps < 1:
        raise ValueError("optimizer_steps must be positive.")
    gate = memory_gate()
    if not gate["eligible"]:
        return _write_summary(
            output_path,
            {
                "status": "skipped_insufficient_memory",
                "reason": (
                    f"Requires {MIN_TRAINING_RAM_GB:.1f} GB available RAM before "
                    f"training; measured {gate['available_ram_gb']:.2f} GB."
                ),
                "resources_before": gate,
            },
        )
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Model is not downloaded. Run `python -m finetuning.download_model` first."
        )

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    train_examples = read_jsonl(train_path)
    validation_examples = read_jsonl(validation_path)
    if not train_examples:
        raise ValueError("Training dataset is empty.")

    monitor = ResourceMonitor()
    monitor.start()
    run_started = time.perf_counter()
    model = None
    tokenizer = None
    optimizer = None
    summary: dict[str, Any]
    resources_after_load: Optional[dict[str, float]] = None

    try:
        model, tokenizer, load_seconds = load_model_and_tokenizer()
        module_names = {
            name.rsplit(".", 1)[-1] for name, _ in model.named_modules()
        }
        missing_modules = {"q_proj", "v_proj"} - module_names
        if missing_modules:
            raise ValueError(
                f"Expected attention modules are missing: {sorted(missing_modules)}"
            )

        base_parameters = sum(parameter.numel() for parameter in model.parameters())
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        lora_config = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.to("cpu")
        trainable_parameters = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError("PEFT did not mark any adapter parameters trainable.")
        if any(
            "lora_" not in name
            or not any(target in name for target in ("q_proj", "v_proj"))
            for name, _ in trainable_parameters
        ):
            raise RuntimeError(
                "Unexpected non-LoRA or non-target parameter is trainable."
            )
        if any(
            parameter.requires_grad
            for name, parameter in model.named_parameters()
            if "lora_" not in name
        ):
            raise RuntimeError("A base-model parameter is unexpectedly trainable.")

        resources_after_load = memory_snapshot()
        if resources_after_load["available_ram_gb"] < MIN_TRAINING_RAM_GB:
            raise _TrainingAbort(
                "skipped_insufficient_memory_after_load",
                f"Available RAM fell below {MIN_TRAINING_RAM_GB:.1f} GB after "
                "loading the model; no optimizer step was run.",
            )

        indices = list(range(len(train_examples)))
        random.Random(SEED).shuffle(indices)
        probe_example = train_examples[indices[0]]
        if monitor.available_ram_gb() < CRITICAL_RAM_GB:
            raise _TrainingAbort(
                "aborted_critical_memory",
                f"Available RAM fell below the {CRITICAL_RAM_GB:.1f} GB "
                "critical floor before training.",
            )
        initial_training_loss = _probe_loss(model, tokenizer, probe_example)
        if not math.isfinite(initial_training_loss):
            raise _TrainingAbort(
                "aborted_non_finite_loss",
                "Initial training loss was not finite; training stopped.",
            )

        model.train()
        optimizer = torch.optim.AdamW(
            (parameter for _, parameter in trainable_parameters),
            lr=LEARNING_RATE,
        )
        optimizer.zero_grad(set_to_none=True)
        batch_losses = []
        post_step_losses = []
        training_started = time.perf_counter()

        for optimizer_step in range(optimizer_steps):
            accumulated_loss = 0.0
            for accumulation_step in range(GRADIENT_ACCUMULATION_STEPS):
                available_ram = monitor.available_ram_gb()
                if available_ram < CRITICAL_RAM_GB:
                    raise _TrainingAbort(
                        "aborted_critical_memory",
                        f"Available RAM fell to {available_ram:.2f} GB during "
                        "training; stopped before the next micro-batch.",
                    )
                example_index = indices[
                    (
                        optimizer_step * GRADIENT_ACCUMULATION_STEPS
                        + accumulation_step
                    )
                    % len(indices)
                ]
                encoded = encode_supervised_example(
                    tokenizer,
                    train_examples[example_index],
                    MAX_LENGTH,
                )
                outputs = model(
                    input_ids=encoded["input_ids"].unsqueeze(0),
                    attention_mask=encoded["attention_mask"].unsqueeze(0),
                    labels=encoded["labels"].unsqueeze(0),
                )
                loss = outputs.loss
                if not bool(torch.isfinite(loss)):
                    raise _TrainingAbort(
                        "aborted_non_finite_loss",
                        f"Non-finite loss at optimizer step {optimizer_step + 1}; "
                        "training stopped.",
                    )
                loss_value = float(loss.detach())
                (loss / GRADIENT_ACCUMULATION_STEPS).backward()
                accumulated_loss += loss_value
                del outputs, loss, encoded

            gradient_norm = torch.nn.utils.clip_grad_norm_(
                (parameter for _, parameter in trainable_parameters),
                max_norm=1.0,
            )
            if not bool(torch.isfinite(gradient_norm)):
                raise _TrainingAbort(
                    "aborted_non_finite_gradient",
                    f"Non-finite gradient norm at optimizer step {optimizer_step + 1}; "
                    "training stopped.",
                )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            batch_loss = accumulated_loss / GRADIENT_ACCUMULATION_STEPS
            batch_losses.append(batch_loss)

            if monitor.available_ram_gb() < CRITICAL_RAM_GB:
                raise _TrainingAbort(
                    "aborted_critical_memory",
                    f"Available RAM fell below {CRITICAL_RAM_GB:.1f} GB after "
                    f"optimizer step {optimizer_step + 1}.",
                )
            post_step_loss = _probe_loss(model, tokenizer, probe_example)
            if not math.isfinite(post_step_loss):
                raise _TrainingAbort(
                    "aborted_non_finite_loss",
                    f"Training probe loss was not finite after optimizer step "
                    f"{optimizer_step + 1}; training stopped.",
                )
            post_step_losses.append(post_step_loss)
            print(
                f"Optimizer step {optimizer_step + 1}/{optimizer_steps}: "
                f"batch_loss={batch_loss:.4f}, probe_loss={post_step_loss:.4f}"
            )

        model.eval()
        validation_loss = evaluate_loss(
            model,
            tokenizer,
            validation_examples,
            max_length=MAX_LENGTH,
        )
        if not math.isfinite(validation_loss):
            raise _TrainingAbort(
                "aborted_non_finite_loss",
                "Validation loss was not finite; adapter was not saved.",
            )
        training_elapsed_seconds = time.perf_counter() - training_started
        total_parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable_parameter_count = sum(
            parameter.numel() for _, parameter in trainable_parameters
        )
        model.save_pretrained(adapter_dir, safe_serialization=True)
        tokenizer.save_pretrained(adapter_dir)
        summary = {
            "status": "completed",
            "model_id": MODEL_ID,
            "device": "cpu",
            "precision": "float32",
            "cpu_threads": 4,
            "optimizer_steps": optimizer_steps,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "batch_size": 1,
            "max_sequence_length": MAX_LENGTH,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "lora": {
                "rank": 4,
                "alpha": 8,
                "dropout": 0.05,
                "target_modules": ["q_proj", "v_proj"],
            },
            "base_model_parameters": base_parameters,
            "total_model_parameters": total_parameters,
            "trainable_parameters": trainable_parameter_count,
            "trainable_parameter_percent": (
                100 * trainable_parameter_count / total_parameters
            ),
            "trainable_parameter_names": [
                name for name, _ in trainable_parameters
            ],
            "initial_training_loss": initial_training_loss,
            "optimizer_step_batch_losses": batch_losses,
            "training_loss_after_each_optimizer_step": post_step_losses,
            "validation_loss": validation_loss,
            "validation_perplexity": math.exp(validation_loss),
            "model_load_seconds": load_seconds,
            "training_elapsed_seconds": training_elapsed_seconds,
            "elapsed_seconds": time.perf_counter() - run_started,
            "adapter_dir": str(adapter_dir),
            "adapter_format": "safetensors",
            "resources_before": gate,
            "resources_after_load": resources_after_load,
        }
    except _TrainingAbort as error:
        summary = {
            "status": error.status,
            "reason": str(error),
            "resources_before": gate,
            "resources_after_load": resources_after_load,
            "elapsed_seconds": time.perf_counter() - run_started,
        }
    finally:
        resource_usage = monitor.stop()
        optimizer = None
        model = None
        tokenizer = None
        gc.collect()

    summary["resource_usage"] = resource_usage
    return _write_summary(output_path, summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--optimizer-steps", type=int, default=OPTIMIZER_STEPS)
    parser.add_argument("--adapter-dir", type=Path, default=ADAPTER_DIR)
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    print(
        json.dumps(
            run_lora_smoke(
                adapter_dir=args.adapter_dir,
                output_path=args.output_path,
                optimizer_steps=args.optimizer_steps,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
