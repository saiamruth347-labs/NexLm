"""Prepare or explicitly launch resumable LoRA training on the advanced dataset."""

import argparse
import gc
import hashlib
import json
import math
import signal
import time
from pathlib import Path
from typing import Any

import matplotlib
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import get_linear_schedule_with_warmup

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from finetuning.baseline import (
    MODEL_DIR,
    MODEL_ID,
    load_model_and_tokenizer,
)
from finetuning.data_utils import encode_supervised_example, evaluate_loss, read_jsonl
from finetuning.resource_monitor import (
    ResourceMonitor,
    memory_snapshot,
)


MIN_TRAINING_RAM_GB = 5.0
CRITICAL_RAM_GB = 1.0
TRAIN_PATH = Path("data/advanced/train.jsonl")
VALIDATION_PATH = Path("data/advanced/validation.jsonl")
QUALITY_REPORT_PATH = Path("data/advanced/quality-report.json")
CHECKPOINT_DIR = Path("checkpoints/smollm2-advanced")
BEST_ADAPTER_DIR = Path("adapters/SmolLM2-135M-Instruct-lora-r8-advanced")
PLAN_PATH = Path("results/smollm2/advanced-training-plan.json")
GRADIENT_ACCUMULATION = 4
EPOCHS = 3
SEED = 42
LEARNING_RATE = 0.0002
CHECKPOINT_EVERY_STEPS = 10
WARMUP_STEPS = 10
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]


def build_training_plan() -> dict[str, Any]:
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Local model directory is missing: {MODEL_DIR}")
    if not TRAIN_PATH.is_file() or not VALIDATION_PATH.is_file():
        raise FileNotFoundError(
            "Build the advanced dataset first with "
            "`python -m finetuning.prepare_advanced_dataset`."
        )
    if not QUALITY_REPORT_PATH.is_file():
        raise FileNotFoundError(f"Dataset quality report is missing: {QUALITY_REPORT_PATH}")
    report = json.loads(QUALITY_REPORT_PATH.read_text(encoding="utf-8"))
    dataset_hash = hashlib.sha256(
        TRAIN_PATH.read_bytes() + VALIDATION_PATH.read_bytes()
    ).hexdigest()
    train_examples = read_jsonl(TRAIN_PATH)
    if len(train_examples) != 400:
        raise ValueError(f"Expected 400 training examples, found {len(train_examples)}.")
    validation_examples = read_jsonl(VALIDATION_PATH)
    test_examples = read_jsonl(Path("data/advanced/test.jsonl"))
    if len(validation_examples) != 51 or len(test_examples) != 49:
        raise ValueError(
            "Expected 51 validation and 49 test examples; found "
            f"{len(validation_examples)} and {len(test_examples)}."
        )
    optimizer_steps_per_epoch = math.ceil(
        len(train_examples) / GRADIENT_ACCUMULATION
    )
    total_optimizer_steps = optimizer_steps_per_epoch * EPOCHS
    length = report["sequence_analysis"]

    smoke = json.loads(
        Path("results/smollm2/lora-smoke.json").read_text(encoding="utf-8")
    )
    measured_seconds_per_step = (
        smoke["training_elapsed_seconds"] / smoke["optimizer_steps"]
    )
    previous_mean = length.get("previous_dataset_mean_tokens", 0.0)
    if not previous_mean:
        raise ValueError(
            "The dataset report is missing token-length measurements for the "
            "previous training set."
        )
    sequence_ratio = length["mean_tokens"] / previous_mean
    estimated_training_seconds = (
        measured_seconds_per_step * total_optimizer_steps * sequence_ratio
    )
    current_available_ram = memory_snapshot()["available_ram_gb"]
    plan = {
        "status": "prepared_not_started",
        "model_id": MODEL_ID,
        "dataset": str(TRAIN_PATH),
        "dataset_sha256": dataset_hash,
        "training_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "test_examples": len(test_examples),
        "method": "LoRA",
        "device": "CPU",
        "precision": "FP32",
        "cpu_threads": 4,
        "lora": {
            "rank": LORA_RANK,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "target_modules": LORA_TARGET_MODULES,
        },
        "batch_size": 1,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION,
        "learning_rate": LEARNING_RATE,
        "max_sequence_length": report["sequence_length_for_training"],
        "epochs": EPOCHS,
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "total_optimizer_steps": total_optimizer_steps,
        "random_seed": SEED,
        "warmup_steps": WARMUP_STEPS,
        "checkpoint_interval_steps": CHECKPOINT_EVERY_STEPS,
        "checkpoint_directory": str(CHECKPOINT_DIR),
        "best_adapter_directory": str(BEST_ADAPTER_DIR),
        "required_available_ram_gb": MIN_TRAINING_RAM_GB,
        "critical_available_ram_gb": CRITICAL_RAM_GB,
        "measured_smoke_seconds_per_optimizer_step": measured_seconds_per_step,
        "estimated_training_seconds": round(estimated_training_seconds, 1),
        "estimated_training_minutes": round(
            estimated_training_seconds / 60,
            1,
        ),
        "historical_peak_process_ram_gb": smoke["resource_usage"][
            "process_peak_rss_gb"
        ],
        "historical_min_available_system_ram_gb": smoke["resource_usage"][
            "system_available_ram_min_gb"
        ],
        "current_available_system_ram_gb": current_available_ram,
        "training_memory_gate_ready": (
            current_available_ram >= MIN_TRAINING_RAM_GB
        ),
        "estimate_note": (
            "Uses the measured five-step training time and a conservative "
            "sequence-length adjustment. Model loading, validation, checkpoint "
            "I/O, and machine load add time; this is not a measured result."
        ),
    }
    return plan


def _save_losses(
    results_dir: Path,
    training_losses: list[float],
    validation_losses: list[float],
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(range(1, len(training_losses) + 1), training_losses)
    plt.xlabel("Optimizer step")
    plt.ylabel("Training loss")
    plt.tight_layout()
    plt.savefig(results_dir / "advanced-training-loss.png")
    plt.close()
    plt.figure()
    plt.plot(range(1, len(validation_losses) + 1), validation_losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.tight_layout()
    plt.savefig(results_dir / "advanced-validation-loss.png")
    plt.close()


def _save_checkpoint(
    checkpoint_root: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    order_generator: torch.Generator,
    current_order: torch.Tensor,
    epoch_index: int,
    next_example_index: int,
    optimizer_step: int,
    best_validation_loss: float,
    best_optimizer_step: int,
    training_losses: list[float],
    validation_losses: list[float],
    dataset_sha256: str,
    max_sequence_length: int,
) -> Path:
    checkpoint_dir = checkpoint_root / f"step-{optimizer_step:04d}"
    if checkpoint_dir.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {checkpoint_dir}")
    adapter_dir = checkpoint_dir / "adapter"
    adapter_dir.mkdir(parents=True)
    model.save_pretrained(adapter_dir, safe_serialization=True)
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "order_generator_state": order_generator.get_state(),
            "current_order": current_order,
        },
        checkpoint_dir / "training-state.pt",
    )
    progress = {
        "epoch_index": epoch_index,
        "next_example_index": next_example_index,
        "optimizer_step": optimizer_step,
        "best_optimizer_step": best_optimizer_step,
        "best_validation_loss": (
            best_validation_loss
            if math.isfinite(best_validation_loss)
            else None
        ),
        "training_losses": training_losses,
        "validation_losses": validation_losses,
        "dataset_sha256": dataset_sha256,
        "max_sequence_length": max_sequence_length,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION,
        "seed": SEED,
        "checkpoint_adapter": str(adapter_dir),
    }
    (checkpoint_dir / "progress.json").write_text(
        json.dumps(progress, indent=2),
        encoding="utf-8",
    )
    return checkpoint_dir


def train_advanced_lora(
    resume_from: Path | None = None,
) -> dict[str, Any]:
    plan = build_training_plan()
    output_root = CHECKPOINT_DIR
    if resume_from is None and (
        output_root.exists() or BEST_ADAPTER_DIR.exists()
    ):
        raise FileExistsError(
            "A training output already exists. Choose a separate output location "
            "or resume from its checkpoint; existing adapters are never replaced."
        )
    before = memory_snapshot()
    if before["available_ram_gb"] < MIN_TRAINING_RAM_GB:
        return {
            **plan,
            "status": "skipped_insufficient_memory",
            "resources_before": before,
        }

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    train_examples = read_jsonl(TRAIN_PATH)
    validation_examples = read_jsonl(VALIDATION_PATH)
    max_length = plan["max_sequence_length"]
    monitor = ResourceMonitor()
    monitor.start()
    started = time.perf_counter()
    model = None
    tokenizer = None
    optimizer = None
    scheduler = None
    stop_requested = False
    previous_handler = signal.getsignal(signal.SIGINT)

    def request_stop(_signal_number: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    try:
        base_model, tokenizer, load_seconds = load_model_and_tokenizer()
        if resume_from is None:
            config = LoraConfig(
                r=LORA_RANK,
                lora_alpha=LORA_ALPHA,
                lora_dropout=LORA_DROPOUT,
                target_modules=LORA_TARGET_MODULES,
                task_type=TaskType.CAUSAL_LM,
                bias="none",
            )
            model = get_peft_model(base_model, config)
        else:
            if resume_from.resolve().parent != output_root.resolve():
                raise ValueError(
                    f"Checkpoint must be stored under {output_root} to resume."
                )
            progress_path = resume_from / "progress.json"
            state_path = resume_from / "training-state.pt"
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            if (
                progress.get("dataset_sha256") != plan["dataset_sha256"]
                or progress.get("max_sequence_length") != max_length
                or progress.get("epochs") != EPOCHS
                or progress.get("learning_rate") != LEARNING_RATE
                or progress.get("gradient_accumulation_steps")
                != GRADIENT_ACCUMULATION
                or progress.get("seed") != SEED
            ):
                raise ValueError(
                    "Checkpoint dataset or training settings do not match the "
                    "current configuration."
                )
            state = torch.load(
                state_path,
                map_location="cpu",
                weights_only=True,
            )
            model = PeftModel.from_pretrained(
                base_model,
                resume_from / "adapter",
                is_trainable=True,
                local_files_only=True,
            )

        model.to("cpu")
        model.config.use_cache = False
        trainable_parameters = [
            (name, parameter)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        trainable = [parameter for _, parameter in trainable_parameters]
        if not trainable_parameters or any(
            "lora_" not in name
            or not any(target in name for target in ("q_proj", "v_proj"))
            for name, _ in trainable_parameters
        ):
            raise RuntimeError("Only intended LoRA parameters may be trainable.")
        if any(
            parameter.requires_grad
            for name, parameter in model.named_parameters()
            if "lora_" not in name
        ):
            raise RuntimeError("A base-model parameter is unexpectedly trainable.")
        after_load = memory_snapshot()
        if after_load["available_ram_gb"] < MIN_TRAINING_RAM_GB:
            return {
                **plan,
                "status": "skipped_insufficient_memory_after_load",
                "resources_before": before,
                "resources_after_load": after_load,
                "model_load_seconds": load_seconds,
            }

        total_steps = plan["total_optimizer_steps"]
        optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=WARMUP_STEPS,
            num_training_steps=total_steps,
        )
        order_generator = torch.Generator(device="cpu").manual_seed(SEED)
        training_losses: list[float] = []
        validation_losses: list[float] = []
        epoch_index = 0
        next_example_index = 0
        optimizer_step = 0
        best_validation_loss = math.inf
        best_optimizer_step = 0
        current_order = torch.empty(0, dtype=torch.long)
        if resume_from is not None:
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["torch_rng_state"])
            order_generator.set_state(state["order_generator_state"])
            current_order = state["current_order"]
            epoch_index = progress["epoch_index"]
            next_example_index = progress["next_example_index"]
            optimizer_step = progress["optimizer_step"]
            best_validation_loss = (
                progress["best_validation_loss"]
                if progress["best_validation_loss"] is not None
                else math.inf
            )
            best_optimizer_step = progress["best_optimizer_step"]
            training_losses = progress["training_losses"]
            validation_losses = progress["validation_losses"]
            if optimizer_step >= total_steps:
                raise ValueError("The selected checkpoint has already completed training.")
        elif output_root.exists():
            raise FileExistsError(f"Refusing to overwrite training data: {output_root}")

        if memory_snapshot()["available_ram_gb"] < CRITICAL_RAM_GB:
            raise RuntimeError("Available RAM is below the 1 GiB critical floor.")

        output_root.mkdir(parents=True, exist_ok=True)
        model.train()
        while epoch_index < EPOCHS:
            if current_order.numel() == 0:
                current_order = torch.randperm(
                    len(train_examples),
                    generator=order_generator,
                )
                next_example_index = 0

            while next_example_index < len(train_examples):
                accumulation_count = min(
                    GRADIENT_ACCUMULATION,
                    len(train_examples) - next_example_index,
                )
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for offset in range(accumulation_count):
                    available = monitor.available_ram_gb()
                    if available < CRITICAL_RAM_GB:
                        raise RuntimeError(
                            f"Available RAM fell to {available:.2f} GiB; "
                            "training stopped before the next micro-batch."
                        )
                    example_index = int(
                        current_order[next_example_index + offset]
                    )
                    encoded = encode_supervised_example(
                        tokenizer,
                        train_examples[example_index],
                        max_length,
                    )
                    outputs = model(
                        input_ids=encoded["input_ids"].unsqueeze(0),
                        attention_mask=encoded["attention_mask"].unsqueeze(0),
                        labels=encoded["labels"].unsqueeze(0),
                    )
                    loss = outputs.loss
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError(
                            f"Non-finite training loss at optimizer step "
                            f"{optimizer_step + 1}."
                        )
                    value = float(loss.detach())
                    (loss / accumulation_count).backward()
                    step_loss += value
                    del outputs, loss, encoded

                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    trainable,
                    max_norm=1.0,
                )
                if not bool(torch.isfinite(gradient_norm)):
                    raise RuntimeError(
                        f"Non-finite gradient at optimizer step {optimizer_step + 1}."
                    )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                next_example_index += accumulation_count
                optimizer_step += 1
                training_losses.append(step_loss / accumulation_count)
                print(
                    f"Epoch {epoch_index + 1}/{EPOCHS}, "
                    f"step {optimizer_step}/{total_steps}: "
                    f"loss={training_losses[-1]:.4f}"
                )
                if memory_snapshot()["available_ram_gb"] < CRITICAL_RAM_GB:
                    raise RuntimeError("Available RAM fell below 1 GiB after an update.")

                epoch_finished = next_example_index == len(train_examples)
                if (
                    not epoch_finished
                    and optimizer_step % CHECKPOINT_EVERY_STEPS == 0
                ) or stop_requested:
                    _save_checkpoint(
                        output_root,
                        model,
                        optimizer,
                        scheduler,
                        order_generator,
                        current_order,
                        epoch_index,
                        next_example_index,
                        optimizer_step,
                        best_validation_loss,
                        best_optimizer_step,
                        training_losses,
                        validation_losses,
                        plan["dataset_sha256"],
                        max_length,
                    )
                if stop_requested:
                    break

            if stop_requested:
                break
            model.eval()
            validation_loss = evaluate_loss(
                model,
                tokenizer,
                validation_examples,
                max_length=max_length,
            )
            if not math.isfinite(validation_loss):
                raise RuntimeError("Validation loss is non-finite.")
            validation_losses.append(validation_loss)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_optimizer_step = optimizer_step
                model.save_pretrained(BEST_ADAPTER_DIR, safe_serialization=True)
                tokenizer.save_pretrained(BEST_ADAPTER_DIR)
            epoch_index += 1
            current_order = torch.empty(0, dtype=torch.long)
            next_example_index = 0
            _save_checkpoint(
                output_root,
                model,
                optimizer,
                scheduler,
                order_generator,
                current_order,
                epoch_index,
                next_example_index,
                optimizer_step,
                best_validation_loss,
                best_optimizer_step,
                training_losses,
                validation_losses,
                plan["dataset_sha256"],
                max_length,
            )
            model.train()
            if stop_requested:
                break

        _save_losses(
            Path("results/smollm2/advanced-training"),
            training_losses,
            validation_losses,
        )
        summary = {
            **plan,
            "status": "interrupted_checkpoint_saved" if stop_requested else "completed",
            "optimizer_steps_completed": optimizer_step,
            "training_loss": training_losses[-1] if training_losses else None,
            "validation_loss_by_epoch": validation_losses,
            "best_validation_loss": (
                best_validation_loss if math.isfinite(best_validation_loss) else None
            ),
            "best_optimizer_step": best_optimizer_step,
            "training_elapsed_seconds": time.perf_counter() - started,
            "model_load_seconds": load_seconds,
            "resources_before": before,
            "resources_after_load": after_load,
            "resource_usage": monitor.stop(),
            "checkpoint_directory": str(output_root),
            "best_adapter_directory": str(BEST_ADAPTER_DIR),
        }
        Path("results/smollm2").mkdir(parents=True, exist_ok=True)
        Path("results/smollm2/advanced-training.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        return summary
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        if monitor.thread.is_alive():
            monitor.stop()
        model = None
        tokenizer = None
        optimizer = None
        scheduler = None
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Explicitly start training; without this flag only print the plan.",
    )
    args = parser.parse_args()
    plan = build_training_plan()
    if not args.train:
        PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
        PLAN_PATH.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(json.dumps(plan, indent=2))
        return
    if args.resume is not None and not args.resume.is_dir():
        parser.error("--resume must point to a saved step-NNNN checkpoint directory.")
    print(json.dumps(train_advanced_lora(args.resume), indent=2))


if __name__ == "__main__":
    main()
