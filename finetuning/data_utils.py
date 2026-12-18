"""Chat-template encoding and deterministic CPU inference helpers."""

import json
import time
from pathlib import Path
from typing import Any, Optional

import torch

SYSTEM_PROMPT = "You are a helpful AI tutor. Explain concepts clearly."


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Dataset row {index} must be a JSON object.")
        if {"instruction", "input", "output"} <= set(row) and set(row) <= {
            "instruction",
            "input",
            "output",
            "category",
        }:
            if not all(
                isinstance(row[key], str)
                for key in ("instruction", "input", "output")
            ):
                raise ValueError(f"Dataset row {index} has non-string fields.")
            if not row["instruction"].strip() or not row["output"].strip():
                raise ValueError(f"Dataset row {index} has an empty target or prompt.")
            continue
        if set(row) - {"messages", "category"} or "messages" not in row:
            raise ValueError(
                f"Dataset row {index} must contain instruction/input/output "
                "or a messages list."
            )
        messages = row["messages"]
        if (
            not isinstance(messages, list)
            or len(messages) < 2
            or not isinstance(messages[-1], dict)
            or messages[-1].get("role") != "assistant"
        ):
            raise ValueError(
                f"Dataset row {index} must end with an assistant message."
            )
        if any(
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] not in {"system", "user", "assistant"}
            or not isinstance(message["content"], str)
            or not message["content"].strip()
            for message in messages
        ):
            raise ValueError(f"Dataset row {index} contains an invalid message.")
    return rows


def user_content(example: dict[str, Any]) -> str:
    instruction = example["instruction"].strip()
    extra_input = example["input"].strip()
    if extra_input:
        return f"{instruction}\n\nContext:\n{extra_input}"
    return instruction


def _example_messages(
    example: dict[str, Any],
    include_target: bool,
) -> tuple[list[dict[str, str]], Optional[str]]:
    if "messages" in example:
        messages = [
            {"role": message["role"], "content": message["content"].strip()}
            for message in example["messages"]
        ]
        target = messages[-1]["content"] if include_target else None
        messages = messages[:-1]
        if not messages or messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        return messages, target

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content(example)},
    ]
    target = example["output"].strip() if include_target else None
    return messages, target


def _token_ids(tokenizer: Any, messages: list[dict[str, str]], **kwargs: Any) -> list[int]:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("The model tokenizer does not define an official chat template.")
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        **kwargs,
    )
    if hasattr(token_ids, "input_ids"):
        token_ids = token_ids.input_ids
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.tolist()
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return list(token_ids)


def generation_finish_reason(
    output_ids: list[int],
    eos_token_id: Optional[int],
    max_new_tokens: int,
) -> str:
    if output_ids and eos_token_id is not None and output_ids[-1] == eos_token_id:
        return "eos"
    if len(output_ids) >= max_new_tokens:
        return "max_new_tokens"
    return "other"


def encode_supervised_example(
    tokenizer: Any,
    example: dict[str, Any],
    max_length: int = 128,
) -> dict[str, torch.Tensor]:
    if max_length < 2:
        raise ValueError("max_length must be at least 2.")
    prompt_messages, target = _example_messages(example, include_target=True)
    if target is None:
        raise ValueError("Training examples require an assistant target.")
    prompt_ids = _token_ids(
        tokenizer,
        prompt_messages,
        add_generation_prompt=True,
    )
    full_ids = _token_ids(
        tokenizer,
        prompt_messages + [{"role": "assistant", "content": target}],
        add_generation_prompt=False,
    )
    target_ids = full_ids[len(prompt_ids) :]
    if not target_ids:
        raise ValueError("Example has no assistant target tokens.")
    if len(target_ids) >= max_length:
        raise ValueError(
            "Assistant target does not fit within max_length; increase the limit."
        )

    retained_prompt = prompt_ids[-(max_length - len(target_ids)) :]
    input_ids = retained_prompt + target_ids
    labels = [-100] * len(retained_prompt) + target_ids
    if not any(label != -100 for label in labels):
        raise ValueError("Example has no assistant target tokens within max_length.")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must define a pad token or EOS token.")

    attention_mask = [1] * len(input_ids)
    padding_length = max_length - len(input_ids)
    input_ids.extend([pad_id] * padding_length)
    labels.extend([-100] * padding_length)
    attention_mask.extend([0] * padding_length)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def generate_response(
    model: Any,
    tokenizer: Any,
    example: dict[str, Any],
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    messages, _ = _example_messages(example, include_target=False)
    prompt_ids = _token_ids(
        tokenizer,
        messages,
        add_generation_prompt=True,
    )
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - started
    output_ids = generated[0, input_ids.size(1) :].tolist()
    finish_reason = generation_finish_reason(
        output_ids,
        tokenizer.eos_token_id,
        max_new_tokens,
    )
    return {
        "response": tokenizer.decode(output_ids, skip_special_tokens=True).strip(),
        "generated_tokens": len(output_ids),
        "finish_reason": finish_reason,
        "generation_truncated": finish_reason == "max_new_tokens",
        "elapsed_seconds": elapsed,
        "tokens_per_second": len(output_ids) / elapsed if elapsed else None,
    }


def evaluate_loss(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    max_length: int = 128,
) -> float:
    losses = []
    model.eval()
    with torch.inference_mode():
        for example in examples:
            encoded = encode_supervised_example(tokenizer, example, max_length)
            outputs = model(
                input_ids=encoded["input_ids"].unsqueeze(0),
                attention_mask=encoded["attention_mask"].unsqueeze(0),
                labels=encoded["labels"].unsqueeze(0),
            )
            losses.append(float(outputs.loss))
            del outputs, encoded
    if not losses:
        raise ValueError("Cannot evaluate loss on an empty dataset.")
    return sum(losses) / len(losses)
