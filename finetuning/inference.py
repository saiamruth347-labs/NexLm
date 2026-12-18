"""Interactive, CPU-only chat with SmolLM2 or a saved LoRA adapter."""

import argparse
import gc
import time
from pathlib import Path
from typing import Any, Callable

import torch
from peft import PeftModel

from finetuning.baseline import (
    MIN_INFERENCE_RAM_GB,
    MODEL_DIR,
    load_model_and_tokenizer,
)
from finetuning.data_utils import (
    _token_ids,
    generation_finish_reason,
)
from local_llm.router import RequestRouter, is_follow_up
from finetuning.resource_monitor import memory_snapshot


DEFAULT_ADAPTER_DIR = Path("adapters/SmolLM2-135M-Instruct-lora-r8-advanced")
DEFAULT_SYSTEM_PROMPT = (
    "You are NexLM, a local AI assistant powered by SmolLM2-135M-Instruct. "
    "The custom NexLM LoRA adapter is used when the LoRA model is selected, "
    "including hybrid mode configured with LoRA. Hybrid mode can use a "
    "reviewed local knowledge base and a restricted arithmetic calculator. "
    "Do not claim internet access, arbitrary file access, or arbitrary code "
    "execution. Be clear about uncertainty; model-generated answers can be "
    "incomplete or incorrect."
)
POST_LOAD_RAM_GB = 0.75


def load_inference_model(
    kind: str,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
) -> tuple[Any, Any]:
    """Load one frozen CPU model after checking available-memory safeguards."""
    if kind not in {"base", "lora"}:
        raise ValueError(f"Unsupported inference model: {kind}")
    if kind == "lora" and not adapter_dir.is_dir():
        raise FileNotFoundError(f"LoRA adapter not found: {adapter_dir}")

    memory = memory_snapshot()
    if memory["available_ram_gb"] < MIN_INFERENCE_RAM_GB:
        raise RuntimeError(
            f"Inference requires at least {MIN_INFERENCE_RAM_GB:.1f} GB "
            f"available RAM; measured {memory['available_ram_gb']:.2f} GB."
        )
    loaded_model = None
    loaded_tokenizer = None
    try:
        loaded_model, loaded_tokenizer, _ = load_model_and_tokenizer()
        if kind == "lora":
            loaded_model = PeftModel.from_pretrained(
                loaded_model,
                adapter_dir,
                is_trainable=False,
                local_files_only=True,
            )
        loaded_model.to("cpu")
        loaded_model.requires_grad_(False)
        loaded_model.eval()
        if any(parameter.requires_grad for parameter in loaded_model.parameters()):
            raise RuntimeError(
                "Inference model unexpectedly has trainable parameters."
            )
        available_ram = memory_snapshot()["available_ram_gb"]
        if available_ram < POST_LOAD_RAM_GB:
            raise RuntimeError(
                f"Only {available_ram:.2f} GB available RAM remained after "
                "loading; refusing to start chat."
            )
        return loaded_model, loaded_tokenizer
    except (RuntimeError, OSError, ValueError):
        loaded_model = None
        loaded_tokenizer = None
        gc.collect()
        raise


def _trim_history(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_context_length: int,
) -> list[int]:
    has_system = bool(messages and messages[0]["role"] == "system")
    while True:
        token_ids = _token_ids(
            tokenizer,
            messages,
            add_generation_prompt=True,
        )
        if len(token_ids) <= max_context_length:
            return token_ids
        earliest_pair = 1 if has_system else 0
        if len(messages) - earliest_pair <= 2:
            raise ValueError(
                "The system prompt and current question exceed the context limit."
            )
        del messages[earliest_pair : earliest_pair + 2]


def generate_reply(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    temperature: float,
    max_new_tokens: int,
    max_context_length: int,
) -> dict[str, Any]:
    input_ids = _trim_history(
        messages,
        tokenizer,
        max_context_length - max_new_tokens,
    )
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device="cpu")
    attention_mask = torch.ones_like(input_tensor)
    generation_options: dict[str, Any] = {
        "input_ids": input_tensor,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "use_cache": True,
        "pad_token_id": (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        generation_options["temperature"] = temperature

    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**generation_options)
    elapsed = time.perf_counter() - started
    response_ids = generated[0, input_tensor.size(1) :].tolist()
    response = tokenizer.decode(
        response_ids,
        skip_special_tokens=True,
    ).strip()
    finish_reason = generation_finish_reason(
        response_ids,
        tokenizer.eos_token_id,
        max_new_tokens,
    )
    del generated, input_tensor, attention_mask
    return {
        "response": response,
        "generated_tokens": len(response_ids),
        "finish_reason": finish_reason,
        "generation_truncated": finish_reason == "max_new_tokens",
        "elapsed_seconds": elapsed,
        "tokens_per_second": len(response_ids) / elapsed if elapsed else None,
    }


def chat(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    temperature: float,
    max_new_tokens: int,
    max_context_length: int,
    mode: str = "lora",
    model_kind: str = "lora",
    switch_model: Callable[[str], tuple[Any, Any]] | None = None,
    router: RequestRouter | None = None,
) -> None:
    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    router = router or RequestRouter()
    print(
        "Chat ready. Commands: /mode base|lora|hybrid, /model base|lora, "
        "/reset, /exit."
    )

    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting chat.")
            return
        command = user_text.lower()
        if command in {"/exit", "/quit"}:
            print("Exiting chat.")
            return
        if command in {"/reset", "/clear"}:
            messages = (
                [{"role": "system", "content": system_prompt.strip()}]
                if system_prompt.strip()
                else []
            )
            print("Conversation reset.")
            continue
        if command.startswith("/mode ") or command.startswith("/model "):
            operation, target = command.split(maxsplit=1)
            if operation == "/model":
                if target not in {"base", "lora"}:
                    print("Usage: /model base|lora")
                    continue
                next_mode = mode if mode == "hybrid" else target
                next_model_kind = target
            else:
                if target not in {"base", "lora", "hybrid"}:
                    print("Usage: /mode base|lora|hybrid")
                    continue
                next_mode = target
                next_model_kind = (
                    target if target in {"base", "lora"} else model_kind
                )
            if next_model_kind != model_kind:
                if switch_model is None:
                    print("Model switching is unavailable in this session.")
                    continue
                previous_model, previous_tokenizer = model, tokenizer
                model = None
                tokenizer = None
                del previous_model, previous_tokenizer
                gc.collect()
                try:
                    model, tokenizer = switch_model(next_model_kind)
                except RuntimeError as error:
                    print(f"Model switch failed: {error}")
                    print("Chat is ending because no model remains loaded.")
                    return
                model_kind = next_model_kind
            mode = next_mode
            print(
                f"Mode: {mode}; language model: "
                f"{'base' if model_kind == 'base' else 'advanced LoRA'}."
            )
            continue
        if not user_text:
            continue

        follow_up = is_follow_up(user_text)
        messages.append({"role": "user", "content": user_text})

        def generate_for_request(prompt: str) -> dict[str, Any]:
            system_messages = (
                [messages[0]] if messages and messages[0]["role"] == "system" else []
            )
            previous_turn = messages[-3:-1] if len(messages) >= 3 else []
            conversation_context = (
                previous_turn if follow_up else []
            )
            generation_messages = (
                system_messages
                + conversation_context
                + [{"role": "user", "content": prompt}]
            )
            return generate_reply(
                model,
                tokenizer,
                generation_messages,
                temperature,
                max_new_tokens,
                max_context_length,
            )

        route_started = time.perf_counter()
        result = router.route(
            user_text,
            mode,
            generate_for_request,
            follow_up=follow_up,
        )
        route_elapsed = time.perf_counter() - route_started

        messages.append({"role": "assistant", "content": result.response})
        system_messages = (
            [messages[0]] if messages and messages[0]["role"] == "system" else []
        )
        messages = system_messages + messages[-2:]
        print(f"[mode: {result.mode}; route: {result.source}]")
        print(f"AI: {result.response}")
        print(f"[response latency: {route_elapsed:.2f}s]")
        if result.citations:
            print("Sources:")
            for source in result.citations:
                print(f"  - {source}")
        generation = result.generation
        if generation and generation["tokens_per_second"] is not None:
            print(
                f"[{generation['generated_tokens']} tokens, "
                f"{generation['elapsed_seconds']:.2f}s, "
                f"{generation['tokens_per_second']:.2f} tokens/s]"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("base", "lora"),
        default="lora",
        help="Chat with the original model or the saved LoRA adapter.",
    )
    parser.add_argument(
        "--mode",
        choices=("base", "lora", "hybrid"),
        help="Select model-only or hybrid calculator/retrieval routing.",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=DEFAULT_ADAPTER_DIR,
    )
    parser.add_argument(
        "--system-prompt",
        default=DEFAULT_SYSTEM_PROMPT,
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-context-length", type=int, default=2048)
    args = parser.parse_args()
    if args.temperature < 0:
        parser.error("--temperature must be zero or greater.")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if args.max_context_length <= args.max_new_tokens + 1:
        parser.error("--max-context-length must exceed max-new-tokens by at least 2.")
    mode = args.mode or args.model
    model_kind = args.model if mode == "hybrid" else mode
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Local model directory is missing: {MODEL_DIR}")
    if model_kind == "lora" and not args.adapter_dir.is_dir():
        raise FileNotFoundError(
            f"LoRA adapter not found: {args.adapter_dir}. Run training successfully first."
        )

    torch.set_num_threads(4)
    model = None
    tokenizer = None

    try:
        model, tokenizer = load_inference_model(model_kind, args.adapter_dir)

        def switch_model(kind: str) -> tuple[Any, Any]:
            nonlocal model, tokenizer
            model = None
            tokenizer = None
            gc.collect()
            return load_inference_model(kind, args.adapter_dir)

        chat(
            model=model,
            tokenizer=tokenizer,
            system_prompt=args.system_prompt,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            max_context_length=args.max_context_length,
            mode=mode,
            model_kind=model_kind,
            switch_model=switch_model,
            router=RequestRouter(),
        )
    finally:
        model = None
        tokenizer = None
        gc.collect()


if __name__ == "__main__":
    main()
