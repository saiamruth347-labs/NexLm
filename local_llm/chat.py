"""Interactive, streaming chat with the local Ollama server."""

import argparse
from typing import Optional

import requests

from local_llm.client import (
    DEFAULT_MODEL,
    GenerationSettings,
    OllamaClient,
    OllamaAPIError,
    OllamaConnectionError,
    OllamaTimeoutError,
)


SYSTEM_PROMPT = "You are a helpful assistant."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with a local Ollama model.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=128)
    return parser.parse_args()


def main(client: Optional[OllamaClient] = None) -> int:
    args = parse_args()
    client = client or OllamaClient()
    model = args.model
    settings = GenerationSettings(
        temperature=args.temperature,
        context_length=args.context_length,
        max_tokens=args.max_tokens,
        top_k=args.top_k,
        top_p=args.top_p,
    )

    print("NexLM - Local AI Assistant")
    print(f"Model: {model}")

    try:
        if not client.has_model(model):
            print(f"Model {model!r} is not installed. Check available models with `ollama list`.")
            return 1
    except (
        OllamaConnectionError,
        OllamaTimeoutError,
        OllamaAPIError,
        requests.HTTPError,
    ) as exc:
        print(f"Ollama connection failed: {exc}")
        return 1

    print("Ollama connection: SUCCESS")
    print("Commands: /clear resets the conversation; /exit quits.")
    messages = [{"role": "system", "content": args.system_prompt}]

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0

        if prompt.lower() in {"/exit", "/quit"}:
            print("Goodbye.")
            return 0
        if prompt.lower() == "/clear":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Conversation cleared.")
            continue
        if not prompt:
            continue

        messages.append({"role": "user", "content": prompt})
        print("NexLM: ", end="", flush=True)
        answer_parts: list[str] = []
        try:
            for chunk in client.chat_stream(messages, model=model, settings=settings):
                content = chunk.get("message", {}).get("content", "")
                if content:
                    print(content, end="", flush=True)
                    answer_parts.append(content)
            print()
        except (
            OllamaConnectionError,
            OllamaTimeoutError,
            OllamaAPIError,
            requests.HTTPError,
        ) as exc:
            messages.pop()
            print(f"\nOllama request failed: {exc}")
            continue

        messages.append({"role": "assistant", "content": "".join(answer_parts)})


if __name__ == "__main__":
    raise SystemExit(main())
