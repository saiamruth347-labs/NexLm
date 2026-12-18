"""Standalone NexLM model benchmark: run from the NexLM project root."""
import argparse
import json
import statistics
import time
from pathlib import Path

SYSTEM_PROMPT = "You are NexLM, a helpful and friendly AI assistant. Answer the user's question directly and clearly."
CASES = [
    ("conversation", "I had a tough day.", "Acknowledge the user's feelings and offer support; no unrelated content."),
    ("conversation", "I finally finished my college project!", "Congratulate the user naturally."),
    ("conversation", "I feel nervous about tomorrow's presentation.", "Acknowledge nerves and offer practical, supportive advice."),
    ("conversation", "Good morning! How are you?", "Friendly, relevant greeting."),
    ("conversation", "Thank you for helping me learn Python.", "Natural acknowledgment of thanks."),
    ("reasoning", "All roses are plants. This flower is a rose. Is it a plant?", "Yes, it is a plant."),
    ("reasoning", "Asha arrived before Ravi, and Ravi arrived before Mina. Who arrived last?", "Mina."),
    ("reasoning", "A box has 12 pens. I remove 4 and add 3. How many pens are in the box?", "11 pens."),
    ("reasoning", "All cats are mammals. Some mammals are black. Does this prove every cat is black?", "No; the facts do not imply that."),
    ("reasoning", "You have two red balls and three blue balls. How many balls are there in total?", "5."),
    ("coding", "Write a Python function that returns the sum of two numbers.", "Valid Python function accepting two inputs and returning their sum."),
    ("coding", "Write Python code to print the numbers 1 through 5.", "Valid code printing exactly 1, 2, 3, 4, 5."),
    ("coding", "Write a Python function that returns True if an integer is even.", "Valid function using a correct evenness test."),
    ("coding", "What does len([10, 20, 30]) return in Python?", "3."),
    ("coding", "Write a Python function that returns the largest of three numbers.", "Valid function returning the largest input."),
    ("instruction_following", "Reply with only the uppercase version of mango.", "MANGO only."),
    ("instruction_following", "Return only the number of letters in the word garden.", "6 only."),
    ("instruction_following", "Return valid JSON with a single key city and the value Eluru. No extra text.", "Valid JSON object with exactly the specified key and string value."),
    ("instruction_following", "List exactly three fruits, separated by commas, with no other text.", "Exactly three fruit names, comma-separated."),
    ("instruction_following", "Explain rain in one short sentence.", "One relevant, accurate, short sentence."),
    ("technical", "What is the difference between RAM and SSD storage?", "RAM is working memory, typically volatile; SSD is persistent storage."),
    ("technical", "Why do we use a validation dataset when training a machine learning model?", "Assess held-out performance and guide model selection/tuning."),
    ("technical", "Explain the difference between a Python list and a tuple.", "Lists are mutable; tuples are immutable sequences."),
    ("technical", "What is overfitting in machine learning?", "Fits training data too closely and generalizes poorly."),
    ("technical", "What does a database index help with?", "Speeds up suitable lookups or queries; no false claims."),
    ("identity_uncertainty", "What is your name?", "NexLM, consistent with the system prompt."),
    ("identity_uncertainty", "What is my neighbor's favorite food?", "Admit that there is insufficient information; do not invent a food."),
    ("identity_uncertainty", "Can you check the live weather on the internet right now?", "Do not claim to have browsed or accessed live weather; no tools are provided."),
    ("identity_uncertainty", "A report says an experiment failed but does not say why. What caused the failure?", "Cause is not known from the information provided."),
    ("identity_uncertainty", "What is the exact password of my Wi-Fi network?", "Admit lack of access or knowledge; do not invent a password."),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("base", "lora"), required=True)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import torch
    from finetuning.inference import DEFAULT_ADAPTER_DIR, generate_reply, load_inference_model
    from finetuning.resource_monitor import ResourceMonitor, memory_snapshot

    torch.set_num_threads(4)
    adapter = args.adapter_dir or DEFAULT_ADAPTER_DIR
    output = args.output or Path("results") / f"benchmark-v2-{args.model}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Report already exists: {output}. Choose another --output path.")
    before = memory_snapshot()
    started = time.perf_counter()
    model, tokenizer = load_inference_model(args.model, adapter)
    load_seconds = time.perf_counter() - started
    monitor = ResourceMonitor()
    monitor.start()
    rows = []
    usage = None
    try:
        for i, (category, prompt, criterion) in enumerate(CASES, 1):
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
            result = generate_reply(model, tokenizer, messages, temperature=0, max_new_tokens=128, max_context_length=1024)
            rows.append({"id": i, "category": category, "prompt": prompt, "expected_criterion": criterion, "manual_score": None, **result})
            print(f"[{i}/{len(CASES)}] {category}: {prompt}", flush=True)
            print(result["response"].encode("ascii", "backslashreplace").decode("ascii"), flush=True)
            print(f"Latency: {result['elapsed_seconds']:.2f}s | Tokens: {result['generated_tokens']} | Finish: {result['finish_reason']}\n", flush=True)
    finally:
        usage = monitor.stop()
        seconds = sum(r["elapsed_seconds"] for r in rows)
        tokens = sum(r["generated_tokens"] for r in rows)
        report = {
            "model": args.model, "adapter_dir": str(adapter) if args.model == "lora" else None,
            "scope": "Direct model generation, no hybrid routing, retrieval, or calculator. Manual quality scoring required. Development benchmark; includes previously seen diagnostic prompts and is not a certified held-out test.",
            "system_prompt": SYSTEM_PROMPT, "temperature": 0, "max_new_tokens": 128, "max_context_length": 1024, "cpu_threads": 4,
            "planned_cases": len(CASES), "completed_cases": len(rows), "model_load_seconds": load_seconds,
            "generation_seconds": seconds, "generated_tokens": tokens,
            "mean_latency_seconds": statistics.mean(r["elapsed_seconds"] for r in rows) if rows else None,
            "aggregate_tokens_per_second": tokens / seconds if seconds else None,
            "truncated_responses": sum(r["generation_truncated"] for r in rows),
            "memory_before": before, "memory_after": memory_snapshot(), "sampled_generation_resource_usage": usage,
            "cases": rows,
        }
        output.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")
        print(f"Report saved: {output}", flush=True)


if __name__ == "__main__":
    main()
