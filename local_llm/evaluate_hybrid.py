"""Reproducibly evaluate NexLM hybrid routing, retrieval, and optional inference."""

import argparse
import gc
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from finetuning.resource_monitor import ResourceMonitor, memory_snapshot
from local_llm.knowledge import DEFAULT_KNOWLEDGE_PATH, LocalKnowledgeBase
from local_llm.router import RequestRouter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "hybrid-evaluation.json"
_CASES = (
    {
        "id": "greeting",
        "request": "hii",
        "expected_source": "direct_response",
        "expected_fragments": ["nexlm", "smollm2"],
    },
    {
        "id": "identity",
        "request": "Who are you?",
        "expected_source": "direct_response",
        "expected_fragments": ["nexlm", "smollm2", "lora"],
    },
    {
        "id": "capabilities",
        "request": "How can you help me?",
        "expected_source": "direct_response",
        "expected_fragments": ["reviewed local knowledge base", "supported arithmetic"],
    },
    {
        "id": "thanks",
        "request": "Thank you!",
        "expected_source": "direct_response",
        "expected_fragments": ["welcome"],
    },
    {
        "id": "farewell",
        "request": "Goodbye.",
        "expected_source": "direct_response",
        "expected_fragments": ["goodbye"],
    },
    {
        "id": "calculator-percentage",
        "request": "What is 15 percent of 240?",
        "expected_source": "calculator",
        "expected_response": "36",
        "group": "calculator",
    },
    {
        "id": "calculator-negative-power",
        "request": "What is (-8 + 3) ^ 2?",
        "expected_source": "calculator",
        "expected_response": "25",
        "group": "calculator",
    },
    {
        "id": "calculator-division-by-zero",
        "request": "Calculate 8 / 0",
        "expected_source": "calculator_error",
        "expected_response": "Cannot divide by zero.",
        "group": "calculator",
    },
    {
        "id": "calculator-unsupported-operation",
        "request": "What is the square root of 81?",
        "expected_source": "calculator_abstained",
        "group": "calculator",
    },
    {
        "id": "retrieval-data-science",
        "request": "What is data science?",
        "expected_source": "retrieved_knowledge",
        "expected_entry": "data-science",
        "expected_fragments": ["data preparation", "decision"],
    },
    {
        "id": "retrieval-spelling-mistake",
        "request": "How can I avoid AI haullinate the things?",
        "expected_source": "retrieved_knowledge",
        "expected_entry": "hallucinations",
        "expected_fragments": ["unsupported by evidence"],
    },
    {
        "id": "retrieval-technical-term",
        "request": "Explain QLoRA.",
        "expected_source": "retrieved_knowledge",
        "expected_entry": "qlora",
        "expected_fragments": ["quantized base model", "memory"],
    },
    {
        "id": "context-switch-data-science",
        "request": "Tell me about data science.",
        "expected_source": "retrieved_knowledge",
        "expected_entry": "data-science",
    },
    {
        "id": "context-switch-python",
        "request": "What is Python?",
        "expected_source": "retrieved_knowledge",
        "expected_entry": "python-programming",
        "expected_fragments": ["general-purpose programming language"],
        "forbidden_fragments": ["data science"],
    },
    {
        "id": "unsupported-live-request",
        "request": "Can you browse the internet for today's weather?",
        "expected_source": "direct_response",
        "expected_fragments": ["can't access live websites"],
    },
    {
        "id": "uncertainty-unknown-technical",
        "request": "Explain quantum teleportation.",
        "expected_source": "uncertainty",
        "expected_fragments": ["won't guess"],
    },
    {
        "id": "uncertainty-personal-fact",
        "request": "What is my neighbor's favorite color?",
        "expected_source": "uncertainty",
    },
    {
        "id": "general-conversation",
        "request": "I had a tough day.",
        "expected_source": "model_generated",
        "expected_fragments": ["tough day"],
    },
)


def _citation_is_valid(source: str) -> bool:
    source_path, separator, section = source.partition("#")
    resolved = PROJECT_ROOT / source_path
    if not resolved.is_file():
        return False
    return not separator or section.casefold() in resolved.read_text(
        encoding="utf-8"
    ).casefold()


def _make_model_generator(
    model: Any,
    tokenizer: Any,
    max_context_length: int,
    max_new_tokens: int,
):
    from finetuning.inference import DEFAULT_SYSTEM_PROMPT, generate_reply

    def generate(prompt: str) -> dict[str, Any]:
        return generate_reply(
            model,
            tokenizer,
            [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_new_tokens=max_new_tokens,
            max_context_length=max_context_length,
        )

    return generate


def evaluate_hybrid(
    with_model: bool = False,
    model_kind: str = "lora",
    adapter_dir: Path = Path("adapters/SmolLM2-135M-Instruct-lora-r8-advanced"),
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    knowledge = LocalKnowledgeBase(DEFAULT_KNOWLEDGE_PATH)
    router = RequestRouter(knowledge)
    model = tokenizer = None
    model_load_seconds = None

    resources_before = memory_snapshot()
    if with_model:
        from finetuning.inference import load_inference_model

        model_load_started = time.perf_counter()
        model, tokenizer = load_inference_model(model_kind, adapter_dir)
        model_load_seconds = time.perf_counter() - model_load_started
        generator = _make_model_generator(model, tokenizer, 1024, 96)
    else:
        generator = lambda _prompt: {
            "response": "Model inference was not requested for this evaluation."
        }

    monitor = ResourceMonitor()
    monitor.start()
    results = []
    latencies = []
    try:
        for case in _CASES:
            started = time.perf_counter()
            result = router.route(case["request"], "hybrid", generator)
            elapsed = time.perf_counter() - started
            latencies.append(elapsed)

            actual_entry = (
                result.retrieved[0].entry_id if result.retrieved else None
            )
            citations_valid = all(
                _citation_is_valid(source) for source in result.citations
            )
            fragments = case.get("expected_fragments", [])
            fragments_found = all(
                fragment.casefold() in result.response.casefold()
                for fragment in fragments
            )
            forbidden_fragments_absent = all(
                fragment.casefold() not in result.response.casefold()
                for fragment in case.get("forbidden_fragments", [])
            )
            response_match = (
                "expected_response" not in case
                or result.response == case["expected_response"]
            )
            source_match = result.source == case["expected_source"]
            entry_match = (
                "expected_entry" not in case
                or actual_entry == case["expected_entry"]
            )
            quality_applicable = bool(fragments) or "expected_response" in case
            if case["id"] == "general-conversation":
                quality_applicable = with_model
            results.append(
                {
                    "id": case["id"],
                    "request": case["request"],
                    "expected_source": case["expected_source"],
                    "actual_source": result.source,
                    "expected_entry": case.get("expected_entry"),
                    "actual_entry": actual_entry,
                    "response": result.response,
                    "citations": list(result.citations),
                    "citations_valid": citations_valid,
                    "elapsed_seconds": elapsed,
                    "routing_correct": source_match,
                    "retrieval_relevant": (
                        entry_match if "expected_entry" in case else None
                    ),
                    "response_quality_pass": (
                        fragments_found and response_match
                        if quality_applicable
                        else None
                    ),
                    "response_quality_checks": {
                        "required_fragments": fragments,
                        "forbidden_fragments": case.get("forbidden_fragments", []),
                        "expected_response_match": response_match,
                    }
                    if quality_applicable
                    else None,
                    "context_switch_clean": (
                        forbidden_fragments_absent
                        if "forbidden_fragments" in case
                        else None
                    ),
                }
            )
    finally:
        resource_usage = monitor.stop()

    routing_correct = sum(item["routing_correct"] for item in results)
    expected_retrievals = [
        item for item in results if item["expected_entry"] is not None
    ]
    retrieval_relevant = sum(
        item["retrieval_relevant"] for item in expected_retrievals
    )
    cited_retrievals = [
        item for item in results if item["actual_source"] == "retrieved_knowledge"
    ]
    quality_results = [
        item
        for item in results
        if item["response_quality_pass"] is not None
    ]
    context_switch_results = [
        item for item in results if item["context_switch_clean"] is not None
    ]
    calculator_results = [
        item for item in results if item["id"].startswith("calculator-")
    ]
    cases_by_id = {case["id"]: case for case in _CASES}
    numeric_calculator_results = [
        item
        for item in calculator_results
        if item["id"] in {"calculator-percentage", "calculator-negative-power"}
    ]

    report = {
        "evaluation_scope": (
            "hybrid routing and curated responses; model inference included"
            if with_model
            else "hybrid routing and curated responses; model inference not run"
        ),
        "model": model_kind if with_model else None,
        "model_load_seconds": model_load_seconds,
        "routing_accuracy": {
            "correct": routing_correct,
            "total": len(results),
            "rate": routing_correct / len(results) if results else None,
        },
        "calculator": {
            "safe_cases_correct": sum(
                item["routing_correct"]
                and item["response"]
                == cases_by_id[item["id"]].get(
                    "expected_response",
                    item["response"],
                )
                for item in calculator_results
            ),
            "safe_cases_total": len(calculator_results),
            "numeric_cases_correct": sum(
                item["response_quality_pass"] is True
                for item in numeric_calculator_results
            ),
            "numeric_cases_total": len(numeric_calculator_results),
        },
        "retrieval_relevance": {
            "relevant": retrieval_relevant,
            "expected_topics": len(expected_retrievals),
            "rate": (
                retrieval_relevant / len(expected_retrievals)
                if expected_retrievals
                else None
            ),
            "all_returned_citations_valid": all(
                item["citations_valid"] for item in cited_retrievals
            ),
            "cited_responses": len(cited_retrievals),
        },
        "context_switching": {
            "clean": sum(
                item["context_switch_clean"] for item in context_switch_results
            ),
            "checked": len(context_switch_results),
        },
        "response_quality": {
            "passed": sum(
                item["response_quality_pass"] is True
                for item in quality_results
            ),
            "scored": len(quality_results),
            "rate": (
                sum(
                    item["response_quality_pass"] is True
                    for item in quality_results
                )
                / len(quality_results)
                if quality_results
                else None
            ),
            "model_generated_quality": (
                "scored against the declared phrase checks"
                if with_model
                else "not measured; rerun with --with-model"
            ),
        },
        "latency_seconds": {
            "mean": statistics.mean(latencies) if latencies else None,
            "p95": (
                sorted(latencies)[
                    max(0, math.ceil(len(latencies) * 0.95) - 1)
                ]
                if latencies
                else None
            ),
            "maximum": max(latencies) if latencies else None,
        },
        "memory": {
            "before_gb": resources_before,
            "after_gb": memory_snapshot(),
            "sampled_usage": resource_usage,
        },
        "cases": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))
    model = tokenizer = None
    gc.collect()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-model",
        action="store_true",
        help="Load the local CPU model to measure model-generated responses.",
    )
    parser.add_argument("--model", choices=("base", "lora"), default="lora")
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("adapters/SmolLM2-135M-Instruct-lora-r8-advanced"),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    evaluate_hybrid(
        with_model=args.with_model,
        model_kind=args.model,
        adapter_dir=args.adapter_dir,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
