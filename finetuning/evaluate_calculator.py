"""Score the safe calculator separately on held-out arithmetic regressions."""

import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from finetuning.calculator import calculate, parse_math_request
from finetuning.data_utils import read_jsonl
from finetuning.evaluation_metrics import expected_answer


TEST_PATH = Path("data/advanced/test.jsonl")
OUTPUT_PATH = Path(
    "results/smollm2/advanced-calculator-regression-evaluation.json"
)


def evaluate_calculator_regressions(
    test_path: Path = TEST_PATH,
    output_path: Path = OUTPUT_PATH,
) -> dict[str, Any]:
    examples = [
        example
        for example in read_jsonl(test_path)
        if example.get("category") == "arithmetic"
    ]
    if len(examples) != 10:
        raise ValueError(
            f"Expected ten arithmetic regression rows, found {len(examples)}."
        )

    results = []
    for index, example in enumerate(examples):
        instruction = (
            example["instruction"]
            if "instruction" in example
            else "\n".join(
                message["content"]
                for message in example["messages"]
                if message["role"] == "user"
            )
        )
        expected = expected_answer(example)
        expression = parse_math_request(instruction)
        response = None
        error = None
        if expression is None:
            error = "unsupported_expression"
        else:
            try:
                value = calculate(expression)
                response = (
                    str(value)
                    if isinstance(value, int) or not value.is_integer()
                    else str(int(value))
                )
            except (ValueError, ZeroDivisionError) as exception:
                error = type(exception).__name__

        numeric_correct = False
        if response is not None:
            try:
                numeric_correct = Decimal(response) == Decimal(expected)
            except InvalidOperation:
                numeric_correct = False
        results.append(
            {
                "index": index,
                "instruction": instruction,
                "expected": expected,
                "parsed_expression": expression,
                "response": response,
                "arithmetic_numerically_correct": numeric_correct,
                "arithmetic_numeric_only_format": response is not None,
                "exact_reference_match": response == expected,
                "error": error,
            }
        )

    count = len(results)
    numeric_correct_count = sum(
        result["arithmetic_numerically_correct"] for result in results
    )
    numeric_only_count = sum(
        result["arithmetic_numeric_only_format"] for result in results
    )
    report = {
        "status": "completed",
        "evaluation_scope": "calculator-only arithmetic regression; not training data",
        "dataset": str(test_path),
        "model_only_results": {
            "status": "not run",
            "note": "No language model was loaded or scored by this script.",
        },
        "tool_assisted_results": {
            "tool": "restricted AST calculator",
            "arithmetic_count": count,
            "arithmetic_numerically_correct": numeric_correct_count,
            "arithmetic_numerical_accuracy": numeric_correct_count / count,
            "arithmetic_numeric_only_responses": numeric_only_count,
            "arithmetic_numeric_only_rate": numeric_only_count / count,
            "exact_reference_matches": sum(
                result["exact_reference_match"] for result in results
            ),
            "responses": results,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate_calculator_regressions(args.test_path, args.output_path),
            indent=2,
        )
    )
