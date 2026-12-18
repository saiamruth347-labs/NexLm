"""Answer-level evaluation metrics that do not depend on exact wording."""

import re
from decimal import Decimal, InvalidOperation
from typing import Any


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_NUMBER_ONLY = re.compile(rf"^\s*({_NUMBER})\s*$")
_ANSWER_NUMBER = re.compile(
    rf"(?:\b(?:final\s+)?answer\b|\bresult\b|\btotal\b)"
    rf"\s*(?:is|=|:)?\s*({_NUMBER})"
    rf"|\b(?:equals?|gives?)\s+({_NUMBER})"
    rf"|=\s*({_NUMBER})",
    re.IGNORECASE,
)


def expected_answer(example: dict[str, Any]) -> str:
    if "messages" in example:
        return example["messages"][-1]["content"].strip()
    return example["output"].strip()


def _decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


def _numeric_answer_candidates(response: str) -> list[str]:
    matches = [
        value
        for match in _ANSWER_NUMBER.finditer(response)
        for value in match.groups()
        if value is not None
    ]
    if matches:
        return matches
    number_only = _NUMBER_ONLY.fullmatch(response)
    return [number_only.group(1)] if number_only else []


def score_response(
    example: dict[str, Any],
    response: str,
) -> dict[str, Any]:
    expected = expected_answer(example)
    score: dict[str, Any] = {
        "exact_reference_match": response.strip().casefold()
        == expected.casefold(),
        "quality_review": {
            "semantic_correctness": "requires human review",
            "relevance": "requires human review",
            "instruction_following": "requires human review",
            "clarity": "requires human review",
        },
    }
    if example.get("category") not in {
        "arithmetic",
        "arithmetic_regression",
        "conversation_regression",
    }:
        return score

    expected_match = _NUMBER_ONLY.fullmatch(expected)
    if expected_match is None:
        return score

    expected_number = _decimal(expected_match.group(1))
    candidates = _numeric_answer_candidates(response)
    numerical_correct = expected_number is not None and any(
        _decimal(candidate) == expected_number
        for candidate in candidates
        if _decimal(candidate) is not None
    )
    response_match = _NUMBER_ONLY.fullmatch(response)
    numeric_only = bool(response_match)
    format_compliant = bool(
        response_match
        and expected_number is not None
        and _decimal(response_match.group(1)) == expected_number
    )
    score["arithmetic_numerically_correct"] = numerical_correct
    score["arithmetic_numeric_only_format"] = numeric_only
    score["arithmetic_format_compliant"] = format_compliant
    return score


def summarize_scores(responses: list[dict[str, Any]]) -> dict[str, Any]:
    exact_count = sum(row["exact_reference_match"] for row in responses)
    arithmetic_rows = [
        row for row in responses if "arithmetic_numerically_correct" in row
    ]
    arithmetic_count = len(arithmetic_rows)
    numeric_count = sum(
        row["arithmetic_numerically_correct"] for row in arithmetic_rows
    )
    format_count = sum(
        row["arithmetic_format_compliant"] for row in arithmetic_rows
    )
    numeric_only_count = sum(
        row.get("arithmetic_numeric_only_format", False)
        for row in arithmetic_rows
    )
    return {
        "exact_reference_matches": exact_count,
        "exact_reference_count": len(responses),
        "exact_reference_accuracy": (
            exact_count / len(responses) if responses else None
        ),
        "arithmetic_numerically_correct": numeric_count,
        "arithmetic_numeric_only_responses": numeric_only_count,
        "arithmetic_format_compliant": format_count,
        "arithmetic_count": arithmetic_count,
        "arithmetic_numerical_accuracy": (
            numeric_count / arithmetic_count if arithmetic_count else None
        ),
        "arithmetic_numeric_only_rate": (
            numeric_only_count / arithmetic_count if arithmetic_count else None
        ),
        "arithmetic_format_compliance": (
            format_count / arithmetic_count if arithmetic_count else None
        ),
    }
