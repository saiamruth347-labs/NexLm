"""Safely parse and evaluate arithmetic for NexLM's deterministic tool route."""

import ast
import math
import re
from typing import TypeAlias


Number: TypeAlias = int | float
MAX_EXPRESSION_LENGTH = 256
MAX_AST_NODES = 80
MAX_NESTING_DEPTH = 20
MAX_INTEGER_BITS = 1024
MAX_INTEGER_ABS = 10**100
MAX_ABS_FLOAT = 1e100
MAX_EXPONENT = 100

_BINARY_OPERATORS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
    ast.Mod: lambda left, right: left % right,
    ast.Pow: lambda left, right: left**right,
}
_UNARY_OPERATORS = {
    ast.UAdd: lambda value: value,
    ast.USub: lambda value: -value,
}
_PERCENT_OF = re.compile(
    r"(?i)(?<![\w.])(\d+(?:\.\d+)?)\s*%\s+of\s*"
    r"([+-]?\d+(?:\.\d+)?|\([^()]{1,60}\))"
)
_TRAILING_PERCENT = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*%(?=\s*(?:$|[+*/^)-]))"
)
_NUMBER_OR_GROUP = r"(?:[+-]?(?:\d+(?:\.\d*)?|\.\d+)|\([^()]{1,60}\))"
_MATH_INTENT = re.compile(
    r"(?i)(?:\d\s*[%+*/^()-]|"
    r"\b(?:calculate|compute|evaluate|solve|sum|add|subtract|minus|plus|"
    r"multiply|times|divide|divided|percent|percentage|power|squared|cubed|"
    r"square root|cube root|sqrt|factorial|derivative|integral)\b)"
)


def _normalize_percentages(expression: str) -> str:
    expression = _PERCENT_OF.sub(
        lambda match: f"(({match.group(1)} / 100) * ({match.group(2)}))",
        expression,
    )
    return _TRAILING_PERCENT.sub(
        lambda match: f"({match.group(1)} / 100)",
        expression,
    )


def _check_result(value: Number) -> Number:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expression did not produce a number.")
    if isinstance(value, int):
        if value.bit_length() > MAX_INTEGER_BITS or abs(value) > MAX_INTEGER_ABS:
            raise ValueError("Result is too large.")
    elif not math.isfinite(value) or abs(value) > MAX_ABS_FLOAT:
        raise ValueError("Result is too large or not finite.")
    return value


def _evaluate(node: ast.AST, depth: int, counter: list[int]) -> Number:
    counter[0] += 1
    if counter[0] > MAX_AST_NODES:
        raise ValueError("Expression is too complex.")
    if depth > MAX_NESTING_DEPTH:
        raise ValueError("Expression nesting is too deep.")

    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _check_result(node.value)

    if isinstance(node, ast.BinOp):
        operator = _BINARY_OPERATORS.get(type(node.op))
        if operator is None:
            raise ValueError("Unsupported operator.")
        left = _evaluate(node.left, depth + 1, counter)
        right = _evaluate(node.right, depth + 1, counter)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError(
                    f"Exponent magnitude must not exceed {MAX_EXPONENT}."
                )
            if isinstance(left, int) and isinstance(right, int):
                estimated_bits = max(1, left.bit_length()) * max(0, right)
                if estimated_bits > MAX_INTEGER_BITS:
                    raise ValueError("Power result would be too large.")
        return _check_result(operator(left, right))

    if isinstance(node, ast.UnaryOp):
        operator = _UNARY_OPERATORS.get(type(node.op))
        if operator is None:
            raise ValueError("Unsupported unary operator.")
        return _check_result(operator(_evaluate(node.operand, depth + 1, counter)))

    if isinstance(node, ast.Expression):
        return _evaluate(node.body, depth + 1, counter)

    raise ValueError("Only numeric literals and basic arithmetic are supported.")


def calculate(expression: str) -> Number:
    """Evaluate basic arithmetic without executing arbitrary Python code."""
    if not isinstance(expression, str):
        raise TypeError("expression must be a string.")
    if not expression.strip():
        raise ValueError("Expression cannot be empty.")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(
            f"Expression must be at most {MAX_EXPRESSION_LENGTH} characters."
        )

    normalized = _normalize_percentages(expression.strip()).replace("^", "**")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as error:
        raise ValueError("Invalid arithmetic expression.") from error
    return _evaluate(tree, 0, [0])


def is_math_request(request: str) -> bool:
    """Return whether a request clearly asks for arithmetic."""
    return bool(_MATH_INTENT.search(request))


def parse_math_request(request: str) -> str | None:
    """Translate a small, explicit set of natural-language arithmetic forms."""
    if not isinstance(request, str):
        raise TypeError("request must be a string.")
    text = request.strip().rstrip("?!.,;:")
    if not text:
        return None

    text = re.sub(r"(?i)^please\s+", "", text)
    text = re.sub(
        r"(?i)^(?:(?:please\s+)?(?:calculate|compute|evaluate|solve)\s*[:,-]?\s*"
        r"|work out\s+|what(?:'s| is)\s+|how much is\s+|"
        r"can you (?:calculate|compute|solve)\s+)+",
        "",
        text,
    )
    text = re.sub(r"(?i)\s+please$", "", text).strip()
    text = re.sub(
        r"(?i)(?:\s+and\s+(?:give the exact result|state only the answer)"
        r"|\s*[;,.]\s*(?:reply with only the number|"
        r"return the result as a number|state only the answer))$",
        "",
        text,
    ).strip()

    action_patterns = (
        (rf"(?i)^add\s+({_NUMBER_OR_GROUP})\s+and\s+({_NUMBER_OR_GROUP})$",
         lambda left, right: f"({left}) + ({right})"),
        (rf"(?i)^sum\s+({_NUMBER_OR_GROUP})\s+and\s+({_NUMBER_OR_GROUP})$",
         lambda left, right: f"({left}) + ({right})"),
        (rf"(?i)^subtract\s+({_NUMBER_OR_GROUP})\s+from\s+({_NUMBER_OR_GROUP})$",
         lambda left, right: f"({right}) - ({left})"),
        (rf"(?i)^multiply\s+({_NUMBER_OR_GROUP})\s+by\s+({_NUMBER_OR_GROUP})$",
         lambda left, right: f"({left}) * ({right})"),
        (rf"(?i)^divide\s+({_NUMBER_OR_GROUP})\s+by\s+({_NUMBER_OR_GROUP})$",
         lambda left, right: f"({left}) / ({right})"),
    )
    for pattern, render in action_patterns:
        match = re.fullmatch(pattern, text)
        if match:
            return render(*match.groups())

    text = re.sub(
        r"(?i)(\d+(?:\.\d+)?|\.\d+)\s+percent\s+of\b",
        r"\1% of",
        text,
    )
    text = re.sub(
        rf"(?i)({_NUMBER_OR_GROUP})\s+(?:to the power of|raised to the power of|"
        rf"raised to|power)\s+({_NUMBER_OR_GROUP})",
        r"(\1) ** (\2)",
        text,
    )
    text = re.sub(
        rf"(?i)({_NUMBER_OR_GROUP})\s+squared\b",
        r"(\1) ** 2",
        text,
    )
    text = re.sub(
        rf"(?i)({_NUMBER_OR_GROUP})\s+cubed\b",
        r"(\1) ** 3",
        text,
    )
    for words, operator in (
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
        (r"\b(?:times|multiplied by)\b", "*"),
        (r"\bdivided by\b", "/"),
    ):
        text = re.sub(rf"(?i){words}", operator, text)

    text = re.sub(r"(?i)\b(percent|percentage)\b", "%", text)
    text = re.sub(r"[×x]", "*", text)
    text = re.sub(r"÷", "/", text)
    text = re.sub(r"(?i)\b(?:what is|the result of|equals?)\b", "", text)
    text = text.strip()

    if re.fullmatch(
        r"[\d\s.+*/^()%\-]+(?:\s+of\s+[\d\s.+*/^()%\-]+)?",
        text,
    ):
        return text
    return None
