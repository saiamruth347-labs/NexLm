import pytest

from finetuning.calculator import calculate


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3 * 4", 14),
        ("(10 - 4) / 3", 2),
        ("2 ^ 5", 32),
        ("10 % 3", 1),
        ("15%", 0.15),
        ("20% of 150", 30),
        ("-3 + +5", 2),
    ],
)
def test_calculate_basic_expressions(expression, expected):
    assert calculate(expression) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "1 / 0",
        "open('secret.txt').read()",
        "__import__('os').system('whoami')",
        "2 ** 101",
        "9 ** 999",
        "1 +",
        "x + 1",
        "1 << 2",
    ],
)
def test_calculate_rejects_unsafe_or_invalid_expressions(expression):
    with pytest.raises((ValueError, ZeroDivisionError)):
        calculate(expression)


def test_calculate_limits_expression_length():
    with pytest.raises(ValueError, match="characters"):
        calculate("1" * 257)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Please add 47 and 58.", 105),
        ("Subtract 19 from 80", 61),
        ("Multiply 12 by 13", 156),
        ("Divide 144 by 12", 12),
        ("What is 15 percent of 240?", 36),
        ("What is (12 + 8) * 3?", 60),
        ("What is -8 plus 3?", -5),
        ("What is 2 to the power of 10?", 1024),
        ("What is 4 squared?", 16),
        ("What is -10% of 250?", -25),
    ],
)
def test_natural_language_math_requests(question, expected):
    from finetuning.calculator import parse_math_request

    expression = parse_math_request(question)

    assert expression is not None
    assert calculate(expression) == pytest.approx(expected)


def test_math_intent_does_not_claim_unsupported_expression_is_calculable():
    from finetuning.calculator import is_math_request, parse_math_request

    request = "What is the square root of 81?"

    assert is_math_request(request)
    assert parse_math_request(request) is None
