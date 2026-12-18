from finetuning.evaluation_metrics import score_response


def test_comparison_scores_exact_reference_and_numeric_arithmetic_separately():
    example = {"category": "arithmetic", "output": "223"}

    exact = score_response(example, "223")
    explained = score_response(example, "The calculation gives 223.")
    incorrect = score_response(example, "123")

    assert exact["exact_reference_match"] is True
    assert exact["arithmetic_numerically_correct"] is True
    assert exact["arithmetic_format_compliant"] is True
    assert explained["exact_reference_match"] is False
    assert explained["arithmetic_numerically_correct"] is True
    assert explained["arithmetic_format_compliant"] is False
    assert incorrect["arithmetic_numerically_correct"] is False


def test_arithmetic_finds_calculated_answer_inside_explanation():
    example = {"category": "arithmetic_regression", "output": "223"}

    result = score_response(example, "The answer is 223.")

    assert result["arithmetic_numerically_correct"] is True
    assert result["arithmetic_format_compliant"] is False


def test_arithmetic_uses_decimal_value_not_string_format():
    example = {"category": "arithmetic", "output": "5"}

    result = score_response(example, "2 + 3 = 5.0")

    assert result["arithmetic_numerically_correct"] is True
    assert result["arithmetic_format_compliant"] is False
