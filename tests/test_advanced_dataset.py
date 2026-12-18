from fractions import Fraction

from finetuning.prepare_advanced_dataset import build_splits


def test_advanced_dataset_has_expected_sizes_categories_and_verified_math():
    splits = build_splits(seed=42)

    assert {name: len(rows) for name, rows in splits.items()} == {
        "train": 400,
        "validation": 51,
        "test": 49,
    }
    all_rows = [row for rows in splits.values() for row in rows]
    assert {
        category: sum(row["category"] == category for row in all_rows)
        for category in (
            "ai_ml",
            "python_cs",
            "arithmetic",
            "instruction_following",
            "conversation_context",
            "reasoning",
        )
    } == {
        "ai_ml": 100,
        "python_cs": 100,
        "arithmetic": 100,
        "instruction_following": 75,
        "conversation_context": 75,
        "reasoning": 50,
    }

    arithmetic_rows = [
        row for row in all_rows if row["category"] == "arithmetic"
    ]
    assert len(arithmetic_rows) == 100
    assert all(
        Fraction(row["output"]) == Fraction(row["_math_expected"])
        for row in arithmetic_rows
    )
    assert not any(
        row.get("_math_expression") in {"156 + 67", "2 + 3"}
        for row in splits["train"]
    )


def test_conversation_examples_include_prior_turns_and_target_answer():
    splits = build_splits(seed=42)
    conversation = next(
        row
        for row in splits["train"]
        if row["category"] == "conversation_context"
    )

    assert conversation["messages"][-1]["role"] == "assistant"
    assert conversation["messages"][-2]["role"] == "user"
    assert conversation["messages"][0]["role"] == "user"
