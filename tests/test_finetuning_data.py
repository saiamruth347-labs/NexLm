import json

import torch
from transformers.tokenization_utils_base import BatchEncoding

from finetuning.data_utils import (
    encode_supervised_example,
    generation_finish_reason,
    read_jsonl,
)
from finetuning.inference import generate_reply
from finetuning.inference import _trim_history
from finetuning.prepare_instructions import split_examples, write_splits


class DummyChatTokenizer:
    chat_template = "dummy"
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is True
        if add_generation_prompt:
            return BatchEncoding({"input_ids": [1, 2, 3]})
        return BatchEncoding({"input_ids": [1, 2, 3, 4, 5]})


class DummyGenerationModel:
    def generate(self, **kwargs):
        assert kwargs["input_ids"].tolist() == [[1, 2, 3]]
        assert kwargs["attention_mask"].tolist() == [[1, 1, 1]]
        assert kwargs["do_sample"] is False
        assert kwargs["use_cache"] is True
        assert kwargs["eos_token_id"] == 0
        assert kwargs["max_new_tokens"] == 8
        return torch.cat(
            (kwargs["input_ids"], torch.tensor([[42, 0]], dtype=torch.long)),
            dim=1,
        )


class DummyGenerationTokenizer(DummyChatTokenizer):
    def decode(self, token_ids, skip_special_tokens):
        assert token_ids == [42, 0]
        assert skip_special_tokens is True
        return " 223 "


class MultiTurnTokenizer:
    chat_template = "dummy"
    pad_token_id = 0
    eos_token_id = 0

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.calls.append((messages, add_generation_prompt))
        return list(range(1, 6)) if add_generation_prompt else list(range(1, 9))


def test_instruction_dataset_has_exact_deterministic_split_sizes(tmp_path):
    first = split_examples(seed=42)
    second = split_examples(seed=42)
    assert {name: len(rows) for name, rows in first.items()} == {
        "train": 80,
        "validation": 10,
        "test": 10,
    }
    assert first == second

    paths = write_splits(tmp_path, seed=42)
    rows = {
        name: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for name, path in paths.items()
    }
    assert {name: len(items) for name, items in rows.items()} == {
        "train": 80,
        "validation": 10,
        "test": 10,
    }


def test_supervised_encoding_masks_prompt_and_padding_tokens():
    encoded = encode_supervised_example(
        DummyChatTokenizer(),
        {"instruction": "Question", "input": "", "output": "Answer"},
        max_length=8,
    )

    assert encoded["input_ids"].tolist() == [1, 2, 3, 4, 5, 0, 0, 0]
    assert encoded["labels"].tolist() == [-100, -100, -100, 4, 5, -100, -100, -100]
    assert encoded["attention_mask"].tolist() == [1, 1, 1, 1, 1, 0, 0, 0]


def test_multiturn_training_masks_history_and_preserves_full_assistant_target():
    tokenizer = MultiTurnTokenizer()
    example = {
        "category": "conversation_context",
        "messages": [
            {"role": "user", "content": "Tell me about bicycles."},
            {"role": "assistant", "content": "A bicycle has two wheels."},
            {"role": "user", "content": "Switch topics: what is an embedding?"},
            {"role": "assistant", "content": "A learned vector represents an item."},
        ],
    }

    encoded = encode_supervised_example(tokenizer, example, max_length=6)

    assert encoded["input_ids"].tolist() == [3, 4, 5, 6, 7, 8]
    assert encoded["labels"].tolist() == [-100, -100, -100, 6, 7, 8]
    assert encoded["attention_mask"].tolist() == [1, 1, 1, 1, 1, 1]
    assert [message["role"] for message in tokenizer.calls[0][0]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert tokenizer.calls[1][0][-1]["content"] == (
        "A learned vector represents an item."
    )


def test_jsonl_reader_accepts_message_examples_and_category(tmp_path):
    path = tmp_path / "messages.jsonl"
    path.write_text(
        json.dumps(
            {
                "category": "conversation_context",
                "messages": [
                    {"role": "user", "content": "Hello."},
                    {"role": "assistant", "content": "Hi."},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rows = read_jsonl(path)

    assert rows[0]["category"] == "conversation_context"


def test_interactive_reply_uses_prompt_mask_eos_and_decodes_only_new_tokens():
    messages = [{"role": "user", "content": "156+67"}]

    result = generate_reply(
        DummyGenerationModel(),
        DummyGenerationTokenizer(),
        messages,
        temperature=0,
        max_new_tokens=8,
        max_context_length=16,
    )

    assert result["response"] == "223"
    assert result["generated_tokens"] == 2
    assert result["finish_reason"] == "eos"
    assert result["generation_truncated"] is False


def test_generation_finish_reason_distinguishes_eos_from_token_cap():
    assert generation_finish_reason([4, 0], 0, 8) == "eos"
    assert generation_finish_reason([4, 5, 6], 0, 3) == "max_new_tokens"


def test_context_trimming_keeps_system_prompt_and_current_question():
    class HistoryTokenizer:
        chat_template = "dummy"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return list(range(len(messages)))

    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Old question"},
        {"role": "assistant", "content": "Old answer"},
        {"role": "user", "content": "Recent question"},
        {"role": "assistant", "content": "Recent answer"},
        {"role": "user", "content": "Current question"},
    ]

    token_ids = _trim_history(messages, HistoryTokenizer(), max_context_length=4)

    assert len(token_ids) == 4
    assert messages[0]["role"] == "system"
    assert messages[-1]["content"] == "Current question"
    assert "Old question" not in [message["content"] for message in messages]


def test_lora_memory_gate_skips_before_loading_model(tmp_path, monkeypatch):
    from finetuning import train_lora

    monkeypatch.setattr(
        train_lora,
        "memory_gate",
        lambda: {
            "available_ram_gb": 4.9,
            "process_rss_gb": 0.3,
            "minimum_required_gb": 5.0,
            "eligible": False,
        },
    )

    def fail_if_loaded():
        raise AssertionError("The model must not load below the RAM gate.")

    monkeypatch.setattr(train_lora, "load_model_and_tokenizer", fail_if_loaded)
    output_path = tmp_path / "lora-smoke.json"

    summary = train_lora.run_lora_smoke(
        train_path=tmp_path / "unused-train.jsonl",
        output_path=output_path,
    )

    assert summary["status"] == "skipped_insufficient_memory"
    assert output_path.is_file()
