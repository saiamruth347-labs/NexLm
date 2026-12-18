import torch

from finetuning.compare_advanced_models import _audit_dataset
from finetuning.evaluate_calculator import evaluate_calculator_regressions
from finetuning.inference import chat, generate_reply
from local_llm.evaluate_hybrid import evaluate_hybrid
from local_llm.knowledge import LocalKnowledgeBase
from local_llm.router import RequestRouter, detect_intent, is_follow_up


def _generation(response="model answer"):
    return {
        "response": response,
        "generated_tokens": 2,
        "finish_reason": "eos",
        "generation_truncated": False,
        "elapsed_seconds": 0.1,
        "tokens_per_second": 20.0,
    }


def test_retrieval_returns_relevant_local_sources_and_no_unknown_match():
    knowledge = LocalKnowledgeBase()

    passages = knowledge.retrieve("Explain LoRA adapters and low-rank updates.")

    assert passages
    assert passages[0].entry_id == "lora"
    assert "LoRA freezes" in passages[0].text
    assert all(
        (knowledge.path.parents[1] / source.split("#", 1)[0]).is_file()
        for source in passages[0].sources
    )
    assert knowledge.retrieve("zxqv unrelated item") == []
    assert knowledge.retrieve("data") == []
    assert len(passages[0].sources) == 1


def test_knowledge_base_covers_all_requested_topics_with_verified_sources():
    knowledge = LocalKnowledgeBase()
    topic_ids = {
        "artificial-intelligence",
        "machine-learning",
        "deep-learning",
        "python-programming",
        "neural-networks",
        "tokenization",
        "embeddings",
        "attention",
        "transformers",
        "pretraining",
        "fine-tuning",
        "lora",
        "qlora",
        "quantization",
        "data-science",
        "data-analytics",
        "retrieval-augmented-generation",
        "hallucinations",
        "model-inference",
        "evaluation",
        "overfitting",
        "underfitting",
    }

    assert topic_ids <= {entry.entry_id for entry in knowledge.entries}
    for entry in knowledge.entries:
        assert any(
            result.entry_id == entry.entry_id
            for result in knowledge.retrieve(entry.terms[0])
        )


def test_router_uses_calculator_without_calling_the_language_model():
    calls = []
    router = RequestRouter()

    result = router.route(
        "What is 47 plus 58?",
        "hybrid",
        lambda prompt: calls.append(prompt) or _generation(),
    )

    assert result.source == "calculator"
    assert result.response == "105"
    assert calls == []


def test_router_abstains_for_unsupported_math_without_model_fallback():
    calls = []
    result = RequestRouter().route(
        "What is the square root of 81?",
        "hybrid",
        lambda prompt: calls.append(prompt) or _generation(),
    )

    assert result.source == "calculator_abstained"
    assert "can't safely calculate" in result.response
    assert calls == []


def test_hybrid_calculator_handles_supported_math_and_rejects_errors():
    cases = (
        ("What is 15 percent of 240?", "calculator", "36"),
        ("What is (-8 + 3) ^ 2?", "calculator", "25"),
        ("Calculate 8 / 0", "calculator_error", "Cannot divide by zero."),
        ("What is the square root of 81?", "calculator_abstained", None),
    )
    calls = []

    for request, expected_source, expected_response in cases:
        result = RequestRouter().route(
            request,
            "hybrid",
            lambda prompt: calls.append(prompt) or _generation(),
        )
        assert result.source == expected_source
        if expected_response is not None:
            assert result.response == expected_response
    assert calls == []


def test_router_retrieval_passes_context_and_returns_real_source_references():
    calls = []
    result = RequestRouter().route(
        "Explain LoRA adapters.",
        "hybrid",
        lambda prompt: calls.append(prompt) or _generation("Grounded answer"),
    )

    assert result.source == "retrieved_knowledge"
    assert "LoRA freezes pretrained weights" in result.response
    assert calls == []
    assert result.citations
    assert result.citations[0].startswith("docs/06_finetuning.md#")


def test_deterministic_social_intents_do_not_call_generation_or_retrieval():
    calls = []
    router = RequestRouter()

    for request, intent in (
        ("hii", "greeting"),
        ("Hello, how are you?", "greeting"),
        ("Who are you?", "identity"),
        ("How can you help me?", "capabilities"),
        ("Thank you!", "thanks"),
        ("Thanks for your help.", "thanks"),
        ("Bye for now!", "farewell"),
    ):
        assert detect_intent(request) == intent
        result = router.route(
            request,
            "hybrid",
            lambda prompt: calls.append(prompt) or _generation(),
        )
        assert result.source == "direct_response"
    base_identity = router.route(
        "Who are you?",
        "base",
        lambda prompt: calls.append(prompt) or _generation(),
    )
    assert base_identity.source == "direct_response"
    assert calls == []


def test_retrieval_corrects_technical_spelling_and_abstains_without_support():
    calls = []
    router = RequestRouter()

    typo_result = router.route(
        "How can resist Ai haullinate the things?",
        "hybrid",
        lambda prompt: calls.append(prompt) or _generation(),
    )
    unknown_result = router.route(
        "Explain quantum teleportation.",
        "hybrid",
        lambda prompt: calls.append(prompt) or _generation(),
    )

    assert typo_result.source == "retrieved_knowledge"
    assert typo_result.retrieved[0].entry_id == "hallucinations"
    assert len(typo_result.citations) == 1
    assert unknown_result.source == "uncertainty"
    assert calls == []


def test_explicit_follow_up_uses_contextual_generation_instead_of_abstaining():
    calls = []

    assert is_follow_up("Can you explain that?")
    result = RequestRouter().route(
        "Can you explain that?",
        "hybrid",
        lambda prompt: calls.append(prompt) or _generation("Here is more detail."),
        follow_up=True,
    )

    assert result.source == "model_generated"
    assert result.response == "Here is more detail."
    assert calls == ["Can you explain that?"]


def test_experiment_results_are_retrieved_only_when_explicitly_requested():
    knowledge = LocalKnowledgeBase()

    general_results = knowledge.retrieve("What is the best validation loss?")
    specific_results = knowledge.retrieve(
        "What was NexLM's best validation loss?"
    )

    assert all(
        result.entry_id != "nexlm-experiment-results"
        for result in general_results
    )
    assert specific_results[0].entry_id == "nexlm-experiment-results"


def test_model_only_mode_does_not_invoke_tools_and_hybrid_uncertainty_is_uncited():
    calls = []
    router = RequestRouter()

    model_only = router.route(
        "What is 47 + 58?",
        "base",
        lambda prompt: calls.append(prompt) or _generation("base output"),
    )
    fallback = router.route(
        "What is my neighbor's favorite color?",
        "hybrid",
        lambda prompt: calls.append(prompt) or _generation("uncertain output"),
    )

    assert model_only.source == "model_generated"
    assert model_only.response == "base output"
    assert fallback.source == "uncertainty"
    assert fallback.citations == ()
    assert "won't guess" in fallback.response
    assert calls == ["What is 47 + 58?"]


def test_calculator_regression_report_is_separate_and_uses_only_ten_math_rows(
    tmp_path,
):
    report = evaluate_calculator_regressions(
        output_path=tmp_path / "calculator-regressions.json"
    )

    assert report["evaluation_scope"].startswith("calculator-only")
    assert report["model_only_results"]["status"] == "not run"
    assert report["tool_assisted_results"]["arithmetic_count"] == 10
    assert report["tool_assisted_results"]["arithmetic_numerically_correct"] == 10
    assert report["tool_assisted_results"]["arithmetic_numeric_only_responses"] == 10
    assert len(report["tool_assisted_results"]["responses"]) == 10


def test_dataset_audit_reports_reused_templates_across_splits():
    splits = {
        "train": [
            {"category": "ai_ml", "instruction": "Explain LoRA simply.", "input": "", "output": "A."}
        ],
        "validation": [
            {"category": "ai_ml", "instruction": "Explain quantization simply.", "input": "", "output": "B."}
        ],
        "test": [],
    }

    audit = _audit_dataset(splits)

    assert audit["template_signatures_shared_across_splits"] == 1
    assert audit["cross_split_prompt_pairs_at_or_above_review_threshold"] == 0
    assert audit["interpretation"].startswith("Repeated templates")


def test_dataset_audit_detects_reused_arithmetic_expression_across_splits():
    splits = {
        "train": [
            {
                "category": "arithmetic",
                "instruction": "Calculate 2 + 3 and return only the number.",
                "input": "",
                "output": "5",
            }
        ],
        "validation": [],
        "test": [
            {
                "category": "arithmetic",
                "instruction": "Evaluate 2 + 3 and give the exact result.",
                "input": "",
                "output": "5",
            }
        ],
    }

    audit = _audit_dataset(splits)

    assert audit["cross_split_arithmetic_expression_overlaps"] == 1
    assert audit["cross_split_prompt_pairs_at_or_above_review_threshold"] == 0


def test_chat_reset_starts_a_fresh_history(monkeypatch, capsys):
    observed_messages = []
    prompts = iter(
        ["Explain neural networks.", "/reset", "Tell me about Python.", "/exit"]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))

    def fake_generate_reply(_model, _tokenizer, messages, *_args):
        observed_messages.append([dict(message) for message in messages])
        return _generation("reply")

    monkeypatch.setattr("finetuning.inference.generate_reply", fake_generate_reply)
    chat(
        model=object(),
        tokenizer=object(),
        system_prompt="Be concise.",
        temperature=0.0,
        max_new_tokens=8,
        max_context_length=64,
        mode="base",
        model_kind="base",
        router=RequestRouter(),
    )

    assert observed_messages[0] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Explain neural networks."},
    ]
    assert observed_messages[1] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Tell me about Python."},
    ]
    output = capsys.readouterr().out
    assert "Conversation reset." in output
    assert "[mode: base; route: model_generated]" in output


def test_chat_drops_unrelated_context_but_keeps_explicit_follow_up(
    monkeypatch,
    capsys,
):
    observed_messages = []
    prompts = iter(
        ["Tell me about neural networks.", "What is Python?", "Tell me more", "/exit"]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))

    def fake_generate_reply(_model, _tokenizer, messages, *_args):
        observed_messages.append([dict(message) for message in messages])
        return _generation("reply")

    monkeypatch.setattr("finetuning.inference.generate_reply", fake_generate_reply)
    chat(
        model=object(),
        tokenizer=object(),
        system_prompt="Be concise.",
        temperature=0.0,
        max_new_tokens=8,
        max_context_length=64,
        mode="base",
        model_kind="base",
        router=RequestRouter(),
    )

    assert observed_messages[1] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What is Python?"},
    ]
    assert observed_messages[2] == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "Tell me more"},
    ]
    capsys.readouterr()


def test_hybrid_evaluation_records_measured_metrics(tmp_path):
    output_path = tmp_path / "hybrid-evaluation.json"

    report = evaluate_hybrid(output_path=output_path)

    assert output_path.is_file()
    assert report["evaluation_scope"].endswith("model inference not run")
    assert report["routing_accuracy"]["total"] >= 15
    assert report["calculator"]["numeric_cases_total"] == 2
    assert report["retrieval_relevance"]["expected_topics"] >= 3
    assert report["response_quality"]["scored"] == 14
    assert report["context_switching"]["clean"] == 1
    assert report["memory"]["sampled_usage"]["process_peak_rss_gb"] > 0


def test_chat_switches_models_and_keeps_hybrid_mode(monkeypatch, capsys):
    prompts = iter(["/model base", "/mode hybrid", "/model lora", "/exit"])
    switch_targets = []
    monkeypatch.setattr("builtins.input", lambda _prompt: next(prompts))

    def switch_model(kind):
        switch_targets.append(kind)
        return f"{kind}-model", "tokenizer"

    chat(
        model="lora-model",
        tokenizer="tokenizer",
        system_prompt="",
        temperature=0.0,
        max_new_tokens=8,
        max_context_length=64,
        mode="lora",
        model_kind="lora",
        switch_model=switch_model,
        router=RequestRouter(),
    )

    assert switch_targets == ["base", "lora"]
    assert "Mode: hybrid; language model: base." in capsys.readouterr().out


def test_existing_generate_reply_contract_remains_compatible(monkeypatch):
    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 9

        def decode(self, token_ids, skip_special_tokens):
            assert token_ids == [7, 9]
            assert skip_special_tokens is True
            return "compatibility response"

    class FakeModel:
        def generate(self, input_ids, **_kwargs):
            return torch.cat(
                (input_ids, torch.tensor([[7, 9]], dtype=torch.long)),
                dim=1,
            )

    monkeypatch.setattr(
        "finetuning.inference._token_ids",
        lambda *_args, **_kwargs: [1, 2],
    )
    result = generate_reply(
        FakeModel(),
        FakeTokenizer(),
        [{"role": "user", "content": "hello"}],
        temperature=0,
        max_new_tokens=8,
        max_context_length=32,
    )

    assert result["response"] == "compatibility response"
    assert result["finish_reason"] == "eos"
    assert result["generated_tokens"] == 2
