"""Reusable request routing for the local NexLM assistant."""

import re
from dataclasses import dataclass
from typing import Any, Callable

from finetuning.calculator import (
    calculate,
    is_math_request,
    parse_math_request,
)
from local_llm.knowledge import (
    LocalKnowledgeBase,
    RetrievedPassage,
)


Generator = Callable[[str], dict[str, Any]]
_NON_WORDS = re.compile(r"[^a-z0-9\s]+")
_TECHNICAL_QUESTION = re.compile(
    r"^(?:what is|what are|define|explain|describe|how does|how do|"
    r"why does|why do|difference between|compare|tell me about|"
    r"give me an overview of)\b"
)
_UNSUPPORTED_REQUEST = re.compile(
    r"\b(?:browse the internet|search the web|visit (?:a )?website|"
    r"live (?:news|weather|prices?)|current (?:news|weather|prices?)|"
    r"today(?:'s)? (?:news|weather|prices?)|open (?:my )?(?:file|folder)|"
    r"read (?:my )?files?|access (?:my )?files?|run (?:arbitrary )?code|"
    r"execute (?:arbitrary )?code|send (?:an )?email|make (?:a )?phone call)\b"
)
_FOLLOW_UP = re.compile(
    r"^(?:why|how so|what do you mean|(?:can|could) you explain "
    r"(?:that|this|more)|tell me more|give me (?:an example|more details)|"
    r"what about (?:that|it)|and then|continue|elaborate)(?:\b.*)?$"
)
_DIRECT_RESPONSES = {
    "greeting": (
        "Hi! I'm NexLM, a local AI assistant powered by "
        "SmolLM2-135M-Instruct. What would you like to work on?"
    ),
    "identity": (
        "I'm NexLM, a local AI assistant powered by "
        "SmolLM2-135M-Instruct. When the LoRA model is selected, I also use "
        "the custom NexLM LoRA adapter. Hybrid mode provides a reviewed local "
        "knowledge base and a safe arithmetic calculator."
    ),
    "capabilities": (
        "I can chat with the local model. In hybrid mode, I can also answer "
        "questions covered by my reviewed local knowledge base with source "
        "references, and calculate supported arithmetic such as percentages, "
        "powers, parentheses, and negative numbers. I don't browse the "
        "internet, inspect arbitrary files, or execute arbitrary code, and "
        "model-generated answers can be incomplete or wrong."
    ),
    "thanks": "You're welcome!",
    "farewell": "Goodbye! Take care.",
    "unsupported": (
        "I can't access live websites or external files, or perform actions "
        "outside this local assistant. I won't pretend that I've completed them."
    ),
}


@dataclass(frozen=True)
class RouteResult:
    mode: str
    source: str
    response: str
    generation: dict[str, Any] | None = None
    citations: tuple[str, ...] = ()
    retrieved: tuple[RetrievedPassage, ...] = ()


def _format_number(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    if value.is_integer():
        return str(int(value))
    return format(value, ".15g")


def _normalize_intent_text(request: str) -> str:
    return " ".join(_NON_WORDS.sub(" ", request.casefold()).split())


def is_follow_up(request: str) -> bool:
    """Identify explicit continuation requests that need the previous exchange."""
    return bool(_FOLLOW_UP.fullmatch(_normalize_intent_text(request)))


def detect_intent(request: str) -> str:
    """Classify common deterministic intents without changing the user text."""
    normalized = _normalize_intent_text(request)

    if re.fullmatch(
        r"(?:hi+|hello+|hey+|good morning|good afternoon|good evening)"
        r"(?: nex ?lm| there)?"
        r"(?: how are you| how is it going| what s up)?",
        normalized,
    ):
        return "greeting"
    if re.fullmatch(
        r"(?:thanks?(?: so much| very much| a lot| for your help)?|"
        r"thank you(?: so much| very much| for your help)?)",
        normalized,
    ):
        return "thanks"
    if re.fullmatch(
        r"(?:bye|bye for now|goodbye|goodbye for now|see you|"
        r"see you later|farewell|good night)",
        normalized,
    ):
        return "farewell"
    if re.search(
        r"\b(?:who are you|what are you|what is your name|what s your name|"
        r"tell me your name|are you an? ai)\b",
        normalized,
    ):
        return "identity"
    if re.search(
        r"\b(?:what can you do|what are your capabilities|"
        r"how can you help(?: me)?|how do you help|"
        r"what can you help me with|what are you able to do)\b",
        normalized,
    ):
        return "capabilities"
    if is_math_request(request):
        return "mathematics"
    if _UNSUPPORTED_REQUEST.search(normalized):
        return "unsupported"
    if _TECHNICAL_QUESTION.search(normalized):
        return "technical_question"
    return "general_conversation"


class RequestRouter:
    """Route requests to direct responses, safe tools, reviewed knowledge, or a model."""

    def __init__(self, knowledge_base: LocalKnowledgeBase | None = None) -> None:
        self.knowledge_base = knowledge_base

    def route(
        self,
        request: str,
        mode: str,
        generate: Generator,
        follow_up: bool = False,
    ) -> RouteResult:
        if not isinstance(request, str):
            raise TypeError("request must be a string.")
        if mode not in {"base", "lora", "hybrid"}:
            raise ValueError(f"Unsupported inference mode: {mode}")

        intent = detect_intent(request)
        if intent in _DIRECT_RESPONSES:
            return RouteResult(
                mode=mode,
                source="direct_response",
                response=_DIRECT_RESPONSES[intent],
            )

        if mode != "hybrid":
            generated = generate(request)
            return RouteResult(
                mode=mode,
                source="model_generated",
                response=generated["response"],
                generation=generated,
            )

        if intent == "mathematics":
            expression = parse_math_request(request)
            if expression is None:
                return RouteResult(
                    mode=mode,
                    source="calculator_abstained",
                    response=(
                        "I can't safely calculate that form yet. Try a supported "
                        "expression such as '(12 + 8) * 3' or '15% of 240'."
                    ),
                )
            try:
                value = calculate(expression)
            except ZeroDivisionError:
                return RouteResult(
                    mode=mode,
                    source="calculator_error",
                    response="Cannot divide by zero.",
                )
            except ValueError:
                return RouteResult(
                    mode=mode,
                    source="calculator_error",
                    response=(
                        "I couldn't safely evaluate that expression. Check it "
                        "and try a supported arithmetic form."
                    ),
                )
            return RouteResult(
                mode=mode,
                source="calculator",
                response=_format_number(value),
            )

        if follow_up:
            generated = generate(request)
            return RouteResult(
                mode=mode,
                source="model_generated",
                response=generated["response"],
                generation=generated,
            )

        if self.knowledge_base is None:
            self.knowledge_base = LocalKnowledgeBase()
        passages = self.knowledge_base.retrieve(request, top_k=1)
        if passages:
            passage = passages[0]
            return RouteResult(
                mode=mode,
                source="retrieved_knowledge",
                response=passage.text,
                citations=passage.sources,
                retrieved=(passage,),
            )

        if intent == "technical_question":
            return RouteResult(
                mode=mode,
                source="uncertainty",
                response=(
                    "I don't have a reviewed local source that answers that "
                    "question, so I won't guess."
                ),
            )

        generated = generate(request)
        return RouteResult(
            mode=mode,
            source="model_generated",
            response=generated["response"],
            generation=generated,
        )
