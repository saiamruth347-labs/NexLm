"""Offline lexical retrieval over reviewed NexLM knowledge entries."""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE_PATH = PROJECT_ROOT / "data" / "knowledge_base.jsonl"
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP_WORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "by", "can",
    "do", "does", "for", "from", "how", "i", "in", "is", "it", "me",
    "my", "of", "on", "or", "please", "s", "the", "this", "to", "what", "when",
    "where", "which", "who", "why", "with", "you", "your",
}
_TECHNICAL_CORRECTIONS = {
    "haullinate": "hallucination",
    "hallucinate": "hallucination",
    "hallucinations": "hallucination",
    "hallucinaton": "hallucination",
}
_EXPERIMENT_TERMS = {
    "experiment", "experiments", "result", "results", "run", "training",
    "validation", "loss", "optimizer", "step", "steps", "epoch", "epochs",
}


@dataclass(frozen=True)
class KnowledgeEntry:
    entry_id: str
    terms: tuple[str, ...]
    text: str
    sources: tuple[str, ...]


@dataclass(frozen=True)
class RetrievedPassage:
    entry_id: str
    text: str
    sources: tuple[str, ...]
    score: float


def _tokens(text: str) -> list[str]:
    return [
        token for token in _TOKEN.findall(text.casefold())
        if token not in _STOP_WORDS
    ]


def _correct_technical_tokens(tokens: list[str], vocabulary: set[str]) -> list[str]:
    corrected = []
    for token in tokens:
        replacement = _TECHNICAL_CORRECTIONS.get(token)
        if replacement is None and len(token) >= 8:
            matches = get_close_matches(token, vocabulary, n=1, cutoff=0.9)
            replacement = matches[0] if matches else None
        corrected.append(replacement or token)
    return corrected


def _contains_phrase(tokens: list[str], phrase: list[str]) -> bool:
    if not phrase or len(phrase) > len(tokens):
        return False
    return any(
        tokens[index:index + len(phrase)] == phrase
        for index in range(len(tokens) - len(phrase) + 1)
    )


class LocalKnowledgeBase:
    """Load reviewed knowledge and rank topic-matched passages with BM25."""

    def __init__(self, path: Path = DEFAULT_KNOWLEDGE_PATH) -> None:
        self.path = Path(path)
        self.entries = self._load_entries()
        self._entry_tokens = tuple(
            Counter(_tokens(" ".join(entry.terms) + " " + entry.text))
            for entry in self.entries
        )
        self._entry_term_tokens = tuple(
            tuple(_tokens(term) for term in entry.terms)
            for entry in self.entries
        )
        self._document_frequency = Counter(
            token
            for token in set(
                token for counts in self._entry_tokens for token in counts
            )
            for counts in self._entry_tokens
            if token in counts
        )
        self._vocabulary = set(self._document_frequency)
        self._average_length = (
            sum(sum(counts.values()) for counts in self._entry_tokens)
            / len(self._entry_tokens)
        )

    def _load_entries(self) -> tuple[KnowledgeEntry, ...]:
        entries = []
        seen_ids = set()
        with self.path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                required = {"id", "terms", "text", "sources"}
                if not isinstance(row, dict) or set(row) != required:
                    raise ValueError(
                        f"Knowledge row {line_number} has an invalid schema."
                    )
                if (
                    not isinstance(row["id"], str)
                    or not row["id"]
                    or row["id"] in seen_ids
                    or not isinstance(row["terms"], list)
                    or not row["terms"]
                    or not all(isinstance(item, str) for item in row["terms"])
                    or not isinstance(row["text"], str)
                    or not row["text"].strip()
                    or not isinstance(row["sources"], list)
                    or not row["sources"]
                    or not all(isinstance(item, str) for item in row["sources"])
                ):
                    raise ValueError(
                        f"Knowledge row {line_number} has invalid or empty values."
                    )
                for source in row["sources"]:
                    source_path, separator, section = source.partition("#")
                    resolved = PROJECT_ROOT / source_path
                    if not resolved.is_file():
                        raise ValueError(
                            f"Knowledge source does not exist: {source_path}"
                        )
                    if separator:
                        source_text = resolved.read_text(encoding="utf-8")
                        if section.casefold() not in source_text.casefold():
                            raise ValueError(
                                f"Knowledge source reference is missing: {source}"
                            )
                seen_ids.add(row["id"])
                entries.append(
                    KnowledgeEntry(
                        entry_id=row["id"],
                        terms=tuple(row["terms"]),
                        text=row["text"].strip(),
                        sources=tuple(row["sources"]),
                    )
                )
        if not entries:
            raise ValueError(f"Knowledge base is empty: {self.path}")
        return tuple(entries)

    def retrieve(
        self,
        query: str,
        top_k: int = 1,
        minimum_score: float = 1.7,
    ) -> list[RetrievedPassage]:
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        original_tokens = _tokens(query)
        query_tokens = _correct_technical_tokens(
            original_tokens,
            self._vocabulary,
        )
        if not query_tokens:
            return []

        unique_query_tokens = set(query_tokens)
        query_length = len(query_tokens)
        explicitly_requests_experiment = (
            "nexlm" in unique_query_tokens
            and bool(unique_query_tokens.intersection(_EXPERIMENT_TERMS))
        )
        ranked = []
        for entry, token_counts, term_tokens in zip(
            self.entries,
            self._entry_tokens,
            self._entry_term_tokens,
        ):
            if (
                entry.entry_id == "nexlm-experiment-results"
                and not explicitly_requests_experiment
            ):
                continue
            matched_topic_tokens = unique_query_tokens.intersection(
                token
                for term in term_tokens
                for token in term
            )
            if not matched_topic_tokens:
                continue

            phrase_match = any(
                _contains_phrase(query_tokens, term)
                for term in term_tokens
            )
            # Generic words such as "data" must not independently select a topic.
            if (
                not phrase_match
                and not any(
                    self._document_frequency[token] == 1
                    for token in matched_topic_tokens
                )
            ):
                continue

            score = 0.0
            document_length = sum(token_counts.values())
            for token in unique_query_tokens:
                frequency = token_counts.get(token, 0)
                if frequency:
                    document_frequency = self._document_frequency[token]
                    inverse_document_frequency = math.log(
                        1
                        + (len(self.entries) - document_frequency + 0.5)
                        / (document_frequency + 0.5)
                    )
                    denominator = frequency + 1.2 * (
                        1 - 0.75
                        + 0.75 * document_length / self._average_length
                    )
                    score += inverse_document_frequency * (
                        frequency * 2.2 / denominator
                    )
            if phrase_match:
                score += 3.0
            score += 0.5 * len(matched_topic_tokens) / max(query_length, 1)
            if score >= minimum_score:
                ranked.append(
                    RetrievedPassage(
                        entry_id=entry.entry_id,
                        text=entry.text,
                        sources=entry.sources,
                        score=score,
                    )
                )
        ranked.sort(key=lambda passage: (-passage.score, passage.entry_id))

        unique_passages = []
        seen_text = set()
        for passage in ranked:
            normalized_text = " ".join(_tokens(passage.text))
            if normalized_text in seen_text:
                continue
            seen_text.add(normalized_text)
            unique_passages.append(passage)
        if not unique_passages:
            return []

        best_score = unique_passages[0].score
        return [
            passage
            for passage in unique_passages
            if passage.score >= max(minimum_score, best_score * 0.72)
        ][:top_k]


def format_retrieved_context(passages: list[RetrievedPassage]) -> str:
    """Format retrieved snippets with their exact local source references."""
    return "\n\n".join(
        f"[Source: {'; '.join(passage.sources)}]\n{passage.text}"
        for passage in passages
    )
