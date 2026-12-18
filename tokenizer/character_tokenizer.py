"""A small character tokenizer with an explicit unknown-character token."""

import json
from pathlib import Path
from typing import Optional


class CharacterTokenizer:
    def __init__(self, text: Optional[str] = None, vocabulary: Optional[list[str]] = None):
        if vocabulary is None:
            if text is None:
                raise ValueError("Provide training text or a saved vocabulary.")
            vocabulary = sorted(set(text))
            if "<unk>" not in vocabulary:
                vocabulary.append("<unk>")
        self.vocabulary = vocabulary
        self.token_to_id = {token: index for index, token in enumerate(vocabulary)}
        self.unknown_id = self.token_to_id["<unk>"]

    @property
    def vocabulary_size(self) -> int:
        return len(self.vocabulary)

    def encode(self, text: str) -> list[int]:
        return [self.token_to_id.get(character, self.unknown_id) for character in text]

    def decode(self, token_ids: list[int]) -> str:
        decoded = []
        for token_id in token_ids:
            if token_id < 0 or token_id >= self.vocabulary_size:
                raise ValueError(f"Token ID {token_id} is outside the vocabulary.")
            token = self.vocabulary[token_id]
            decoded.append("\ufffd" if token == "<unk>" else token)
        return "".join(decoded)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"vocabulary": self.vocabulary}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "CharacterTokenizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(vocabulary=payload["vocabulary"])
