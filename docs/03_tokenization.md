# Lesson 3: Tokenization and embeddings

A tokenizer converts text into token IDs. Character tokenization uses one
character per token; subword tokenization combines frequent pieces into larger
tokens. Byte Pair Encoding (BPE) repeatedly merges common neighboring pieces.
The vocabulary maps tokens to IDs, while an embedding maps each ID to a learned
vector.

`tokenizer/character_tokenizer.py` implements a character tokenizer from
scratch and maps unseen characters to an explicit unknown token. Run
`tokenizer/train_bpe.py` to train a byte-level BPE tokenizer from the small,
original `data/corpus.txt`; it writes `tokenizer/tokenizer.json`.

```powershell
.\venv\Scripts\python.exe -m tokenizer.train_bpe
.\venv\Scripts\python.exe foundations/09_embeddings.py
```

**Analogy:** token IDs are dictionary entries, and embeddings are coordinates
that let a model compare how tokens are used.

**Practice:** encode a sentence, print its token IDs, decode them, and try a
character missing from the character tokenizer's training text.
