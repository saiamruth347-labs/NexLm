from pathlib import Path

from tokenizers import Tokenizer

from tokenizer.train_bpe import train_bpe


def test_bpe_tokenizer_trains_and_round_trips(tmp_path: Path):
    corpus = tmp_path / "corpus.txt"
    output = tmp_path / "tokenizer.json"
    sample = "Small models learn patterns from text. "
    corpus.write_text(sample * 20, encoding="utf-8")

    tokenizer = train_bpe(corpus, output, vocab_size=300)
    loaded = Tokenizer.from_file(str(output))
    encoded = loaded.encode(sample)

    assert output.is_file()
    assert loaded.decode(encoded.ids) == sample
    assert tokenizer.get_vocab_size() <= 300
