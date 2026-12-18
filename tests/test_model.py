import pytest
import torch

from model.attention import MultiHeadSelfAttention
from model.config import GPTConfig
from model.gpt import GPT
from tokenizer.character_tokenizer import CharacterTokenizer
from training.prepare_dataset import make_windows, prepare_splits, split_text


def test_config_rejects_non_divisible_attention_heads():
    with pytest.raises(ValueError, match="divisible"):
        GPTConfig(vocab_size=20, embedding_dim=10, num_heads=4)


def test_forward_returns_expected_shapes_and_loss():
    model = GPT(
        GPTConfig(
            vocab_size=17,
            context_length=8,
            embedding_dim=16,
            num_heads=4,
            num_layers=2,
            dropout=0.0,
        )
    )
    token_ids = torch.randint(0, 17, (2, 6))

    logits, loss = model(token_ids, token_ids)

    assert logits.shape == (2, 6, 17)
    assert loss is not None and torch.isfinite(loss)


def test_attention_cannot_use_future_tokens():
    torch.manual_seed(1)
    attention = MultiHeadSelfAttention(embedding_dim=8, num_heads=2, context_length=4, dropout=0.0)
    attention.eval()
    first = torch.randn(1, 4, 8)
    changed_future = first.clone()
    changed_future[:, 3] += 100

    first_output = attention(first)
    changed_output = attention(changed_future)

    torch.testing.assert_close(first_output[:, :3], changed_output[:, :3])


def test_generation_keeps_prefix_and_adds_requested_tokens():
    model = GPT(
        GPTConfig(
            vocab_size=12,
            context_length=4,
            embedding_dim=8,
            num_heads=2,
            num_layers=1,
            dropout=0.0,
        )
    )
    prefix = torch.tensor([[1, 2]])

    generated = model.generate(prefix, max_new_tokens=3, top_k=4)

    assert generated.shape == (1, 5)
    assert torch.equal(generated[:, :2], prefix)


def test_character_tokenizer_round_trip_and_unknown_character():
    tokenizer = CharacterTokenizer("hello")

    assert tokenizer.decode(tokenizer.encode("hello")) == "hello"
    assert tokenizer.decode(tokenizer.encode("?")) == "\ufffd"


def test_validation_windows_do_not_cross_text_split():
    tokenizer = CharacterTokenizer("abcdefghijklmnop")
    train, validation = prepare_splits(
        "abcdefghijklmnop",
        tokenizer,
        context_length=3,
        validation_fraction=0.25,
    )

    train_inputs, train_targets = train.tensors
    validation_inputs, validation_targets = validation.tensors
    assert all("m" not in tokenizer.decode(row.tolist()) for row in train_inputs)
    assert all(
        set(tokenizer.decode(row.tolist())) <= set("mnop")
        for row in validation_inputs
    )
    assert torch.equal(train_targets[:, :-1], train_inputs[:, 1:])
    assert torch.equal(validation_targets[:, :-1], validation_inputs[:, 1:])


def test_make_windows_rejects_short_partitions():
    with pytest.raises(ValueError, match="context_length"):
        make_windows([1, 2, 3], context_length=3)


def test_text_split_preserves_all_characters_without_overlap():
    training_text, validation_text = split_text("abcdefghij", 0.2)
    assert training_text + validation_text == "abcdefghij"
    assert training_text[-1] != validation_text[0]
