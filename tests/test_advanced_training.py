import json

import pytest
import torch

from finetuning.train_advanced_lora import _save_checkpoint
from finetuning.train_advanced_lora import build_training_plan


class DummyAdapter:
    def save_pretrained(self, path, safe_serialization):
        assert safe_serialization is True
        path.mkdir(parents=True, exist_ok=True)
        (path / "weights.marker").write_text("adapter", encoding="utf-8")


def _training_state():
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: 1.0 / (step + 1),
    )
    optimizer.zero_grad(set_to_none=True)
    model(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    scheduler.step()
    order_generator = torch.Generator(device="cpu").manual_seed(42)
    order = torch.randperm(4, generator=order_generator)
    return optimizer, scheduler, order_generator, order


def test_checkpoint_saves_adapter_optimizer_scheduler_rng_and_progress(tmp_path):
    optimizer, scheduler, generator, order = _training_state()

    checkpoint = _save_checkpoint(
        tmp_path,
        DummyAdapter(),
        optimizer,
        scheduler,
        generator,
        order,
        epoch_index=0,
        next_example_index=2,
        optimizer_step=1,
        best_validation_loss=float("inf"),
        best_optimizer_step=0,
        training_losses=[0.5],
        validation_losses=[],
        dataset_sha256="dataset-hash",
        max_sequence_length=128,
    )

    state = torch.load(
        checkpoint / "training-state.pt",
        map_location="cpu",
        weights_only=True,
    )
    progress = json.loads(
        (checkpoint / "progress.json").read_text(encoding="utf-8")
    )
    assert (checkpoint / "adapter" / "weights.marker").is_file()
    assert state["optimizer"]["state"]
    assert state["scheduler"]["last_epoch"] == scheduler.last_epoch
    assert torch.equal(state["current_order"], order)
    assert torch.equal(state["order_generator_state"], generator.get_state())
    assert state["torch_rng_state"].numel() > 0
    assert progress["optimizer_step"] == 1
    assert progress["next_example_index"] == 2
    assert progress["best_optimizer_step"] == 0
    assert progress["best_validation_loss"] is None
    assert progress["dataset_sha256"] == "dataset-hash"
    assert progress["max_sequence_length"] == 128

    resumed_model = torch.nn.Linear(1, 1)
    resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=0.001)
    resumed_scheduler = torch.optim.lr_scheduler.LambdaLR(
        resumed_optimizer,
        lr_lambda=lambda step: 1.0 / (step + 1),
    )
    resumed_optimizer.load_state_dict(state["optimizer"])
    resumed_scheduler.load_state_dict(state["scheduler"])
    assert resumed_scheduler.last_epoch == scheduler.last_epoch
    assert resumed_optimizer.state

    resumed_generator = torch.Generator(device="cpu")
    resumed_generator.set_state(state["order_generator_state"])
    assert torch.equal(
        torch.randperm(4, generator=resumed_generator),
        torch.randperm(4, generator=generator),
    )
    original_rng_state = torch.get_rng_state()
    try:
        torch.set_rng_state(state["torch_rng_state"])
        expected_random = torch.rand(3)
        torch.set_rng_state(state["torch_rng_state"])
        assert torch.equal(expected_random, torch.rand(3))
    finally:
        torch.set_rng_state(original_rng_state)


def test_checkpoint_refuses_to_overwrite_an_existing_step_directory(tmp_path):
    optimizer, scheduler, generator, order = _training_state()
    arguments = (
        tmp_path,
        DummyAdapter(),
        optimizer,
        scheduler,
        generator,
        order,
        0,
        2,
        1,
        0.5,
        0,
        [0.5],
        [],
        "dataset-hash",
        128,
    )

    _save_checkpoint(*arguments)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        _save_checkpoint(*arguments)


def test_advanced_training_plan_matches_prepared_splits_and_cpu_lora_config():
    plan = build_training_plan()

    assert plan["training_examples"] == 400
    assert plan["validation_examples"] == 51
    assert plan["test_examples"] == 49
    assert plan["lora"]["rank"] == 8
    assert plan["lora"]["alpha"] == 16
    assert plan["batch_size"] == 1
    assert plan["gradient_accumulation_steps"] == 4
    assert plan["epochs"] == 3
    assert plan["optimizer_steps_per_epoch"] == 100
    assert plan["total_optimizer_steps"] == 300
    assert plan["device"] == "CPU"
