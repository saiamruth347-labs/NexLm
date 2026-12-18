"""Verify the model's target module names without allocating model weights."""

from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM

from finetuning.baseline import MODEL_DIR, MODEL_ID


def inspect_target_modules() -> list[str]:
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Model is not downloaded. Run `python -m finetuning.download_model` first."
        )
    config = AutoConfig.from_pretrained(MODEL_DIR, local_files_only=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config,
            attn_implementation="eager",
        )
    paths = [
        name
        for name, _ in model.named_modules()
        if name.endswith(("q_proj", "v_proj"))
    ]
    found = {name.rsplit(".", 1)[-1] for name in paths}
    if found != {"q_proj", "v_proj"}:
        raise ValueError(f"{MODEL_ID} does not expose both target modules: {found}")
    print(f"Verified {len(paths)} q_proj/v_proj modules from config without model weights.")
    for path in paths[:4]:
        print(path)
    return paths


if __name__ == "__main__":
    inspect_target_modules()
