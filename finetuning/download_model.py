"""Download SmolLM2-135M-Instruct into the ignored local models directory."""

from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_DIR = Path("models/SmolLM2-135M-Instruct")


def download_model() -> Path:
    model_path = Path(
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(MODEL_DIR),
        )
    )
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if not tokenizer.chat_template:
        raise ValueError("Downloaded model tokenizer has no chat template.")
    print(
        f"Downloaded {MODEL_ID}: model_type={config.model_type}, "
        f"layers={config.num_hidden_layers}, hidden_size={config.hidden_size}, "
        f"chat_template=available"
    )
    return model_path


if __name__ == "__main__":
    download_model()
