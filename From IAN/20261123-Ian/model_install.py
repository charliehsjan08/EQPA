import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
from huggingface_hub import snapshot_download
from pathlib import Path

model_root = Path("/home/extoozpic/Desktop/LLM Models")

# GPT-2 (compatible with older Transformers versions)
snapshot_download(
    repo_id="gpt2",
    local_dir=model_root / "GPT2",
    allow_patterns=[
        "*.json",
        "pytorch_model.bin",
        "vocab.json",
        "merges.txt",
    ],
)

print("GPT-2 download complete.")

# Gemma 2 2B (requires Hugging Face authentication)
snapshot_download(
    repo_id="google/gemma-2-2b",
    local_dir=model_root / "Gemma2-2B",
    allow_patterns=[
        "*.json",
        "*.safetensors",
        "tokenizer.model",
    ],
)

print("Gemma 2 download complete.")