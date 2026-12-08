from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_ID = "Qwen/Qwen1.5-0.5B"
MODEL_REVISION = "8f445e3628f3500ee69f24e1303c9f10f5342a39"


def load_qwen(model_dir: Path | None, device: torch.device, *, attention_backend: str = "eager"):
    source = str(model_dir.resolve()) if model_dir is not None else MODEL_ID
    options = {"local_files_only": True} if model_dir is not None else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.float32, attn_implementation=attention_backend, **options
    ).to(device).eval()
    config = model.config
    if config.model_type != "qwen2" or config.num_attention_heads != config.num_key_value_heads:
        raise ValueError("Expected a Qwen model with equal query and KV head counts")
    return model, tokenizer
