from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import eager_mask
from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward

from model import load_qwen

CAPTURE_BACKEND = "qwen_replay_capture"

PROMPTS = (
    "A city can learn a lot from its river. In the spring, high water reaches the old stone steps "
    "and covers the footpath near the bridge. By late summer, the water recedes until the rocks are "
    "visible again. The park ranger keeps a handwritten record of the water level each morning.",
    "At the university workshop, students are building a small solar-powered vehicle. They first "
    "measured the current from each panel in direct sunlight, then repeated the experiment after "
    "moving the vehicle into the shade. One group changed the angle of the panels while another "
    "compared three designs for the wheels. The class collected measurements over several weeks. "
    "During the final lesson, the students discussed how temperature might have influenced their "
    "results and decided to design a follow-up experiment with a more controlled setup. The "
    "teacher asked them to record their assumptions and explain how they would repeat the work.",
)


@dataclass(frozen=True)
class PromptAttention:
    query: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    reference: torch.Tensor


def capture_prompts(model_dir: Path | None, layer: int, device: torch.device) -> list[PromptAttention]:
    captured: list[PromptAttention] = []

    def capture_eager_attention(module, query, key, value, attention_mask, **kwargs):
        output, weights = eager_attention_forward(module, query, key, value, attention_mask, **kwargs)
        if module.layer_idx == layer:
            captured.append(PromptAttention(
                query=query[0, :, -1].clone(memory_format=torch.contiguous_format),
                keys=key[0].transpose(0, 1).contiguous(),
                values=value[0].transpose(0, 1).contiguous(),
                reference=output[0, -1].clone(),
            ))
        return output, weights

    AttentionInterface.register(CAPTURE_BACKEND, capture_eager_attention)
    AttentionMaskInterface.register(CAPTURE_BACKEND, eager_mask)

    model, tokenizer = load_qwen(model_dir, device, attention_backend=CAPTURE_BACKEND)
    config = model.config
    if not 0 <= layer < config.num_hidden_layers:
        raise ValueError(f"Layer must be between 0 and {config.num_hidden_layers - 1}, got {layer}")

    prompts = []
    for prompt in PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        model(**inputs, use_cache=False, logits_to_keep=1)
        if len(captured) != 1:
            raise RuntimeError(f"Expected one attention capture from layer {layer}")
        prompts.append(captured.pop())
    return prompts
