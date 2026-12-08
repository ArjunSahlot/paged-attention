"""Adapt Qwen's attention hook to the project's CUDA KV write and decode calls."""

from dataclasses import dataclass, replace

import torch
from transformers import AttentionInterface

if __package__:
    from .cuda_bridge import CudaDecodeBridge, ReplayCache
else:
    from cuda_bridge import CudaDecodeBridge, ReplayCache


DECODE_BACKEND = "qwen_project_decode"
LOGIT_ABSOLUTE_TOLERANCE = 2e-4
LOGIT_RELATIVE_TOLERANCE = 2e-4


@dataclass
class DecodeStep:
    bridge: CudaDecodeBridge
    layer_pools: list[ReplayCache]
    slots: torch.Tensor
    lengths: torch.Tensor
    block_tables: torch.Tensor | None
    sequence_capacity: int
    layer_calls: int = 0


def decode_attention(module, query, key, value, attention_mask, *, decode_step: DecodeStep, **kwargs):
    # Each active row supplies one unpadded token and can see its full cache.
    if query.shape[2] != 1 or attention_mask is not None:
        raise ValueError("Benchmark decode attention requires one unpadded token per request")
    if module.layer_idx != decode_step.layer_calls:
        raise RuntimeError(f"Unexpected attention dispatch for layer {module.layer_idx}")

    pool = replace(decode_step.layer_pools[module.layer_idx], block_tables=decode_step.block_tables)
    decode_step.bridge.write_kv(key[:, :, 0].contiguous(), value[:, :, 0].contiguous(), decode_step.slots, pool)
    output = decode_step.bridge.decode(
        query[:, :, 0].contiguous(), decode_step.lengths, pool, decode_step.sequence_capacity
    )
    decode_step.layer_calls += 1
    return output.unsqueeze(1), None


class PagedQwen:
    def __init__(self, model, bridge: CudaDecodeBridge, page_count: int, page_size: int, device: torch.device):
        self.model = model
        self.bridge = bridge
        self.page_size = page_size
        self.device = device
        config = model.config
        if any(layer_type != "full_attention" for layer_type in config.layer_types):
            raise ValueError("Benchmark generation requires full attention in every layer")
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        shape = (page_count * page_size, config.num_key_value_heads, head_dim)
        self.layer_pools = [
            ReplayCache(
                keys=torch.empty(shape, dtype=torch.float32, device=device),
                values=torch.empty(shape, dtype=torch.float32, device=device),
                block_size=page_size,
            )
            for _ in range(config.num_hidden_layers)
        ]
        AttentionInterface.register(DECODE_BACKEND, decode_attention)

    def _set_backend(self, backend: str):
        # The measured adapters can share one loaded instance of the model.
        if self.model.config._attn_implementation != backend:
            self.model.set_attn_implementation(backend)

    def prefill(self, input_ids: torch.Tensor, request) -> torch.Tensor:
        self._set_backend("eager")
        result = self.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        slots = torch.tensor(
            [request.append_token() for _ in range(input_ids.shape[1])], dtype=torch.int32, device=self.device
        )
        for pool, (dense_keys, dense_values, _) in zip(self.layer_pools, result.past_key_values, strict=True):
            keys = dense_keys[0].transpose(0, 1).contiguous()
            values = dense_values[0].transpose(0, 1).contiguous()
            self.bridge.write_kv(keys, values, slots, pool)
        return result.logits[:, -1]

    def _decode_layout(self, requests, slots: list[int], lengths: list[int]) -> tuple[torch.Tensor | None, int]:
        max_length = max(lengths)
        table_width = (max_length + self.page_size - 1) // self.page_size
        block_tables = [request.block_table() for request in requests]
        for blocks in block_tables:
            blocks.extend([-1] * (table_width - len(blocks)))
        return torch.tensor(block_tables, dtype=torch.int32, device=self.device), max_length

    def decode(self, tokens: torch.Tensor, requests) -> tuple[torch.Tensor, int]:
        slots = [request.append_token() for request in requests]
        lengths = [request.sequence_length() for request in requests]
        block_tables, sequence_capacity = self._decode_layout(requests, slots, lengths)
        step = DecodeStep(
            bridge=self.bridge,
            layer_pools=self.layer_pools,
            slots=torch.tensor(slots, dtype=torch.int32, device=self.device),
            lengths=torch.tensor(lengths, dtype=torch.int32, device=self.device),
            block_tables=block_tables,
            sequence_capacity=sequence_capacity,
        )
        self._set_backend(DECODE_BACKEND)
        # The new slot is part of the context, so its absolute position is length minus one.
        positions = (step.lengths.to(torch.long) - 1).unsqueeze(1)
        result = self.model(
            input_ids=tokens, position_ids=positions, use_cache=False, logits_to_keep=1, decode_step=step
        )
        if step.layer_calls != len(self.layer_pools) or result.past_key_values is not None:
            raise RuntimeError("Decode did not use project attention and its KV pools in every layer")
        return result.logits[:, -1], step.layer_calls


class ContiguousQwen(PagedQwen):
    """Use one fixed contiguous KV reservation per row for the lifetime of a cohort."""

    def __init__(self, model, bridge: CudaDecodeBridge, reservation_count: int, reservation_tokens: int, device: torch.device):
        super().__init__(model, bridge, reservation_count, reservation_tokens, device)

    def _decode_layout(self, requests, slots: list[int], lengths: list[int]) -> tuple[torch.Tensor | None, int]:
        stride = self.page_size
        for row, (slot, length) in enumerate(zip(slots, lengths, strict=True)):
            if length > stride or slot != row * stride + length - 1:
                raise ValueError("Contiguous decode requires one fixed reservation per request in row order")
        return None, stride


def stop_token_ids(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    return {eos} if isinstance(eos, int) else set(eos or ())


def reference_logits(model, input_ids: torch.Tensor, max_new_tokens: int, stop_tokens: set[int]) -> list[torch.Tensor]:
    """Finish the stock run before acquiring the paged pools so its dense KV is released."""
    model.set_attn_implementation("eager")
    result = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    logits = [result.logits[:, -1]]
    for _ in range(1, max_new_tokens):
        token = logits[-1].argmax(dim=-1, keepdim=True)
        if token.item() in stop_tokens:
            break
        result = model(input_ids=token, past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1)
        logits.append(result.logits[:, -1])
    return logits


def verify_token(logits, token_id: int, expected, token_index: int) -> float:
    torch.testing.assert_close(
        logits, expected, atol=LOGIT_ABSOLUTE_TOLERANCE, rtol=LOGIT_RELATIVE_TOLERANCE,
        msg=lambda details: f"Logits differ at generated token {token_index + 1}\n{details}",
    )
    expected_id = expected.argmax(dim=-1).item()
    if token_id != expected_id:
        raise RuntimeError(f"Token {token_index + 1} is {token_id}, expected {expected_id}")
    return (logits - expected).abs().max().item()
