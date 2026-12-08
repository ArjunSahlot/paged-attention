"""Stream a Qwen continuation using the project's CUDA kernels for decode attention."""

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from transformers import AttentionInterface, TextStreamer

from capture import PROMPTS
from cuda_bridge import CudaDecodeBridge, ReplayCache
from model import load_qwen


PAGED_BACKEND = "qwen_project_paged_decode"
LOGIT_ABSOLUTE_TOLERANCE = 2e-4
LOGIT_RELATIVE_TOLERANCE = 2e-4


@dataclass
class DecodeStep:
    bridge: CudaDecodeBridge
    layer_pools: list[ReplayCache]
    slot: torch.Tensor
    lengths: torch.Tensor
    block_table: torch.Tensor
    sequence_length: int
    layer_calls: int = 0


def paged_decode_attention(module, query, key, value, attention_mask, *, paged_step: DecodeStep, **kwargs):
    # This backend handles one unpadded token from one request. All cached tokens are visible to it.
    if query.shape[0] != 1 or query.shape[2] != 1 or attention_mask is not None:
        raise ValueError("Paged demo attention requires one unpadded decode token")
    if module.layer_idx != paged_step.layer_calls:
        raise RuntimeError(f"Unexpected attention dispatch for layer {module.layer_idx}")

    layer_cache = replace(paged_step.layer_pools[module.layer_idx], block_tables=paged_step.block_table)
    paged_step.bridge.write_kv(key[:, :, 0].contiguous(), value[:, :, 0].contiguous(), paged_step.slot, layer_cache)
    output = paged_step.bridge.decode(query[:, :, 0].contiguous(), paged_step.lengths, layer_cache, paged_step.sequence_length)
    paged_step.layer_calls += 1
    return output.unsqueeze(1), None


def stop_token_ids(model) -> set[int]:
    eos = model.generation_config.eos_token_id
    return {eos} if isinstance(eos, int) else set(eos or ())


def reference_logits(model, input_ids: torch.Tensor, max_new_tokens: int, stop_tokens: set[int]) -> list[torch.Tensor]:
    """Finish the stock run before acquiring the paged pools so its dense KV is released."""
    result = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    logits = [result.logits[:, -1]]
    for _ in range(1, max_new_tokens):
        token = logits[-1].argmax(dim=-1, keepdim=True)
        if token.item() in stop_tokens:
            break
        result = model(input_ids=token, past_key_values=result.past_key_values, use_cache=True, logits_to_keep=1)
        logits.append(result.logits[:, -1])
    return logits


def prefill(model, input_ids, request, bridge, num_slots: int, block_size: int):
    result = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    slots = torch.tensor(
        [request.append_token() for _ in range(input_ids.shape[1])], dtype=torch.int32, device=input_ids.device
    )
    layer_pools = []
    for dense_keys, dense_values, _ in result.past_key_values:
        keys = dense_keys[0].transpose(0, 1).contiguous()
        values = dense_values[0].transpose(0, 1).contiguous()
        pool_shape = (num_slots, *keys.shape[1:])
        layer_cache = ReplayCache(keys=keys.new_empty(pool_shape), values=values.new_empty(pool_shape), block_size=block_size)
        bridge.write_kv(keys, values, slots, layer_cache)
        layer_pools.append(layer_cache)
    return result.logits[:, -1], layer_pools


def decode_logits(model, token, request, bridge, layer_pools):
    slot = request.append_token()
    sequence_length = request.sequence_length()
    device = token.device
    step = DecodeStep(
        bridge=bridge,
        layer_pools=layer_pools,
        slot=torch.tensor([slot], dtype=torch.int32, device=device),
        lengths=torch.tensor([sequence_length], dtype=torch.int32, device=device),
        block_table=torch.tensor([request.block_table()], dtype=torch.int32, device=device),
        sequence_length=sequence_length,
    )
    # The paged cache includes the incoming token, whose RoPE position is the preceding length.
    position = torch.tensor([[sequence_length - 1]], dtype=torch.long, device=device)
    result = model(input_ids=token, position_ids=position, use_cache=False, logits_to_keep=1, paged_step=step)
    if step.layer_calls != len(layer_pools) or result.past_key_values is not None:
        raise RuntimeError("Decode did not use paged attention and its KV pools in every layer")
    return result.logits[:, -1], step.layer_calls


def verify_token(logits, token_id: int, expected, token_index: int) -> float:
    torch.testing.assert_close(
        logits, expected, atol=LOGIT_ABSOLUTE_TOLERANCE, rtol=LOGIT_RELATIVE_TOLERANCE,
        msg=lambda details: f"Logits differ at generated token {token_index + 1}\n{details}",
    )
    expected_id = expected.argmax(dim=-1).item()
    if token_id != expected_id:
        raise RuntimeError(f"Token {token_index + 1} is {token_id}, expected {expected_id}")
    return (logits - expected).abs().max().item()


def generate(model, tokenizer, input_ids, bridge, args):
    stop_tokens = stop_token_ids(model)
    reference = reference_logits(model, input_ids, args.max_new_tokens, stop_tokens) if args.verify else None
    prompt_length = input_ids.shape[1]
    capacity = prompt_length + args.max_new_tokens - 1
    num_blocks = (capacity + args.block_size - 1) // args.block_size
    streamer = TextStreamer(tokenizer, skip_special_tokens=True)
    max_error = 0.0
    decode_steps = 0
    paged_launches = 0

    with bridge.request(num_blocks, args.block_size) as request:
        logits, layer_pools = prefill(model, input_ids, request, bridge, num_blocks * args.block_size, args.block_size)
        prefill_blocks = len(request.block_table())
        model.set_attn_implementation(PAGED_BACKEND)
        for index in range(args.max_new_tokens):
            token = logits.argmax(dim=-1, keepdim=True)
            cpu_token = token.cpu()
            token_id = cpu_token.item()
            if reference is not None:
                max_error = max(max_error, verify_token(logits, token_id, reference[index], index))
            streamer.put(cpu_token)
            if token_id in stop_tokens or index + 1 == args.max_new_tokens:
                break
            logits, launches = decode_logits(model, token, request, bridge, layer_pools)
            decode_steps += 1
            paged_launches += launches
        final_blocks = len(request.block_table())

    streamer.end()
    print(
        f"Generated {index + 1} tokens from a {prompt_length}-token prompt. "
        f"Paged decode ran {decode_steps} steps and {paged_launches} attention launches. "
        f"KV pages grew from {prefill_blocks} to {final_blocks}.",
        file=sys.stderr,
    )
    if reference is not None:
        print(f"Stock Transformers matched every greedy token. Max absolute logit error {max_error:.6g}.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libqwen_replay.so"), help="CMake-built CUDA bridge")
    parser.add_argument("--model-dir", type=Path, help="local model and tokenizer snapshot")
    parser.add_argument("--prompt", default=PROMPTS[0], help="text to continue (default: first replay prompt)")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="greedy token limit (default: 32)")
    parser.add_argument("--block-size", type=int, default=16, help="tokens per page (default: 16)")
    parser.add_argument("--verify", action="store_true", help="compare logits and greedy tokens with stock Transformers")
    args = parser.parse_args()

    if not args.library.is_file():
        parser.error(f"CUDA bridge not found at {args.library}. Build the qwen_replay CMake target.")
    if args.model_dir is not None and not args.model_dir.is_dir():
        parser.error(f"Model directory not found at {args.model_dir}")
    if not args.prompt or not 0 < args.max_new_tokens < 2**31 or not 0 < args.block_size < 2**31:
        parser.error("Provide a nonempty prompt and positive 32-bit --max-new-tokens and --block-size")
    if not torch.cuda.is_available():
        parser.error("PyTorch must have access to an NVIDIA CUDA device")

    device = torch.device("cuda:0")
    bridge = CudaDecodeBridge(args.library)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    AttentionInterface.register(PAGED_BACKEND, paged_decode_attention)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.default_stream(device)), torch.inference_mode():
        model, tokenizer = load_qwen(args.model_dir, device)
        if any(layer_type != "full_attention" for layer_type in model.config.layer_types):
            parser.error("Paged generation requires full attention in every layer")
        input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
        if input_ids.shape[1] == 0:
            parser.error("The prompt must contain at least one token")
        if input_ids.shape[1] + args.max_new_tokens - 1 > model.config.max_position_embeddings:
            parser.error("The prompt and requested decode exceed the model context length")
        generate(model, tokenizer, input_ids, bridge, args)


if __name__ == "__main__":
    main()
