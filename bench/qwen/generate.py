"""Stream a Qwen continuation using the project's CUDA kernels for decode attention."""

import argparse
import sys
from pathlib import Path

import torch
from transformers import TextStreamer

from capture import PROMPTS
from cuda_bridge import CudaDecodeBridge
from model import load_qwen
from paged_decode import PagedQwen, reference_logits, stop_token_ids, verify_token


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

    runner = PagedQwen(model, bridge, num_blocks, args.block_size, input_ids.device)
    with bridge.request(num_blocks, args.block_size) as request:
        logits = runner.prefill(input_ids, request)
        prefill_blocks = len(request.block_table())
        for index in range(args.max_new_tokens):
            token = logits.argmax(dim=-1, keepdim=True)
            cpu_token = token.cpu()
            token_id = cpu_token.item()
            if reference is not None:
                max_error = max(max_error, verify_token(logits, token_id, reference[index], index))
            streamer.put(cpu_token)
            if token_id in stop_tokens or index + 1 == args.max_new_tokens:
                break
            logits, launches = runner.decode(token, [request])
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
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.default_stream(device)), torch.inference_mode():
        model, tokenizer = load_qwen(args.model_dir, device)
        input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
        if input_ids.shape[1] == 0:
            parser.error("The prompt must contain at least one token")
        if input_ids.shape[1] + args.max_new_tokens - 1 > model.config.max_position_embeddings:
            parser.error("The prompt and requested decode exceed the model context length")
        generate(model, tokenizer, input_ids, bridge, args)


if __name__ == "__main__":
    main()
