"""Compare the CUDA attention kernels on the final query of fixed Qwen prompts."""

import argparse
import hashlib
import json
import platform
import statistics
from pathlib import Path

import torch
import transformers
from torch.nn.utils.rnn import pad_sequence

from capture import PromptAttention, capture_prompts
from cuda_bridge import CudaReplayBridge, ReplayCache
from model import MODEL_ID, MODEL_REVISION


WARMUP_LAUNCHES = 30
ABSOLUTE_TOLERANCE = 2e-5
RELATIVE_TOLERANCE = 2e-4


def contiguous_cache(prompts: list[PromptAttention]) -> ReplayCache:
    return ReplayCache(
        keys=pad_sequence([prompt.keys for prompt in prompts], batch_first=True, padding_value=float("nan")),
        values=pad_sequence([prompt.values for prompt in prompts], batch_first=True, padding_value=float("nan")),
    )


def paged_cache(prompts: list[PromptAttention], block_size: int, bridge: CudaReplayBridge) -> ReplayCache:
    device = prompts[0].keys.device
    batch_size = len(prompts)
    blocks_per_prompt = [(len(prompt.keys) + block_size - 1) // block_size for prompt in prompts]
    table_width = max(blocks_per_prompt)
    block_tables = torch.full((batch_size, table_width), -1, dtype=torch.int32, device=device)
    slots = []
    for request_index, (prompt, block_count) in enumerate(zip(prompts, blocks_per_prompt, strict=True)):
        # Interleave requests so advancing one logical page skips physical pages.
        pages = torch.arange(block_count, dtype=torch.int32, device=device) * batch_size + request_index
        block_tables[request_index, :block_count] = pages
        positions = torch.arange(len(prompt.keys), dtype=torch.int32, device=device)
        slots.append(pages[positions // block_size] * block_size + positions % block_size)

    pool_shape = (batch_size * table_width * block_size, *prompts[0].keys.shape[1:])
    key_pool = prompts[0].keys.new_full(pool_shape, float("nan"))
    cache = ReplayCache(
        keys=key_pool,
        values=torch.full_like(key_pool, float("nan")),
        block_tables=block_tables,
        block_size=block_size,
    )
    bridge.write_kv(
        torch.cat([prompt.keys for prompt in prompts]),
        torch.cat([prompt.values for prompt in prompts]),
        torch.cat(slots),
        cache,
    )
    return cache


def benchmark_attention(
    prompts: list[PromptAttention], bridge: CudaReplayBridge, *, block_size: int, trials: int, launches: int
) -> dict:
    queries = torch.stack([prompt.query for prompt in prompts])
    reference = torch.stack([prompt.reference for prompt in prompts])
    sequence_lengths = [len(prompt.keys) for prompt in prompts]
    lengths = torch.tensor(sequence_lengths, dtype=torch.int32, device=queries.device)
    max_length = max(sequence_lengths)
    output = torch.empty_like(reference)
    caches = {
        "contiguous": contiguous_cache(prompts),
        "paged": paged_cache(prompts, block_size, bridge),
    }

    errors = {}
    for name, cache in caches.items():
        output.fill_(float("nan"))
        bridge.attention(queries, lengths, cache, output, max_sequence_length=max_length)
        torch.testing.assert_close(
            output, reference, atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE,
            msg=lambda details: f"{name} attention failed against Transformers\n{details}",
        )
        errors[name] = (output - reference).abs().max().item()
        bridge.attention(queries, lengths, cache, output, max_sequence_length=max_length, launches=WARMUP_LAUNCHES)

    samples = {name: [] for name in caches}
    for _ in range(trials):
        for name, cache in caches.items():
            elapsed_ms = bridge.attention(
                queries, lengths, cache, output, max_sequence_length=max_length, launches=launches
            )
            samples[name].append(elapsed_ms * 1000)

    return {
        "sequence_lengths": sequence_lengths,
        "num_heads": queries.shape[1],
        "head_dim": queries.shape[2],
        "kernels": {
            name: {
                "max_absolute_error": errors[name],
                "median_us_per_launch": statistics.median(samples[name]),
                "trial_us_per_launch": samples[name],
            }
            for name in caches
        },
    }


def positive_int(value: str) -> int:
    number = int(value)
    if not 0 < number <= 2**31 - 1:
        raise argparse.ArgumentTypeError("expected a positive 32-bit integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libqwen_replay.so"), help="CMake-built CUDA bridge")
    parser.add_argument("--model-dir", type=Path, help="local directory containing the model and tokenizer snapshot")
    parser.add_argument("--layer", type=int, default=5, help="zero-based layer index (default: 5)")
    parser.add_argument("--block-size", type=positive_int, default=16, help="tokens per physical page (default: 16)")
    parser.add_argument("--trials", type=positive_int, default=5, help="timed trials per kernel (default: 5)")
    parser.add_argument("--launches", type=positive_int, default=500, help="launches per trial (default: 500)")
    args = parser.parse_args()

    if not args.library.is_file():
        parser.error(f"CUDA bridge not found at {args.library}. Build the qwen_replay CMake target.")
    if args.model_dir is not None and not args.model_dir.is_dir():
        parser.error(f"Model directory not found at {args.model_dir}")
    if not torch.cuda.is_available():
        parser.error("PyTorch must have access to an NVIDIA CUDA device")

    library_path = args.library.resolve()
    with library_path.open("rb") as library_file:
        library_sha256 = hashlib.file_digest(library_file, "sha256").hexdigest()
    bridge = CudaReplayBridge(library_path)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.default_stream(device)), torch.inference_mode():
        prompts = capture_prompts(args.model_dir, args.layer, device)
        results = benchmark_attention(
            prompts, bridge, block_size=args.block_size, trials=args.trials, launches=args.launches
        )

    model = {"repository": MODEL_ID, "revision": MODEL_REVISION}
    if args.model_dir is not None:
        model = {"local_path": str(args.model_dir.resolve())}

    report = {
        "benchmark": "qwen_attention_replay",
        "model": model,
        "cuda_bridge": {"path": str(library_path), "sha256": library_sha256},
        "layer": args.layer,
        "dtype": "float32",
        "block_size": args.block_size,
        "warmup_launches": WARMUP_LAUNCHES,
        "launches_per_trial": args.launches,
        "absolute_tolerance": ABSOLUTE_TOLERANCE,
        "relative_tolerance": RELATIVE_TOLERANCE,
        "environment": {
            "device": torch.cuda.get_device_name(device),
            "compute_capability": torch.cuda.get_device_capability(device),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "pytorch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
        },
        **results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
