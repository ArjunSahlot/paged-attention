"""Measure fixed-concurrency cohorts using the live paged Qwen decoder."""

import argparse
import csv
import json
import math
import statistics
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import transformers

from ..qwen.cuda_bridge import CudaDecodeBridge
from ..qwen.model import MODEL_ID, MODEL_REVISION, load_qwen
from ..qwen.paged_decode import PagedQwen


PROMPT = (
    "A city can learn a lot from its river. In the spring, high water reaches the old stone steps "
    "and covers the footpath near the bridge. By late summer, the water recedes until the rocks are "
    "visible again. The park ranger keeps a handwritten record of the water level each morning."
)


@dataclass(frozen=True)
class CohortTiming:
    concurrency: int
    trial: int
    elapsed_ms: float
    ttft_ms: list[float]
    itl_ms: list[list[float]]


def emitted_tokens(logits: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, int]:
    if logits.ndim != 2 or logits.shape[0] != batch_size:
        raise RuntimeError(f"Expected one next-token prediction per active request, got {tuple(logits.shape)}")
    tokens = logits.argmax(dim=-1, keepdim=True)
    # Emission is timed when the token IDs have reached the host, after queued GPU work.
    tokens.cpu()
    return tokens, time.perf_counter_ns()


def measure_cohort(
    runner: PagedQwen,
    input_ids: torch.Tensor,
    concurrency: int,
    output_length: int,
    page_count: int,
    trial: int,
) -> CohortTiming:
    with runner.bridge.manager(page_count, runner.page_size) as manager:
        torch.cuda.synchronize(runner.device)
        start = time.perf_counter_ns()
        requests = []
        first_tokens = []
        first_token_ns = []
        for _ in range(concurrency):
            request = manager.add_request()
            token, emitted_ns = emitted_tokens(runner.prefill(input_ids, request), 1)
            requests.append(request)
            first_tokens.append(token)
            first_token_ns.append(emitted_ns)

        tokens = torch.cat(first_tokens)
        decode_token_ns = []
        # Keep every row active for the same number of generated tokens, even after EOS.
        for _ in range(1, output_length):
            logits, _ = runner.decode(tokens, requests)
            tokens, emitted_ns = emitted_tokens(logits, concurrency)
            decode_token_ns.append(emitted_ns)

    ttft = [(first - start) / 1_000_000 for first in first_token_ns]
    itl = [
        [
            (current - previous) / 1_000_000
            for previous, current in zip([first, *decode_token_ns[:-1]], decode_token_ns, strict=True)
        ]
        for first in first_token_ns
    ]
    return CohortTiming(concurrency, trial, (decode_token_ns[-1] - start) / 1_000_000, ttft, itl)


def percentile95(samples: list[float]) -> float:
    return sorted(samples)[math.ceil(0.95 * len(samples)) - 1]


def summarize(timing: CohortTiming, prompt_length: int, output_length: int) -> dict:
    output_tokens = timing.concurrency * output_length
    gaps = [gap for request_gaps in timing.itl_ms for gap in request_gaps]
    return {
        "concurrency": timing.concurrency,
        "trial": timing.trial,
        "prompt_tokens": prompt_length,
        "output_tokens": output_tokens,
        "output_tokens_per_request": output_length,
        "requests": timing.concurrency,
        "elapsed_ms": timing.elapsed_ms,
        "output_tokens_per_s": output_tokens * 1000 / timing.elapsed_ms,
        "p50_ttft_ms": statistics.median(timing.ttft_ms),
        "p95_ttft_ms": percentile95(timing.ttft_ms),
        "p50_itl_ms": statistics.median(gaps),
        "p95_itl_ms": percentile95(gaps),
    }


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libqwen_replay.so"))
    parser.add_argument("--model-dir", type=Path, help="local Qwen model and tokenizer snapshot")
    parser.add_argument("--output", type=Path, help="summary CSV (defaults to stdout)")
    parser.add_argument("--samples", type=Path, help="raw per-request latency samples and settings as JSON")
    parser.add_argument("--concurrency", type=positive_int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--trials", type=positive_int, default=7)
    parser.add_argument("--output-tokens", type=positive_int, default=32, help="generated tokens per request")
    parser.add_argument("--page-size", type=positive_int, default=16)
    args = parser.parse_args()
    if args.output_tokens < 2:
        parser.error("--output-tokens needs at least two tokens to measure inter-token latency")
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("--concurrency needs distinct values")
    if args.output and args.samples and args.output.resolve() == args.samples.resolve():
        parser.error("--output and --samples must be different files")
    if not torch.cuda.is_available():
        parser.error("PyTorch must have access to an NVIDIA CUDA device")

    device = torch.device("cuda:0")
    bridge = CudaDecodeBridge(args.library)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    trials = []
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.default_stream(device)), torch.inference_mode():
        model, tokenizer = load_qwen(args.model_dir, device)
        input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to(device)
        prompt_length = input_ids.shape[1]
        context_length = prompt_length + args.output_tokens - 1
        if prompt_length == 0 or context_length > model.config.max_position_embeddings:
            parser.error("The prompt and output-token budget must fit in the model context")
        pages_per_request = (context_length + args.page_size - 1) // args.page_size
        page_count = max(args.concurrency) * pages_per_request
        if page_count * args.page_size >= 2**31:
            parser.error("The cache pool must fit in the BlockManager's int32 slot range")
        runner = PagedQwen(model, bridge, page_count, args.page_size, device)
        for concurrency in args.concurrency:
            measure_cohort(runner, input_ids, concurrency, args.output_tokens, page_count, trial=0)
        for trial in range(1, args.trials + 1):
            # Rotate the order to spread elapsed-run effects across concurrency settings.
            offset = (trial - 1) % len(args.concurrency)
            for concurrency in args.concurrency[offset:] + args.concurrency[:offset]:
                trials.append(measure_cohort(runner, input_ids, concurrency, args.output_tokens, page_count, trial))

    trials.sort(key=lambda timing: (timing.concurrency, timing.trial))
    summaries = [summarize(timing, prompt_length, args.output_tokens) for timing in trials]
    with args.output.open("w", encoding="utf-8", newline="") if args.output else nullcontext(sys.stdout) as output:
        writer = csv.DictWriter(output, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    if args.samples:
        payload = {
            "metadata": {
                "model": args.model_dir.name if args.model_dir else f"{MODEL_ID}@{MODEL_REVISION}",
                "gpu": torch.cuda.get_device_name(device),
                "torch": str(torch.__version__),
                "transformers": transformers.__version__,
                "cuda": torch.version.cuda,
                "dtype": "float32",
                "page_size": args.page_size,
                "page_count": page_count,
                "prompt_tokens_per_request": prompt_length,
                "output_tokens_per_request": args.output_tokens,
                "warmup_cohorts_per_setting": 1,
                "prefill": "individual eager prefill followed by batched paged decode",
                "stop_on_eos": False,
                "timing": "host monotonic clock after copying sampled token IDs to CPU",
                "percentiles": {"p50": "median", "p95": "nearest rank"},
            },
            "trials": [asdict(timing) for timing in trials],
        }
        args.samples.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
