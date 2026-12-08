"""Compare live contiguous and paged Qwen decode at matched batch sizes and KV budgets."""

import argparse
import csv
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import transformers

from ..qwen.cuda_bridge import CudaDecodeBridge
from ..qwen.model import MODEL_ID, MODEL_REVISION, load_qwen
from ..qwen.paged_decode import ContiguousQwen, PagedQwen, reference_logits, verify_token
from .qwen_scaling import PROMPT, percentile95, positive_int


PROMPT_LENGTHS = (64, 128, 256, 512)
OUTPUT_TOKENS = 32
PAGE_SIZE = 16
CACHE_SLOTS = 4_352
FIXED_BATCH = 8
BACKLOG_REQUESTS = 32


@dataclass(frozen=True)
class Layout:
    name: str
    runner: type[PagedQwen]
    block_size: int

    @property
    def block_count(self) -> int:
        return CACHE_SLOTS // self.block_size

    def slots_per_request(self, prompt_length: int) -> int:
        # The last emitted token does not get fed back into the cache.
        cache_length = prompt_length + OUTPUT_TOKENS - 1
        return (cache_length + self.block_size - 1) // self.block_size * self.block_size


def fifo_cohorts(prompts: list[torch.Tensor], layout: Layout) -> list[list[torch.Tensor]]:
    """Group the same FIFO backlog into complete, non-overlapping cohorts."""
    cohorts = []
    cohort = []
    occupied_slots = 0
    for prompt in prompts:
        slots = layout.slots_per_request(prompt.shape[1])
        if slots > CACHE_SLOTS:
            raise ValueError(f"A request needs {slots} slots but the pool holds {CACHE_SLOTS}")
        if occupied_slots + slots > CACHE_SLOTS:
            cohorts.append(cohort)
            cohort = []
            occupied_slots = 0
        cohort.append(prompt)
        occupied_slots += slots
    if cohort:
        cohorts.append(cohort)
    return cohorts


@dataclass
class Sample:
    elapsed_ms: float
    decode_ms: float
    ttft_ms: list[float]
    itl_ms: list[float]
    token_ids: list[list[int]]
    max_logit_error: float


def emit(
    logits: torch.Tensor,
    histories: list[list[int]],
    references: list[list[torch.Tensor]] | None,
) -> tuple[torch.Tensor, int, float]:
    tokens = logits.argmax(dim=-1, keepdim=True)
    host_tokens = tokens.cpu()
    emitted_ns = time.perf_counter_ns()
    error = 0.0
    for row, (history, token) in enumerate(zip(histories, host_tokens.flatten().tolist(), strict=True)):
        if references is not None:
            position = len(history)
            error = max(error, verify_token(logits[row : row + 1], token, references[row][position], position))
        history.append(token)
    return tokens, emitted_ns, error


def measure(
    runner: PagedQwen,
    layout: Layout,
    cohorts: list[list[torch.Tensor]],
    references: list[list[torch.Tensor]] | None = None,
) -> Sample:
    ttft_ms = []
    itl_ms = []
    all_histories = []
    decode_ns = 0
    max_error = 0.0
    torch.cuda.synchronize(runner.device)
    start_ns = time.perf_counter_ns()

    for cohort in cohorts:
        histories = [[] for _ in cohort]
        start_row = len(all_histories)
        expected = None if references is None else references[start_row : start_row + len(cohort)]
        with runner.bridge.manager(layout.block_count, layout.block_size) as manager:
            requests = []
            first_ids = []
            previous_ns = []
            for row, prompt in enumerate(cohort):
                request = manager.add_request()
                logits = runner.prefill(prompt, request)
                row_reference = None if expected is None else [expected[row]]
                tokens, emitted_ns, error = emit(logits, [histories[row]], row_reference)
                max_error = max(max_error, error)
                requests.append(request)
                first_ids.append(tokens)
                previous_ns.append(emitted_ns)
                ttft_ms.append((emitted_ns - start_ns) / 1_000_000)

            tokens = torch.cat(first_ids)
            decode_start_ns = time.perf_counter_ns()
            for _ in range(1, OUTPUT_TOKENS):
                logits, _ = runner.decode(tokens, requests)
                tokens, emitted_ns, error = emit(logits, histories, expected)
                max_error = max(max_error, error)
                itl_ms.extend((emitted_ns - previous) / 1_000_000 for previous in previous_ns)
                previous_ns = [emitted_ns] * len(requests)
            decode_ns += emitted_ns - decode_start_ns
        all_histories.extend(histories)

    return Sample((emitted_ns - start_ns) / 1_000_000, decode_ns / 1_000_000, ttft_ms, itl_ms, all_histories, max_error)


def summarize(experiment: str, layout: Layout, trial: int, cohorts: list[list[torch.Tensor]], sample: Sample) -> dict:
    sizes = [len(cohort) for cohort in cohorts]
    requests = sum(sizes)
    output_tokens = requests * OUTPUT_TOKENS
    if [len(tokens) for tokens in sample.token_ids] != [OUTPUT_TOKENS] * requests:
        raise RuntimeError("A measured request emitted the wrong number of tokens")
    return {
        "experiment": experiment,
        "layout": layout.name,
        "trial": trial,
        "requests": requests,
        "cache_slots": CACHE_SLOTS,
        "peak_batch": max(sizes),
        "cohort_sizes": " ".join(map(str, sizes)),
        "output_tokens": output_tokens,
        "elapsed_ms": sample.elapsed_ms,
        "decode_ms": sample.decode_ms,
        "output_tokens_per_s": output_tokens * 1000 / sample.elapsed_ms,
        "decode_tokens_per_s": (output_tokens - requests) * 1000 / sample.decode_ms,
        "p50_ttft_ms": statistics.median(sample.ttft_ms),
        "p95_ttft_ms": percentile95(sample.ttft_ms),
        "p50_itl_ms": statistics.median(sample.itl_ms),
        "p95_itl_ms": percentile95(sample.itl_ms),
    }


def run(model, tokenizer, bridge: CudaDecodeBridge, device: torch.device, trials: int):
    seed = tokenizer(PROMPT, return_tensors="pt").input_ids.to(device)
    copies = (max(PROMPT_LENGTHS) + seed.shape[1] - 1) // seed.shape[1]
    repeated = seed.repeat(1, copies)
    prompt_types = [repeated[:, :length].contiguous() for length in PROMPT_LENGTHS]
    prompts = [prompt_types[index % len(prompt_types)] for index in range(BACKLOG_REQUESTS)]
    fixed = prompts[:FIXED_BATCH]

    max_cached_tokens = max(PROMPT_LENGTHS) + OUTPUT_TOKENS - 1
    reservation = (max_cached_tokens + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE
    layouts = (Layout("contiguous", ContiguousQwen, reservation), Layout("paged", PagedQwen, PAGE_SIZE))
    if any(layout.block_count * layout.block_size != CACHE_SLOTS for layout in layouts):
        raise RuntimeError("The two layouts must allocate the same number of KV slots")

    scenarios = {
        "fixed-batch": {layout.name: [fixed] for layout in layouts},
        "equal-budget": {layout.name: fifo_cohorts(prompts, layout) for layout in layouts},
    }
    reference_by_length = {prompt.shape[1]: reference_logits(model, prompt, OUTPUT_TOKENS, set()) for prompt in prompt_types}
    references = [reference_by_length[prompt.shape[1]] for prompt in fixed]
    expected_ids = {}
    max_logit_error = {}
    rows = []
    latency_samples = []

    for trial in range(trials + 1):
        order = layouts if trial % 2 == 0 else layouts[::-1]
        for layout in order:
            # Allocate one backend's full pool at a time, outside the measured interval.
            runner = layout.runner(model, bridge, layout.block_count, layout.block_size, device)
            for name, by_layout in scenarios.items():
                cohorts = by_layout[layout.name]
                checked = trial == 0 and name == "fixed-batch"
                sample = measure(runner, layout, cohorts, references if checked else None)
                if checked:
                    max_logit_error[layout.name] = sample.max_logit_error
                previous = expected_ids.setdefault(name, sample.token_ids)
                if previous != sample.token_ids:
                    raise RuntimeError(f"{name} emitted different token IDs in {layout.name} trial {trial}")
                if trial > 0:
                    rows.append(summarize(name, layout, trial, cohorts, sample))
                    latency_samples.append({
                        "experiment": name,
                        "layout": layout.name,
                        "trial": trial,
                        "ttft_ms": sample.ttft_ms,
                        "itl_ms": sample.itl_ms,
                    })
            del runner

    return rows, latency_samples, max_logit_error, reservation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libqwen_replay.so"))
    parser.add_argument("--model-dir", type=Path, help="local Qwen model and tokenizer snapshot")
    parser.add_argument("--output-dir", type=Path, default=Path("build-report-followup"))
    parser.add_argument("--trials", type=positive_int, default=7)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("PyTorch must have access to an NVIDIA CUDA device")

    device = torch.device("cuda:0")
    bridge = CudaDecodeBridge(args.library)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.default_stream(device)), torch.inference_mode():
        model, tokenizer = load_qwen(args.model_dir, device)
        rows, samples, errors, reservation = run(model, tokenizer, bridge, device, args.trials)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "qwen-compare.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "metadata": {
            "model": args.model_dir.name if args.model_dir else f"{MODEL_ID}@{MODEL_REVISION}",
            "gpu": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "dtype": "float32",
            "page_size": PAGE_SIZE,
            "contiguous_reservation_tokens": reservation,
            "cache_slots_per_layout": CACHE_SLOTS,
            "prompt_token_lengths": PROMPT_LENGTHS,
            "prompt_construction": "Repeat and truncate token IDs from the original 59-token Qwen benchmark prompt",
            "generated_tokens_per_request": OUTPUT_TOKENS,
            "stop_on_eos": False,
            "arrivals": "All requests arrive together at the start of timing",
            "admission": "FIFO cohorts fit their full token budgets and retain their cache slots until completion",
            "timing": "Host monotonic clock after token IDs are copied to the CPU. decode_ms sums decode phases only.",
            "parity": "Both fixed batches match stock Qwen logits within tolerance. Token IDs match across layouts and trials.",
            "max_abs_logit_error_vs_stock": errors,
        },
        "trials": samples,
    }
    samples_path = args.output_dir / "qwen-compare-samples.json"
    samples_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} measurements to {args.output_dir}")
    print(f"Maximum absolute logit error versus stock Qwen: contiguous {errors['contiguous']:.3g}, paged {errors['paged']:.3g}")


if __name__ == "__main__":
    main()
