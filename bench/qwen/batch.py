"""Run a JSON workload with batched Qwen decode and export a cache trace."""

import argparse
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..workloads.contract import load_workload, write_trace
from .cuda_bridge import CudaDecodeBridge, DecodeRequest
from .model import MODEL_ID, MODEL_REVISION, load_qwen
from .paged_decode import PagedQwen, reference_logits, stop_token_ids, verify_token


@dataclass
class Request:
    spec: dict
    input_ids: torch.Tensor
    reference: list[torch.Tensor] | None
    generated: list[int] = field(default_factory=list)
    text: str = ""
    state: str = "queued"
    cache_request: DecodeRequest | None = None
    arrived_ms: float = 0.0
    first_token_ms: float | None = None

    @property
    def id(self) -> str:
        return self.spec["id"]

    @property
    def cache(self) -> DecodeRequest:
        if self.cache_request is None:
            raise RuntimeError(f"{self.id} has no active KV cache")
        return self.cache_request

    def emit(self, logits, token_id: int, emitted_ms: float, tokenizer, stop_tokens: set[int]) -> float:
        if self.first_token_ms is None:
            self.first_token_ms = emitted_ms - self.arrived_ms
        index = len(self.generated)
        error = verify_token(logits, token_id, self.reference[index], index) if self.reference is not None else 0.0
        self.generated.append(token_id)
        self.text = tokenizer.decode(self.generated, skip_special_tokens=True)
        if token_id in stop_tokens or len(self.generated) == self.spec["maxNewTokens"]:
            self.cache.free()
            self.cache_request = None
            self.state = "finished"
            self.reference = None
        return error

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "state": self.state,
            "cachedTokens": self.cache_request.sequence_length() if self.cache_request else 0,
            "generatedTokens": len(self.generated),
            "text": self.text,
            "blocks": self.cache_request.block_table() if self.cache_request else [],
            "firstTokenMs": self.first_token_ms,
        }


def prepare_requests(workload, model, tokenizer, device, verify, stop_tokens) -> deque[Request]:
    requests = []
    for spec in sorted(workload["requests"], key=lambda spec: spec["arrivalTick"]):
        input_ids = tokenizer(spec["prompt"], return_tensors="pt").input_ids.to(device)
        prompt_length = input_ids.shape[1]
        if prompt_length != spec["promptTokens"]:
            raise ValueError(f"{spec['id']} has {prompt_length} prompt tokens, expected {spec['promptTokens']}")
        if prompt_length + spec["maxNewTokens"] - 1 > model.config.max_position_embeddings:
            raise ValueError(f"{spec['id']} exceeds the Qwen context length")
        reference = reference_logits(model, input_ids, spec["maxNewTokens"], stop_tokens) if verify else None
        requests.append(Request(spec, input_ids, reference))
    return deque(requests)


def replay_workload(workload, model, tokenizer, bridge, device, verify: bool, model_name: str) -> dict:
    stop_tokens = stop_token_ids(model)
    future = prepare_requests(workload, model, tokenizer, device, verify, stop_tokens)
    queued: deque[Request] = deque()
    arrived = []
    frames = []
    page_size, page_count = workload["pageSize"], workload["pageCount"]
    runner = PagedQwen(model, bridge, page_count, page_size, device)
    start = time.perf_counter()

    def elapsed_ms():
        return (time.perf_counter() - start) * 1000

    def record(tick, batch):
        frames.append({
            "tick": tick,
            "elapsedMs": elapsed_ms(),
            "batch": [request.id for request in batch],
            "requests": [request.snapshot() for request in arrived],
        })

    tick = 0
    failure = None
    launches = 0
    max_batch = 0
    max_error = 0.0
    with bridge.manager(page_count, page_size) as manager:
        while future or any(request.state != "finished" for request in arrived):
            batch = [request for request in arrived if request.state == "running"]
            if not batch and not queued:
                tick = max(tick, future[0].spec["arrivalTick"])
            while future and future[0].spec["arrivalTick"] == tick:
                request = future.popleft()
                request.arrived_ms = elapsed_ms()
                queued.append(request)
                arrived.append(request)

            # Check capacity for the whole decode batch before advancing any request.
            pages_for_decode = sum(request.cache.sequence_length() % page_size == 0 for request in batch)
            free_pages = manager.free_blocks()
            if pages_for_decode > free_pages:
                failure = f"Decode batch cannot fit at tick {tick}. Required free pages {pages_for_decode}, available {free_pages}."
                record(tick, [])
                break

            admitted = False
            while queued:
                request = queued[0]
                prompt_pages = (request.spec["promptTokens"] + page_size - 1) // page_size
                if prompt_pages > manager.free_blocks() - pages_for_decode:
                    break
                queued.popleft()
                request.cache_request = manager.add_request()
                request.state = "running"
                logits = runner.prefill(request.input_ids, request.cache)
                token_id = logits.argmax(dim=-1).item()
                max_error = max(max_error, request.emit(logits, token_id, elapsed_ms(), tokenizer, stop_tokens))
                admitted = True

            if batch:
                tokens = torch.tensor([[request.generated[-1]] for request in batch], device=device)
                logits, layer_calls = runner.decode(tokens, [request.cache for request in batch])
                token_ids = logits.argmax(dim=-1).tolist()
                emitted_ms = elapsed_ms()
                for row, (request, token_id) in enumerate(zip(batch, token_ids, strict=True)):
                    error = request.emit(logits[row:row + 1], token_id, emitted_ms, tokenizer, stop_tokens)
                    max_error = max(max_error, error)
                launches += layer_calls
                max_batch = max(max_batch, len(batch))
            record(tick, batch)
            if queued and not batch and not admitted:
                failure = f"Request {queued[0].id} cannot fit its prompt in the configured KV pool."
                break
            tick += 1

    print(f"Qwen decode reached batch size {max_batch} and launched {launches} paged attention kernels.", file=sys.stderr)
    if verify:
        print(f"Verified emitted tokens against stock Transformers. Max absolute logit error {max_error:.6g}.", file=sys.stderr)
    trace = {
        "version": 1, "workload": workload, "source": "measured", "policy": "paged", "model": model_name,
        "status": "completed" if failure is None else "capacity-exhausted", "frames": frames,
    }
    if failure is not None:
        trace["detail"] = failure
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path, help="versioned workload JSON")
    parser.add_argument("--library", type=Path, default=Path("build/libqwen_replay.so"))
    parser.add_argument("--model-dir", type=Path, help="local model and tokenizer snapshot")
    parser.add_argument("--output", type=Path, help="write the trace to a file instead of stdout")
    parser.add_argument("--verify", action="store_true", help="compare each sampled token and all logits to stock Qwen")
    args = parser.parse_args()

    if not args.library.is_file():
        parser.error(f"CUDA bridge not found at {args.library}. Build the qwen_replay CMake target.")
    if args.model_dir is not None and not args.model_dir.is_dir():
        parser.error(f"Model directory not found at {args.model_dir}")
    if not torch.cuda.is_available():
        parser.error("PyTorch must have access to an NVIDIA CUDA device")

    try:
        workload = load_workload(args.workload)
        device = torch.device("cuda:0")
        bridge = CudaDecodeBridge(args.library)
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        model_name = f"{MODEL_ID}@{MODEL_REVISION}" if args.model_dir is None else args.model_dir.name
        with torch.cuda.device(device), torch.cuda.stream(torch.cuda.default_stream(device)), torch.inference_mode():
            model, tokenizer = load_qwen(args.model_dir, device)
            trace = replay_workload(workload, model, tokenizer, bridge, device, args.verify, model_name)
        write_trace(trace, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if trace["status"] != "completed":
        print(trace["detail"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
