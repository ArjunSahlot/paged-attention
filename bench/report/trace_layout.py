"""Replay page tables observed during churn in the CPU serving simulator."""

import argparse
import csv
import json
import random
import statistics
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from ..workloads.contract import validate_trace
from ..workloads.simulate import simulate
from .capacity import PAGE_SIZE, RESERVE_TOKENS, SEED, make_requests


DEFAULT_BUDGET_SLOTS = 3808
MIN_ACTIVE_REQUESTS = 8
MIN_PAGE_HANDOFFS = 8
SHUFFLE_SEED = 0
PAGED_LAYOUTS = ("trace", "ordered", "shuffled")
TRIALS_PER_LAYOUT = 7


@dataclass(frozen=True)
class RequestPages:
    request_id: str
    cached_tokens: int
    physical_pages: list[int]


@dataclass(frozen=True)
class Snapshot:
    tick: int
    requests: list[RequestPages]
    observed_page_handoffs: int
    reused_pages_currently_occupied: int

    @property
    def name(self):
        return f"tick-{self.tick}"


def select_snapshots(trace: dict, count: int) -> list[Snapshot]:
    last_owner: dict[int, str] = {}
    reused_pages: set[int] = set()
    handoffs = 0
    candidates = []
    for frame in trace["frames"]:
        active = [
            RequestPages(row["id"], row["cachedTokens"], row["blocks"])
            for row in frame["requests"]
            if row["state"] == "running"
        ]
        occupied = set()
        for request in active:
            for page in request.physical_pages:
                if page in last_owner and last_owner[page] != request.request_id:
                    handoffs += 1
                    reused_pages.add(page)
                last_owner[page] = request.request_id
                occupied.add(page)

        if (len(active) >= MIN_ACTIVE_REQUESTS and handoffs >= MIN_PAGE_HANDOFFS
                and len({request.cached_tokens for request in active}) > 1):
            candidates.append(Snapshot(frame["tick"], active, handoffs, len(reused_pages & occupied)))

    if len(candidates) < count:
        raise ValueError(f"Expected {count} mixed-length snapshots after page reuse, found {len(candidates)}")
    # Sample the middle of equal-sized rank intervals instead of choosing particular timings.
    return [candidates[(2 * index + 1) * len(candidates) // (2 * count)] for index in range(count)]


def locality(pages: list[int], requests: list[RequestPages]) -> dict:
    jumps = []
    offset = 0
    for request in requests:
        end = offset + len(request.physical_pages)
        jumps.extend(pages[index + 1] - pages[index] for index in range(offset, end - 1))
        offset = end
    return {
        "within_request_transitions": len(jumps),
        "forward_adjacent_fraction": sum(jump == 1 for jump in jumps) / len(jumps) if jumps else None,
        "mean_absolute_jump_pages": statistics.mean(map(abs, jumps)) if jumps else None,
    }


def describe_snapshot(snapshot: Snapshot) -> dict:
    trace_pages = [page for request in snapshot.requests for page in request.physical_pages]
    ordered = sorted(trace_pages)
    shuffled = ordered.copy()
    random.Random(SHUFFLE_SEED).shuffle(shuffled)
    layouts = {"trace": trace_pages, "ordered": ordered, "shuffled": shuffled}
    return {
        "case": snapshot.name,
        **asdict(snapshot),
        "layouts": {
            name: {"physical_pages": pages, **locality(pages, snapshot.requests)}
            for name, pages in layouts.items()
        },
    }


def benchmark_input(summary: dict) -> str:
    workload = summary["workload"]
    cases = summary["cases"]
    lines = [f"{workload['pageSize']} {workload['pageCount']} {len(cases)}"]
    for case in cases:
        lines.append(f"{case['case']} {len(case['requests'])}")
        lines.append(" ".join(str(request["cached_tokens"]) for request in case["requests"]))
        for layout in PAGED_LAYOUTS:
            lines.append(" ".join(map(str, case["layouts"][layout]["physical_pages"])))
    return "\n".join(lines) + "\n"


def write_measurements(binary: Path, inputs: str, cases: list[dict], output: Path):
    result = subprocess.run(
        [str(binary.resolve()), "--trace-layout"], input=inputs, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"bench_attention exited with code {result.returncode}")
    measurements = Counter((row["case"], row["layout"]) for row in csv.DictReader(result.stdout.splitlines()))
    expected = Counter({
        (case["case"], layout): TRIALS_PER_LAYOUT
        for case in cases
        for layout in (*PAGED_LAYOUTS, "contiguous")
    })
    if measurements != expected:
        raise ValueError("CUDA replay did not return the expected cases, layouts, and trial counts")
    output.write_text(result.stdout, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-binary", type=Path, default=Path("build/bench_memory"))
    parser.add_argument("--attention-binary", type=Path, default=Path("build/bench_attention"))
    parser.add_argument("--output-dir", type=Path, default=Path("build-report-followup"))
    parser.add_argument("--budget-slots", type=int, default=DEFAULT_BUDGET_SLOTS)
    parser.add_argument("--snapshot-count", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true", help="save allocator replay inputs without running CUDA")
    args = parser.parse_args()
    if args.budget_slots < RESERVE_TOKENS or args.budget_slots % PAGE_SIZE:
        parser.error(f"--budget-slots must be a multiple of {PAGE_SIZE} and at least {RESERVE_TOKENS}")
    if args.snapshot_count < 1:
        parser.error("--snapshot-count must be positive")

    workload = {
        "version": 1,
        "id": "allocator-trace-layout",
        "title": "Mixed-length arrivals under a constrained paged cache",
        "pageSize": PAGE_SIZE,
        "pageCount": args.budget_slots // PAGE_SIZE,
        "reserveTokens": RESERVE_TOKENS,
        "requests": make_requests()["mixed"],
    }
    try:
        trace = simulate(workload, args.memory_binary, "paged")
        validate_trace(trace)
        if trace["status"] != "completed":
            raise ValueError(trace["detail"])
        cases = [describe_snapshot(snapshot) for snapshot in select_snapshots(trace, args.snapshot_count)]
        summary = {
            "experiment": "Paged CUDA replay of allocator layouts after page reuse",
            "workload": workload,
            "workload_seed": SEED,
            "selection": "Midpoints of equal rank intervals among eligible post-tick snapshots",
            "minimum_active_requests": MIN_ACTIVE_REQUESTS,
            "minimum_observed_page_handoffs": MIN_PAGE_HANDOFFS,
            "shuffle_seed": SHUFFLE_SEED,
            "page_handoff_definition": "A physical page is observed under a different request than its previous observed owner",
            "paged_controls": "Globally sorted and seeded shuffled copies of the exact occupied page IDs in each snapshot",
            "cases": cases,
        }
        inputs = benchmark_input(summary)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "trace-layout-input.txt").write_text(inputs, encoding="utf-8")
        (args.output_dir / "trace-layout-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if not args.prepare_only:
            write_measurements(args.attention_binary, inputs, cases, args.output_dir / "trace-layout.csv")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
