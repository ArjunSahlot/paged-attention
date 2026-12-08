"""Measure queue-free capacity and KV occupancy on matched simulated workloads."""

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from ..workloads.simulate import simulate


PAGE_SIZE = 16
REQUEST_COUNT = 64
REQUESTS_PER_BURST = 4
TICKS_PER_BURST = 8
OUTPUT_TOKENS = 32
MIXED_PROMPT_LENGTHS = (32, 96, 384, 512)
SEED = 759
POLICIES = ("paged", "reserve-max")
MAX_CACHED_TOKENS = max(MIXED_PROMPT_LENGTHS) + OUTPUT_TOKENS - 1
RESERVE_TOKENS = (MAX_CACHED_TOKENS + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE


@dataclass(frozen=True)
class CapacityPoint:
    workload: str
    policy: str
    page_size: int
    budget_slots: int
    mean_active: float
    peak_active: int
    queued_request_ticks: int
    mean_unused_reserved_slots: float
    elapsed_ticks: int
    mean_cached_slots: float
    max_completion_delay_ticks: int


def make_requests() -> dict[str, list[dict]]:
    mixed = list(MIXED_PROMPT_LENGTHS) * (REQUEST_COUNT // len(MIXED_PROMPT_LENGTHS))
    random.Random(SEED).shuffle(mixed)
    uniform = [sum(mixed) // len(mixed)] * REQUEST_COUNT
    return {
        name: [
            {
                "id": f"request-{index + 1}",
                "prompt": "Synthetic prompt token count",
                "promptTokens": length,
                "arrivalTick": index // REQUESTS_PER_BURST * TICKS_PER_BURST,
                "maxNewTokens": OUTPUT_TOKENS,
            }
            for index, length in enumerate(lengths)
        ]
        for name, lengths in (("uniform", uniform), ("mixed", mixed))
    }


def measure(
    name: str, requests: list[dict], policy: str, budget_slots: int, binary: Path, reserve_tokens: int = RESERVE_TOKENS
) -> CapacityPoint:
    workload = {
        "version": 1,
        "id": name,
        "title": f"{name.capitalize()} prompt lengths",
        "pageSize": PAGE_SIZE,
        "pageCount": budget_slots // PAGE_SIZE,
        "reserveTokens": reserve_tokens,
        "requests": requests,
    }
    trace = simulate(workload, binary, policy)
    if trace["status"] != "completed":
        raise RuntimeError(trace["detail"])

    # Simulator frames describe the state after completed requests give up their pages.
    active_request_ticks = 0
    peak_active = 0
    queued_request_ticks = 0
    cached_slot_ticks = 0
    unused_reserved_slot_ticks = 0
    completed_at = {}
    for frame in trace["frames"]:
        active = 0
        for row in frame["requests"]:
            if row["state"] == "running":
                active += 1
                cached = row["cachedTokens"]
                cached_slot_ticks += cached
                unused_reserved_slot_ticks += len(row["blocks"]) * PAGE_SIZE - cached
            elif row["state"] == "queued":
                queued_request_ticks += 1
            elif row["generatedTokens"] == OUTPUT_TOKENS:
                completed_at.setdefault(row["id"], frame["tick"])
        active_request_ticks += active
        peak_active = max(peak_active, active)

    if len(completed_at) != len(requests):
        raise RuntimeError(f"{name}/{policy} did not finish every request")
    max_delay = max(
        completed_at[request["id"]] - (request["arrivalTick"] + OUTPUT_TOKENS - 1) for request in requests
    )
    if max_delay < 0 or (queued_request_ticks == 0 and max_delay != 0):
        raise RuntimeError(f"{name}/{policy} had an inconsistent request timeline")

    # Unrecorded idle ticks count in the elapsed interval and contribute zero occupancy.
    elapsed_ticks = trace["frames"][-1]["tick"] + 1
    return CapacityPoint(
        workload=name,
        policy=policy,
        page_size=PAGE_SIZE,
        budget_slots=budget_slots,
        mean_active=active_request_ticks / elapsed_ticks,
        peak_active=peak_active,
        queued_request_ticks=queued_request_ticks,
        mean_unused_reserved_slots=unused_reserved_slot_ticks / elapsed_ticks,
        elapsed_ticks=elapsed_ticks,
        mean_cached_slots=cached_slot_ticks / elapsed_ticks,
        max_completion_delay_ticks=max_delay,
    )


def minimum_budget(queue_free, reserve_tokens: int = RESERVE_TOKENS) -> int:
    # A queue-free run follows the arrival schedule exactly. Increasing its budget keeps that same schedule.
    first_page = reserve_tokens // PAGE_SIZE
    last_page = first_page * REQUEST_COUNT
    while first_page < last_page:
        midpoint = (first_page + last_page) // 2
        if queue_free(midpoint * PAGE_SIZE):
            last_page = midpoint
        else:
            first_page = midpoint + 1
    return first_page * PAGE_SIZE


def run(binary: Path, output_dir: Path) -> None:
    workloads = make_requests()
    measurements = {}

    def evaluate(name, policy, budget):
        key = (name, policy, budget)
        if key not in measurements:
            measurements[key] = measure(name, workloads[name], policy, budget, binary)
        return measurements[key]

    thresholds = {name: {} for name in workloads}
    boundary_budgets = set()
    for name in workloads:
        for policy in POLICIES:
            budget = minimum_budget(lambda slots: evaluate(name, policy, slots).queued_request_ticks == 0)
            point = evaluate(name, policy, budget)
            preceding = evaluate(name, policy, budget - PAGE_SIZE) if budget > RESERVE_TOKENS else None
            if point.queued_request_ticks != 0 or (preceding and preceding.queued_request_ticks == 0):
                raise RuntimeError(f"{name}/{policy} did not bracket the queue-free threshold")
            thresholds[name][policy] = {
                "budget_slots": budget,
                "budget_pages": budget // PAGE_SIZE,
                "preceding_budget_slots": preceding.budget_slots if preceding else None,
                "preceding_queued_request_ticks": preceding.queued_request_ticks if preceding else None,
            }
            boundary_budgets.add(budget)
            if preceding:
                boundary_budgets.add(preceding.budget_slots)

    # Run every policy and workload at every plotted budget, including both sides of each boundary.
    largest = max(boundary_budgets)
    coarse_budgets = range(2 * RESERVE_TOKENS, largest + 2 * RESERVE_TOKENS, RESERVE_TOKENS)
    budgets = sorted(set(coarse_budgets) | boundary_budgets)
    rows = [asdict(evaluate(name, policy, slots)) for name in workloads for policy in POLICIES for slots in budgets]

    uniform_length = workloads["uniform"][0]["promptTokens"]
    uniform_cached_tokens = uniform_length + OUTPUT_TOKENS - 1
    tight_reservation = (uniform_cached_tokens + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE

    def tight_uniform_queue_free(budget):
        point = measure("uniform", workloads["uniform"], "reserve-max", budget, binary, tight_reservation)
        return point.queued_request_ticks == 0

    tight_budget = minimum_budget(tight_uniform_queue_free, tight_reservation)
    if not tight_uniform_queue_free(tight_budget) or tight_uniform_queue_free(tight_budget - PAGE_SIZE):
        raise RuntimeError("The tight uniform reserve did not bracket the queue-free threshold")

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "capacity.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "experiment": "Fixed-budget serving simulation",
        "threshold_criterion": "All requests finish with zero queued request-ticks in post-tick snapshots.",
        "budget_resolution_slots": PAGE_SIZE,
        "minimum_tested_budget_slots": RESERVE_TOKENS,
        "reserve_tokens_per_request": RESERVE_TOKENS,
        "request_count": REQUEST_COUNT,
        "requests_per_burst": REQUESTS_PER_BURST,
        "ticks_between_bursts": TICKS_PER_BURST,
        "output_tokens_per_request": OUTPUT_TOKENS,
        "kv_length_convention": "Prefill emits the first output. Each later step caches the preceding output.",
        "mixed_prompt_lengths": MIXED_PROMPT_LENGTHS,
        "uniform_prompt_length": uniform_length,
        "mixed_shuffle_seed": SEED,
        "active_and_occupied_slot_measurement": "Post-tick snapshots after completed requests release their pages.",
        "thresholds": thresholds,
        "uniform_tight_reserve_control": {
            "reserve_tokens_per_request": tight_reservation,
            "budget_slots": tight_budget,
        },
        "plotted_budget_slots": budgets,
    }
    (output_dir / "capacity-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, policies in thresholds.items():
        for policy, point in policies.items():
            print(f"{name:7} {policy:11} {point['budget_slots']:5} slots for a queue-free run")
    print(f"uniform tight reserve ({tight_reservation} slots/request): {tight_budget} slots for a queue-free run")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/bench_memory"))
    parser.add_argument("--output-dir", type=Path, default=Path("build-report"))
    args = parser.parse_args()
    try:
        run(args.binary, args.output_dir)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
