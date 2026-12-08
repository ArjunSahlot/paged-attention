"""Replay a workload with the CPU serving simulator and export a viewer trace."""

import argparse
import json
import subprocess
from pathlib import Path

if __package__:
    from .contract import load_workload, write_trace
else:
    from contract import load_workload, write_trace


def _simulator_input(workload: dict, allocation_size: int) -> str:
    requests = workload["requests"]
    lines = [f"{workload['pageSize']} {workload['pageCount']} {allocation_size} {len(requests)}"]
    for request in requests:
        lines.append(f"{request['promptTokens']} {request['maxNewTokens']} {request['arrivalTick']}")
    return "\n".join(lines) + "\n"


def _trace_frame(frame: dict, request_ids: list[str]) -> dict:
    return {
        "tick": frame["tick"],
        "elapsedMs": None,
        "batch": [request_ids[index] for index in frame["batch"]],
        "requests": [
            {**row, "id": request_ids[row["id"]], "text": "", "firstTokenMs": None}
            for row in frame["requests"]
        ],
    }


def _capacity_failure(workload: dict, available_slots: int) -> str | None:
    for request in workload["requests"]:
        required_slots = request["promptTokens"] + request["maxNewTokens"] - 1
        if required_slots > available_slots:
            return (
                f"Request {request['id']} needs {required_slots} KV slots but has "
                f"at most {available_slots} under this policy."
            )
    return None


def simulate(workload: dict, binary: Path, policy: str) -> dict:
    requests = workload["requests"]
    request_ids = [request["id"] for request in requests]
    policy_limits = {
        "paged": (workload["pageSize"], workload["pageSize"] * workload["pageCount"]),
        "reserve-max": (workload["reserveTokens"], workload["reserveTokens"]),
    }
    allocation_size, available_slots = policy_limits[policy]
    trace = {"version": 1, "workload": workload, "source": "simulated", "policy": policy}

    if detail := _capacity_failure(workload, available_slots):
        first_tick = min(request["arrivalTick"] for request in requests)
        frame = {
            "tick": first_tick,
            "batch": [],
            "requests": [
                {"id": index, "state": "queued", "cachedTokens": 0, "generatedTokens": 0, "blocks": []}
                for index, request in enumerate(requests)
                if request["arrivalTick"] == first_tick
            ],
        }
        return {**trace, "status": "capacity-exhausted", "detail": detail, "frames": [_trace_frame(frame, request_ids)]}

    result = subprocess.run(
        [str(binary.resolve()), "--trace"],
        input=_simulator_input(workload, allocation_size),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"bench_memory exited with code {result.returncode}")
    frames = [_trace_frame(json.loads(line), request_ids) for line in result.stdout.splitlines()]
    return {**trace, "status": "completed", "frames": frames}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/bench_memory"))
    parser.add_argument("--policy", choices=("paged", "reserve-max"), default="paged")
    parser.add_argument("--output", type=Path, help="trace file (defaults to stdout)")
    args = parser.parse_args()

    try:
        workload = load_workload(args.workload)
        trace = simulate(workload, args.binary, args.policy)
        write_trace(trace, args.output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if trace["status"] == "capacity-exhausted":
        parser.exit(1, f"{parser.prog}: {trace['detail']}\n")


if __name__ == "__main__":
    main()
