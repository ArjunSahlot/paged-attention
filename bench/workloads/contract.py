"""Validate the shared workload and trace formats used by the runners and viewer."""

import json
import math
from pathlib import Path

from jsonschema import Draft7Validator, ValidationError
from referencing import Registry, Resource


_DIRECTORY = Path(__file__).parent
_WORKLOAD_SCHEMA = json.loads((_DIRECTORY / "workload.schema.json").read_text(encoding="utf-8"))
_TRACE_SCHEMA = json.loads((_DIRECTORY / "trace.schema.json").read_text(encoding="utf-8"))
_REGISTRY = Registry().with_resource(_WORKLOAD_SCHEMA["$id"], Resource.from_contents(_WORKLOAD_SCHEMA))
_WORKLOAD_VALIDATOR = Draft7Validator(_WORKLOAD_SCHEMA)
_TRACE_VALIDATOR = Draft7Validator(_TRACE_SCHEMA, registry=_REGISTRY)
_MAX_SLOT_COUNT = 2**31 - 1


def _validate_schema(document: dict, validator: Draft7Validator, label: str) -> None:
    try:
        validator.validate(document)
    except ValidationError as error:
        raise ValueError(f"{label} {error.json_path}: {error.message}") from error


def _validate_workload_values(workload: dict) -> None:
    total_slots = workload["pageSize"] * workload["pageCount"]
    if total_slots > _MAX_SLOT_COUNT:
        raise ValueError("Workload pageSize × pageCount exceeds the CUDA slot index range")
    if workload["reserveTokens"] > total_slots or workload["reserveTokens"] % workload["pageSize"]:
        raise ValueError("Workload reserveTokens must fit the cache and be a multiple of pageSize")
    request_ids = {request["id"] for request in workload["requests"]}
    if len(request_ids) != len(workload["requests"]):
        raise ValueError("Workload request IDs must be unique")


def _json_number(value: str) -> int | float:
    # JSON Schema treats integers such as 16.0 as whole numbers. Canonicalize them for native calls.
    number = float(value)
    return int(number) if number.is_integer() else number


def load_workload(path: Path) -> dict:
    """Load a workload with physical page sizes and stable request IDs."""
    workload = json.loads(path.read_text(encoding="utf-8"), parse_float=_json_number)
    _validate_schema(workload, _WORKLOAD_VALIDATOR, "Workload")
    _validate_workload_values(workload)
    return workload


def _validate_frame(frame: dict, workload: dict, requests: dict, *, measured: bool) -> None:
    tick = frame["tick"]
    elapsed = frame["elapsedMs"]
    if measured:
        if elapsed is None or not math.isfinite(elapsed):
            raise ValueError(f"Measured frame at tick {tick} requires finite elapsedMs")
    elif elapsed is not None:
        raise ValueError(f"Simulated frame at tick {tick} cannot include elapsedMs")

    visible_requests = set()
    owned_pages = set()
    for row in frame["requests"]:
        request_id = row["id"]
        spec = requests.get(request_id)
        location = f"Frame {tick}, request {request_id!r}"
        if spec is None or tick < spec["arrivalTick"] or request_id in visible_requests:
            raise ValueError(f"{location}: unknown, premature, or duplicate request")
        visible_requests.add(request_id)

        blocks = row["blocks"]
        cached = row["cachedTokens"]
        generated = row["generatedTokens"]
        if row["state"] != "running" and (blocks or cached):
            raise ValueError(f"{location}: queued and finished requests cannot own cached tokens or pages")
        max_cached = min(len(blocks) * workload["pageSize"], spec["promptTokens"] + generated)
        if generated > spec["maxNewTokens"] or cached > max_cached:
            raise ValueError(f"{location}: token counts exceed the request or page capacity")
        for block in blocks:
            if block >= workload["pageCount"] or block in owned_pages:
                raise ValueError(f"{location}: page {block} lies outside the pool or already has an owner")
            owned_pages.add(block)

        first_token = row["firstTokenMs"]
        if first_token is not None and (elapsed is None or not math.isfinite(first_token) or first_token > elapsed):
            raise ValueError(f"{location}: firstTokenMs must be within the measured elapsed time")

    if not visible_requests.issuperset(frame["batch"]):
        raise ValueError(f"Frame {tick}: the batch references a request absent from the frame")


def validate_trace(trace: dict) -> None:
    """Check shared schema, request identity, and physical page accounting."""
    _validate_schema(trace, _TRACE_VALIDATOR, "Trace")
    workload = trace["workload"]
    _validate_workload_values(workload)
    requests = {request["id"]: request for request in workload["requests"]}
    measured = trace["source"] == "measured"

    previous_tick = -1
    previous_elapsed = 0
    for frame in trace["frames"]:
        _validate_frame(frame, workload, requests, measured=measured)
        if frame["tick"] <= previous_tick:
            raise ValueError("Trace ticks must be strictly increasing")
        previous_tick = frame["tick"]
        if measured:
            elapsed = frame["elapsedMs"]
            if elapsed < previous_elapsed:
                raise ValueError("Trace elapsedMs must be nondecreasing")
            previous_elapsed = elapsed

    if trace["status"] == "completed":
        finished = {row["id"] for row in trace["frames"][-1]["requests"] if row["state"] == "finished"}
        if finished != requests.keys():
            raise ValueError("The final frame of a completed trace must include all finished requests")


def write_trace(trace: dict, output: Path | None = None) -> None:
    """Validate and write a JSON trace to a file or standard output."""
    validate_trace(trace)
    payload = json.dumps(trace, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if output is None:
        print(payload)
    else:
        output.write_text(payload + "\n", encoding="utf-8")
