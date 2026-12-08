import json
import tempfile
import unittest
from pathlib import Path

from .contract import load_workload, validate_trace, write_trace


def request_snapshot(request_id: str, *, state: str, block: int | None = None) -> dict:
    return {
        "id": request_id,
        "state": state,
        "cachedTokens": 8 if block is not None else 0,
        "generatedTokens": 1,
        "text": "",
        "blocks": [block] if block is not None else [],
        "firstTokenMs": None,
    }


class TraceContractTest(unittest.TestCase):
    def setUp(self):
        workload = load_workload(Path(__file__).with_name("demo.json"))
        workload["requests"] = workload["requests"][:2]
        self.trace = {
            "version": 1,
            "workload": workload,
            "source": "simulated",
            "policy": "paged",
            "status": "completed",
            "frames": [
                {
                    "tick": 0,
                    "elapsedMs": None,
                    "batch": [],
                    "requests": [request_snapshot("student", state="running", block=2)],
                },
                {
                    "tick": 1,
                    "elapsedMs": None,
                    "batch": [request["id"] for request in workload["requests"]],
                    "requests": [request_snapshot(request["id"], state="finished") for request in workload["requests"]],
                },
            ],
        }

    def test_trace_is_json_and_a_batch_member_can_finish_in_that_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            write_trace(self.trace, path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), self.trace)

    def test_rejects_invalid_ownership(self):
        rows = self.trace["frames"][0]["requests"]
        for block in (2, self.trace["workload"]["pageCount"]):
            with self.subTest(block=block):
                rows[:] = [rows[0], request_snapshot("river", state="running", block=block)]
                with self.assertRaisesRegex(ValueError, "outside the pool or already has an owner"):
                    validate_trace(self.trace)

    def test_rejects_simulated_wall_clock_time(self):
        self.trace["frames"][0]["elapsedMs"] = 10
        with self.assertRaisesRegex(ValueError, "Simulated frame.*cannot include elapsedMs"):
            validate_trace(self.trace)

    def test_rejects_missing_finish(self):
        self.trace["frames"].pop()
        with self.assertRaisesRegex(ValueError, "final frame.*all finished requests"):
            validate_trace(self.trace)
