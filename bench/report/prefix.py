"""Repeat the prefix-write microbenchmark and aggregate its replay medians."""

import argparse
import csv
import statistics
import subprocess
from pathlib import Path


TIMING_COLUMN = "median_replay_ms"


def summarize_runs(runs: list[list[dict[str, str]]]) -> list[dict[str, str]]:
    summary = []
    for trials in zip(*runs, strict=True):
        scenario = {name: value for name, value in trials[0].items() if name != TIMING_COLUMN}
        for trial in trials:
            if any(trial[name] != value for name, value in scenario.items()):
                raise ValueError("Prefix benchmark changed its case or KV counts between runs")
        median = statistics.median(float(trial[TIMING_COLUMN]) for trial in trials)
        summary.append({**scenario, TIMING_COLUMN: f"{median:.3f}"})
    if not summary:
        raise ValueError("Prefix benchmark returned no measurements")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/bench_prefix_cache"))
    parser.add_argument("--directory", type=Path, default=Path("build-report"))
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    raw_directory = args.directory / "prefix-runs"
    raw_directory.mkdir(parents=True, exist_ok=True)
    runs = []
    for trial in range(1, args.runs + 1):
        result = subprocess.run([str(args.binary.resolve())], capture_output=True, text=True, check=True)
        (raw_directory / f"{trial}.csv").write_text(result.stdout, encoding="utf-8")
        runs.append(list(csv.DictReader(result.stdout.splitlines())))

    summary = summarize_runs(runs)
    with (args.directory / "prefix.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
