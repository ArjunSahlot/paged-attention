"""Render report figures from the capacity, CUDA, and Qwen benchmark CSVs."""

import argparse
import csv
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from statistics import median

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


Row = dict[str, str]
CURVES = {
    "contiguous": ("Contiguous", "#343a46", "o", "--"),
    "ordered": ("Paged, ordered", "#246d94", "s", "-"),
    "shuffled": ("Paged, shuffled", "#a34b27", "^", "-"),
    "paged": ("Paged", "#246d94", "s", "-"),
    "reserve-max": ("Reserve max", "#a34b27", "^", "--"),
    "p50": ("p50", "#246d94", "s", "-"),
    "p95": ("p95", "#a34b27", "^", "--"),
}
STYLE = {
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#dce1e6",
    "grid.linewidth": 0.6,
    "figure.titlesize": 12,
    "figure.titleweight": "semibold",
    "legend.frameon": False,
    "pdf.fonttype": 42,
}
QWEN_KV_MIB_PER_SLOT = 192 / 1024


def read_rows(path: Path, required: set[str]) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path.name} has no samples")
    return rows


def value(row: Row, field: str) -> float:
    number = float(row[field])
    if not math.isfinite(number):
        raise ValueError(f"Expected a finite value for {field}, got {row[field]}")
    return number


def curve(axis: Axes, samples: Iterable[tuple[float, float]], name: str, *, show_range: bool = False):
    groups: dict[float, list[float]] = defaultdict(list)
    for position, sample in samples:
        groups[position].append(sample)
    if not groups:
        return

    positions = sorted(groups)
    medians = [median(groups[position]) for position in positions]
    ranges = [
        [center - min(groups[position]) for position, center in zip(positions, medians)],
        [max(groups[position]) - center for position, center in zip(positions, medians)],
    ]
    label, color, marker, line_style = CURVES[name]
    axis.errorbar(
        positions, medians, yerr=ranges if show_range else None, label=label,
        color=color, marker=marker, linestyle=line_style, linewidth=1.5, markersize=4,
        capsize=2.5 if show_range else 0,
    )


def legend(figure: Figure, axes: Iterable[Axes], title: str | None = None):
    handles = {}
    for axis in axes:
        axis_handles, labels = axis.get_legend_handles_labels()
        handles.update(zip(labels, axis_handles))
    if handles:
        figure.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=len(handles), title=title)


def write_figure(figure: Figure, directory: Path, name: str):
    for extension in ("png", "pdf"):
        path = directory / f"{name}.{extension}"
        figure.savefig(path, dpi=300)
        print(path)
    plt.close(figure)


def plot_capacity(rows: list[Row], directory: Path):
    workloads = sorted({row["workload"] for row in rows}, key=lambda name: (name != "uniform", name))
    figure, grid = plt.subplots(2, len(workloads), figsize=(3.65 * len(workloads), 4.9), squeeze=False, layout="constrained")
    figure.suptitle("Simulated serving capacity at fixed KV budgets")
    metrics = [("queued_request_ticks", "Queued request-ticks"), ("mean_active", "Mean active requests")]

    for column, workload in enumerate(workloads):
        grid[0, column].set_title(f"{workload.capitalize()} request lengths")
        for row_index, (metric, ylabel) in enumerate(metrics):
            axis = grid[row_index, column]
            for policy in ("reserve-max", "paged"):
                points = (
                    (value(row, "budget_slots") * QWEN_KV_MIB_PER_SLOT, value(row, metric))
                    for row in rows if row["workload"] == workload and row["policy"] == policy
                )
                curve(axis, points, policy)
            axis.set_ylim(bottom=0)
            axis.set_ylabel(ylabel)
        grid[-1, column].set_xlabel("KV budget (MiB, FP32 Qwen equivalent)")

    legend(figure, grid.flat)
    write_figure(figure, directory, "capacity")

    summary_path = directory / "capacity-summary.json"
    if summary_path.is_file():
        plot_capacity_thresholds(json.loads(summary_path.read_text(encoding="utf-8")), directory)


def plot_capacity_thresholds(summary: dict, directory: Path):
    thresholds = summary["thresholds"]
    common_reserve = summary["reserve_tokens_per_request"]
    cases = [
        (f"{name.capitalize()} prompts\n{common_reserve}-token reservation", points["paged"], points["reserve-max"])
        for name, points in thresholds.items()
    ]
    if tight := summary.get("uniform_tight_reserve_control"):
        cases.append((f"Uniform prompts\n{tight['reserve_tokens_per_request']}-token reservation", thresholds["uniform"]["paged"], tight))

    figure, axis = plt.subplots(figsize=(7.25, 3.25), layout="constrained")
    figure.suptitle("Minimum simulated KV budget with zero queueing")
    axis.set_yticks(range(len(cases)), labels=[name for name, _, _ in cases])
    axis.set_xlabel("KV budget (MiB, FP32 Qwen equivalent)")
    axis.grid(False, axis="y")
    axis.grid(True, axis="x")
    axis.set_xlim(0, max(point["budget_slots"] for _, *points in cases for point in points) * QWEN_KV_MIB_PER_SLOT * 1.13)
    for policy, index, offset in (("paged", 1, -0.18), ("reserve-max", 2, 0.18)):
        label, color, _, _ = CURVES[policy]
        mib = [case[index]["budget_slots"] * QWEN_KV_MIB_PER_SLOT for case in cases]
        bars = axis.barh([row + offset for row in range(len(cases))], mib, height=0.33, color=color, label=label)
        axis.bar_label(bars, labels=[f"{size:,.0f}" for size in mib], padding=4)
    axis.invert_yaxis()
    legend(figure, [axis])
    write_figure(figure, directory, "capacity-thresholds")


def decode_us(rows: Iterable[Row], x: Callable[[Row], float]):
    return ((x(row), value(row, "ms") * 1000) for row in rows)


def plot_kernel(rows: list[Row], directory: Path):
    page_size = 16
    uniform = [row for row in rows if int(row["total_tokens"]) == int(row["batch_size"]) * int(row["max_context"])]
    batch_sizes = sorted({int(row["batch_size"]) for row in uniform})
    if batch_sizes:
        figure, grid = plt.subplots(1, len(batch_sizes), figsize=(3.65 * len(batch_sizes), 3.65), squeeze=False, layout="constrained")
        axes = grid[0]
        figure.suptitle(f"CUDA attention per decode step · {page_size}-token pages")
        for axis, batch_size in zip(axes, batch_sizes):
            batch = [row for row in uniform if int(row["batch_size"]) == batch_size]
            for layout in ("contiguous", "ordered", "shuffled"):
                points = (
                    row for row in batch
                    if row["layout"] == layout and int(row["page_size"]) == (0 if layout == "contiguous" else page_size)
                )
                curve(axis, decode_us(points, lambda row: value(row, "max_context")), layout, show_range=True)
            axis.set_title(f"Batch size {batch_size}")
            axis.set_xlabel("Cached tokens per request")
            axis.set_ylabel("Median kernel time (µs)")
            axis.set_xticks(sorted({int(row["max_context"]) for row in batch}))
            axis.set_ylim(bottom=0)
        legend(figure, axes, "Median and observed range across trials")
        write_figure(figure, directory, "kernel-latency")

    plot_page_size(rows, directory)


def plot_page_size(rows: list[Row], directory: Path):
    experiments: dict[tuple[str, int, int, int], list[Row]] = defaultdict(list)
    for row in rows:
        key = (row["case"], int(row["batch_size"]), int(row["max_context"]), int(row["total_tokens"]))
        experiments[key].append(row)

    representatives = []
    for is_uniform in (True, False):
        candidates = [key for key in experiments if (key[1] * key[2] == key[3]) == is_uniform]
        if candidates:
            representatives.append(max(candidates, key=lambda key: key[3]))

    figure, grid = plt.subplots(1, len(representatives), figsize=(3.65 * len(representatives), 3.65), squeeze=False, layout="constrained")
    axes = grid[0]
    figure.suptitle("CUDA attention by page size and physical placement")
    for axis, (case, batch_size, context, total_tokens) in zip(axes, representatives):
        experiment = experiments[case, batch_size, context, total_tokens]
        baseline = [value(row, "ms") * 1000 for row in experiment if row["layout"] == "contiguous"]
        if baseline:
            label, color, _, line_style = CURVES["contiguous"]
            axis.axhspan(min(baseline), max(baseline), color=color, alpha=0.09)
            axis.axhline(median(baseline), label=label, color=color, linestyle=line_style, linewidth=1.5)
        for layout in ("ordered", "shuffled"):
            points = (row for row in experiment if row["layout"] == layout)
            curve(axis, decode_us(points, lambda row: value(row, "page_size")), layout, show_range=True)
        kind = "Uniform" if batch_size * context == total_tokens else "Mixed lengths"
        axis.set_title(f"{kind} · batch {batch_size}, max context {context}")
        axis.set_xlabel("Page size (tokens)")
        axis.set_ylabel("Median kernel time (µs)")
        page_sizes = sorted({int(row["page_size"]) for row in experiment if int(row["page_size"]) > 0})
        if page_sizes:
            axis.set_xscale("log", base=2)
            axis.set_xticks(page_sizes, labels=[str(size) for size in page_sizes])
        axis.set_ylim(bottom=0)
    legend(figure, axes, "Median and observed range across trials")
    write_figure(figure, directory, "kernel-page-size")


def qwen_latencies(rows: list[Row], samples_path: Path) -> dict[int, tuple[list[float], list[float]]]:
    with samples_path.open(encoding="utf-8") as file:
        samples = json.load(file)["trials"]
    expected_trials = {(int(row["concurrency"]), int(row["trial"])) for row in rows}
    actual_trials = {(trial["concurrency"], trial["trial"]) for trial in samples}
    if actual_trials != expected_trials or len(actual_trials) != len(samples):
        raise ValueError("Qwen CSV and raw JSON trials do not match")

    latencies = defaultdict(lambda: ([], []))
    for trial in samples:
        first, gaps = latencies[trial["concurrency"]]
        first.extend(trial["ttft_ms"])
        gaps.extend(gap for request in trial["itl_ms"] for gap in request)
    return latencies


def nearest_rank_p95(samples: list[float]) -> float:
    return sorted(samples)[math.ceil(0.95 * len(samples)) - 1]


def plot_qwen(rows: list[Row], directory: Path):
    latencies = qwen_latencies(rows, directory / "qwen-samples.json")
    figure, axes = plt.subplots(1, 3, figsize=(9.6, 3.6), layout="constrained")
    figure.suptitle("Qwen1.5-0.5B paged decode scaling")
    concurrency = sorted({int(row["concurrency"]) for row in rows})

    throughput = ((value(row, "concurrency"), value(row, "output_tokens_per_s")) for row in rows)
    curve(axes[0], throughput, "paged", show_range=True)
    axes[0].set_title("Output throughput\nMedian and observed range")
    axes[0].set_ylabel("Output tokens/s")

    for index, (axis, title) in enumerate(zip(axes[1:], ("Time to first token", "Inter-token gap"))):
        axis.set_title(f"{title}\nPooled across cohorts")
        axis.set_ylabel("Milliseconds")
        curve(axis, ((count, median(latencies[count][index])) for count in concurrency), "p50")
        curve(axis, ((count, nearest_rank_p95(latencies[count][index])) for count in concurrency), "p95")

    for axis in axes:
        axis.set_xlabel("Concurrent requests")
        axis.set_xscale("log", base=2)
        axis.set_xticks(concurrency, labels=[str(count) for count in concurrency])
        axis.set_ylim(bottom=0)
    axes[-1].legend()
    write_figure(figure, directory, "qwen-scaling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("build-report"), help="directory containing the benchmark CSVs")
    directory = parser.parse_args().directory

    plots = [
        ("capacity.csv", {"workload", "policy", "budget_slots", "mean_active", "queued_request_ticks"}, plot_capacity),
        ("kernel.csv", {"case", "batch_size", "max_context", "total_tokens", "page_size", "layout", "ms"}, plot_kernel),
        ("qwen.csv", {"concurrency", "trial", "output_tokens_per_s"}, plot_qwen),
    ]
    with mpl.rc_context(STYLE):
        for filename, columns, plot in plots:
            path = directory / filename
            if path.is_file():
                plot(read_rows(path, columns), directory)


if __name__ == "__main__":
    main()
