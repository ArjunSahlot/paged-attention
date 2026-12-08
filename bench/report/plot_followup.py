"""Render the matched-Qwen and allocator-trace follow-up benchmark figures."""

import argparse
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import median

from .plot import CURVES, QWEN_KV_MIB_PER_SLOT, STYLE, Row, legend, mpl, plt, read_rows, value, write_figure


QWEN_LAYOUTS = ("contiguous", "paged")
TRACE_LAYOUTS = (
    ("ordered", "Sorted pages", "#343a46", "o", -0.24),
    ("trace", "Allocator trace", "#246d94", "s", 0.0),
    ("shuffled", "Shuffled pages", "#a34b27", "^", 0.24),
)
QWEN_COLUMNS = {
    "experiment", "layout", "trial", "requests", "cache_slots", "peak_batch",
    "output_tokens", "decode_ms", "output_tokens_per_s", "p95_ttft_ms",
}
TRACE_COLUMNS = {"case", "batch_size", "max_context", "total_tokens", "page_size", "layout", "trial", "ms"}


def pair_qwen_trials(rows: list[Row], experiment: str) -> list[tuple[Row, Row]]:
    trials: dict[int, dict[str, Row]] = defaultdict(dict)
    for row in rows:
        if row["experiment"] != experiment:
            continue
        trial = int(row["trial"])
        layout = row["layout"]
        if layout not in QWEN_LAYOUTS or layout in trials[trial]:
            raise ValueError(f"Unexpected {experiment} layout {layout!r} at trial {trial}")
        trials[trial][layout] = row
    if not trials:
        raise ValueError(f"No Qwen trials for {experiment}")

    common_field = "peak_batch" if experiment == "fixed-batch" else "cache_slots"
    pairs = []
    for trial, layouts in sorted(trials.items()):
        if set(layouts) != set(QWEN_LAYOUTS):
            raise ValueError(f"Missing a Qwen layout for {experiment} trial {trial}")
        contiguous, paged = (layouts[layout] for layout in QWEN_LAYOUTS)
        if any(value(contiguous, field) != value(paged, field) for field in ("requests", "output_tokens", common_field)):
            raise ValueError(f"Unmatched Qwen workloads for {experiment} trial {trial}")
        pairs.append((contiguous, paged))
    return pairs


def qwen_panel(axis, rows: list[tuple[Row, Row]], metric: Callable[[Row], float], ylabel: str, title: str):
    observations = [(metric(contiguous), metric(paged)) for contiguous, paged in rows]
    for trial in observations:
        axis.plot((0, 1), trial, color="#929ca8", alpha=0.36, linewidth=0.65, zorder=2)

    for index, layout in enumerate(QWEN_LAYOUTS):
        samples = [trial[index] for trial in observations]
        center = median(samples)
        width = [[center - min(samples)], [max(samples) - center]]
        _, color, marker, _ = CURVES[layout]
        axis.errorbar(index, center, yerr=width, color=color, marker=marker, capsize=4, markersize=6, zorder=3)

    axis.set_xticks((0, 1), labels=[CURVES[layout][0] for layout in QWEN_LAYOUTS])
    axis.set_xlim(-0.4, 1.4)
    axis.set_ylim(bottom=0)
    axis.set_ylabel(ylabel)
    axis.set_title(title)


def decode_throughput(row: Row) -> float:
    decode_tokens = value(row, "output_tokens") - value(row, "requests")
    milliseconds = value(row, "decode_ms")
    if decode_tokens <= 0 or milliseconds <= 0:
        raise ValueError("Fixed-batch decode throughput requires generated decode tokens and positive decode time")
    return decode_tokens * 1000 / milliseconds


def plot_qwen_compare(rows: list[Row], directory: Path):
    fixed = pair_qwen_trials(rows, "fixed-batch")
    equal = pair_qwen_trials(rows, "equal-budget")
    batch_sizes = {int(row["peak_batch"]) for pair in fixed for row in pair}
    budgets = {int(row["cache_slots"]) for pair in equal for row in pair}
    if len(batch_sizes) != 1 or len(budgets) != 1:
        raise ValueError("Expected one fixed batch size and one shared cache budget across Qwen trials")
    batch_size, = batch_sizes
    budget_slots, = budgets
    budget = budget_slots * QWEN_KV_MIB_PER_SLOT

    figure, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), layout="constrained")
    figure.suptitle("Matched Qwen1.5-0.5B FP32 inference")
    budget_title = f"Equal budget\n{budget:,.0f} MiB"
    qwen_panel(axes[0], fixed, decode_throughput, "Decode tokens/s", f"Fixed batch\n{batch_size} requests")
    qwen_panel(axes[1], equal, lambda row: value(row, "output_tokens_per_s"), "Backlog output tokens/s", budget_title)
    qwen_panel(axes[2], equal, lambda row: value(row, "p95_ttft_ms"), "Per-trial p95 TTFT (ms)", budget_title)
    figure.supxlabel("Markers show medians, whiskers show observed ranges, and lines join paired trials.", fontsize=8)
    write_figure(figure, directory, "qwen-compare")


def plot_trace_layouts(rows: list[Row], directory: Path):
    cases: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        cases[row["case"]].append(row)

    figure, axis = plt.subplots(figsize=(7.4, max(2.7, 1.5 + 0.46 * len(cases))), layout="constrained")
    figure.suptitle("CUDA attention with allocator-recorded page tables")
    case_labels = []
    for index, (case, samples) in enumerate(cases.items()):
        baseline = samples[0]
        shape = {tuple(row[field] for field in ("batch_size", "max_context", "total_tokens")) for row in samples}
        if len(shape) != 1:
            raise ValueError(f"Unmatched shapes in the {case} layout comparison")
        page_sizes = {row["page_size"] for row in samples if row["layout"] != "contiguous"}
        if len(page_sizes) != 1:
            raise ValueError(f"Unmatched page sizes in the {case} layout comparison")

        case_labels.append(f"{case}\nBatch {baseline['batch_size']} · max context {baseline['max_context']}")
        by_layout = {}
        for layout, *_ in TRACE_LAYOUTS:
            layout_samples = [row for row in samples if row["layout"] == layout]
            times = {row["trial"]: value(row, "ms") for row in layout_samples}
            if len(times) != len(layout_samples):
                raise ValueError(f"Duplicate {layout} trials for {case}")
            by_layout[layout] = times
        if not by_layout["ordered"] or any(times.keys() != by_layout["ordered"].keys() for times in by_layout.values()):
            raise ValueError(f"Missing layout trials for {case}")
        if any(time <= 0 for times in by_layout.values() for time in times.values()):
            raise ValueError(f"CUDA event times must be positive in {case}")
        reference = median(by_layout["ordered"].values())
        for layout, label, color, marker, offset in TRACE_LAYOUTS:
            ratios = [time / reference for time in by_layout[layout].values()]
            center = median(ratios)
            width = [[center - min(ratios)], [max(ratios) - center]]
            axis.errorbar(
                center, index + offset, xerr=width, label=label, color=color,
                marker=marker, capsize=3, markersize=5, zorder=3,
            )

    axis.axvline(1, color="#929ca8", linewidth=0.85, linestyle="--")
    axis.set_yticks(range(len(case_labels)), labels=case_labels)
    axis.invert_yaxis()
    axis.set_xlabel("CUDA event time / sorted-page median in the same snapshot")
    axis.grid(False, axis="y")
    axis.grid(True, axis="x")
    legend(figure, [axis], title="Markers show medians and whiskers show observed ranges")
    write_figure(figure, directory, "trace-layout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("build-report-followup"), help="directory containing benchmark CSVs")
    directory = parser.parse_args().directory
    plots = (
        ("qwen-compare.csv", QWEN_COLUMNS, plot_qwen_compare),
        ("trace-layout.csv", TRACE_COLUMNS, plot_trace_layouts),
    )
    with mpl.rc_context(STYLE):
        for filename, columns, plot in plots:
            path = directory / filename
            if path.is_file():
                plot(read_rows(path, columns), directory)


if __name__ == "__main__":
    main()
