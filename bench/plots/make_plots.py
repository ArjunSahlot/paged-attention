"""Slide figures from the CSVs that serving_sim and kernel_sweep write.

usage: uv run --with matplotlib --with numpy --with pandas make_plots.py [data_dir] [out_dir]
"""

import os
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
OUT.mkdir(exist_ok=True)
# BARE=1: no figure title/subtitle, for pasting under a slide's own title
BARE = os.environ.get("BARE") == "1"

# Palette: categorical slots in fixed order, one entity = one color across every figure
PAGED = "#257de0"  # slot 1 blue: our paged kernel / paged cache
CONTIG = "#f47230"  # slot 2 orange: contiguous kernel / reserve-max cache
IN_ORDER = "#00b894"  # slot 3 aqua: paged, blocks in order
CPU = "#f2a600"  # slot 4 yellow: CPU reference
REQ = [PAGED, CONTIG, IN_ORDER, CPU]  # toy requests A-D

INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
FREE = "#eeeeee"
TOKEN = "#1b64be"  # memory map: slot holds a token
WASTE = "#f9c3a6"  # memory map: reserved but empty
HILITE = "#f2a600"

MAX_SEQ_LEN, TOTAL_SLOTS = 2048, 64 * 2048
H, D = 32, 128
SPEC_GBS = 672  # RTX 5070 Ti Laptop: 192-bit GDDR7 @ 28 Gbps

# Inter if installed (matplotlib doesn't scan ~/.local/share/fonts on its own), else DejaVu Sans
for font_dir in [Path.home() / ".local/share/fonts", Path("/usr/share/fonts")]:
    for f in font_dir.rglob("Inter*.ttf") if font_dir.exists() else []:
        fm.fontManager.addfont(str(f))

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"],
    "font.size": 13,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1,
    "axes.titlesize": 14,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "legend.frameon": False,
    "legend.fontsize": 12,
    "lines.linewidth": 2.2,
    "lines.solid_capstyle": "round",
    "savefig.dpi": 220,
    "figure.facecolor": "white",
})


def header(fig, title, subtitle=None, room=1.35):
    """Title + subtitle at fixed inch offsets from the top; leaves `room` inches above the axes."""
    h = fig.get_figheight()
    if BARE:
        fig.subplots_adjust(top=1 - 0.45 / h)
        return
    fig.text(0.012, 1 - 0.12 / h, title, fontsize=19, fontweight="bold", va="top", ha="left")
    if subtitle:
        fig.text(0.012, 1 - 0.50 / h, subtitle, fontsize=13, color=INK2, va="top", ha="left")
    fig.subplots_adjust(top=1 - room / h)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def end_label(ax, x, y, text, color, dx=8, dy=0, ha="left", va="center", **kw):
    ax.plot([x], [y], "o", ms=8, color=color, mec="white", mew=2, zorder=5, clip_on=False)
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, color=INK, **kw)


def log2_axis(ax, ticks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()


def paired_overhead(raw, kernel, key):
    """% slower than contiguous, from paged/contiguous ratios measured in the same round."""
    base = raw[raw.kernel == "contiguous"].set_index(["seq_len", "round"]).ms
    d = raw[raw.kernel == kernel].copy()
    d["ratio"] = d.ms.values / base.loc[list(zip(d.seq_len, d["round"]))].values
    g = d.groupby(key).ratio
    return pd.DataFrame({"med": 100 * (g.median() - 1), "lo": 100 * (g.quantile(0.25) - 1),
                         "hi": 100 * (g.quantile(0.75) - 1)})


def bandwidth(raw):
    """GB/s per (kernel, seq_len, block_size): median over rounds, IQR band, best round."""
    d = raw.copy()
    d["gbs"] = 2 * d.batch * d.seq_len * H * D * 4 / 1e9 / (d.ms / 1e3)
    g = d.groupby(["kernel", "seq_len", "block_size"]).gbs
    return pd.DataFrame({"med": g.median(), "lo": g.quantile(0.25), "hi": g.quantile(0.75),
                         "best": g.max()}).reset_index()


sim = pd.read_csv(DATA / "sim_summary.csv")
sim["waste"] = 1 - sim.avg_used / sim.avg_reserved
reserve = sim[sim.block_size == MAX_SEQ_LEN].iloc[0]
paged16 = sim[sim.block_size == 16].iloc[0]
paged_sim = sim[sim.block_size < MAX_SEQ_LEN]


# 1. Workload: how long requests actually are vs the 2048 reserve-max reserves --------------------
def fig_workload():
    lens = pd.read_csv(DATA / "sim_lengths.csv")
    total = lens.prompt_len + lens.output_len
    fig, ax = plt.subplots(figsize=(12, 5.2))
    bins = np.arange(0, MAX_SEQ_LEN + 32, 32)
    ax.hist(total, bins=bins, color=PAGED, edgecolor="white", linewidth=1.5)
    ax.set_xlim(0, MAX_SEQ_LEN + 40)
    ax.set_xlabel("tokens a request ends up using (prompt + reply)")
    ax.set_ylabel("requests")
    ax.grid(axis="x", visible=False)
    ymax = ax.get_ylim()[1]
    mean, p90 = total.mean(), np.percentile(total, 90)
    for x, label in [(mean, f"average {mean:,.0f}"), (p90, f"90% of requests\nuse under {p90:,.0f}")]:
        ax.axvline(x, color=INK, lw=1.2, ls=(0, (1, 2)))
        ax.text(x + 18, ymax * 0.93, label, va="top", fontsize=12, color=INK)
    ax.axvline(MAX_SEQ_LEN, color=CONTIG, lw=2.2)
    ax.text(MAX_SEQ_LEN - 18, ymax * 0.93, "reserve-max sets aside\n2,048 slots for every request",
            ha="right", va="top", fontsize=12, color=INK)
    header(fig, "Most requests use a small fraction of the maximum length",
           f"{len(total):,} chat-like requests (ShareGPT-style lengths: prompt ≈ 160, reply ≈ 340 tokens on average)")
    save(fig, "01_workload_lengths")


# 2. Block tables: logical blocks -> physical blocks, before and after a request finishes --------
def fig_block_tables():
    toy = pd.read_csv(DATA / "toy_tables.csv")
    color = dict(zip("ABCD", REQ))
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.4))
    fig.subplots_adjust(bottom=0.10, left=0.01, right=0.99, wspace=0.06)
    cell, gap = 0.42, 0.10  # token cell size, spacing between blocks
    block_w = 4 * cell
    pool_x0, pool_cols = 6.0, 4

    def pool_xy(p):
        r, c = divmod(p, pool_cols)
        return pool_x0 + c * (block_w + 0.35), 5.2 - r * 1.5

    for ax, (phase, title) in zip(axes, [("before", "① A, B and C grow one token at a time"),
                                          ("after", "② B finishes, new request D reuses its blocks")]):
        ax.set_xlim(-0.3, pool_x0 + pool_cols * (block_w + 0.35))
        ax.set_ylim(0.75, 7.25)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=14, pad=4)
        ax.text(0, 6.95, "block tables (per request)", color=INK2, fontsize=12)
        ax.text(pool_x0, 6.95, "physical KV pool (12 blocks × 4 tokens)", color=INK2, fontsize=12)
        owner = {}
        rows = toy[toy.phase == phase]
        for p in range(12):
            x, y = pool_xy(p)
            for j in range(4):
                ax.add_patch(Rectangle((x + j * cell, y), cell - 0.04, cell * 1.6, fc=FREE, ec="none"))
            ax.text(x + block_w / 2, y - 0.18, f"#{p}", ha="center", va="top", fontsize=10, color=INK2)
        for i, (req, grp) in enumerate(rows.groupby("request", sort=True)):
            y = 5.25 - i * 1.5
            ax.text(0, y + cell * 0.8, req, fontsize=15, fontweight="bold", va="center")
            for _, r in grp.iterrows():
                lx = 0.55 + r.logical * (cell * 2 + gap)
                ax.add_patch(Rectangle((lx, y), cell * 2, cell * 1.6, fc="white", ec=color[req], lw=2))
                ax.text(lx + cell, y + cell * 0.8, f"{r.physical}", ha="center", va="center", fontsize=12)
                px, py = pool_xy(r.physical)
                for j in range(4):
                    filled = j < r.fill
                    ax.add_patch(Rectangle((px + j * cell, py), cell - 0.04, cell * 1.6,
                                           fc=color[req] if filled else "white",
                                           ec="none" if filled else color[req], lw=1.2,
                                           hatch=None if filled else "////", alpha=1 if filled else 0.6))
                owner[r.physical] = req
                ax.add_patch(FancyArrowPatch((lx + cell, y + cell * 1.6), (px + block_w / 2, py + cell * 1.6),
                                             connectionstyle="arc3,rad=-0.15", shrinkA=2, shrinkB=3, arrowstyle="-|>",
                                             mutation_scale=11, color=color[req], lw=1.1, alpha=0.6))
        if phase == "after":
            ax.text(0, 1.05, "D's table is 1, 4, 6: exactly the blocks B freed",
                    fontsize=12.5, color=INK)
    handles = [Patch(fc=REQ[0], label="token stored"),
               Patch(fc="white", ec=INK2, hatch="////", label="reserved, not yet filled (only in the last block)"),
               Patch(fc=FREE, label="free block")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    header(fig, "A block table maps each request's logical blocks to any free physical block",
           "Output of our BlockManager on a tiny pool. Blocks come from a free list, so neighbors in a "
           "request need not be neighbors in memory.")
    save(fig, "02_block_tables")


# 3. Memory map: the same KV pool under reserve-max vs paged, mid-run -----------------------------
def fig_memory_map():
    snap = pd.read_csv(DATA / "sim_snapshot.csv")
    fig, axes = plt.subplots(2, 1, figsize=(14, 7.6))
    fig.subplots_adjust(hspace=0.42)
    cmap = ListedColormap([FREE, TOKEN, WASTE, HILITE])
    stats = []
    for ax, bs in zip(axes, [MAX_SEQ_LEN, 16]):
        s = snap[snap.block_size == bs]
        img = np.zeros(TOTAL_SLOTS, dtype=np.int8)
        # longest-running paged request gets highlighted so the scatter is visible
        hi = None
        if bs != MAX_SEQ_LEN:
            jumps = s.sort_values(["request", "logical"]).groupby("request").physical.apply(
                lambda p: (p.diff().abs() != 1).sum() if len(p) >= 12 else -1)
            hi = jumps.idxmax()
        for r in s.itertuples():
            base = r.physical * bs
            img[base:base + r.fill] = 3 if r.request == hi else 1
            img[base + r.fill:base + bs] = 2
        used, reserved = (img == 1).sum() + (img == 3).sum(), (img > 0).sum()
        n = s.request.nunique()
        stats.append((n, used / TOTAL_SLOTS))
        ax.imshow(img.reshape(64, MAX_SEQ_LEN), cmap=cmap, vmin=0, vmax=3, aspect="auto",
                  interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        name = "Reserve-max (contiguous)" if bs == MAX_SEQ_LEN else "Paged, 16-token blocks (ours)"
        ax.set_title(f"{name}:  {n} requests running,  {used / TOTAL_SLOTS:.0%} of memory holds tokens",
                     fontsize=15)
        if hi is not None:
            nb = (s.request == hi).sum()
            ax.text(1.0, -0.06, f"yellow = one request's {nb} blocks: logically in order, physically all over the pool",
                    transform=ax.transAxes, ha="right", va="top", fontsize=11.5, color=INK2)
        if bs == MAX_SEQ_LEN:
            ax.text(1.0, -0.06, "each row = one request's 2,048-slot reservation",
                    transform=ax.transAxes, ha="right", va="top", fontsize=11.5, color=INK2)
    handles = [Patch(fc=TOKEN, label="holds a token"), Patch(fc=WASTE, label="reserved but empty (wasted)"),
               Patch(fc=FREE, label="free")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    ratio = stats[1][0] / stats[0][0]
    header(fig, f"Same 4 GB of KV memory, {ratio:.1f}× more requests running",
           "Snapshot of the whole KV pool (131,072 token slots) at decoding step 400 of the serving simulation")
    save(fig, "03_memory_map")


# 4. Serving over time: requests in flight and memory holding tokens ------------------------------
def fig_timeline():
    tl = pd.read_csv(DATA / "sim_timeline.csv")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 7.6), sharex=True)
    fig.subplots_adjust(hspace=0.32)
    for bs, color, name in [(MAX_SEQ_LEN, CONTIG, "reserve-max"), (16, PAGED, "paged (16)")]:
        t = tl[tl.block_size == bs]
        a1.plot(t.step, t.running.rolling(25, min_periods=1).mean(), color=color, lw=1.8, label=name)
        a2.plot(t.step, 100 * t.used.rolling(25, min_periods=1).mean() / TOTAL_SLOTS, color=color, lw=1.8)
        last = t.step.iloc[-1]
        a1.axvline(last, color=color, lw=1, ls=(0, (1, 2)))
        a1.annotate(f"all 2,000 done\nat step {last:,}", (last, 0.45), xycoords=("data", "axes fraction"),
                    xytext=(6, 0), textcoords="offset points", fontsize=11.5, va="bottom", color=INK)
    a1.set_ylabel("requests running")
    a2.set_ylabel("% of KV memory\nholding tokens")
    a2.set_ylim(0, 100)
    a2.set_xlabel("decoding step (each step = one forward pass of the model)")
    a1.set_xlim(0, tl.step.max() * 1.08)
    a1.set_ylim(0, None)
    a1.set_title("Requests running at once", fontsize=14)
    a2.set_title("KV memory that holds real tokens", fontsize=14)
    a1.legend(loc="upper right", ncol=2)
    speed = reserve.steps / paged16.steps
    header(fig, f"Same workload, same memory: paged finishes in {speed:.1f}× fewer steps",
           "Serving simulation driven by our BlockManager. 2,000 requests queued at step 0; "
           "25-step rolling average.")
    save(fig, "04_serving_timeline")


# 5. Headline numbers --------------------------------------------------------------------------------
def fig_headline():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    fig.subplots_adjust(wspace=0.45)
    metrics = [
        ("Requests running at once (avg)", reserve.avg_running, paged16.avg_running, "{:,.0f}"),
        ("Reserved KV slots holding a token", 100 * (1 - reserve.waste), 100 * (1 - paged16.waste), "{:.0f}%"),
        ("Decoding steps to serve 2,000 requests", reserve.steps, paged16.steps, "{:,.0f}"),
    ]
    for ax, (title, r, p, fmt) in zip(axes, metrics):
        ax.barh([1, 0], [r, p], height=0.5, color=[CONTIG, PAGED])
        ax.set_yticks([1, 0])
        ax.set_yticklabels(["reserve-max", "paged (16)"], fontsize=13, color=INK)
        ax.set_xlim(0, max(r, p) * 1.3)
        ax.set_xticks([])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        for y, v in [(1, r), (0, p)]:
            ax.text(v + max(r, p) * 0.03, y, fmt.format(v), va="center", fontsize=15, fontweight="semibold")
        ax.set_title(title, fontsize=13.5)
    header(fig, f"Paging: {paged16.avg_running / reserve.avg_running:.1f}× more requests in flight, "
                f"{reserve.steps / paged16.steps:.1f}× fewer steps",
           "Serving simulation, 4 GB KV pool (room for 64 max-length requests), ShareGPT-style lengths")
    save(fig, "05_headline")


# 6. Block size trade-off: memory vs kernel speed --------------------------------------------------
def fig_tradeoff():
    raw = pd.read_csv(DATA / "kernel_block_raw.csv")
    over = paired_overhead(raw, "paged_shuffled", "block_size")
    lookup = paired_overhead(raw, "paged_in_order", "block_size")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    fig.subplots_adjust(wspace=0.32)
    ticks = [1, 4, 16, 64, 256]
    xs = paged_sim.block_size

    ax = axes[0]
    ax.plot(xs, 100 * paged_sim.waste, color=PAGED, marker="o", ms=6, mec="white", mew=1.5)
    ax.axhline(100 * reserve.waste, color=CONTIG, lw=2)
    ax.text(1, 100 * reserve.waste + 2, f"reserve-max {reserve.waste:.0%}", fontsize=12, va="bottom")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of reserved slots left empty")
    ax.set_title("Memory wasted  (lower is better)")

    ax = axes[1]
    ax.plot(xs, paged_sim.avg_running, color=PAGED, marker="o", ms=6, mec="white", mew=1.5)
    ax.axhline(reserve.avg_running, color=CONTIG, lw=2)
    ax.text(1, reserve.avg_running + 4, f"reserve-max {reserve.avg_running:.0f}", fontsize=12, va="bottom")
    ax.set_ylim(0, paged_sim.avg_running.max() * 1.15)
    ax.set_ylabel("requests running at once (avg)")
    ax.set_title("Requests served  (higher is better)")

    ax = axes[2]
    ax.plot(lookup.index, lookup.med, color=IN_ORDER, marker="o", ms=6, mec="white", mew=1.5,
            label="blocks in order (lookup only)")
    ax.fill_between(over.index, over.lo, over.hi, color=PAGED, alpha=0.12, lw=0)
    ax.plot(over.index, over.med, color=PAGED, marker="o", ms=6, mec="white", mew=1.5,
            label="blocks scattered (real server)")
    ax.legend(loc="upper right", fontsize=11)
    ax.axhline(0, color=CONTIG, lw=2)
    ax.text(1, -0.4, "contiguous", fontsize=11.5, va="top", ha="left")
    ax.set_ylabel("% slower than contiguous kernel")
    ax.set_title("Kernel cost  (lower is better)")
    ax.set_ylim(min(-2, over.lo.min() * 1.2), over.hi.max() * 1.15)

    for ax in axes:
        log2_axis(ax, ticks)
        ax.set_xlabel("block size (tokens)")
        ax.axvspan(16 / 1.3, 32 * 1.3, color=INK, alpha=0.05, lw=0)
    axes[0].text(16 * 1.45, 92, "16–32: sweet spot", fontsize=11.5, color=INK2, ha="center")
    header(fig, "Block size trades memory waste against kernel speed",
           "Small blocks waste almost nothing but scatter reads; big blocks read fast but waste memory "
           "like reserve-max. Shaded: 16–32.")
    save(fig, "06_block_size_tradeoff")


# 7. Kernel bandwidth vs block size: where the paging cost comes from ------------------------------
def fig_kernel_block():
    bw = bandwidth(pd.read_csv(DATA / "kernel_block_raw.csv"))
    contig = bw[bw.kernel == "contiguous"].iloc[0]
    peak = bw[bw.kernel == "stream_read"].iloc[0]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    for name, color, label in [("paged_shuffled", PAGED, "paged, blocks scattered (real server)"),
                               ("paged_in_order", IN_ORDER, "paged, blocks in order")]:
        d = bw[bw.kernel == name].sort_values("block_size")
        ax.fill_between(d.block_size, d.lo, d.hi, color=color, alpha=0.12, lw=0)
        ax.plot(d.block_size, d.med, color=color, marker="o", ms=7, mec="white", mew=1.5, label=label)
    ax.axhline(contig.med, color=CONTIG, lw=2, label="contiguous kernel")
    ax.axhline(peak.best, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(1, peak.best + 6, f"plain float4 read of the same bytes (best run): {peak.best:.0f} GB/s",
            fontsize=11.5, color=INK2, va="bottom")
    ax.axhline(SPEC_GBS, color=INK2, lw=1.2, ls=(0, (1, 2)))
    ax.text(1, SPEC_GBS + 6, f"spec sheet peak: {SPEC_GBS} GB/s", fontsize=11.5, color=INK2, va="bottom")
    log2_axis(ax, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    ax.set_ylim(0, SPEC_GBS * 1.1)
    ax.set_xlabel("block size (tokens)")
    ax.set_ylabel("effective bandwidth (GB/s of K and V read)")
    ax.legend(loc="lower right")
    d = bw[bw.kernel == "paged_shuffled"].sort_values("block_size").iloc[0]
    ax.annotate("1-token blocks: every token is a\nrandom jump in memory",
                (d.block_size, d.med), xytext=(30, -70), textcoords="offset points", fontsize=11.5,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    header(fig, "Scattered blocks cost bandwidth only when blocks are tiny",
           "Decode attention, 32 requests × 2,048 tokens, 32 heads × 128 dims, fp32 (2.1 GB of K+V). "
           "Median of 25 interleaved rounds; band = IQR.")
    save(fig, "07_kernel_bandwidth_block_size")


# 8. Kernel time vs context length, CPU vs GPU ------------------------------------------------------
def fig_kernel_seqlen():
    ks = pd.read_csv(DATA / "kernel_seqlen.csv")
    over = paired_overhead(pd.read_csv(DATA / "kernel_seqlen_raw.csv"), "paged", "seq_len")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6))
    fig.subplots_adjust(wspace=0.28)
    series = [("cpu", CPU, "CPU (1 core)"), ("contiguous", CONTIG, "GPU contiguous"),
              ("paged", PAGED, "GPU paged (16)")]
    for name, color, label in series:
        d = ks[ks.kernel == name].sort_values("seq_len")
        a1.plot(d.seq_len, d.ms, color=color, marker="o", ms=7, mec="white", mew=1.5, label=label)
        if name != "cpu":
            a2.plot(d.seq_len, d.gb_per_s, color=color, marker="o", ms=7, mec="white", mew=1.5, label=label)
    for ax in (a1, a2):
        log2_axis(ax, [128, 256, 512, 1024, 2048, 4096, 8192])
        ax.set_xlabel("context length (tokens per request)")
    a1.set_yscale("log")
    a1.set_ylabel("ms per decoding step (16 requests)")
    a1.set_title("Attention time  (log scale)")
    a1.legend(loc="upper left")
    c = ks[(ks.kernel == "cpu") & (ks.seq_len == 2048)].ms.iloc[0]
    g = ks[(ks.kernel == "paged") & (ks.seq_len == 2048)].ms.iloc[0]
    a1.annotate(f"{c / g:.0f}× faster\nthan CPU", (2048, np.sqrt(c * g)), xytext=(10, 0),
                textcoords="offset points", fontsize=12, va="center", ha="left")
    a1.annotate("", (2048, g * 1.15), (2048, c / 1.15),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.2))
    a2.axhline(SPEC_GBS, color=INK2, lw=1.2, ls=(0, (1, 2)))
    a2.text(128, SPEC_GBS + 8, f"spec sheet peak {SPEC_GBS} GB/s", fontsize=11.5, color=INK2, va="bottom")
    a2.set_ylim(0, SPEC_GBS * 1.12)
    a2.set_ylabel("effective bandwidth (GB/s)")
    a2.set_title("GPU bandwidth")
    a2.legend(loc="lower left")
    a2.text(0.98, 0.06, f"paged costs {over.med.median():.0f}% over contiguous\n(median of same-round ratios)",
            transform=a2.transAxes, ha="right", fontsize=12, color=INK)
    header(fig, f"Paged attention costs ~{over.med.median():.0f}% over the contiguous kernel",
           "16 requests, 32 heads × 128 dims, fp32. GPU: RTX 5070 Ti Laptop. Bandwidth = bytes of K+V read / time.")
    save(fig, "08_kernel_context_length")


for f in [fig_workload, fig_block_tables, fig_memory_map, fig_timeline, fig_headline, fig_tradeoff,
          fig_kernel_block, fig_kernel_seqlen]:
    f()
