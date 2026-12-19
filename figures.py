#!/usr/bin/env python3
"""Figures for the paper, drawn from the measured CSVs and nothing else.

Every series here is read from a results file produced by bench.py,
sketch_error.py or complexity.py. No value is typed in by hand.

Vector PDF for the manuscript, 300 dpi PNG alongside for previews.
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito steps, checked with the palette validator: worst all-pairs CVD
# separation dE 11.0 (deutan), normal-vision floor 18.7, all above surface
# contrast 3:1.
BASELINE = "#0072B2"
PROPOSED = "#D55E00"
THIRD = "#009E73"
INK = "#1A1A1A"
MUTED = "#6B6B6B"

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "figure.dpi": 300,
})


def read(path):
    with open(path) as fh:
        return [{k: float(v) if v.replace(".", "").replace("-", "").isdigit() else v
                 for k, v in row.items()} for row in csv.DictReader(fh)]


def save(fig, name):
    os.makedirs("figures", exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}.pdf")


FOURTH = "#CC79A7"


def fig_memory(rows):
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    x = [r["traces"] for r in rows]
    ax.plot(x, [r["baseline_bytes"] / 1024 for r in rows], "-o", color=BASELINE,
            lw=2, ms=5, label="Stored traces (list)")
    ax.plot(x, [r["hash_bytes"] / 1024 for r in rows], "-D", color=FOURTH,
            lw=2, ms=4, label="Hash table of distinct traces")
    ax.plot(x, [r["index_bytes"] / 1024 for r in rows], "-v", color=THIRD,
            lw=2, ms=5, label="Table keyed by failure context")
    ax.plot(x, [r["whole_bytes"] / 1024 for r in rows], ":^", color=MUTED,
            lw=2, ms=5, label="Whole-trace automaton")
    ax.plot(x, [r["dawg_bytes"] / 1024 for r in rows], "-s", color=PROPOSED,
            lw=2.4, ms=6, label="Experience store")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Traces observed")
    ax.set_ylabel("Memory held (KiB)")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=7.5)
    last = rows[-1]
    ax.text(0.98, 0.04,
            f"at {int(last['traces']):,} traces: ×{last['compression_hash']:.1f} vs hash, "
            f"×{last['compression_index']:.1f} vs context table",
            transform=ax.transAxes, ha="right", va="bottom",
            color=PROPOSED, fontsize=7.5)
    save(fig, "memory_scaling")


def fig_retrieval(rows):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    x = [r["traces"] for r in rows]
    ax.plot(x, [r["baseline_ops"] for r in rows], "-o", color=BASELINE, lw=2,
            ms=5, label="Scan over stored traces")
    ax.plot(x, [r["hash_ops"] for r in rows], "-D", color=FOURTH, lw=2, ms=4,
            label="Hash probe")
    ax.plot(x, [r["dawg_ops"] for r in rows], "-s", color=PROPOSED, lw=2.4,
            ms=6, label="Store: walk, filter, sketch")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Traces observed")
    ax.set_ylabel("Operations per query")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title("Exact-trace lookup", fontsize=9, color=MUTED)

    ax2.plot(x, [r["hash_prefix_ops"] for r in rows], "-D", color=FOURTH, lw=2,
             ms=4, label="Hash table: scan every key")
    ax2.plot(x, [r["index_prefix_ops"] for r in rows], "-v", color=THIRD, lw=2,
             ms=5, label="Context table: probe, read list")
    ax2.plot(x, [r["dawg_prefix_ops"] for r in rows], "-s", color=PROPOSED,
             lw=2.4, ms=6, label="Store: walk, query filter")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Traces observed")
    ax2.grid(True, which="both", ls="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.5)
    ax2.set_title("Failure $\\rightarrow$ correction query", fontsize=9,
                  color=MUTED)
    fig.tight_layout()
    save(fig, "retrieval_cost")


def fig_quality(curve, simplex_rows, quality):
    """What retrieval is worth, not what it costs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    ax1.plot([r["traces"] for r in curve], [r["p_at_1"] for r in curve], "-o",
             color=PROPOSED, lw=2, ms=5, label="precision@1")
    ax1.plot([r["traces"] for r in curve], [r["p_at_3"] for r in curve], "-s",
             color=THIRD, lw=2, ms=5, label="precision@3")
    ax1.axhline(1 / 6, ls="--", lw=1.2, color=MUTED)
    ax1.text(curve[0]["traces"], 1 / 6 + 0.03, "random choice", fontsize=7.5,
             color=MUTED)
    ax1.set_xscale("log")
    ax1.set_ylim(0, 1.08)
    ax1.set_xlabel("Traces of history available")
    ax1.set_ylabel("Correct repair retrieved")
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    ax1.legend(loc="center right", fontsize=8)
    ax1.set_title("Advice quality against evidence", fontsize=9, color=MUTED)

    vals = sorted(r["p_at_1_tune"] for r in simplex_rows)
    ax2.plot(range(len(vals)), vals, lw=2, color=BASELINE)
    dep = [r for r in quality if str(r["variant"]).startswith("deployed at")]
    if dep:
        y = dep[0]["p_at_1"]
        ax2.axhline(y, ls="--", lw=1.4, color=PROPOSED)
        ax2.text(2, y + 0.015, f"deployed weights ({y:.2f})", fontsize=7.5,
                 color=PROPOSED)
    ax2.set_xlabel("Weight vectors, ordered by score")
    ax2.set_ylabel("precision@1")
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.set_title("Sensitivity over the weight simplex", fontsize=9, color=MUTED)

    fig.tight_layout()
    save(fig, "retrieval_quality")


def fig_sketch(rows):
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = [r["width"] for r in rows]
    ax.plot(x, [r["bound_abs"] for r in rows], "--", color=MUTED, lw=1.5,
            label=r"Bound $\varepsilon N$")
    ax.plot(x, [r["max_error"] for r in rows], "-o", color=PROPOSED, lw=2, ms=5,
            label="Largest observed error")
    ax.plot(x, [max(r["mean_error"], 0.01) for r in rows], "-s", color=THIRD,
            lw=2, ms=5, label="Mean observed error")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Sketch width $w$ (counters per row, depth 4)")
    ax.set_ylabel("Absolute count error")
    ax.grid(True, which="both", ls="--", alpha=0.5)
    ax.legend(loc="lower left")
    save(fig, "sketch_error")


def fig_insert(rows):
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = [r["stored"] for r in rows]
    ax.plot(x, [r["us_per_insert"] for r in rows], "-o", color=PROPOSED, lw=2,
            ms=5, label="Insertion")
    ax.plot(x, [r["us_per_lookup"] for r in rows], "-s", color=THIRD, lw=2,
            ms=5, label="Lookup")
    ax.set_xlabel("Traces already stored")
    ax.set_ylabel("Time per operation (µs)")
    ax.set_ylim(0, max(r["us_per_insert"] for r in rows) * 1.35)
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(loc="upper left", ncol=2)
    save(fig, "operation_cost")


def fig_ablation(div, corr):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))

    ax1.plot([r["families"] for r in div], [r["compression"] for r in div],
             "-o", color=PROPOSED, lw=2, ms=5)
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Routine families in the workload")
    ax1.set_ylabel("Compression vs stored traces")
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    ax1.set_title("Store tracks diversity", fontsize=9, color=MUTED)

    x = [100 * r["deviate"] for r in corr]
    ax2.plot(x, [r["whole_kib"] for r in corr], ":^", color=MUTED, lw=2, ms=5,
             label="Whole-trace automaton")
    ax2.plot(x, [r["index_kib"] for r in corr], "-v", color=THIRD, lw=2, ms=5,
             label="Context table")
    ax2.plot(x, [r["store_kib"] for r in corr], "-s", color=PROPOSED, lw=2.4,
             ms=6, label="Experience store")
    ax2.set_xlabel("Runs applying a non-routine correction (%)")
    ax2.set_ylabel("Memory held (KiB)")
    ax2.set_ylim(0, max(r["whole_kib"] for r in corr) * 1.15)
    ax2.grid(True, ls="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=7.5)
    ax2.set_title("Corrections kept out of the automaton", fontsize=9,
                  color=MUTED)

    fig.tight_layout()
    save(fig, "ablation")


def fig_normalisation(rows):
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    x = range(len(rows))
    labels = [r["level"] for r in rows]
    ax.bar([i - 0.19 for i in x], [r["states_vs_strict"] for r in rows],
           width=0.38, color=PROPOSED, label="Consolidation vs strict")
    ax.bar([i + 0.19 for i in x], [r["purity"] for r in rows],
           width=0.38, color=BASELINE, label="Purity")
    for i, r in enumerate(rows):
        ax.text(i - 0.19, r["states_vs_strict"] + 0.03,
                f"{r['states_vs_strict']:.2f}", ha="center", fontsize=8,
                color=INK)
        ax.text(i + 0.19, r["purity"] + 0.03, f"{r['purity']:.2f}",
                ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Ratio")
    ax.set_ylim(0, 2.3)
    ax.grid(True, axis="y", ls="--", alpha=0.5)
    ax.legend(loc="upper center", ncol=2)
    save(fig, "normalisation")


def main():
    print("drawing from measured CSVs")
    fig_memory(read("results.csv"))
    fig_retrieval(read("results.csv"))
    fig_sketch(read("sketch_results.csv"))
    fig_insert(read("complexity_repository.csv"))
    fig_ablation(read("ablation_diversity.csv"), read("ablation_corrections.csv"))
    fig_normalisation(read("normalisation.csv"))
    fig_quality(read("retrieval_curve.csv"), read("retrieval_simplex.csv"),
                read("retrieval_quality.csv"))


if __name__ == "__main__":
    main()
