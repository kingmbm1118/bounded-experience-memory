#!/usr/bin/env python3
"""How the store responds to the shape of the workload, and to its own knobs.

Three sweeps the analysis predicts and the paper should show rather than assert:

    diversity   more routine families means more distinct traces, so the store
                should grow with families and the compression ratio should fall
    deviation   a higher share of one-off variants has the same effect through a
                different mechanism
    schedule    how often the batch variant minimises trades insertion
                throughput against peak memory

Writes ablation_diversity.csv, ablation_deviation.csv and ablation_schedule.csv.
"""

import argparse
import csv
import time

from bench import (REPAIRS, SKETCH_DEPTH, SKETCH_WIDTH, PrefixIndex,
                   StoredTraces, make_stream)
from store import ExperienceStore
from tracegraph import BatchDAWG, IncrementalDAWG


def build(stream, **kw):
    s = ExperienceStore(REPAIRS, width=SKETCH_WIDTH, depth=SKETCH_DEPTH, **kw)
    for i, t in enumerate(stream, 1):
        s.insert(t, when=i)
    return s


def sweep_diversity(values, n, tail, seed):
    rows = []
    for f in values:
        stream = make_stream(n, seed=seed, families=f, tail=tail)
        d, base = build(stream), StoredTraces()
        for t in stream:
            base.insert(t)
        sz = d.contexts.size()
        rows.append({"families": f, "distinct": len(set(stream)),
                     "states": sz["states"], "edges": sz["edges"],
                     "compression": round(base.footprint_bytes()
                                          / d.footprint_bytes(), 1)})
        r = rows[-1]
        print(f"  families={f:>4}  distinct={r['distinct']:>5}  "
              f"states={r['states']:>5}  compression x{r['compression']}")
    return rows


def sweep_deviation(values, n, families, seed):
    rows = []
    for tail in values:
        stream = make_stream(n, seed=seed, families=families, tail=tail)
        d, base = build(stream), StoredTraces()
        for t in stream:
            base.insert(t)
        sz = d.contexts.size()
        rows.append({"tail": tail, "distinct": len(set(stream)),
                     "states": sz["states"],
                     "compression": round(base.footprint_bytes()
                                          / d.footprint_bytes(), 1)})
        r = rows[-1]
        print(f"  tail={tail:<5}  distinct={r['distinct']:>5}  "
              f"states={r['states']:>5}  compression x{r['compression']}")
    return rows


def sweep_schedule(values, n, families, tail, seed):
    """Minimisation interval against throughput and peak size."""
    rows = []
    for every in values:
        stream = make_stream(n, seed=seed, families=families, tail=tail)
        s = ExperienceStore(REPAIRS, width=SKETCH_WIDTH, depth=SKETCH_DEPTH,
                            batch_every=every)
        d = s.contexts
        peak = 0
        t0 = time.perf_counter()
        for i, t in enumerate(stream, 1):
            s.insert(t, when=i)
            if i % max(1, n // 20) == 0:
                peak = max(peak, d.size()["states"])
        dt = time.perf_counter() - t0
        d.minimize()
        rows.append({"every": every or n, "traces_per_s": round(n / dt),
                     "peak_states": peak, "final_states": d.size()["states"]})
        r = rows[-1]
        print(f"  minimise every {str(every or 'never'):>6}  "
              f"{r['traces_per_s']:>7}/s  peak={r['peak_states']:>6}  "
              f"final={r['final_states']:>5}")
    return rows


def sweep_fit(values, n, families, tail, seed):
    """Correction diversity: how often a run applies a repair other than the
    routine's own. The store keeps corrections out of the automaton; the
    whole-trace automaton keeps them in. This is where the two part ways."""
    rows = []
    for fit in values:
        stream = make_stream(n, seed=seed, families=families, tail=tail, fit=fit)
        s = build(stream)
        whole = IncrementalDAWG()
        idx = PrefixIndex()
        for t in stream:
            whole.insert(t)
            idx.insert(t)
        sb = s.footprint_bytes()
        whole_b = whole.footprint_bytes() + s.stats.footprint_bytes()
        rows.append({"deviate": round(1 - fit, 2), "distinct": len(set(stream)),
                     "states": s.contexts.size()["states"],
                     "whole_states": whole.size()["states"],
                     "store_kib": round(sb / 1024),
                     "whole_kib": round(whole_b / 1024),
                     "index_kib": round(idx.footprint_bytes() / 1024),
                     "index_vs_store": round(idx.footprint_bytes() / sb, 2),
                     "index_vs_whole": round(idx.footprint_bytes() / whole_b, 2)})
        print("  ", rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    print("workload diversity (families), n=%d, tail=0.15" % a.n)
    div = sweep_diversity([10, 20, 40, 80, 160], a.n, 0.15, a.seed)
    print("\ndeviation rate (tail), n=%d, families=40" % a.n)
    dev = sweep_deviation([0.0, 0.05, 0.15, 0.30, 0.50], a.n, 40, a.seed)
    print("\nminimisation schedule, n=%d" % a.n)
    sch = sweep_schedule([100, 1000, 5000, 0], a.n, 40, 0.15, a.seed)
    print("\ncorrection diversity, n=50000")
    fit = sweep_fit([1.0, 0.95, 0.9, 0.7, 0.5], 50000, 40, 0.15, a.seed)

    for name, rows in (("diversity", div), ("deviation", dev), ("schedule", sch),
                       ("corrections", fit)):
        p = f"ablation_{name}.csv"
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", p)


if __name__ == "__main__":
    main()
