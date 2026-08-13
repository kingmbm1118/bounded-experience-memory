#!/usr/bin/env python3
"""Does the sketch honour its bound, and what does it cost in accuracy?

Compares every sketch estimate against the exact count for the same stream and
reports three things the paper needs: whether any estimate undercounts (the
guarantee says none can), how far the worst overcount sits inside the eps * N
bound, and the memory saved against the exact table.
"""

import argparse
import csv

from bench import make_stream
from sketch import BoundedStats, exact_counts


def measure(stream, width, depth):
    exact = exact_counts(stream)
    stats = BoundedStats(width=width, depth=depth)
    for t in stream:
        stats.record(t)

    n = len(stream)
    bound = stats.error_bound()
    errors = []
    under = 0
    over_bound = 0
    for k, true in exact.items():
        est = stats.get(k)["count"]
        err = est - true
        if err < 0:
            under += 1
        if err > bound:
            over_bound += 1
        errors.append(err)

    exact_bytes = sum(64 + 8 * len(k) for k in exact)   # key plus a counter
    return {
        "traces": n,
        "distinct": len(exact),
        "width": width,
        "depth": depth,
        "eps": round(stats.count.eps, 5),
        "delta": round(stats.count.delta, 5),
        "bound_abs": round(bound, 1),
        "max_error": max(errors),
        "mean_error": round(sum(errors) / len(errors), 3),
        "exact_matches": sum(1 for e in errors if e == 0),
        "undercounts": under,
        "over_bound": over_bound,
        # The bound is probabilistic: delta of the queries are allowed to
        # exceed eps * N. Reporting the count of violations without the rate it
        # is permitted invites the reading that any violation is a failure.
        "over_bound_rate": round(over_bound / len(exact), 5),
        "over_bound_allowed": round(stats.count.delta, 5),
        "sketch_bytes": stats.footprint_bytes(),
        "exact_bytes": exact_bytes,
        "bytes_ratio": round(exact_bytes / stats.footprint_bytes(), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=int, default=50000)
    ap.add_argument("--families", type=int, default=40)
    ap.add_argument("--widths", default="256,512,1024,2048,4096")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--csv")
    a = ap.parse_args()

    stream = make_stream(a.traces, families=a.families)
    rows = []
    print(f"stream={a.traces} distinct={len(set(stream))} depth={a.depth}")
    for w in [int(x) for x in a.widths.split(",")]:
        r = measure(stream, w, a.depth)
        rows.append(r)
        print(f"  width={w:>5}  eps={r['eps']:.4f}  bound={r['bound_abs']:>8.0f}  "
              f"max_err={r['max_error']:>6}  mean_err={r['mean_error']:>8.3f}  "
              f"exact={r['exact_matches']:>5}/{r['distinct']:<5}  "
              f"under={r['undercounts']}  over_bound={r['over_bound']}  "
              f"mem x{r['bytes_ratio']}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
