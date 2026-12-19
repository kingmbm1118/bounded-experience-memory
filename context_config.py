#!/usr/bin/env python3
"""Table 2 with the optional context-term grids included.

The context term of Equation 1 reads four more Count-Min grids of the store's
shape (another depth * width * 8 * 4 bytes). bench.py leaves them out because
its workload records no pipeline context. This script adds them to the store and
to the two structures that share its fixed parts, and leaves the exact
baselines as they are, although an exact table would need its own per-context
counters for the same term, so the ratios here understate the store.

Reads results.csv, writes context_config.csv.
"""
import csv

from bench import SKETCH_DEPTH, SKETCH_WIDTH
from sketch import BoundedStats

EXTRA = BoundedStats(SKETCH_WIDTH, SKETCH_DEPTH).footprint_bytes()


def main():
    rows = []
    for r in csv.DictReader(open("results.csv")):
        store = int(r["dawg_bytes"]) + EXTRA
        rows.append({
            "traces": int(r["traces"]),
            "store_kib": store // 1024,
            "vs_list": round(int(r["baseline_bytes"]) / store, 1),
            "vs_hash": round(int(r["hash_bytes"]) / store, 2),
            "vs_index": round(int(r["index_bytes"]) / store, 2),
            "vs_index_same": round((int(r["index_same_bytes"]) + EXTRA) / store, 2),
            "vs_whole": round((int(r["whole_bytes"]) + EXTRA) / store, 2),
        })
        print(rows[-1])
    with open("context_config.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
