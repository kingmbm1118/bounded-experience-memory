#!/usr/bin/env python3
"""Measured cost of the operations the complexity analysis reasons about.

The analysis claims insertion costs O(|t|) amortised, independent of how much is
already stored, and lookup costs exactly |t| transitions. Both are claims about
this implementation, so both are measured here rather than argued from
pseudocode: insertion cost against trace length, insertion and lookup cost
against repository size, and the number of clones, register probes and merges
each insertion performs.
"""

import argparse
import csv
import time

from bench import REPAIRS, SKETCH_DEPTH, SKETCH_WIDTH, make_stream
from store import ExperienceStore
from tracegraph import IncrementalDAWG


def cost_vs_length(lengths, per_length=2000, seed=0):
    """Insertion cost against |t|, with the repository size held constant."""
    rows = []
    for L in lengths:
        stream = [tuple(f"s{i%12}" for i in range(L)) for _ in range(0)]
        import random
        rng = random.Random(seed + L)
        syms = [f"s{i}" for i in range(12)]
        stream = [tuple(rng.choice(syms) for _ in range(L))
                  for _ in range(per_length)]
        d = IncrementalDAWG()
        t0 = time.perf_counter()
        for t in stream:
            d.insert(t)
        dt = time.perf_counter() - t0
        rows.append({"length": L,
                     "us_per_insert": round(dt / per_length * 1e6, 2),
                     "us_per_symbol": round(dt / per_length / L * 1e6, 3)})
        print(f"  |t|={L:>3}  {rows[-1]['us_per_insert']:>8.2f} us/insert  "
              f"{rows[-1]['us_per_symbol']:>7.3f} us/symbol")
    return rows


def cost_vs_repository(total=200000, step=20000, seed=0, families=40):
    """Insertion and lookup cost as the repository grows."""
    stream = make_stream(total, seed=seed, families=families)
    store = ExperienceStore(REPAIRS, width=SKETCH_WIDTH, depth=SKETCH_DEPTH)
    d = store.contexts
    rows = []
    probes = stream[:200]
    for start in range(0, total, step):
        chunk = stream[start:start + step]
        c0, p0, m0 = d.n_clones, d.n_register_probes, d.n_merges
        t0 = time.perf_counter()
        for i, t in enumerate(chunk, start + 1):
            store.insert(t, when=i)
        dt = time.perf_counter() - t0

        # Lookup is the retrieval the layer serves: walk the context, then
        # collect the corrections the filter reports for it.
        t1 = time.perf_counter()
        for p in probes:
            store.candidates(p[:-2])
        lookup = (time.perf_counter() - t1) / len(probes)

        sz = d.size()
        rows.append({
            "stored": start + len(chunk),
            "states": sz["states"],
            "edges": sz["edges"],
            "us_per_insert": round(dt / len(chunk) * 1e6, 2),
            "us_per_lookup": round(lookup * 1e6, 3),
            "clones_per_insert": round((d.n_clones - c0) / len(chunk), 3),
            "probes_per_insert": round((d.n_register_probes - p0) / len(chunk), 3),
            "merges_per_insert": round((d.n_merges - m0) / len(chunk), 3),
        })
        r = rows[-1]
        print(f"  stored={r['stored']:>7}  states={r['states']:>5}  "
              f"insert={r['us_per_insert']:>7.2f}us  lookup={r['us_per_lookup']:>6.3f}us  "
              f"clones/ins={r['clones_per_insert']:>6.3f}  "
              f"probes/ins={r['probes_per_insert']:>6.2f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=200000)
    ap.add_argument("--step", type=int, default=20000)
    ap.add_argument("--lengths", default="4,8,16,32,64")
    ap.add_argument("--csv-prefix", default="complexity")
    a = ap.parse_args()

    print("insertion cost against trace length")
    by_len = cost_vs_length([int(x) for x in a.lengths.split(",")])
    print("\ninsertion and lookup cost against repository size")
    by_repo = cost_vs_repository(a.total, a.step)

    for name, rows in (("length", by_len), ("repository", by_repo)):
        path = f"{a.csv_prefix}_{name}.csv"
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", path)


if __name__ == "__main__":
    main()
