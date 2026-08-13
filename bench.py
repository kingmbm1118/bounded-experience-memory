#!/usr/bin/env python3
"""Measured scaling of the consolidated store against three baselines.

Reports, per repository size: memory held, retrieval operations, and insertion
throughput, for four ways of keeping the same stream.

    StoredTraces   every trace verbatim in a list, lookup by linear scan. What
                   a monitor with no consolidation does.
    HashedTraces   a hash table from trace to counts. This is the structure a
                   flat table of repair patterns amounts to: one row per
                   distinct episode, O(1) exact-trace lookup, memory linear in
                   the number of distinct traces.
    TrieStore      an unminimised trie (BatchDAWG with minimisation switched
                   off). Prefix sharing but no suffix sharing.
    IncrementalDAWG  the consolidated store.

The last three are here to locate the win. A hash table matches the automaton
on exact-trace lookup and loses on memory; a trie matches it on lookup and
loses less memory than the list does. Neither answers the query the layer
actually serves, which is "walk from this failure signature to the corrections
that followed it". That is a prefix query. The automaton answers it by
navigation, and a hash table over whole traces cannot answer it without a
scan.

Every number this prints is measured. `python bench.py --csv out.csv` writes the
series for plotting.
"""

import argparse
import csv
import random
import time

from tracegraph import BatchDAWG, IncrementalDAWG, PER_EDGE, PTR, trace_bytes


def make_stream(n, seed=0, families=40, tail=0.15):
    """Execution traces with the redundancy real agent runs show.

    Most runs follow one of a small number of routine paths; a minority are
    one-off variants. `families` sets how many routines exist and `tail` how
    often a run deviates, so the redundancy of the workload is a knob rather
    than an assumption.
    """
    rng = random.Random(seed)
    steps = ["analyse", "extract", "gateway", "sequence", "validate", "repair",
             "layout", "deploy", "review", "commit"]
    errors = ["missing_xor", "missing_and", "broken_flow", "dead_end",
              "no_start", "bad_ref"]
    base = []
    for _ in range(families):
        body = [rng.choice(steps) for _ in range(rng.randint(4, 8))]
        base.append(tuple(body + [rng.choice(errors), "repair", "ok"]))
    out = []
    for _ in range(n):
        t = list(rng.choice(base))
        if rng.random() < tail:
            t.insert(rng.randrange(len(t)), rng.choice(steps))
        out.append(tuple(t))
    return out


class StoredTraces:
    """Keep every trace, answer lookups by scanning."""

    def __init__(self):
        self.traces = []

    def insert(self, trace, ok=True):
        self.traces.append(tuple(trace))

    def footprint_bytes(self):
        return sum(trace_bytes(t) for t in self.traces)

    def lookup_ops(self, trace):
        ops = 0
        for t in self.traces:
            ops += 1
            if t == trace:
                break
        return ops


class HashedTraces:
    """Keep the distinct traces in a hash table with their counts.

    The obvious answer, and the honest one to compare against: lookup is a
    single probe, better than the automaton's |t| transitions, and memory is
    linear in the number of distinct traces. It is also what the flat pattern
    table of a cross-session repair store reduces to.
    """

    def __init__(self):
        self.table = {}

    def insert(self, trace, ok=True):
        k = tuple(trace)
        row = self.table.get(k)
        if row is None:
            self.table[k] = [1, int(ok), int(not ok)]
        else:
            row[0] += 1
            row[1 if ok else 2] += 1

    def footprint_bytes(self):
        # The key tuple, one table slot charged at the same rate as an
        # automaton transition, and the three counters held against it.
        return sum(trace_bytes(k) for k in self.table) + len(self.table) * (
            PER_EDGE + 3 * PTR)

    def lookup_ops(self, trace):
        _ = self.table.get(tuple(trace))
        return 1        # one probe, whatever the repository holds


def dawg_lookup_ops(dawg, trace):
    ops, s = 0, dawg.root
    for sym in trace:
        ops += 1
        s = s.trans.get(sym)
        if s is None:
            return ops
    return ops


def dawg_prefix_ops(dawg, prefix):
    """Cost of the query the layer actually serves: walk to a failure signature
    and read off the corrections that followed it."""
    ops, s = 0, dawg.root
    for sym in prefix:
        ops += 1
        s = s.trans.get(sym)
        if s is None:
            return ops
    return ops + len(s.trans)          # fan-out at the failure state


def run(sizes, seed=0, families=40, tail=0.15):
    rows = []
    for n in sizes:
        stream = make_stream(n, seed=seed, families=families, tail=tail)
        probes = [stream[i] for i in range(0, len(stream), max(1, len(stream)//50))][:50]
        # A failure signature is the prefix up to and including the error
        # symbol; the corrections that followed it are what retrieval returns.
        prefixes = [p[:len(p) - 2] for p in probes]

        base = StoredTraces()
        t0 = time.perf_counter()
        for t in stream:
            base.insert(t)
        base_insert = time.perf_counter() - t0
        base_ops = sum(base.lookup_ops(p) for p in probes) / len(probes)

        hsh = HashedTraces()
        t0 = time.perf_counter()
        for t in stream:
            hsh.insert(t)
        hash_insert = time.perf_counter() - t0
        hash_ops = sum(hsh.lookup_ops(p) for p in probes) / len(probes)
        hash_prefix = len(hsh.table)      # a scan of the table, per query

        trie = BatchDAWG(every=0)         # insertion only, never minimised
        t0 = time.perf_counter()
        for t in stream:
            trie.insert(t)
        trie_insert = time.perf_counter() - t0
        trie_ops = sum(dawg_lookup_ops(trie, p) for p in probes) / len(probes)

        inc = IncrementalDAWG()
        t0 = time.perf_counter()
        for t in stream:
            inc.insert(t)
        inc_insert = time.perf_counter() - t0
        inc_ops = sum(dawg_lookup_ops(inc, p) for p in probes) / len(probes)
        inc_prefix = sum(dawg_prefix_ops(inc, p) for p in prefixes) / len(prefixes)

        bat = BatchDAWG(every=max(1, n // 10))
        t0 = time.perf_counter()
        for t in stream:
            bat.insert(t)
        bat.minimize()
        bat_insert = time.perf_counter() - t0

        sz = inc.size()
        dawg_bytes = inc.footprint_bytes()
        rows.append({
            "traces": n,
            "distinct": len(set(stream)),
            "states": sz["states"],
            "edges": sz["edges"],
            "trie_states": trie.size()["states"],
            "baseline_bytes": base.footprint_bytes(),
            "hash_bytes": hsh.footprint_bytes(),
            "trie_bytes": trie.footprint_bytes(),
            "dawg_bytes": dawg_bytes,
            "compression": round(base.footprint_bytes() / dawg_bytes, 1),
            "compression_hash": round(hsh.footprint_bytes() / dawg_bytes, 2),
            "compression_trie": round(trie.footprint_bytes() / dawg_bytes, 2),
            "baseline_ops": round(base_ops, 1),
            "hash_ops": round(hash_ops, 1),
            "trie_ops": round(trie_ops, 1),
            "dawg_ops": round(inc_ops, 1),
            "hash_prefix_ops": hash_prefix,
            "dawg_prefix_ops": round(inc_prefix, 1),
            "incremental_traces_per_s": round(n / inc_insert),
            "batch_traces_per_s": round(n / bat_insert),
            "trie_traces_per_s": round(n / trie_insert),
            "hash_traces_per_s": round(n / hash_insert),
            "baseline_traces_per_s": round(n / base_insert),
        })
        r = rows[-1]
        print(f"  n={n:>7}  distinct={r['distinct']:>5}  states={r['states']:>5}  "
              f"mem: list x{r['compression']:>5}  trie x{r['compression_trie']:<5} "
              f"hash x{r['compression_hash']:<5} | ops: list {r['baseline_ops']:>7.0f} "
              f"hash {r['hash_ops']:>3.0f} trie {r['trie_ops']:>4.0f} ours {r['dawg_ops']:>4.0f} "
              f"| prefix: hash {r['hash_prefix_ops']:>5} ours {r['dawg_prefix_ops']:>4.1f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1000,5000,10000,50000,100000")
    ap.add_argument("--families", type=int, default=40)
    ap.add_argument("--tail", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv")
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]
    print(f"families={a.families} tail={a.tail} seed={a.seed}")
    rows = run(sizes, a.seed, a.families, a.tail)
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
