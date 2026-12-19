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

from sketch import BoundedStats
from store import ExperienceStore
from tracegraph import BatchDAWG, IncrementalDAWG, PER_EDGE, PTR, trace_bytes

# Counters held per distinct trace by every exact structure: occurrences,
# successes, failures and last use, the same four the sketches hold.
COUNTERS = 4
SKETCH_WIDTH = 2048
SKETCH_DEPTH = 4


REPAIRS = ["insert_element", "reconnect_flow", "add_namespace",
           "add_history_ttl", "set_executable", "add_diagram_shape"]


def make_stream(n, seed=0, families=40, tail=0.15, fit=0.7):
    """Execution traces with the redundancy real agent runs show.

    Most runs follow one of a small number of routine paths; a minority are
    one-off variants. `families` sets how many routines exist and `tail` how
    often a run deviates, so the redundancy of the workload is a knob rather
    than an assumption.

    A routine is a step sequence ending in a failure signature. The correction
    applied to it is drawn from the six repair actions of the deployed
    framework: the routine's own fitting repair with probability `fit`, any of
    the six otherwise. A fitting repair succeeds three times in four and any
    other one time in four, and the outcome is the last symbol. A failure state
    therefore has up to six outgoing corrections, so the failure-to-correction
    query has a real fan-out to read.
    """
    rng = random.Random(seed)
    steps = ["analyse", "extract", "gateway", "sequence", "validate", "repair",
             "layout", "deploy", "review", "commit"]
    errors = ["missing_xor", "missing_and", "broken_flow", "dead_end",
              "no_start", "bad_ref"]
    base = []
    for _ in range(families):
        body = [rng.choice(steps) for _ in range(rng.randint(4, 8))]
        base.append((body + [rng.choice(errors)], rng.choice(REPAIRS)))
    out = []
    for _ in range(n):
        prefix, fitting = rng.choice(base)
        t = list(prefix)
        if rng.random() < tail:
            t.insert(rng.randrange(len(t)), rng.choice(steps))
        fix = fitting if rng.random() < fit else rng.choice(REPAIRS)
        ok = rng.random() < (0.75 if fix == fitting else 0.25)
        out.append(tuple(t + [fix, "ok" if ok else "fail"]))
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
            self.table[k] = [1, int(ok), int(not ok), 0]
        else:
            row[0] += 1
            row[1 if ok else 2] += 1

    def footprint_bytes(self):
        # The key tuple, one table slot charged at the same rate as an
        # automaton transition, and the four counters held against it.
        return sum(trace_bytes(k) for k in self.table) + len(self.table) * (
            PER_EDGE + COUNTERS * PTR)

    def lookup_ops(self, trace):
        _ = self.table.get(tuple(trace))
        return 1        # one probe, whatever the repository holds


class PrefixIndex:
    """A second table keyed by the failure prefix, beside HashedTraces.

    This is the strongest hash-based answer to the failure-to-correction query:
    one probe reaches the prefix, and its entry lists the corrections that
    followed it with their counters. Its cost is memory, one slot per distinct
    prefix plus one per (prefix, correction) pair.
    """

    def __init__(self):
        self.index = {}

    def insert(self, trace, ok=True):
        self.index.setdefault(tuple(trace[:-2]), set()).add(trace[-2])

    def footprint_bytes(self):
        pairs = sum(len(v) for v in self.index.values())
        return (sum(trace_bytes(k) for k in self.index)
                + len(self.index) * PER_EDGE
                + pairs * (PER_EDGE + COUNTERS * PTR))

    def prefix_ops(self, prefix):
        return 1 + len(self.index.get(tuple(prefix), ()))   # probe, read list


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


def run(sizes, seed=0, families=40, tail=0.15, fit=0.7):
    rows = []
    for n in sizes:
        stream = make_stream(n, seed=seed, families=families, tail=tail, fit=fit)
        probes = [stream[i] for i in range(0, len(stream), max(1, len(stream)//50))][:50]
        # The failure context is the trace up to and including the error
        # symbol; the corrections that followed it are what retrieval returns.
        contexts = [p[:-2] for p in probes]
        distinct = set(stream)

        base = StoredTraces()
        for t in stream:
            base.insert(t)
        base_ops = sum(base.lookup_ops(p) for p in probes) / len(probes)

        hsh = HashedTraces()
        t0 = time.perf_counter()
        for t in stream:
            hsh.insert(t)
        hash_insert = time.perf_counter() - t0

        idx = PrefixIndex()
        for t in stream:
            idx.insert(t)
        idx_nav = sum(idx.prefix_ops(c) for c in contexts) / len(contexts)

        store = ExperienceStore(REPAIRS, width=SKETCH_WIDTH, depth=SKETCH_DEPTH)
        t0 = time.perf_counter()
        for i, t in enumerate(stream, 1):
            store.insert(t, when=i)
        store_insert = time.perf_counter() - t0
        store_ops = sum(store.lookup_ops(p) for p in probes) / len(probes)
        store_nav = sum(store.navigation_ops(c) for c in contexts) / len(contexts)
        fixed = store.applied.footprint_bytes() + store.stats.footprint_bytes()

        batch = ExperienceStore(REPAIRS, width=SKETCH_WIDTH, depth=SKETCH_DEPTH,
                                batch_every=max(1, n // 10))
        t0 = time.perf_counter()
        for i, t in enumerate(stream, 1):
            batch.insert(t, when=i)
        batch.contexts.minimize()
        batch_insert = time.perf_counter() - t0

        # The same store with an unminimised trie for the contexts: the price of
        # minimisation, everything else equal.
        trie = BatchDAWG(every=0)
        for c in {t[:-2] for t in stream}:
            trie.insert(c)
        trie_bytes = trie.footprint_bytes() + fixed

        # The prefix table with the same fixed relations beside it: contexts as
        # hash keys instead of automaton paths, everything else equal.
        index_same = (sum(trace_bytes(k) for k in idx.index)
                      + len(idx.index) * PER_EDGE + fixed)

        # The earlier design: whole traces, correction and outcome included, in
        # one automaton, with the same sketches.
        whole = IncrementalDAWG()
        t0 = time.perf_counter()
        for t in stream:
            whole.insert(t)
        whole_insert = time.perf_counter() - t0
        whole_bytes = whole.footprint_bytes() + store.stats.footprint_bytes()

        sb = store.footprint_bytes()
        sz = store.contexts.size()
        rows.append({
            "traces": n,
            "distinct": len(distinct),
            "contexts": len(idx.index),
            "pairs": sum(len(v) for v in idx.index.values()),
            "states": sz["states"],
            "edges": sz["edges"],
            "whole_states": whole.size()["states"],
            "baseline_bytes": base.footprint_bytes(),
            "hash_bytes": hsh.footprint_bytes(),
            "index_bytes": idx.footprint_bytes(),
            "index_same_bytes": index_same,
            "trie_bytes": trie_bytes,
            "whole_bytes": whole_bytes,
            "automaton_bytes": store.contexts.footprint_bytes(),
            "fixed_bytes": fixed,
            "dawg_bytes": sb,
            "compression": round(base.footprint_bytes() / sb, 1),
            "compression_hash": round(hsh.footprint_bytes() / sb, 2),
            "compression_index": round(idx.footprint_bytes() / sb, 2),
            "compression_index_same": round(index_same / sb, 2),
            "compression_trie": round(trie_bytes / sb, 2),
            "compression_whole": round(whole_bytes / sb, 2),
            "bloom_fp": round(store.applied.fp_rate(), 6),
            "baseline_ops": round(base_ops, 1),
            "hash_ops": 1.0,
            "dawg_ops": round(store_ops, 1),
            "hash_prefix_ops": len(hsh.table),
            "index_prefix_ops": round(idx_nav, 1),
            "dawg_prefix_ops": round(store_nav, 1),
            "incremental_traces_per_s": round(n / store_insert),
            "batch_traces_per_s": round(n / batch_insert),
            "whole_traces_per_s": round(n / whole_insert),
            "hash_traces_per_s": round(n / hash_insert),
        })
        r = rows[-1]
        print(f"  n={n:>7} distinct={r['distinct']:>6} contexts={r['contexts']:>5} "
              f"states={r['states']:>5} | mem x list {r['compression']:>5} "
              f"hash {r['compression_hash']:<5} index {r['compression_index']:<5} "
              f"index+same {r['compression_index_same']:<5} trie {r['compression_trie']:<5} "
              f"whole {r['compression_whole']:<5} | ops list {r['baseline_ops']:>7.0f} "
              f"ours {r['dawg_ops']:>4.1f} | nav hash {r['hash_prefix_ops']:>6} "
              f"index {r['index_prefix_ops']:>4.1f} ours {r['dawg_prefix_ops']:>4.1f} "
              f"| {r['incremental_traces_per_s']}/s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1000,5000,10000,50000,200000")
    ap.add_argument("--families", type=int, default=40)
    ap.add_argument("--tail", type=float, default=0.15)
    ap.add_argument("--fit", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv")
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]
    print(f"families={a.families} tail={a.tail} fit={a.fit} seed={a.seed}")
    rows = run(sizes, a.seed, a.families, a.tail, a.fit)
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
