#!/usr/bin/env python3
"""The experience store: a context automaton with its relations held beside it.

A trace is a failure context followed by a correction and an outcome,

    pi(f) . a . o      pi(f) = the steps that led to the failure, ending in its
                       normalised signature; a = the correction; o = ok | fail.

Only the contexts go into the automaton. Putting the correction and outcome in
as well makes the right language of every failure state the set of corrections
seen there, which differs from context to context, so the suffix sharing that
makes the automaton small is lost as soon as corrections vary (bench.py measures
this as the `trace automaton`). The correction relation goes in a Bloom filter
keyed by (context, correction), and the counts in the Count-Min grids keyed by
the full trace, so both are fixed in size before the first insertion.

Exact for: whether a failure context has been seen.
One-sided for: which corrections were applied there (Bloom, false positives
only) and how often each succeeded (Count-Min, overestimates only).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from sketch import BloomFilter, BoundedStats
from tracegraph import BatchDAWG, IncrementalDAWG

OUTCOMES = ("ok", "fail")


class ExperienceStore:
    def __init__(self, repairs: Sequence[str], width: int = 2048, depth: int = 4,
                 bloom_bits: int = 1 << 17, bloom_hashes: int = 4, seed: int = 0,
                 batch_every: int = None):
        self.repairs = list(repairs)
        self.contexts = (IncrementalDAWG() if batch_every is None
                         else BatchDAWG(every=batch_every))
        self.applied = BloomFilter(bloom_bits, bloom_hashes, seed)
        self.stats = BoundedStats(width=width, depth=depth, seed=seed)
        self.traces = 0

    @staticmethod
    def split(trace: Sequence[str]) -> Tuple[Tuple[str, ...], str, str]:
        return tuple(trace[:-2]), trace[-2], trace[-1]

    def insert(self, trace: Sequence[str], when: int = 0) -> None:
        ctx, a, o = self.split(trace)
        self.traces += 1
        if not self.contexts.accepts(ctx):
            self.contexts.insert(ctx)
        self.applied.add(ctx + (a,))
        self.stats.record(tuple(trace), ok=(o == "ok"), when=when)

    def seen(self, ctx: Sequence[str]) -> bool:
        return self.contexts.accepts(tuple(ctx))

    def candidates(self, ctx: Sequence[str]) -> List[str]:
        """Corrections applied after this context: walk, then |R| filter probes."""
        ctx = tuple(ctx)
        if not self.contexts.accepts(ctx):
            return []
        return [a for a in self.repairs if ctx + (a,) in self.applied]

    def lookup_ops(self, trace: Sequence[str]) -> int:
        ctx, _, _ = self.split(trace)
        return len(ctx) + 1 + self.stats.count.depth     # walk, filter, sketch

    def navigation_ops(self, ctx: Sequence[str]) -> int:
        return len(ctx) + len(self.repairs)               # walk, |R| probes

    def footprint_bytes(self) -> int:
        return (self.contexts.footprint_bytes() + self.applied.footprint_bytes()
                + self.stats.footprint_bytes())
