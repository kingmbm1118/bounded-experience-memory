#!/usr/bin/env python3
"""Bounded statistics for the consolidated store.

The automaton compresses structure but cannot carry per-trace statistics.
Minimisation merges two states exactly when their futures agree, whatever
reached them, so a merged state cannot say how often one particular trace
occurred. Keeping an exact table beside it restores growth linear in the number
of distinct traces, which is the growth the design set out to remove.

A Count-Min sketch fixes the table size in advance and pays for it in accuracy.
For a sketch of `depth` rows and `width` columns over a stream of total weight N:

    estimate(x) >= true(x)                                always
    estimate(x) <= true(x) + eps * N   with probability   1 - delta

where eps = e / width and delta = exp(-depth). The estimate never undercounts, so
a repair the store recommends was genuinely seen at least as often as claimed;
the error is one-sided in the safe direction. Memory is depth * width counters
regardless of how many distinct traces arrive, which is what makes the footprint
bound hold for an unbounded stream.

Conservative update is applied on increment: only the smallest counters among
the d that a key touches are raised. It preserves the one-sided guarantee and
reduces observed error, at no extra memory.

Reference: Cormode and Muthukrishnan, "An improved data stream summary: the
count-min sketch and its applications", J. Algorithms 55(1), 2005.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Dict, Iterable, List, Sequence, Tuple

Trace = Sequence[str]


class CountMinSketch:
    def __init__(self, width: int = 2048, depth: int = 4, seed: int = 0):
        if width < 1 or depth < 1:
            raise ValueError("width and depth must be positive")
        # Multiply-shift needs a power-of-two range, so round up. Rounding up
        # only ever tightens eps.
        width = 1 << max(1, (width - 1).bit_length())
        self._shift = 64 - width.bit_length() + 1
        rng = random.Random(seed)
        self._hashes = [((rng.getrandbits(64) | 1), rng.getrandbits(64))
                        for _ in range(depth)]
        self.width = width
        self.depth = depth
        self.seed = seed
        self.rows: List[List[int]] = [[0] * width for _ in range(depth)]
        self.total = 0

    # -- guarantees ------------------------------------------------------

    @property
    def eps(self) -> float:
        """Additive error as a fraction of the total stream weight."""
        return math.e / self.width

    @property
    def delta(self) -> float:
        """Probability that a query exceeds the eps * N bound."""
        return math.exp(-self.depth)

    def error_bound(self) -> float:
        """Absolute additive error the bound allows at the current weight."""
        return self.eps * self.total

    @classmethod
    def for_guarantee(cls, eps: float, delta: float, seed: int = 0) -> "CountMinSketch":
        """Smallest sketch meeting a requested (eps, delta)."""
        width = int(math.ceil(math.e / eps))
        depth = int(math.ceil(math.log(1.0 / delta)))
        return cls(width=width, depth=depth, seed=seed)

    # -- operations ------------------------------------------------------

    def _cells(self, key: Tuple[str, ...]) -> List[int]:
        """Multiply-shift hashing, one independent function per row.

        The Count-Min bound assumes the rows use independent hash functions.
        Deriving them from a single value by xor-ing a constant, as a first cut
        of this code did, leaves them correlated: the measured share of queries
        exceeding eps * N came out at 15% where delta permits 1.8%. Each row now
        draws its own odd multiplier and takes the high bits of a * x + b, which
        is 2-universal, and the key is hashed with blake2b so results do not
        depend on PYTHONHASHSEED.
        """
        x = int.from_bytes(
            hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest(),
            "big")
        return [((a * x + b) & 0xFFFFFFFFFFFFFFFF) >> self._shift
                for a, b in self._hashes]

    def add(self, key: Trace, n: int = 1) -> None:
        k = tuple(key)
        cells = self._cells(k)
        self.total += n
        # Conservative update: raise only the counters that are at the minimum.
        current = min(self.rows[i][c] for i, c in enumerate(cells))
        target = current + n
        for i, c in enumerate(cells):
            if self.rows[i][c] < target:
                self.rows[i][c] = target

    def estimate(self, key: Trace) -> int:
        k = tuple(key)
        return min(self.rows[i][c] for i, c in enumerate(self._cells(k)))

    def footprint_bytes(self) -> int:
        """Counters only: the size is fixed at construction and never grows."""
        return self.depth * self.width * 8


class MaxSketch(CountMinSketch):
    """Last-use time in the same fixed geometry, by max instead of sum.

    Ranking needs the age of a path as well as its counts. Holding a timestamp
    per distinct trace would restore the linear table the sketch exists to
    remove, so the timestamp goes in a grid of the same shape, each cell keeping
    the largest value written to it. A collision can only make a path look more
    recent than it is, never staler, which is the same direction the count
    sketch errs in: ranking can promote a candidate but never suppress one.
    """

    def touch(self, key: Trace, when: int) -> None:
        for i, c in enumerate(self._cells(tuple(key))):
            if self.rows[i][c] < when:
                self.rows[i][c] = when
        self.total = max(self.total, when)

    def last_seen(self, key: Trace) -> int:
        return min(self.rows[i][c] for i, c in enumerate(self._cells(tuple(key))))


class BoundedStats:
    """Occurrence, success, failure counts and last-use time in fixed memory.

    Four sketches share one geometry so the record for a trace is read with a
    fixed number of lookups and the whole structure stays inside a stated byte
    budget.
    """

    def __init__(self, width: int = 2048, depth: int = 4, seed: int = 0):
        self.count = CountMinSketch(width, depth, seed)
        self.ok = CountMinSketch(width, depth, seed + 1)
        self.bad = CountMinSketch(width, depth, seed + 2)
        self.seen = MaxSketch(width, depth, seed + 3)

    def record(self, trace: Trace, ok: bool = True, when: int = 0) -> None:
        self.count.add(trace)
        (self.ok if ok else self.bad).add(trace)
        if when:
            self.seen.touch(trace, when)

    def get(self, trace: Trace) -> Dict[str, int]:
        return {"count": self.count.estimate(trace),
                "ok": self.ok.estimate(trace),
                "bad": self.bad.estimate(trace),
                "last_seen": self.seen.last_seen(trace)}

    def footprint_bytes(self) -> int:
        return (self.count.footprint_bytes() + self.ok.footprint_bytes()
                + self.bad.footprint_bytes() + self.seen.footprint_bytes())

    def error_bound(self) -> float:
        return self.count.error_bound()


def exact_counts(stream: Iterable[Trace]) -> Dict[Tuple[str, ...], int]:
    out: Dict[Tuple[str, ...], int] = {}
    for t in stream:
        k = tuple(t)
        out[k] = out.get(k, 0) + 1
    return out


class BloomFilter:
    """Fixed-size set membership with a one-sided error: no false negatives.

    The store uses it for one relation, which corrections have been applied in
    which failure context. With m bits, k hash functions and n inserted keys the
    false-positive rate is about (1 - exp(-k n / m)) ** k, and the size is fixed
    at construction, like the sketches beside it.
    """

    def __init__(self, bits: int = 1 << 17, hashes: int = 4, seed: int = 0):
        bits = 1 << max(3, (bits - 1).bit_length())
        self.bits = bits
        self._shift = 64 - bits.bit_length() + 1
        rng = random.Random(seed + 991)
        self._hashes = [((rng.getrandbits(64) | 1), rng.getrandbits(64))
                        for _ in range(hashes)]
        self.array = bytearray(bits // 8)
        self.n = 0

    def _cells(self, key) -> List[int]:
        x = int.from_bytes(
            hashlib.blake2b(repr(tuple(key)).encode("utf-8"),
                            digest_size=8).digest(), "big")
        return [((a * x + b) & 0xFFFFFFFFFFFFFFFF) >> self._shift
                for a, b in self._hashes]

    def add(self, key) -> None:
        new = False
        for c in self._cells(key):
            if not self.array[c >> 3] & (1 << (c & 7)):
                new = True
                self.array[c >> 3] |= 1 << (c & 7)
        self.n += new

    def __contains__(self, key) -> bool:
        return all(self.array[c >> 3] & (1 << (c & 7)) for c in self._cells(key))

    def fp_rate(self) -> float:
        k = len(self._hashes)
        return (1 - math.exp(-k * self.n / self.bits)) ** k

    def footprint_bytes(self) -> int:
        return len(self.array)
