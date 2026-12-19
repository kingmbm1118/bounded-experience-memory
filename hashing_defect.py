#!/usr/bin/env python3
"""The correlated-row defect of Section 6.1, reproduced on the current stream.

An early version derived every row's cell from one hash value by xor with a
per-row constant. With a power-of-two width, xor-then-mask only relabels the
same low bits, so two keys that collide in one row collide in every row and the
depth buys nothing. This script measures that variant against the independent
multiply-shift rows the store uses, at the same width and depth.
"""
import hashlib
import random

from bench import make_stream
from sketch import CountMinSketch, exact_counts


class XorRows(CountMinSketch):
    def __init__(self, width, depth, seed=0):
        super().__init__(width, depth, seed)
        rng = random.Random(seed)
        self._consts = [rng.getrandbits(64) for _ in range(depth)]

    def _cells(self, key):
        x = int.from_bytes(hashlib.blake2b(repr(key).encode("utf-8"),
                                           digest_size=8).digest(), "big")
        return [(x ^ c) & (self.width - 1) for c in self._consts]


def measure(cls, stream, width=256, depth=4):
    sk = cls(width, depth)
    for t in stream:
        sk.add(t)
    exact = exact_counts(stream)
    bound = sk.error_bound()
    errs = [sk.estimate(k) - v for k, v in exact.items()]
    over = sum(e > bound for e in errs)
    return {"variant": cls.__name__, "max_error": max(errs),
            "bound": round(bound, 1), "over_bound_rate": round(over / len(errs), 4),
            "allowed": round(sk.delta, 4)}


if __name__ == "__main__":
    stream = make_stream(50000)
    for cls in (XorRows, CountMinSketch):
        print(measure(cls, stream))
