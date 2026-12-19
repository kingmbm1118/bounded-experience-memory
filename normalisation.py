#!/usr/bin/env python3
"""What normalisation costs and what it buys.

Normalisation decides which two experiences count as the same, so it sets the
ceiling on how much the store can consolidate and the floor on how precisely it
can answer. Neither effect was measured in earlier drafts; both are measured
here.

Three levels are compared over the same stream:

    strict      the raw error text, nothing removed
    standard    the signature the deployed validator produces:
                category / kind / normalised kernel
    aggressive  the error category alone

The cost of over-merging is reported as purity. Each generated failure carries
the identity of the true error that produced it. A normalised signature is pure
when every trace mapped to it came from the same true error; purity below 1
means the store would answer a query with corrections drawn from a different
failure, which is precisely the risk of stripping too much.

The real vocabulary comes from the deployed system: 24 signatures produced by
running its own classifier over every message its deterministic validator can
emit.
"""

import argparse
import csv
import json
import os
import random

from tracegraph import IncrementalDAWG

VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_vocab.json")

PHASES = ["analyse", "extract", "gateway", "sequence", "layout", "visualise",
          "validate", "optimise", "deploy"]
REPAIRS = ["insert_element", "reconnect_flow", "add_namespace",
           "add_history_ttl", "set_executable", "add_diagram_shape"]


def load_signatures():
    with open(VOCAB) as fh:
        return json.load(fh)["signatures"]


def strict(sig, instance):
    """No normalisation: the instance detail survives."""
    return f"{sig}#{instance}"


def standard(sig, instance):
    """What the deployed system does: keep the three-part signature."""
    return sig


def aggressive(sig, instance):
    """Category only."""
    return sig.split("/")[0]


LEVELS = [("strict", strict), ("standard", standard), ("aggressive", aggressive)]


def make_stream(n, signatures, seed=0, instances=6):
    """Traces carrying a known true error, so over-merging is detectable."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        sig = rng.choice(signatures)
        inst = rng.randrange(instances)
        body = [rng.choice(PHASES) for _ in range(rng.randint(3, 6))]
        out.append((tuple(body), sig, inst, rng.choice(REPAIRS)))
    return out


def measure(stream, level_name, fn):
    dawg = IncrementalDAWG()
    groups = {}
    for body, sig, inst, repair in stream:
        key = fn(sig, inst)
        # The automaton holds failure contexts (see store.py); the correction
        # and outcome go to the filter and the sketches, which do not change
        # with the normalisation level.
        context = tuple(body) + ("fail:" + key,)
        if not dawg.accepts(context):
            dawg.insert(context)
        groups.setdefault(key, []).append(sig)

    # purity: share of traces whose signature agrees with the majority
    # true error under this level
    total = sum(len(v) for v in groups.values())
    pure = 0
    for members in groups.values():
        counts = {}
        for s in members:
            counts[s] = counts.get(s, 0) + 1
        pure += max(counts.values())
    sz = dawg.size()
    return {"level": level_name, "signatures": len(groups),
            "states": sz["states"], "edges": sz["edges"],
            "purity": round(pure / total, 4),
            "traces_per_signature": round(total / len(groups), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv", default="normalisation.csv")
    a = ap.parse_args()

    sigs = load_signatures()
    print(f"{len(sigs)} real signatures from the deployed validator")
    stream = make_stream(a.n, sigs, a.seed)

    rows = []
    base = None
    for name, fn in LEVELS:
        r = measure(stream, name, fn)
        if base is None:
            base = r["states"]
        r["states_vs_strict"] = round(base / r["states"], 2)
        rows.append(r)
        print(f"  {name:<11} signatures={r['signatures']:>5}  "
              f"states={r['states']:>5}  compression vs strict "
              f"x{r['states_vs_strict']:<6} purity={r['purity']}")

    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.csv)


if __name__ == "__main__":
    main()
