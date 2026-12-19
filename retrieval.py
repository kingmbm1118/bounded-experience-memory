#!/usr/bin/env python3
"""Does the store return the correction that actually resolves the failure?

Everything else in this repository measures what the store costs. This measures
whether its answers are any good, which is the question a practitioner asks
first: given a failure, is the repair ranked first the repair that works?

The setting is a labelled one, so the question has an answer. Each of the 24
failure signatures the deployed validator produces has one repair action that
resolves it and five that do not, and the generator knows which. A run picks a
signature, picks a repair, and succeeds with high probability when the repair
was the right one and low probability when it was not. Retrieval is then scored
against the label with precision@k.

Three complications are deliberate. Without them the task is trivial and the
ranking function would not have to be any good:

    misleading frequency  for a third of the signatures one wrong repair is
                          tried more often than the right one, so ranking by
                          count alone picks the wrong repair
    drift                 for a quarter of the signatures the correct repair
                          changes halfway through the stream, so a ranking that
                          ignores recency keeps recommending the old one
    context               a fifth of the signatures take a different repair in
                          a different pipeline context, so a ranking that
                          ignores context cannot separate them

The weights of the score are the other thing measured here. Equation 1 of the
paper carries four of them, and they were configuration rather than derivation.
So this script sweeps the whole simplex on a 0.1 grid and reports where the
deployed setting falls, how much the best setting would buy, and what dropping
each term costs. A fixed constant needs that much evidence behind it.

Writes retrieval_quality.csv and retrieval_weights.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from typing import Dict, List, Sequence, Tuple

from sketch import BloomFilter, BoundedStats
from tracegraph import IncrementalDAWG

VOCAB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_vocab.json")

PHASES = ["analyse", "extract", "gateway", "sequence", "layout", "visualise",
          "validate", "optimise", "deploy"]
REPAIRS = ["insert_element", "reconnect_flow", "add_namespace",
           "add_history_ttl", "set_executable", "add_diagram_shape"]
CONTEXTS = ["ctx_short", "ctx_long", "ctx_lanes"]

DEFAULT_WEIGHTS = {"alpha": 0.4, "beta": 0.2, "gamma": 0.1, "eta": 0.3}
LAMBDA = 3.0            # decay in units of the stream's own length
P_OK_RIGHT = 0.75       # the fitting repair still fails a quarter of the time
P_OK_WRONG = 0.25       # and a repair that does not fit sometimes works anyway


def load_signatures() -> List[str]:
    with open(VOCAB) as fh:
        return json.load(fh)["signatures"]


# ---------------------------------------------------------------------------
# A labelled stream
# ---------------------------------------------------------------------------

class Workload:
    """Failures with a known correct repair, and the three complications."""

    def __init__(self, seed: int = 0):
        rng = random.Random(seed)
        self.rng = rng
        self.signatures = load_signatures()
        n = len(self.signatures)

        # The correct repair for each signature, before drift and context.
        self.correct = {s: rng.choice(REPAIRS) for s in self.signatures}

        # Misleading frequency: a wrong repair that agents try more often.
        self.decoy = {}
        for s in rng.sample(self.signatures, n // 3):
            wrong = [r for r in REPAIRS if r != self.correct[s]]
            self.decoy[s] = rng.choice(wrong)

        # Drift: the correct repair changes at the halfway point.
        self.drifted = {}
        for s in rng.sample(self.signatures, n // 4):
            wrong = [r for r in REPAIRS if r != self.correct[s]]
            self.drifted[s] = rng.choice(wrong)

        # Context: one context takes a different repair.
        self.ctx_special = {}
        for s in rng.sample(self.signatures, n // 5):
            wrong = [r for r in REPAIRS if r != self.correct[s]]
            self.ctx_special[s] = (rng.choice(CONTEXTS), rng.choice(wrong))

        self.phase = {s: rng.choice(PHASES) for s in self.signatures}

    def truth(self, sig: str, ctx: str, when: float) -> str:
        """The repair that resolves `sig` in context `ctx` at time `when`,
        where `when` is a fraction of the way through the stream."""
        special = self.ctx_special.get(sig)
        if special and special[0] == ctx:
            return special[1]
        if when >= 0.5 and sig in self.drifted:
            return self.drifted[sig]
        return self.correct[sig]

    def generate(self, n: int) -> List[Tuple[Tuple[str, ...], bool, int]]:
        """A stream of (trace, outcome, arrival index).

        A trace is phase / signature / repair / outcome. The context is recorded
        against the path rather than written into it, exactly as the ranking
        function reads it.
        """
        rng = self.rng
        out = []
        for i in range(n):
            when = i / n
            sig = rng.choice(self.signatures)
            ctx = rng.choice(CONTEXTS)
            right = self.truth(sig, ctx, when)
            decoy = self.decoy.get(sig)
            roll = rng.random()
            if decoy is not None and roll < 0.45:
                repair = decoy            # tried often, works rarely
            elif roll < 0.80:
                repair = right
            else:
                repair = rng.choice(REPAIRS)
            # A repair that fits still fails sometimes and one that does not
            # still succeeds sometimes, so the label is recoverable from the
            # evidence but not read straight off a single run.
            ok = rng.random() < (P_OK_RIGHT if repair == right else P_OK_WRONG)
            trace = (self.phase[sig], sig, repair, "ok" if ok else "fail")
            out.append((trace, ok, i + 1, ctx))
        return out


# ---------------------------------------------------------------------------
# The store, and the ranking of Equation 1
# ---------------------------------------------------------------------------

class RankedStore:
    """The consolidated store plus the four scalars the score reads."""

    def __init__(self, width: int = 2048, depth: int = 4, seed: int = 0):
        # The automaton holds failure contexts only; which corrections followed
        # a context is a Bloom filter beside it (see store.py for why).
        self.dawg = IncrementalDAWG()
        self.applied = BloomFilter(seed=seed)
        self.stats = BoundedStats(width=width, depth=depth, seed=seed)
        # Context is read the same bounded way as everything else: the count of
        # the path extended by the context symbol, over the count of the path.
        self.ctx = BoundedStats(width=width, depth=depth, seed=seed + 17)
        self.now = 0
        self.cmax = 1

    def record(self, trace: Sequence[str], ok: bool, when: int, ctx: str) -> None:
        failure = tuple(trace[:-2])
        if not self.dawg.accepts(failure):
            self.dawg.insert(failure)
        self.applied.add(failure + (trace[-2],))
        self.stats.record(trace, ok=ok, when=when)
        self.ctx.record(tuple(trace) + (ctx,), ok=ok, when=when)
        self.now = max(self.now, when)
        self.cmax = max(self.cmax, self.stats.get(trace)["count"])

    def candidates(self, prefix: Sequence[str]) -> List[str]:
        """The corrections that followed this failure: walk the context, then
        ask the filter about each repair action."""
        prefix = tuple(prefix)
        if not self.dawg.accepts(prefix):
            return []
        return [r for r in REPAIRS if prefix + (r,) in self.applied]

    def _path(self, prefix: Sequence[str], repair: str) -> Tuple[str, ...]:
        return tuple(prefix) + (repair, "ok")

    def score(self, prefix: Sequence[str], repair: str, ctx: str,
              w: Dict[str, float]) -> float:
        """Equation 1, read from the bounded statistics."""
        succ = self._path(prefix, repair)
        fail = tuple(prefix) + (repair, "fail")
        s_hat = self.stats.get(succ)["count"]
        c_hat = s_hat + self.stats.get(fail)["count"]
        last = max(self.stats.get(succ)["last_seen"],
                   self.stats.get(fail)["last_seen"])
        age = (self.now - last) / max(1, self.now)
        ctx_hit = (self.ctx.get(succ + (ctx,))["count"]
                   + self.ctx.get(fail + (ctx,))["count"])
        ctx_sim = min(1.0, ctx_hit / c_hat) if c_hat else 0.0
        return (w["alpha"] * (s_hat + 1) / (c_hat + 2)
                + w["beta"] * math.log1p(c_hat) / math.log1p(self.cmax)
                + w["gamma"] * math.exp(-LAMBDA * age)
                + w["eta"] * ctx_sim)

    def retrieve(self, prefix: Sequence[str], ctx: str, w: Dict[str, float],
                 k: int = 3) -> List[str]:
        cands = self.candidates(prefix)
        cands.sort(key=lambda r: (-self.score(prefix, r, ctx, w), r))
        return cands[:k]


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def build(n: int, seed: int) -> Tuple[RankedStore, Workload, list]:
    wl = Workload(seed=seed)
    stream = wl.generate(n)
    store = RankedStore(seed=seed)
    for trace, ok, when, ctx in stream:
        store.record(trace, ok, when, ctx)
    return store, wl, stream


def queries(wl: Workload, m: int, seed: int) -> List[Tuple]:
    """Queries posed at the end of the stream, where drift has settled.

    Two disjoint sets are drawn, from different seeds: the first is what the
    weight sweep is allowed to see, the second is what every reported number is
    measured on. Choosing weights and reporting accuracy on the same queries
    would make the sweep a fit to its own test.
    """
    rng = random.Random(seed)
    out = []
    for _ in range(m):
        sig = rng.choice(wl.signatures)
        ctx = rng.choice(CONTEXTS)
        out.append(((wl.phase[sig], sig), ctx, wl.truth(sig, ctx, 1.0)))
    return out


def evaluate(store: RankedStore, qs: List[Tuple], w: Dict[str, float],
             ks=(1, 3)) -> Dict[str, float]:
    hits = {k: 0 for k in ks}
    reciprocal = 0.0
    answered = 0
    for prefix, ctx, truth in qs:
        ranked = store.retrieve(prefix, ctx, w, k=max(ks))
        if not ranked:
            continue
        answered += 1
        for k in ks:
            if truth in ranked[:k]:
                hits[k] += 1
        if truth in ranked:
            reciprocal += 1.0 / (ranked.index(truth) + 1)
    denom = max(1, answered)
    out = {f"p_at_{k}": round(hits[k] / denom, 4) for k in ks}
    out["mrr"] = round(reciprocal / denom, 4)
    out["answered"] = answered
    return out


def simplex(step: float = 0.1) -> List[Dict[str, float]]:
    """Every weight vector on a 0.1 grid of the 3-simplex."""
    n = int(round(1 / step))
    out = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for g in range(n + 1 - a - b):
                e = n - a - b - g
                out.append({"alpha": a * step, "beta": b * step,
                            "gamma": g * step, "eta": e * step})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", type=int, default=20000)
    ap.add_argument("--sizes", default="200,400,800,1600,3200,20000")
    ap.add_argument("--sweep-traces", type=int, default=400,
                    help="stream size for the weight sweep; the task saturates "
                         "on a full stream, so the weights are separated where "
                         "the evidence is still thin")
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-csv", action="store_true")
    a = ap.parse_args()

    store, wl, _ = build(a.traces, a.seed)
    tune = queries(wl, a.queries, a.seed + 101)     # the sweep sees these
    test = queries(wl, a.queries, a.seed + 202)     # everything is reported on these
    print(f"stream={a.traces} signatures={len(wl.signatures)} "
          f"repairs={len(REPAIRS)} tune={len(tune)} test={len(test)} "
          f"states={store.dawg.size()['states']}")
    print(f"a random guess scores {1/len(REPAIRS):.3f} at k=1\n")

    # -- accuracy against the evidence available ---------------------------
    # How much history the store needs before its advice is worth taking is a
    # more useful number than accuracy at one arbitrary stream length.
    curve = []
    print("evidence budget:")
    for n in [int(x) for x in a.sizes.split(",")]:
        st, w2, _ = build(n, a.seed)
        r = evaluate(st, queries(w2, a.queries, a.seed + 202), DEFAULT_WEIGHTS)
        curve.append({"traces": n, "per_signature": round(n / len(wl.signatures), 1),
                      **r})
        print(f"  n={n:>6}  {curve[-1]['per_signature']:>6.1f} runs per signature  "
              f"P@1={r['p_at_1']:.3f}  P@3={r['p_at_3']:.3f}  MRR={r['mrr']:.3f}")
    print()

    # -- what the deployed weights achieve, and what each term contributes ---
    rows = []
    variants = [("deployed", DEFAULT_WEIGHTS)]
    for drop in ("alpha", "beta", "gamma", "eta"):
        w = dict(DEFAULT_WEIGHTS)
        rest = 1.0 - w[drop]
        w = {k: (0.0 if k == drop else v / rest) for k, v in w.items()}
        variants.append((f"without {drop}", w))
    variants.append(("uniform", {k: 0.25 for k in DEFAULT_WEIGHTS}))
    variants.append(("success rate only", {"alpha": 1.0, "beta": 0, "gamma": 0, "eta": 0}))
    variants.append(("frequency only", {"alpha": 0, "beta": 1.0, "gamma": 0, "eta": 0}))
    variants.append(("recency only", {"alpha": 0, "beta": 0, "gamma": 1.0, "eta": 0}))
    variants.append(("context only", {"alpha": 0, "beta": 0, "gamma": 0, "eta": 1.0}))

    for name, w in variants:
        r = evaluate(store, test, w)
        rows.append({"variant": name, **{k: round(v, 2) for k, v in w.items()}, **r})
        print(f"  {name:<18} a={w['alpha']:.2f} b={w['beta']:.2f} "
              f"g={w['gamma']:.2f} e={w['eta']:.2f}  "
              f"P@1={r['p_at_1']:.3f}  P@3={r['p_at_3']:.3f}  MRR={r['mrr']:.3f}")

    # -- the whole simplex, selected on tune and reported on test ----------
    # Run where the task still separates weightings. On a full stream every
    # sensible weighting is right about everything and the sweep says nothing.
    sweep_store, sweep_wl, _ = build(a.sweep_traces, a.seed)
    sweep_tune = queries(sweep_wl, a.queries, a.seed + 101)
    sweep_test = queries(sweep_wl, a.queries, a.seed + 202)

    grid = simplex(0.1)
    scored = [(evaluate(sweep_store, sweep_tune, w, ks=(1,))["p_at_1"], w)
              for w in grid]
    scored.sort(key=lambda x: -x[0])
    tuned_w = scored[0][1]
    tuned = evaluate(sweep_store, sweep_test, tuned_w)
    dep_sweep = evaluate(sweep_store, sweep_test, DEFAULT_WEIGHTS)

    values = sorted(p for p, _ in scored)
    best, worst = values[-1], values[0]
    median = values[len(values) // 2]
    q1, q3 = values[len(values) // 4], values[3 * len(values) // 4]
    dep_tune = evaluate(sweep_store, sweep_tune, DEFAULT_WEIGHTS, ks=(1,))["p_at_1"]
    better = sum(1 for p in values if p > dep_tune)
    within = sum(1 for p in values if best - p <= 0.02)

    print(f"\nsimplex sweep over {len(grid)} weight vectors, step 0.1, at "
          f"{a.sweep_traces} traces, scored on the tuning queries")
    print(f"  deployed {dep_tune:.3f}   best {best:.3f}   "
          f"median {median:.3f}   quartiles {q1:.3f}/{q3:.3f}   worst {worst:.3f}")
    print(f"  {better} of {len(grid)} vectors beat the deployed setting "
          f"({100*better/len(grid):.1f}%); {within} are within 0.02 of the best")
    print(f"  best weights {tuned_w}")
    print(f"  held out, the tuned setting scores P@1={tuned['p_at_1']:.3f} "
          f"against the deployed {dep_sweep['p_at_1']:.3f}")

    rows.append({"variant": f"deployed at {a.sweep_traces} traces",
                 **{k: round(v, 2) for k, v in DEFAULT_WEIGHTS.items()},
                 **dep_sweep})
    rows.append({"variant": f"grid-tuned at {a.sweep_traces} traces",
                 **{k: round(v, 2) for k, v in tuned_w.items()}, **tuned})

    summary = {"grid_points": len(grid), "sweep_traces": a.sweep_traces,
               "deployed_p_at_1_full": rows[0]["p_at_1"],
               "deployed_p_at_1_test": dep_sweep["p_at_1"],
               "tuned_p_at_1_test": tuned["p_at_1"],
               "deployed_p_at_1_tune": dep_tune,
               "best_p_at_1_tune": best, "median_p_at_1_tune": median,
               "q1_p_at_1_tune": q1, "q3_p_at_1_tune": q3,
               "worst_p_at_1_tune": worst,
               "beat_deployed": better, "within_002_of_best": within,
               "tuned_weights": " ".join(f"{k}={v:.1f}" for k, v in tuned_w.items())}

    if not a.no_csv:
        with open("retrieval_curve.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(curve[0]))
            w.writeheader()
            w.writerows(curve)
        with open("retrieval_quality.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open("retrieval_weights.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary))
            w.writeheader()
            w.writerow(summary)
        with open("retrieval_simplex.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["alpha", "beta", "gamma", "eta", "p_at_1_tune"])
            for p, wv in scored:
                w.writerow([wv["alpha"], wv["beta"], wv["gamma"], wv["eta"], p])
        print("\nwrote retrieval_quality.csv, retrieval_weights.csv, "
              "retrieval_simplex.csv")


if __name__ == "__main__":
    main()
