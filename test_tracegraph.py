#!/usr/bin/env python3
"""Correctness tests for both constructions.

The two properties that matter are that consolidation loses no information and
that the result really is minimal. Everything else in the paper rests on them,
so they are asserted directly rather than inferred from the size numbers.
"""

import random
import unittest

from tracegraph import (BatchDAWG, IncrementalDAWG, verify_language,
                        verify_minimal)


def random_traces(n, alphabet=6, lo=3, hi=9, seed=0):
    rng = random.Random(seed)
    syms = [f"s{i}" for i in range(alphabet)]
    return [tuple(rng.choice(syms) for _ in range(rng.randint(lo, hi)))
            for _ in range(n)]


class RegisterHoldsOnlyLiveStates(unittest.TestCase):
    """The register must not keep unreachable states alive.

    An earlier version left a cloned state registered after its last parent
    moved to the clone, so dead states accumulated and the memory actually held
    grew with the number of insertions while the reachable automaton did not.
    """

    def test_register_matches_reachable(self):
        for seed in (1, 2, 3):
            d = IncrementalDAWG()
            traces = random_traces(400, seed=seed)
            for t in traces + traces[:200]:
                d.insert(t)
            live = {s.sid for s in d.reachable()}
            reg = {s.sid for s in d.register.values()}
            self.assertTrue(reg <= live, "register holds unreachable states")
            self.assertEqual(len(reg), len(live) - 1,
                             "every live state but the root is registered")
            self.assertTrue(verify_language(d, traces))
            self.assertTrue(verify_minimal(d))


class StoreKeepsWhatItPromises(unittest.TestCase):
    """The store is exact on contexts and one-sided on everything else."""

    def test_contexts_exact_and_no_false_negatives(self):
        from bench import REPAIRS, make_stream
        from store import ExperienceStore
        stream = make_stream(5000, seed=3)
        s = ExperienceStore(REPAIRS)
        applied = {}
        for i, t in enumerate(stream, 1):
            s.insert(t, when=i)
            applied.setdefault(tuple(t[:-2]), set()).add(t[-2])
        self.assertEqual(s.contexts.language(), set(applied))
        self.assertTrue(verify_minimal(s.contexts))
        for ctx, fixes in applied.items():
            self.assertTrue(fixes <= set(s.candidates(ctx)),
                            "a correction that was applied went missing")
        self.assertEqual(s.candidates(("never", "seen")), [])

    def test_fixed_parts_do_not_grow(self):
        from bench import REPAIRS, make_stream
        from store import ExperienceStore
        s = ExperienceStore(REPAIRS)
        fixed = s.applied.footprint_bytes() + s.stats.footprint_bytes()
        for i, t in enumerate(make_stream(5000, seed=4), 1):
            s.insert(t, when=i)
        self.assertEqual(fixed,
                         s.applied.footprint_bytes() + s.stats.footprint_bytes())


class LanguagePreserved(unittest.TestCase):
    def _check(self, dawg, traces):
        for t in traces:
            dawg.insert(t)
        if isinstance(dawg, BatchDAWG):
            dawg.minimize()
        self.assertTrue(verify_language(dawg, traces),
                        "accepted language differs from the inserted set")
        self.assertTrue(verify_minimal(dawg), "two equivalent states survived")
        for t in traces:
            self.assertTrue(dawg.accepts(t))

    def test_incremental_random(self):
        self._check(IncrementalDAWG(), random_traces(300, seed=1))

    def test_batch_random(self):
        self._check(BatchDAWG(every=50), random_traces(300, seed=1))

    def test_incremental_with_repeats(self):
        base = random_traces(40, seed=2)
        stream = [base[i % len(base)] for i in range(400)]
        self._check(IncrementalDAWG(), stream)

    def test_shared_prefixes_and_suffixes(self):
        traces = [("a", "b", "c"), ("a", "b", "d"), ("x", "b", "c"),
                  ("x", "b", "d"), ("a", "b"), ("a",)]
        self._check(IncrementalDAWG(), traces)

    def test_one_is_a_prefix_of_another(self):
        self._check(IncrementalDAWG(), [("a",), ("a", "b"), ("a", "b", "c")])

    def test_both_constructions_agree(self):
        traces = random_traces(200, seed=3)
        inc, bat = IncrementalDAWG(), BatchDAWG(every=0)
        for t in traces:
            inc.insert(t)
            bat.insert(t)
        bat.minimize()
        self.assertEqual(inc.language(), bat.language())
        self.assertEqual(inc.size()["states"], bat.size()["states"],
                         "the two constructions disagree on the minimal size")


class StatisticsPreserved(unittest.TestCase):
    def test_counts_survive_merging(self):
        dawg = IncrementalDAWG()
        t = ("open", "check", "fail", "repair", "ok")
        for i in range(10):
            dawg.insert(t, ok=(i % 2 == 0))
        st = dawg.path_stats(t)
        self.assertEqual(st["count"], 10)
        self.assertEqual(st["ok"], 5)
        self.assertEqual(st["bad"], 5)

    def test_totals_are_conserved(self):
        traces = random_traces(150, seed=4)
        dawg = IncrementalDAWG()
        for t in traces:
            dawg.insert(t)
        total = sum(row[0] for row in dawg.stats.values())
        self.assertEqual(total, len(traces),
                         "consolidation dropped or duplicated observations")


class SizeBehaviour(unittest.TestCase):
    def test_repeats_do_not_grow_the_structure(self):
        dawg = IncrementalDAWG()
        traces = random_traces(30, seed=5)
        for t in traces:
            dawg.insert(t)
        after_first_pass = dawg.size()["states"]
        for _ in range(20):
            for t in traces:
                dawg.insert(t)
        self.assertEqual(dawg.size()["states"], after_first_pass,
                         "re-inserting known traces allocated new states")

    def test_minimal_is_no_larger_than_the_trie(self):
        traces = random_traces(200, seed=6)
        trie, dawg = BatchDAWG(every=0), IncrementalDAWG()
        for t in traces:
            trie.insert(t)
            dawg.insert(t)
        self.assertLess(dawg.size()["states"], trie.size()["states"])


class MemoryAccounting(unittest.TestCase):
    """The compression ratios are only worth reading if the two sides are
    counted the same way, so the accounting is asserted rather than trusted."""

    def test_a_stored_trace_costs_a_pointer_per_symbol(self):
        from tracegraph import PTR, TUPLE_HEADER, trace_bytes
        long_symbol = "a_very_long_symbol_name_" * 4
        self.assertEqual(trace_bytes((long_symbol, long_symbol)),
                         trace_bytes(("x", "y")),
                         "the accounting charged a trace for the body of a "
                         "shared symbol string")
        self.assertEqual(trace_bytes(("x", "y", "z")), TUPLE_HEADER + 3 * PTR)

    def test_the_automaton_is_charged_at_least_as_much_per_slot(self):
        from tracegraph import PER_EDGE, PTR
        self.assertGreaterEqual(PER_EDGE, 3 * PTR,
                                "the automaton must not be charged less per "
                                "transition than a hash table pays per entry")


class BoundedStatistics(unittest.TestCase):
    def test_estimates_never_undercount(self):
        from sketch import BoundedStats, exact_counts
        traces = random_traces(400, seed=11)
        stats = BoundedStats(width=256, depth=4)
        for i, t in enumerate(traces, 1):
            stats.record(t, ok=(i % 3 != 0), when=i)
        for key, true in exact_counts(traces).items():
            self.assertGreaterEqual(stats.get(key)["count"], true,
                                    "a Count-Min estimate undercounted")

    def test_recency_errs_towards_looking_recent(self):
        """A collision in the max sketch may make a path look newer than it is,
        never staler, so ranking can promote a candidate but never suppress it."""
        from sketch import BoundedStats
        traces = random_traces(400, seed=12)
        stats = BoundedStats(width=64, depth=4)      # deliberately crowded
        last = {}
        for i, t in enumerate(traces, 1):
            stats.record(t, when=i)
            last[tuple(t)] = i
        for key, when in last.items():
            self.assertGreaterEqual(stats.get(key)["last_seen"], when,
                                    "the recency sketch reported a stale time")


if __name__ == "__main__":
    unittest.main(verbosity=2)
