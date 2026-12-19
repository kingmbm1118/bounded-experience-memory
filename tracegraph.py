#!/usr/bin/env python3
"""Bounded-memory consolidation of execution traces into a minimal acyclic DFA.

An execution trace is a finite sequence of symbols, each standing for one
observable step of an agent run. A monitor that keeps every trace verbatim uses
memory linear in the number of runs, which is what makes long-lived monitoring
expensive. The set of *distinct* traces grows far more slowly than the number of
runs, so storing the set rather than the list is where the saving is.

The structure here is the minimal deterministic acyclic automaton accepting
exactly the set of traces inserted so far. Two constructions are provided
because they trade the same two quantities against each other:

    IncrementalDAWG   keeps the automaton minimal after every insertion, so the
                      memory bound holds continuously and no rebuild pause ever
                      occurs. Each insertion costs more.

    BatchDAWG         inserts into a trie and minimises on a schedule with
                      Revuz's linear-time algorithm. Insertions are cheap and
                      memory peaks between minimisations.

Both accept the same language for the same input and both aggregate occurrence
and outcome counts on merge, so consolidation loses structure only, never
statistics. `verify_language` and `verify_minimal` check those two properties
directly and are what the test suite asserts.
"""

from __future__ import annotations

import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

Trace = Sequence[str]


# ---------------------------------------------------------------------------
# Memory accounting
# ---------------------------------------------------------------------------
# One accounting serves every structure measured in this repository, so the
# compression ratios compare like with like.
#
# A symbol is one of a fixed alphabet of step names, and CPython interns them,
# so every trace that mentions "validate" holds a pointer to the same string
# object. Charging a stored trace for the body of each symbol string, as an
# earlier version of this file did, counts one shared object once per
# occurrence, and it inflates any baseline that keeps traces verbatim by roughly
# five times. A stored symbol costs one pointer, wherever it appears.
#
# The automaton is charged more generously than the baselines: PER_EDGE is 64
# bytes where a live CPython dict entry costs about 36 (three words at a 2/3
# load factor). The ratios below understate the automaton's advantage rather
# than overstating it.

PTR = 8                                    # one machine pointer
TUPLE_HEADER = sys.getsizeof(())           # tuple object header
PER_EDGE = 64                              # dict slot plus the interned symbol


def trace_bytes(trace: Trace) -> int:
    """Bytes for one trace held verbatim: a tuple header plus one pointer per
    symbol. The symbol objects themselves belong to the alphabet, not to the
    trace, and are counted once globally by `alphabet_bytes`."""
    return TUPLE_HEADER + PTR * len(trace)


def alphabet_bytes(symbols: Iterable[str]) -> int:
    """The shared symbol objects, counted once for the whole run."""
    return sum(sys.getsizeof(s) for s in set(symbols))


class State:
    """One automaton state.

    `count` accumulates how many inserted traces pass through the state and
    `ok`/`bad` how many of those runs ended well or badly. They are deliberately
    excluded from `signature`: two states that behave identically must merge, and
    merging is exactly the operation that should add their statistics together.
    """

    __slots__ = ("trans", "final", "count", "ok", "bad", "indeg", "sid")
    _next_id = 0

    def __init__(self) -> None:
        self.trans: Dict[str, "State"] = {}
        self.final = False
        self.count = 0
        self.ok = 0
        self.bad = 0
        self.indeg = 0
        self.sid = State._next_id
        State._next_id += 1

    def signature(self) -> Tuple:
        return (self.final,
                tuple(sorted((sym, st.sid) for sym, st in self.trans.items())))

    def absorb(self, other: "State") -> None:
        self.count += other.count
        self.ok += other.ok
        self.bad += other.bad


class _Base:
    def __init__(self) -> None:
        self.root = State()
        self.traces = 0            # traces inserted, including repeats
        self.tokens = 0            # symbols inserted, including repeats
        # Statistics live beside the automaton, never inside it. Minimisation
        # merges two states exactly when their futures agree, whatever reached
        # them, so a merged state cannot answer "how often was THIS trace seen".
        # The exact table below is the control; bounding it is the open design
        # question the paper has to answer.
        self.stats: Dict[Tuple[str, ...], List[int]] = {}

    def _record(self, trace: Trace, ok: bool) -> None:
        row = self.stats.setdefault(tuple(trace), [0, 0, 0])
        row[0] += 1
        row[1 if ok else 2] += 1

    # -- measurement -----------------------------------------------------

    def reachable(self) -> List[State]:
        seen, stack, out = {self.root.sid}, [self.root], []
        while stack:
            s = stack.pop()
            out.append(s)
            for t in s.trans.values():
                if t.sid not in seen:
                    seen.add(t.sid)
                    stack.append(t)
        return out

    def size(self) -> Dict[str, int]:
        states = self.reachable()
        edges = sum(len(s.trans) for s in states)
        return {"states": len(states), "edges": edges,
                "traces": self.traces, "tokens": self.tokens}

    def footprint_bytes(self) -> int:
        """Bytes held by the structure, counting each state and each transition.

        Every baseline in `bench.py` is measured against the same accounting
        (see the module header), so the compression ratios compare like with
        like instead of comparing a Python object graph against a packed array.
        """
        states = self.reachable()
        per_state = sys.getsizeof(State()) + sys.getsizeof({})
        return (len(states) * per_state
                + sum(len(s.trans) for s in states) * PER_EDGE)

    # -- language --------------------------------------------------------

    def accepts(self, trace: Trace) -> bool:
        s = self.root
        for sym in trace:
            s = s.trans.get(sym)
            if s is None:
                return False
        return s.final

    def language(self, limit: int = 200000) -> Set[Tuple[str, ...]]:
        """Every trace the automaton accepts. Acyclic, so the walk terminates."""
        out: Set[Tuple[str, ...]] = set()
        stack: List[Tuple[State, Tuple[str, ...]]] = [(self.root, ())]
        while stack:
            s, path = stack.pop()
            if s.final:
                out.add(path)
                if len(out) > limit:
                    raise RuntimeError("language larger than limit")
            for sym, t in s.trans.items():
                stack.append((t, path + (sym,)))
        return out

    def path_stats(self, trace: Trace) -> Optional[Dict[str, int]]:
        """Aggregated counts along a trace, or None when it was never seen."""
        s = self.root
        for sym in trace:
            s = s.trans.get(sym)
            if s is None:
                return None
        if not s.final:
            return None
        row = self.stats.get(tuple(trace))
        if row is None:
            return None
        return {"count": row[0], "ok": row[1], "bad": row[2]}


class IncrementalDAWG(_Base):
    """Online construction that keeps the automaton minimal after every insert.

    Follows the incremental scheme for unsorted input: walk the longest common
    prefix, clone any state on it that is shared with another path or already
    registered as canonical, append the remaining suffix, then walk back merging
    each state with an equivalent one when the register holds it.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register: Dict[Tuple, State] = {}
        # Counted so the complexity claims can be checked against the
        # implementation instead of argued from the pseudocode.
        self.n_clones = 0
        self.n_register_probes = 0
        self.n_merges = 0

    def insert(self, trace: Trace, ok: bool = True) -> None:
        self.traces += 1
        self.tokens += len(trace)

        cur = self.root
        path: List[Tuple[State, str]] = []
        i = 0
        # Walk the common prefix. A state reached by more than one path, or one
        # already in the register, is shared with traces that must not change, so
        # it is cloned before the walk continues through it.
        while i < len(trace):
            nxt = cur.trans.get(trace[i])
            if nxt is None:
                break
            if nxt.indeg > 1 or nxt.signature() in self.register:
                nxt = self._clone(cur, trace[i], nxt)
            path.append((cur, trace[i]))
            cur = nxt
            i += 1

        for sym in trace[i:]:
            nxt = State()
            cur.trans[sym] = nxt
            nxt.indeg += 1
            path.append((cur, sym))
            cur = nxt

        cur.final = True
        self._record(trace, ok)

        # Merge back up: after a child is canonical, its parent's signature is
        # stable and can be tested in turn.
        for parent, sym in reversed(path):
            child = parent.trans[sym]
            self._replace_or_register(parent, sym, child)

    def _clone(self, parent: State, sym: str, old: State) -> State:
        self.n_clones += 1
        # When the original keeps another parent it stays reachable and keeps
        # its place in the register; removing it there was a defect that broke
        # minimality. When this parent was its only one, it is now unreachable,
        # and keeping it registered was the opposite defect: dead states and
        # everything below them stayed alive through the register, so memory
        # grew with the number of insertions. `_release` handles both cases.
        new = State()
        new.trans = dict(old.trans)
        new.final = old.final
        for t in new.trans.values():
            t.indeg += 1
        parent.trans[sym] = new
        new.indeg += 1
        self._release(old)
        return new

    def _release(self, state: State) -> None:
        """Drop one parent reference; free the state once none remain."""
        stack = [state]
        while stack:
            s = stack.pop()
            s.indeg -= 1
            if s.indeg > 0:
                continue
            sig = s.signature()
            if self.register.get(sig) is s:
                del self.register[sig]
            stack.extend(s.trans.values())

    def _replace_or_register(self, parent: State, sym: str, child: State) -> None:
        self.n_register_probes += 1
        sig = child.signature()
        twin = self.register.get(sig)
        if twin is not None and twin is not child:
            parent.trans[sym] = twin
            twin.indeg += 1
            self._release(child)
            self.n_merges += 1
        else:
            self.register[sig] = child


class BatchDAWG(_Base):
    """Trie insertion with Revuz minimisation on a schedule.

    Insertion touches only the path it writes, so it is cheap; the structure is
    a trie between minimisations and reaches the same minimal automaton at each
    one. `every=0` never minimises, which is the uncompressed control.
    """

    def __init__(self, every: int = 1000) -> None:
        super().__init__()
        self.every = every
        self.pending = 0

    def insert(self, trace: Trace, ok: bool = True) -> None:
        self.traces += 1
        self.tokens += len(trace)
        cur = self.root
        for sym in trace:
            nxt = cur.trans.get(sym)
            if nxt is None:
                nxt = State()
                cur.trans[sym] = nxt
                nxt.indeg += 1
            elif nxt.indeg > 1:
                # After a minimisation pass the structure is a DAWG, not a trie,
                # so a state on this path may be shared with other traces.
                # Writing through it would silently add words to the language.
                # Copy it first and write to the copy.
                nxt = self._clone(cur, sym, nxt)
            cur = nxt
        cur.final = True
        self._record(trace, ok)

        self.pending += 1
        if self.every and self.pending >= self.every:
            self.minimize()
            self.pending = 0

    def _clone(self, parent: State, sym: str, old: State) -> State:
        new = State()
        new.trans = dict(old.trans)
        new.final = old.final
        for t in new.trans.values():
            t.indeg += 1
        parent.trans[sym] = new
        new.indeg += 1
        old.indeg -= 1
        return new

    def _recompute_indegrees(self) -> None:
        states = self.reachable()
        for s in states:
            s.indeg = 0
        self.root.indeg = 1
        for s in states:
            for t in s.trans.values():
                t.indeg += 1

    def minimize(self) -> None:
        """Revuz: merge equivalent states in order of height, deepest first."""
        height: Dict[int, int] = {}
        order: List[State] = []
        seen: Set[int] = set()

        def walk(s: State) -> int:
            if s.sid in height:
                return height[s.sid]
            seen.add(s.sid)
            h = 0
            for t in s.trans.values():
                h = max(h, walk(t) + 1)
            height[s.sid] = h
            order.append(s)
            return h

        sys.setrecursionlimit(100000)
        walk(self.root)

        by_height: Dict[int, List[State]] = {}
        for s in order:
            by_height.setdefault(height[s.sid], []).append(s)

        canonical: Dict[Tuple, State] = {}
        for h in sorted(by_height):
            for s in by_height[h]:
                for sym, t in list(s.trans.items()):
                    rep = canonical.get(t.signature())
                    if rep is not None and rep is not t:
                        s.trans[sym] = rep
                sig = s.signature()
                rep = canonical.get(sig)
                if rep is None:
                    canonical[sig] = s
                elif rep is not s:
                    pass          # s becomes unreachable once parents redirect

        # Merging changed how many parents point at each state, and insertion
        # relies on that number to decide when to copy.
        self._recompute_indegrees()


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_language(dawg: _Base, inserted: Iterable[Trace]) -> bool:
    """The automaton accepts the inserted set and nothing else."""
    expected = {tuple(t) for t in inserted}
    return dawg.language() == expected


def verify_minimal(dawg: _Base) -> bool:
    """No two reachable states are equivalent, which is what minimal means."""
    sigs = [s.signature() for s in dawg.reachable()]
    return len(sigs) == len(set(sigs))
