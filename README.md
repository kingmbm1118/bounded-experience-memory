# Bounded experience memory

Consolidated experience memory for BPMN multi-agent systems: an online minimal
acyclic automaton over execution traces, with bounded statistics and ranked
failure-to-correction retrieval.

This repository holds the implementation, the property tests and the measurement
harness behind the paper *Bounded experience memory for BPMN multi-agent
systems: consolidating execution traces into a minimal automaton*. Every number
and figure in the paper is produced by the scripts here from the CSV files here.

## Why

A monitor that keeps every execution trace uses memory linear in the number of
runs. The set of *distinct* traces grows far more slowly, because agents repeat
their routines, and the automaton representing that set is smaller again,
because the routines share prefixes and suffixes. Storing the set instead of the
list turns a cost that grows with volume into one that grows with diversity.

## Layout

```
tracegraph.py        the two constructions: IncrementalDAWG and BatchDAWG
sketch.py            Count-Min statistics and a Bloom filter, both with
                     one-sided error and a size fixed in advance
store.py             the experience store: failure contexts in the automaton,
                     the correction relation in the filter, counts in sketches
test_tracegraph.py   seventeen property tests (language equality, minimality,
                     register liveness, totals, sketch one-sidedness, filter
                     completeness, memory accounting)

bench.py             memory and operation cost against five baselines: a stored
                     trace list, a hash table of distinct traces, a table keyed
                     by failure context (with exact counters, and with the
                     store's own filter and sketches), and an automaton over
                     whole traces
retrieval.py         does retrieval return the repair that works? precision@k
                     on a labelled workload, plus a sweep of the whole ranking
                     weight simplex
complexity.py        insertion and lookup cost vs trace length and repo size
ablation.py          workload diversity, deviation rate, minimisation schedule,
                     correction diversity
hashing_defect.py    the correlated-row sketch defect, reproduced
normalisation.py     what normalisation costs and what it buys
figures.py           draws every figure from the CSVs

real_vocab.json      24 failure signatures from the deployed BPMN validator
*.csv                measured results; the paper reads these
figures/             vector PDF and 300 dpi PNG
```

## Reproducing the paper

```bash
python test_tracegraph.py          # correctness first
python bench.py --csv results.csv
python context_config.py           # Table 2 with the context-term grids
python sketch_error.py --csv sketch_results.csv
python hashing_defect.py
python complexity.py
python ablation.py
python normalisation.py
python retrieval.py                # ~2 min: 286-point weight sweep
python figures.py                  # needs matplotlib; everything else is stdlib
```

No API keys, no network, no database. The stream generator is seeded, so the
numbers reproduce exactly.

## Two defects worth knowing about

Both were found by the property tests rather than by inspection, and both are
silent: the structure stays well formed and only a language check reveals them.

**Cloning must not touch the register.** When a shared state is cloned during
the prefix walk, the original is unchanged and stays reachable, so it keeps its
place among the canonical states. Removing it leaves an unregistered state that
a later equivalent state can duplicate, and minimality is lost.

**Insertion must copy on write.** After a minimisation pass the structure is an
automaton, not a trie, so a state on the insertion path may be shared with other
traces. Writing through it adds words nobody inserted.

## Memory accounting

One accounting serves every structure, because otherwise the compression ratios
mean nothing. Symbols come from a fixed alphabet and are interned, so a stored
symbol costs one pointer wherever it appears; charging each trace for the body
of its symbol strings counts one shared object once per occurrence and inflates
every trace-holding baseline by about five times. An earlier version of
`footprint_bytes` did exactly that. The automaton is charged 64 bytes per
transition where a live dict entry costs about 36, so the ratios understate its
advantage rather than overstating it. Two tests in `test_tracegraph.py` assert
both properties.

The result is a narrower claim than a single ratio against a trace list
suggests. At 50,000 traces the automaton holds 17.6x less than the list, 11.0x
less than the trie and 1.9x less than the hash table -- and *less* than the hash
table only past about 5,000 traces. A hash probe also beats the automaton's |t|
transitions on exact-trace lookup. What the automaton wins is memory that grows
with distinct right languages rather than distinct traces, and the
failure-to-correction query, where a hash table over whole traces must scan
every key.

## Statistics live outside the automaton

Minimisation merges two states exactly when their futures agree, whatever
reached them, so a merged state cannot say how often one particular trace
occurred. Counts are therefore held in Count-Min sketches of fixed size. The
estimate never undercounts, so a repair the store recommends was seen at least
as often as claimed.

The row hashes must be independent. Deriving them from one hash value by
exclusive-or with a per-row constant put 15% of queries outside the `eps * N`
bound where `delta` permits 1.8%; independent multiply-shift functions brought
that to none.

The `eps * N` bound is probabilistic, and `sketch_error.py` reports the
violation rate next to the rate `delta` permits so the two cannot be confused.
At width 256 one query of 2,944 exceeds the bound, a rate of 0.03% against the
1.83% allowed; the correlated-hash defect showed 15%, which is eight times the
allowance and therefore a broken assumption rather than ordinary tail
behaviour.

## Status of the figure scripts

`ExperienceMemoryGraph/`, `failure_correction_success/` and
`failure_memory_architecture/` draw the conceptual diagrams used in the paper.
`memory_access_comparison/` plots illustrative values that were never measured;
it is kept only as a sketch of the expected shape and is **not** a result. The
measured version of that comparison is `figures/retrieval_cost.pdf`, produced by
`bench.py`.
