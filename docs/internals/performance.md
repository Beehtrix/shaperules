# Performance

A run-time client asks a question for every call it records, so the cost of one question matters. A rule over integer sizes takes a fast path: when every size of every operand is a plain `int`, the answer is built directly, with no formulas and no answer per axis. `broadcast`, `matmul` and `index` have one. `ufunc_dtype` keeps its answer for operands written as names, so a repeated question is one lookup.

The fast path answers only what is valid. A call NumPy refuses, a size that is a name, a size that is not a plain `int` (a NumPy integer, a bool) and an index key of more than 64 items go the general way, which gives the same answer for every input the fast path answers. `tests/test_fast_path.py` holds the two to each other. A shape with a [run of axes](runs.md) always goes the general way.

## Timings

Taken with `tools/benchmark.py` on an Apple M1 Pro, Python 3.13, NumPy 2.5, when 0.6.0 added the fast path, and not taken again since: the columns are the version before it and that one. Each time is the best of 5 runs of 20,000 calls.

| Question | 0.5.1 | 0.6.0 | The other way |
|---|---|---|---|
| `sr.broadcast((1000, 500), (500,))` | 5.24 µs | 0.79 µs | `np.broadcast_shapes`: 0.82 µs |
| `sr.broadcast` of two equal shapes | 6.26 µs | 0.54 µs | a tuple comparison: 0.02 µs |
| `sr.ufunc_dtype("add", "float64", "int16")` | 1.78 µs | 0.28 µs | `np.add.resolve_dtypes`: 0.51 µs |
| `sr.index((1000, 500), (slice(1, -1), slice(None)))` | 3.02 µs | 0.89 µs | |
| `sr.reduce_shape("sum", (1000, 500), 1, False)` | 1.40 µs | 1.56 µs | |
| `sr.matmul((1000, 500), (500, 3))` | 4.63 µs | 0.66 µs | |
| `sr.broadcast((n, 500), (n, 1))`, `n` a name | 7.04 µs | 7.84 µs | |

A question about names takes the general path and costs about what it did. So does `reduce_shape`, which has no fast path yet. A rule outside the fast path pays about 0.1 µs for its `facts=` keyword, given or not.

The [cases](cases.md) of an `Unknown` are written the first time they are read, since they can cost far more than the rule: a broadcast of `(n, m)` with `(3, 4)` takes about 16 µs, and 45 µs with its cases read. A rule given facts writes them at once, to answer with the case the facts leave, and an `Unknown` from `broadcast`, `index`, `squeeze` or `reshape` then costs several times what it did: that broadcast takes about 80 µs with `facts=`. See [Cases: design](cases.md#what-they-cost).

The cases are written even when the facts settle nothing, since the facts can leave one case where the rule, which reads them too, answers `Unknown`. The conditions of the cases are built in time linear in their size, but their size grows with the operands: a broadcast of $k$ operands of one axis each, every size a different name, has cases whose conditions name every pair of operands, so writing them grows as $k^2$. With 128 such operands the rule takes about 0.02 s, and 0.6 s with `facts=` or with its cases read.

To take the table again:

```sh
uv run python tools/benchmark.py
```

The timings vary by a few tenths of a microsecond from run to run. The common Tier 1 paths are pure Python; Z3 runs only when Tier 1 cannot decide.

## Repairs

[`repairs`](../guide/repairs.md) is a search, not a question: it tries the call once for each way of editing it, and a client asks for it only when a call fails. Most of the calls it tries put two sizes at one place that need not fit, such as two integers that differ, or a name and an integer, and a check of a few microseconds turns those away before the rule is asked. A name the facts mention is left to the rule, as is every formula. Taken on the same machine after 0.16.0, with the change that added the check ([#132](https://github.com/sofeikov/shaperules/issues/132)), each time the best of 5 runs of 20 calls:

| Search | Calls tried | Rule asked | Time |
|---|---|---|---|
| `sr.repairs(sr.broadcast, [("n",), ("n", "k")])` | 15 | 7 | 0.18 ms |
| `sr.repairs(sr.matmul, [("n", "k"), ("n", "k")])` | 25 | 9 | 0.28 ms |
| `sr.repairs(sr.broadcast, [("b", "n"), ("b", "n", "k")])` | 50 | 7 | 0.34 ms |
| `sr.repairs(sr.matmul, [("a", "b", "n", "k")] * 2)` | 324 | 18 | 1.5 ms |
| `sr.repairs(sr.broadcast, [("a", "n", "k")] * 3)` | 271 | 19 | 1.5 ms |

Integer sizes take the fast path of the rule: `sr.repairs(sr.matmul, [(2, 3), (2, 3)])` takes 0.13 ms.

An operand of $r$ axes has about $r^2$ edits, mostly moves of one axis, and a repair edits two operands, so the calls tried grow as $r^4$ for two operands and $o^2 r^4$ for $o$. Each costs the check, a few microseconds; the rule is asked only for the few the check lets through. Two `matmul` operands of 10 names each try about 17,000 calls and take 0.06 s; a `broadcast` of two integer shapes of 12 axes tries about 36,000 and takes 0.12 s. Rank 4 with three operands, `facts=` included, takes a few milliseconds.

## Cases.expanded

[`Cases.expanded`](cases.md) multiplies the places out, so its cases are as many as the product of the shapes at each place: a broadcast of two shapes of $r$ names each has $2^r$ shapes. Cases with one shape are joined in one pass, so the time grows with the number of cases and the size of each: with $r = 13$, 8205 cases, it takes 0.6 s.
