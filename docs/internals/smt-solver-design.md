# Z3-backed SMT proof layer: design

This design replaces the fragmented 1-variable and fixed-depth solvers in `shaperules` with a unified SMT proof layer in `src/shaperules/_smt.py`, backed by `z3-solver` as a required dependency ([issue #263](https://github.com/sofeikov/shaperules/issues/263)). It specifies the two-tier architecture (fast symbolic algebra first, Z3 fallback on undecided checks), the exact translation of `PolyForm`, `Facts`, and `Condition` to Z3, integration into `Facts`, `dims`, `cases`, `match_shapes`, and cross-axis shape rules, and the packaging and documentation changes required for `z3-solver`.

## 1. Why Z3 instead of custom mini-solvers

Four modules currently maintain separate incomplete solvers:

- **`_solve_unit` (`src/shaperules/facts.py`):** Eliminates only variables with coefficient `1` or `-1` that appear once. Non-unit systems (`2*a + 3*b == 13, 3*a + 2*b == 12`) stay unsolved, and inconsistent systems (`2*a + 3*b == 13, 4*a + 6*b == 24`) miss `Contradiction`.
- **`_swaps` (`src/shaperules/facts.py`):** Substitutes `name <= size` bounds only up to `depth=2`. Chains of length 3 or more (`a <= b <= c <= d`) fail to prove `d - a >= 0`.
- **`_step` (`src/shaperules/matching.py`):** Solves only 1-variable linear axes one at a time. Multi-variable systems, powers (`a*a == 9`), and `Facts`-pinned names stay `Unknown`.
- **`forced` (`src/shaperules/_assemble.py`):** Runs a 1-variable loop for `concatenate`, `stack`, and `tensordot` only. `broadcast`, `broadcast_to`, `matmul`, and `vecdot` run no cross-axis check at all.

Beyond `#263`, the open roadmap includes polynomial divisibility and quadratic signs (`#264`), divisor-aware slices (`#265`), multi-dimensional `layout.overlap` and `layout.in_place` (`#266`, `#239`), `Facts.not_equal` between names (`#267`), cross-library divergence witnesses (`#240`), CEGIS rule synthesis (`#238`), and graph repair (`#241`). Writing a separate custom solver for each of these builds a large, brittle maintenance burden. One ~300-line translation to Z3 handles all of them with a single battle-tested decision engine.

`z3-solver` (currently `5.5.0.0`, 16–50 MB) publishes `py3-none-*` ABI-independent `ctypes` wheels for Linux (`x86_64`, `aarch64`, `riscv64`), macOS (`arm64`, `x86_64`), and Windows (`win32`, `amd64`, `arm64`). Those wheels install on Python 3.11 through 3.14 without compilation. `shaperules` still requires no NumPy, PyTorch, JAX, or MLX.

The table below shows verified reproducers on `main` and their target answers with `_smt.py`:

| Call | Current answer | Target answer |
|---|---|---|
| `Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "3*a+2*b").equal("v", 12)` | `bounds("a") == (0, 4)`, `bounds("b") == (0, 4)` | `bounds("a") == (2, 2)`, `bounds("b") == (3, 3)` |
| `Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "4*a+6*b").equal("v", 24)` | No error raised | Raises `Contradiction` |
| `dims.never_negative("d - a", facts=Facts().at_most("a", "b").at_most("b", "c").at_most("c", "d"))` | `False` | `True` |
| `dims.equal("n//2 + (n + 1)//2", "n")` | `False` | `True` |
| `dims.never_negative("n*n - 3*n + 2")` | `False` | `True` |
| `dims.unequal("n*n", "2*n + 1")` | `False` | `True` |
| `sr.reshape(("n", "n + 1"), (2, -1))` | `Unknown` | `Known((2, (n*n+n)//2))` |
| `sr.match_shapes({"x": ("a+b", "a-b")}, {"x": (10, 2)})` | `Unknown` | `Known(Bindings({'a': 6, 'b': 4}))` |
| `sr.match_shapes({"x": ("a*a",)}, {"x": (9,)})` | `Unknown` | `Known(Bindings({'a': 3}))` |
| `sr.match_shapes({"x": ("a+b",)}, {"x": (5,)}, facts=Facts().equal("a", 2))` | `Unknown` | `Known(Bindings({'a': 2, 'b': 3}))` |
| `sr.broadcast(("n", "n"), (2, 3), facts=Facts().at_least("n", 2))` | `Unknown(..., likely=Known((2, 3)))` | `Refused("broadcast", ...)` |
| `sr.broadcast_to(("n", "n"), (2, 3), facts=Facts().at_least("n", 2))` | `Unknown(..., likely=Known((2, 3)))` | `Refused("broadcast-to", ...)` |
| `sr.matmul(("n", 2, "n"), (3, 4, 5))` | `Unknown(..., likely=Known((3, 2, 5)))` | `Unknown(..., likely=Refused("matmul-core"))` (Issue #150: core holds at `n = 4`) |
| `sr.matmul(("n", "n", 2, 4), (2, 3, 4, 5), facts=Facts().at_least("n", 2))` | `Unknown(..., likely=Known((2, 3, 2, 5)))` | `Refused("matmul-batch", ...)` |
| `sr.matmul(("n-5", 2, "n"), (3, 4, 5))` | `Unknown(..., likely=Refused("matmul-core"))` | `Refused("matmul-core", ...)` |
| `sr.broadcast(("n", "n + 2"), (2, 2))` | `Unknown` | `Refused("broadcast", ...)` |
| `sr.tensordot(("a+b", "a-b"), (10, 3), axes=2)` | `Unknown` | `Refused("tensordot-size", ...)` |

## 2. Two-tier execution model

Z3 does not replace `PolyForm`, `_fast.py`, or `Cases`. It sits behind them as a sound proof oracle:

1. **Tier 0 (nanoseconds):** `_fast.py` handles concrete integer shapes directly. It never calls Z3.
2. **Tier 1 (microseconds):** `PolyForm` canonical equality (`==`), interval arithmetic (`_interval`), and single-variable `_derive` propagation decide the common cases in pure Python.
3. **Tier 2 (milliseconds, resource-bounded):** `src/shaperules/_smt.py` runs only when Tier 1 cannot prove an answer (when a rule or predicate would otherwise return `Unknown` or inconclusive).

Soundness invariant: if Z3 returns `z3.unknown` (for example on a hard nonlinear query that hits the resource limit), `_smt.py` returns `None`, and the caller keeps `Unknown`. Z3 never produces a false `Known` or `Refused`.

Performance rules:

- **Lazy import:** `_smt.py` imports `z3` inside a cached loader on the first Tier 2 query, so `import shaperules` stays fast (< 20 ms) when only concrete or simple symbolic calls run.
- **Resource limit (`rlimit`), never a clock:** Every solver sets `rlimit` (`DEFAULT_RLIMIT = 100_000`). It counts solver steps, so the answer does not depend on the machine's load. It is no bound on time by itself: most queries take 1 to 5 ms, a hard one about 0.1 s, and one with 18-digit coefficients about 1 s a pass. Section 2.1 gives what keeps those numbers true.
- **Memoization:** `Facts` and `PolyForm` are immutable and hashable, so `_smt.py` caches small proof queries with `functools.lru_cache` to avoid repeating identical solver calls inside loops and `Cases` expansion.

### 2.1 The same question gets the same answer, in bounded time

The answer to a query depends on the question alone. It does not depend on earlier calls, on the order the facts were stated in, or on the machine's load ([#279](https://github.com/sofeikov/shaperules/issues/279)). Four rules give that:

- **A context for each query.** In a shared `z3.Context`, earlier queries number the terms, and the numbers steer the search. A hard query then ends within `rlimit` after three unrelated calls and not after five. A new context costs under 1 ms.
- **Sorted facts.** Equal `Facts` can be stated in any order, so `_canonical` sorts them and drops repeats before Z3 or the cache sees them.
- **The SMT core alone (`z3.SimpleSolver`).** `z3.Solver` first runs a chain of tactics, and some of them stop on a wall-clock timeout. On a busy machine the same query can then answer `unknown`.
- **No exact real algebra (`smt.arith.nl.nra` and `smt.arith.nl.nra_check_assignment` are off).** That step computes resultants of polynomials, and `rlimit` does not count the work. Some systems of two quadratic equations in two names did not finish in 8 seconds, so no limit on the size of a system makes it safe.

Three passes make up for the last rule. The first runs as described. Where it answers `unknown`, a second runs without branching and with three times the limit, and a third without Gröbner bases. Two exact checks in Python settle common cases that the passes leave open: a sum of squares is never negative (`n*n + m*m - 2*n*m >= 0`), and a stated `n != m` proves `n*n != m*m`, since `n*n - m*m == (n - m)*(n + m)`.

Some questions stay undecided. For example, `n*n == m*m` with `n != m` has no solution, and `Facts` does not raise `Contradiction` for it. An integer longer than 2048 bits never reaches Z3: a fact that holds one is left out, and a question that holds one is undecided.

## 3. Core module: `src/shaperules/_smt.py`

All `import z3` usage is isolated inside `src/shaperules/_smt.py`. Every function exposes strict Python types at its boundary, and `pyproject.toml` adds a `mypy` override for `z3.*`.

### 3.1 Exact translation from `shaperules` to Z3

- **Variables and domain:** Every named size `name` maps to one `z3.Int(name)` constrained by `x >= 0`. Each `ANY` (`AnyDim`) maps to a fresh `z3.Int(f"__any_{i}")` with `>= 0` so two `ANY` sizes never alias.
- **`PolyForm` and `Floor`:** A `PolyForm` translates term by term into a sum of products of `z3.Int` atoms. Each `Floor(inner, div)` translates to `to_z3(inner) / div`. In SMT-LIB2 integer theory, division by a positive integer constant `div > 0` is Euclidean division: $x = q \cdot \text{div} + r$ with $0 \le r < \text{div}$. For `div > 0`, that equals floor division $\lfloor x / \text{div} \rfloor$ for all integers $x$ (positive, zero, and negative), matching Python's `//` exactly. For example, `n//2 + (n + 1)//2 == n` translates to `n / 2 + (n + 1) / 2 == n`, whose negation is `unsat`, proving `dims.equal("n//2 + (n + 1)//2", "n") == True`.
- **`Facts`:** `facts_to_z3(facts)` translates `facts._stated` directly (skipping `rank>=` facts on `Run`s):
  - `(who, ">=", b)` $\to$ `x >= b`
  - `(who, "<=", b)` $\to$ `x <= to_z3(b)`
  - `(who, "==", b)` $\to$ `x == to_z3(b)`
  - `(who, "!=", b)` $\to$ `x != b`
  - `(who, "%", d)` $\to$ `x % d == 0`
  - Because translation reads `_stated` directly rather than derived intervals, Z3 sees the exact joint constraint system without approximation loss. For example, `Facts().at_most("a", "b").at_most("b", "c").at_most("c", "d")` emits `a <= b`, `b <= c`, `c <= d`, which immediately proves `d - a >= 0`.
- **`Condition`:** `condition_to_z3(cond)` translates `Compare` (`==`, `!=`, `<=`, `>=`), `Divides` (`size % d == 0` or `!= 0`), `AllOf` (`z3.And`), and `AnyOf` (`z3.Or`).

### 3.2 Query primitives

```python
SmtStatus = Literal["sat", "unsat", "unknown"]

def is_sat(
    constraints: Sequence[Any],
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None: ...

def prove(
    assumptions: Sequence[Any],
    goal: Any,
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None: ...

def find_model(
    constraints: Sequence[Any],
    names: Sequence[str],
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> dict[str, int] | None: ...

def unique_values(
    constraints: Sequence[Any],
    names: Sequence[str],
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> tuple[SmtStatus, dict[str, int]]: ...
```

- **`is_sat(constraints)`:** Returns `True` (`sat`), `False` (`unsat`), or `None` (`unknown`).
- **`prove(assumptions, goal)`:** Checks `is_sat([*assumptions, z3.Not(goal)])`. Returns `True` when the negation is `unsat` (goal proven), `False` when a counterexample model exists, or `None` on `unknown`. For example, `prove([n >= 0], n * n - 3 * n + 2 >= 0)` returns `True` because the negation is `unsat` over integers.
- **`find_model(constraints, names)`:** Returns one concrete non-negative assignment `{name: int}` when `sat`, or `None` otherwise.
- **`unique_values(constraints, names)`:** Finds every name in `names` that takes the same integer value across all models of `constraints`:
  1. Run `s.check()` on one incremental `z3.Solver` instance. Return `("unsat", {})` or `("unknown", {})` if not `sat`.
  2. Read model $M_0$ for all `names`, and initialize candidate set `candidates = set(names)`.
  3. While `candidates` is non-empty, pop `x` from `candidates`, `s.push()`, add `env[x] != M_0[x]`, and run `s.check()`:
     - If `unsat`, `x` is uniquely pinned to `M_0[x]`: record `pinned[x] = M_0[x]` and `s.pop()`.
     - If `sat`, read model $M_1$, remove `x` **and every other candidate `y` with `M_1[y] != M_0[y]`** (model-based filtering cuts extra solver calls), then `s.pop()`.
     - If `unknown`, leave `x` unpinned and `s.pop()`.
  - Concrete example: on `a*a == 9` (`a >= 0`), Z3 finds $M_0 = \{a: 3\}$, checks `a != 3` (`unsat`), and returns `("sat", {"a": 3})`. On `a + b == 5` (`a, b >= 0`), Z3 finds $M_0 = \{a: 0, b: 5\}$, checks `a != 0`, gets $M_1 = \{a: 1, b: 4\}$, filters out both `a` and `b` in one step, and returns `("sat", {})`.

## 4. Integration with `Facts`, `dims`, and `cases`

### 4.1 `Facts` (`src/shaperules/facts.py`)

Keep the fast `_derive` interval and `_fixed` substitution loop in place so simple bounds and `Facts.simplify` stay microsecond-fast and preserve canonical naming. Add a Tier 2 Z3 pass in `_derive` only when `stated` contains equations, relational `within` bounds, or multiple discrete constraints:

1. **Exact contradiction check:** Run `is_sat(facts_to_z3(self))`. If `False`, raise `Contradiction`. This catches inconsistent linear systems (`2*a + 3*b == 13, 4*a + 6*b == 24`), arbitrary-length negative cycles (`a <= b - 1, b <= c - 1, c <= d - 1, d <= a`), and nonlinear contradictions (`a*a == 5`).
2. **Pin discovery:** When equations or `within` cycles exist (names appearing in `equations` or in a strongly connected component of `within`), call `unique_values` on those names. Write newly pinned integers into `low`/`high`/`_fixed` so `Facts.bounds` and `Facts.simplify` expose them directly (solving `2*a + 3*b == 13, 3*a + 2*b == 12` to `a = 2, b = 3`).
3. **Preserve `#224`:** `Facts.bounds` still keeps the tighter of original and substituted intervals, and `Facts.bounds(expr)` stays fast (interval + `_swaps`) while exact relational predicates delegate to `_smt.prove` below.

### 4.2 `dims` predicates and `cases` (`src/shaperules/dims.py`, `src/shaperules/cases.py`)

Each boolean proof predicate runs its existing Tier 1 algebraic check first and falls back to `_smt.prove` only when Tier 1 returns inconclusive:

| Function | Tier 2 Z3 goal (under `facts_to_z3(known)` and `x >= 0`) | Concrete win |
|---|---|---|
| `dims.equal(a, b, facts)` | `to_z3(a) == to_z3(b)` | `equal("n//2 + (n+1)//2", "n")` $\to$ `True` |
| `dims.unequal(a, b, facts)` | `to_z3(a) != to_z3(b)` | `unequal("n*n", "2*n + 1")` $\to$ `True` |
| `dims.can_be(v, target, facts)` | `is_sat(..., to_z3(v) == target)` | Exact check under arbitrary `Facts` |
| `dims.at_least(v, bound, facts)` | `to_z3(v) >= bound` | `at_least("d - a", 0, a <= b <= c <= d)` |
| `dims.at_most(v, bound, facts)` | `to_z3(v) <= bound` | Tight upper bounds under chains/equations |
| `dims.never_negative(v, facts)` | `to_z3(v) >= 0` | `never_negative("n*n - 3*n + 2")` $\to$ `True` |
| `dims.never_positive(v, facts)` | `to_z3(v) <= 0` | Mirror of `never_negative` |
| `cases._divides(size, d, facts)` | `to_z3(size) % d == 0` (and `!= 0`) | `reshape(("n", "n+1"), (2, -1))` $\to$ `Known` |
| `AllOf.under` / `AnyOf.under` | `prove(facts, condition_to_z3(self))` | Exact dead-branch pruning in `Cases.under` and `sr.requires` |

Guard against unnecessary Z3 calls: skip Tier 2 when an operand is `ANY`, or in `equal`/`unequal` when two distinct plain names (`n` vs `m`) have no `Facts` mentioning them (two unconstrained names can always be equal or unequal, so the answer is `False` in $O(1)$ without touching Z3).

## 5. Integration with `match_shapes` (`src/shaperules/matching.py`)

`match_shapes` keeps its fast single-axis pass and existing refusal order (`match-rank` $\to$ direct literals, runs, and 1-variable linear formulas), then uses `_smt.unique_values` when `waiting` remains non-empty:

1. **Waiting pass without `facts`:** Translate every remaining waiting axis `item.size == item.actual` (after substituting bound `sizes`) to Z3 constraints and call `unique_values(constraints, free_names)`:
   - If `status == "unsat"`, return `Refused("match-size", ...)` (or `"match-divisible"` / `"match-negative"` for single-axis failures already caught by `_step`), citing the waiting axes.
   - If `pinned` binds new pattern names, record them in `sizes` (with `origin` listing the participating axes, such as `"x axis 0, x axis 1"`) and resume `_step` to evaluate and verify every remaining axis.
   - Concrete examples solved automatically: `("a+b", "a-b")` vs `(10, 2)` $\to$ `a=6, b=4`; `("a*a",)` vs `(9,)` $\to$ `a=3`; `("a*b", "a+b")` vs `(12, 7)` stays `Unknown` (both `(3, 4)` and `(4, 3)` satisfy it), while adding `Facts().at_most("a", "b")` uniquely pins `a=3, b=4`.
2. **`Facts`-assisted pass:** If `waiting` is still non-empty and `facts is not None`:
   - First run `_broken(facts, sizes, origin, runs, run_origin)` on already-bound names so direct axis violations report their exact axis origin.
   - Call `unique_values([*waiting_z3, *facts_to_z3(facts)], free_pattern_names)`.
   - If `status == "unsat"`, return `Refused("match-facts", ...)`.
   - Bind only names present in `patterns` (never add unrelated names from `facts` to `Bindings.dims`), resume `_step`, and run the final `_broken` check.
   - Example: `match_shapes({"x": ("a+b",)}, {"x": (5,)}, facts=Facts().equal("a", 2))` returns `Known(Bindings({'a': 2, 'b': 3}))`.
3. **Existing test update:** Update `tests/test_matching.py:174` where `sr.match_shapes({"x": ("n*n",)}, {"x": (9,)})` currently asserts `Unknown` to assert `Known(Bindings({"n": 3}))`. Keep `("a*b",)` and `("n//2",)` as `Unknown`.

## 6. Cross-axis joint solving (`_assemble.py`, `elementwise.py`, `products.py`, `reshaping.py`)

### 6.1 Direct disjunctive encoding in `joint_unsat` (`src/shaperules/_assemble.py`)

With Z3, cross-axis checking no longer needs a separate linear-only solver or a two-phase substitution workaround. Every axis constraint encodes directly as a Z3 boolean formula:

```python
def joint_unsat(
    constraints: Sequence[tuple[int, Dim, Dim, Literal["meet", "broadcast", "broadcast_to"]]],
    *,
    sizes: Sequence[Dim] = (),
    facts: Facts | None = None,
    assume_large: bool = False,
) -> bool: ...
```

- **Constraint encoding:**
  - `"meet"`: `to_z3(a) == to_z3(b)`
  - `"broadcast"`: `z3.Or(to_z3(a) == to_z3(b), to_z3(a) == 1, to_z3(b) == 1)` (or `to_z3(a) == to_z3(b)` when `assume_large=True` and `1 not in (a, b)`)
  - `"broadcast_to"`: `z3.Or(to_z3(have) == to_z3(want), to_z3(have) == 1)` (or `to_z3(have) == to_z3(want)` when `assume_large=True` and `have != 1`)
- **Operand non-negativity and `Facts`:** Add `to_z3(s) >= 0` for every non-`ANY` operand size `s` (important for formulas such as `n - 1` so Z3 never considers invalid negative axis sizes), plus `facts_to_z3(facts)` when `facts` is active. When `assume_large=True`, also add `x >= 2` for every free name not bounded below `2` by `facts`, matching `shaperules`'s likely-reading convention.
- **Verdict:** Call `is_sat(all_z3_constraints)`. If `False` (`unsat`), no valid size assignment exists across all axes simultaneously, so the rule returns `Refused`!

Concrete examples solved by one `joint_unsat` call:

- `sr.broadcast(("n", "n"), (2, 3), facts=Facts().at_least("n", 2))` $\to$ `unsat` $\to$ `Refused("broadcast", ...)`.
- `sr.broadcast(("n", "n + 2"), (2, 2))` (no `Facts`) $\to$ `unsat` $\to$ `Refused("broadcast", ...)`.
- `sr.broadcast(("n", "n + 1", "n + 2"), (2, 2, 2))` (purely disjunctive contradiction) $\to$ `unsat` $\to$ `Refused("broadcast", ...)`.
- `sr.matmul(("n", 2, "n"), (3, 4, 5))` (no `Facts`) $\to$ `Unknown(..., likely=Refused("matmul-core"))` (core can hold at `n = 4`, where batch fails instead; Issue #150 preserves the refusal-kind distinction).
- `sr.matmul(("n", "n", 2, 4), (2, 3, 4, 5), facts=Facts().at_least("n", 2))` $\to$ `Refused("matmul-batch", ...)` (core is `Known`).
- `sr.matmul(("n-5", 2, "n"), (3, 4, 5))` $\to$ `Refused("matmul-core", ...)` (core alone is `unsat` under `n - 5 >= 0`).
- `sr.tensordot(("a+b", "a-b"), (10, 3), axes=2)` $\to$ `unsat` $\to$ `Refused("tensordot-size", ...)`.

Fast-path gate: call `joint_unsat` only when a rule has at least two undecided axes (or one undecided axis with `facts` that did not already settle it) and no axis is already `Refused`. Concrete shapes (`_fast.py`) and 0- or 1-doubt calls pay zero Z3 cost.

### 6.2 Multi-library exception-class soundness

Verified exception classes in `src/shaperules/_libraries/raises.py` across all six supported libraries:

| Rule | Refusal kind | NumPy / MLX / array-api-strict | torch | JAX (`jax32` / `jax64`) |
|---|---|---|---|---|
| `broadcast`, `where`, `broadcast_arrays` | `broadcast` | `ValueError` | `RuntimeError` | `ValueError` |
| `clip` | `broadcast` | `ValueError` | `RuntimeError` | `Exception` |
| `broadcast_to` | `broadcast-to` / `broadcast-to-rank` | `ValueError` | `RuntimeError` | `ValueError` |
| `matmul` | `matmul-core` | `ValueError` | `RuntimeError` | `Exception` |
| `matmul` | `matmul-batch` | `ValueError` | `RuntimeError` | `ValueError` |
| `vecdot` | `vecdot-core` / `vecdot-batch` | `ValueError` | `RuntimeError` | `ValueError` |
| `tensordot` | `tensordot-size` | `ValueError` | `RuntimeError` | `Exception` |
| `concatenate`, `stack` family | `join-mismatch` / `stack-mismatch` | `ValueError` | `RuntimeError` | `TypeError` (`join-mismatch`), `ValueError` (`stack-mismatch`) |

In JAX, `matmul-core` maps to `"Exception"` (covering both `TypeError` and `ValueError`), while `matmul-batch` maps to `"ValueError"`. Following Issue #150, `matmul` and `vecdot` return `Refused("matmul-core")` / `Refused("vecdot-core")` only when the core axis itself never holds (under `sizes >= 0` and `facts`), return `Refused("matmul-batch")` / `Refused("vecdot-batch")` when the core axis is `Known` and the batch axes conflict, and keep `Unknown(..., likely=Refused(core))` when core can hold on some assignment and only core plus batch is unsatisfiable. In `broadcast`, `broadcast_to`, `concatenate`, `stack`, and `tensordot`, every axis conflict shares the same refusal kind and exception class across all libraries.

### 6.3 Likely-reading sharpening for broadcast rules

On `broadcast(("n", "n"), (2, 3))` without facts, `n = 1` succeeds so `joint_unsat(..., assume_large=False)` is `False` (outcome stays `Unknown`). Running `joint_unsat(..., assume_large=True)` returns `True` (`unsat` when `n >= 2`), sharpening `Unknown.likely` to `Refused("broadcast", ...)`. This matches `tensordot(("n", "n"), (2, 3), 2)` under `contracted_one_broadcasts=True` (`tests/test_library.py:1314-1324`) and agrees with the property test oracle at large sizes.

## 7. Packaging, CI, and documentation updates

Making `z3-solver` a required dependency touches these project files:

- **`pyproject.toml` and `uv.lock`:** Set `dependencies = ["z3-solver>=4.12.4"]` (older 4.12 releases import `pkg_resources`, which a new environment does not have), update project `description` (remove "no dependencies", state "without installing NumPy, PyTorch, JAX, or MLX"), and add `[[tool.mypy.overrides]]` with `module = ["z3", "z3.*"]` and `ignore_missing_imports = true`.
- **CI workflows (`.github/workflows/ci.yml`, `.github/workflows/release.yml`):**
  - `src/shaperules/_smt.py` is automatically covered by `src/shaperules` in `profile_reads` and `properties` `reads`. No new CI job or matrix entry is added.
  - The `wheel` job ("no NumPy installed") stays intact and still asserts `'numpy' not in sys.modules`; `uv pip install dist/*.whl` installs `z3-solver` automatically.
  - Update the comment on the `wheel` job (currently says "pure Python with no dependencies") to "no NumPy installed".
- **Documentation and Pyodide playground:**
  - Update `README.md`, `docs/index.md`, `docs/get-started.md`, `docs/internals/design.md`, `docs/internals/checked-against-numpy.md`, and `docs/internals/limitations.md` to reflect `z3-solver` as the sole runtime dependency (no NumPy/PyTorch/JAX/MLX required) and remove now-solved limitations (`n//2 + (n+1)//2 == n`, `n*n != 2*n + 1`).
  - Remove the Pyodide browser playground (`docs/playground.md`, `docs/javascripts/shaperules-live.js`, and the live Pyodide widget/Run buttons in `docs/index.md` and `mkdocs.yml`) since `z3-solver` ships native `libz3` wheels.

## 8. Open design decisions

Four decisions are open for review before implementation starts in this pull request:

1. **Deterministic resource limit (`rlimit`):** Use `rlimit = 100_000` instead of wall-clock `timeout` so CI and Hypothesis runs never flake on loaded runners. `rlimit` alone is not enough for that: see section 2.1.
2. **Pyodide playground removal timing:** Remove `docs/playground.md` and `docs/javascripts/shaperules-live.js` in this pull request alongside adding `z3-solver`, or keep the docs/playground cleanup in a dedicated commit at the end of this PR?
3. **Scope boundary for this pull request:** Land `_smt.py`, `pyproject.toml` (`z3-solver`), `Facts`/`dims`/`cases` Z3 fallback, `match_shapes`, and cross-axis `joint_unsat` (covering `#263` plus the `#264` polynomial/quadratic wins that come free from Z3) in this PR. Leave `layout.overlap`/`in_place` (`#266`), `_slices.py` (`#265`), `Facts.not_equal(a, b)` (`#267`), and new public APIs (`witness()`, `Condition.implies()`) for follow-up PRs built on `_smt.py`. Confirm this scope.
4. **Sharpening `Unknown.likely` on broadcast rules:** Confirm setting `Unknown.likely = Refused(...)` when `joint_unsat(..., assume_large=True)` is `True` on `broadcast`, `broadcast_to`, `matmul`, and `vecdot`.

## 9. Verification plan

- **New `tests/test_smt.py`:** Unit tests and Hypothesis property tests verifying `to_z3`, `facts_to_z3`, `condition_to_z3`, `prove`, `is_sat`, `find_model`, and `unique_values` against exhaustive evaluation on small non-negative assignments (including negative dividends in `Floor`, `ANY` non-aliasing, and `rlimit` fallback to `None`).
- **Rule and `Facts` tests:** Add targeted tests for every reproducer in Section 1 across `tests/test_facts.py`, `tests/test_dims.py`, `tests/test_matching.py`, `tests/test_shape_rules.py`, `tests/test_cases.py`, `tests/test_library.py`, and `tests/test_deciding.py`.
- **Performance check:** Measure wall-clock duration of `uv run pytest` locally and compare CI `test` / `JAX` / `torch` / `MLX` / `array-api-strict` job durations against `main` (recording before/after CI timings in the PR body) to confirm Tier 1 keeps Z3 off hot paths.
- **Local checks:** Run `uv run ruff check .`, `uv run mypy`, `uv run pytest -n 0 -q tests/test_markdown.py`, and `uv run pytest`.
