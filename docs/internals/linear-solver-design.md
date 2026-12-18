# Shared linear integer solver, transitive facts, and cross-axis checks: design

!!! note "Status: design"

    Nothing on this page is implemented yet. It is the design for [issue #263](https://github.com/sofeikov/shaperules/issues/263), before implementation lands in the same pull request. Code blocks are illustrative rather than doctests.

This document specifies a shared pure-Python linear integer solver and transitive difference-constraint closure in `src/shaperules/_linear.py`, together with their integration into `Facts` (`src/shaperules/facts.py`), `match_shapes` (`src/shaperules/matching.py`), and cross-axis checks across the shape rules (`src/shaperules/_assemble.py`, `src/shaperules/elementwise.py`, `src/shaperules/products.py`, `src/shaperules/reshaping.py`).

## 1. Problem statement and fragmented solvers

Four separate modules currently solve linear constraints with narrow 1-variable loops or fixed-depth rewrites:

- **`_solve_unit` (`src/shaperules/facts.py`):** Eliminates only a variable whose reduced coefficient is `1` or `-1` and that appears nowhere else in the equation. Non-unit systems such as `2*a + 3*b == 13` and `3*a + 2*b == 12` stay unsolved, and inconsistent systems such as `2*a + 3*b == 13` and `4*a + 6*b == 24` fail to raise `Contradiction`.
- **`_swaps` (`src/shaperules/facts.py`):** Propagates relational bounds `name <= size` up to `depth=2` only. A chain of three or more inequalities (`a <= b`, `b <= c`, `c <= d`) fails to prove `d - a >= 0`.
- **`_step` (`src/shaperules/matching.py`):** Solves only 1-variable linear axes `a*n + c == value` one axis at a time. Multi-variable linear systems (`a + b == 10, a - b == 2`), univariate powers (`a*a == 9`), and `Facts`-pinned names (`a == 2` with `a + b == 5`) stay `Unknown`.
- **`forced` (`src/shaperules/_assemble.py`):** Solves only 1-variable equations in a loop for `concatenate`, `stack`, and `tensordot`. Multi-variable contradictions (`tensordot(("a+b", "a-b"), (10, 3), axes=2)`) stay `Unknown`, and `broadcast`, `broadcast_to`, `matmul`, and `vecdot` do not run cross-axis joint checks at all.

The table below shows verified reproducers on `main` and the target answers under this design:

| Call | Current answer | Target answer |
|---|---|---|
| `Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "3*a+2*b").equal("v", 12)` | `bounds("a") == (0, 4)`, `bounds("b") == (0, 4)` | `bounds("a") == (2, 2)`, `bounds("b") == (3, 3)` |
| `Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "4*a+6*b").equal("v", 24)` | No error raised | Raises `Contradiction` |
| `dims.never_negative("d - a", facts=Facts().at_most("a", "b").at_most("b", "c").at_most("c", "d"))` | `False` | `True` |
| `sr.index(("d",), slice(dims.sym("a"), dims.sym("d")), facts=...)` | `Unknown` | `Known((d - a,))` |
| `sr.match_shapes({"x": ("a+b", "a-b")}, {"x": (10, 2)})` | `Unknown` | `Known(Bindings({'a': 6, 'b': 4}))` |
| `sr.match_shapes({"x": ("a*a",)}, {"x": (9,)})` | `Unknown` | `Known(Bindings({'a': 3}))` |
| `sr.match_shapes({"x": ("a+b",)}, {"x": (5,)}, facts=Facts().equal("a", 2))` | `Unknown` | `Known(Bindings({'a': 2, 'b': 3}))` |
| `sr.broadcast(("n", "n"), (2, 3), facts=Facts().at_least("n", 2))` | `Unknown(..., likely=Known((2, 3)))` | `Refused("broadcast", ...)` |
| `sr.broadcast_to(("n", "n"), (2, 3), facts=Facts().at_least("n", 2))` | `Unknown(..., likely=Known((2, 3)))` | `Refused("broadcast-to", ...)` |
| `sr.matmul(("n", 2, "n"), (3, 4, 5))` | `Unknown(..., likely=Known((3, 2, 5)))` | `Refused("matmul-core", ...)` |
| `sr.tensordot(("a+b", "a-b"), (10, 3), axes=2)` | `Unknown` | `Refused("tensordot-size", ...)` |

## 2. Shared core module: `src/shaperules/_linear.py`

All linear solving and difference-constraint closure moves into `src/shaperules/_linear.py`, written in pure Python with standard-library `fractions.Fraction`, `math.gcd`, and `math.lcm` only.

### 2.1 Public-internal data types and entry points

```python
InfeasibleReason = Literal["inconsistent", "divisible", "negative"]

@dataclass(frozen=True, slots=True)
class LinearRow:
    """One primitive integer equation sum(a_i * x_i) == rhs, with gcd(|a_i|) == 1."""
    coeffs: tuple[tuple[str, int], ...]
    rhs: int

@dataclass(frozen=True, slots=True)
class LinearSolution:
    """Result of solving a system of PolyForm equations over non-negative integer names."""
    status: Literal["ok", "inconsistent", "divisible", "negative"]
    pinned: dict[str, int]
    equal_pairs: tuple[tuple[str, str], ...]
    unit_subs: dict[str, PolyForm]
    residuals: tuple[LinearRow, ...]
    skipped: tuple[PolyForm, ...]
    conflict_vars: tuple[str, ...] = ()

def extract_linear(diff: PolyForm) -> tuple[dict[str, int], int] | None: ...

def solve_linear(
    diffs: Sequence[PolyForm],
    *,
    preferred_targets: Collection[str] = (),
    max_vars: int = 64,
    max_rows: int = 128,
) -> LinearSolution: ...
```

- **`extract_linear(diff)`:** Accepts a `PolyForm` representing `diff == 0`. Returns `(coeffs, rhs)` for $\sum a_i x_i = \text{rhs}$ when every non-constant monomial has degree 1 and contains a `str` (no products of names, no powers, no `Floor` atoms). Returns `None` otherwise so nonlinear forms pass cleanly into `skipped`.
- **`MAX_VARS = 64`, `MAX_ROWS = 128`, `MAX_BITS = 256`:** Deterministic size caps prevent exponential coefficient growth or slow elimination on pathological synthetic formulas. Equations beyond the cap go into `skipped` without guessing or raising.

### 2.2 Exact RREF linear integer solver (`solve_linear`)

Every size variable $x_i$ satisfies $x_i \in \mathbb{Z}_{\ge 0}$. `solve_linear` combines exact rational Gauss-Jordan elimination with integer row checks in a fixed-point loop:

1. **Filter and extract:** Partition `diffs` into linear equations $\sum a_i x_i = c$ via `extract_linear` and nonlinear residuals `skipped`. Check trivial linear contradictions at once: `0 = c` ($c \neq 0$) returns `"inconsistent"`; all-positive coefficients with $c < 0$ (or all-negative with $c > 0$) returns `"negative"`; all-positive or all-negative coefficients with $c = 0$ pin every variable in that row to `0`.
2. **Gauss-Jordan RREF over `Fraction`:** Order variables deterministically (names in `preferred_targets` last so they become free variables rather than pivot targets when a choice exists, otherwise sorted alphabetically). Reduce the matrix to reduced row echelon form over `fractions.Fraction`. Stop and degrade to the pins already found if any numerator or denominator exceeds `MAX_BITS` bits.
3. **Clear denominators and check integer feasibility:** For each non-zero row in RREF, multiply by the LCM of its denominators to obtain primitive integers $\sum a_i x_i = c$ with $g = \gcd(|a_i|)$:
   - If no variable remains and $c \neq 0$, return `status="inconsistent"`.
   - If $c \bmod g \neq 0$, return `status="divisible"` (for example, $2a + 2b = 5$, or $2a = 13$ from $a + b = 10, a - b = 3$).
   - Divide the row by $g$ so $\gcd(|a_i|) = 1$.
   - If all $a_i > 0$ and $c < 0$ (or all $a_i < 0$ and $c > 0$), return `status="negative"` (no non-negative assignment satisfies the row).
   - If all $a_i > 0$ and $c = 0$ (or all $a_i < 0$ and $c = 0$), every $x_i$ in that row must be `0`: record $x_i = 0$ in `pinned`.
   - If the row has one variable $a_k x_k = c$, check $c \bmod a_k = 0$ (`"divisible"`) and $c // a_k \ge 0$ (`"negative"`), then record $x_k = c // a_k$ in `pinned`.
4. **Substitute and iterate:** Whenever new variables are pinned in Step 3, substitute them into the remaining rows and repeat Steps 2–3 until no new pins appear. This cascades non-negative zero pins and single-variable solutions (for example, $x + y = 0$ pins $x = 0, y = 0$, which can solve another row $2x + z = 4$).
5. **Extract unit substitutions and equal pairs:** From the final simplified primitive rows:
   - Any row $x_i - x_j = 0$ yields an `equal_pairs` entry `(min(x_i, x_j), max(x_i, x_j))`.
   - Any row containing a variable $x_k$ with coefficient $\pm 1$ yields a candidate substitution $x_k \mapsto \text{expr}$ (provided `len(expr.terms) <= forms.MAX_TERMS`), preferring to eliminate names not in `preferred_targets` first, and otherwise keeping `Facts`'s alphabetical representative rule.
   - All remaining non-trivial primitive equations stay in `residuals` as `LinearRow` objects for bound propagation and modular checks in `Facts`.

### 2.3 Transitive difference-constraint closure (`DifferenceGraph`)

```python
class DifferenceGraph:
    """Shortest-path closure over constraints of the form x - y <= c."""
    @classmethod
    def from_constraints(
        cls,
        edges: Iterable[tuple[str, str, int]],
        upper: Mapping[str, int],
        lower: Mapping[str, int],
        *,
        max_vars: int = 64,
    ) -> DifferenceGraph: ...

    def bound(self, x: str, y: str) -> int | None: ...
    def equalities(self) -> list[tuple[str, str, int]]: ...
    def bounds_of(self, form: PolyForm) -> tuple[int | None, int | None]: ...
```

- **Graph representation:** Every inequality $x \le y + c$ (meaning $x - y \le c$) is a directed edge $y \xrightarrow{+c} x$. Every linear equality $x = y + c$ adds both $y \xrightarrow{+c} x$ and $x \xrightarrow{-c} y$. To include unary bounds without a special node, keep a virtual zero node `"$0"` with $0 \le x$ ($x \xrightarrow{0} \text{\$0}$), $x \le \text{upper}[x]$ ($\text{\$0} \xrightarrow{\text{upper}[x]} x$), and $x \ge \text{lower}[x]$ ($x \xrightarrow{-\text{lower}[x]} \text{\$0}$).
- **Floyd-Warshall closure:** With at most `MAX_VARS = 64` vertices, Floyd-Warshall runs in microseconds and computes exact shortest paths `dist[u][v]` (the tightest implied bound $v - u \le \text{dist}[u][v]$):
  - **Negative cycle detection:** If any `dist[v][v] < 0`, raise `Contradiction` immediately instead of looping `_ROUNDS = 200` times.
  - **Arbitrary-length zero cycles:** If `dist[y][x] + dist[x][y] == 0`, then $x - y \le \text{dist}[y][x]$ and $y - x \le \text{dist}[x][y] = -\text{dist}[y][x]$, proving $x = y + \text{dist}[y][x]$. This generalizes 2-cycles (`a <= b, b <= a`) to chains of any length and offsets (`a <= b + 1, b <= c + 1, c <= a - 2`).
  - **Formula bounding (`bounds_of`):** For `form` over names with no `Floor` and linear terms:
    - Any pair $(x, y)$ with coefficients $k$ and $-k$ directly reads `dist[y][x]` and `dist[x][y]`.
    - For general linear forms $\sum c_i x_i + c_0$, pair positive terms with negative terms greedily along finite `dist` edges (via min-weight cancellation on small bipartite matchings or greedy shortest edges) so forms such as `2*d - a - b` under `a <= b <= c <= d` bound tightly to $\ge 0$.
    - Unary bounds `dist["$0"][x]` and `-dist[x]["$0"]` tighten `high[x]` and `low[x]` directly.

## 3. Integration with `Facts` (`src/shaperules/facts.py`)

Previously, `Facts().equal("u", 13)` wrote `("u", ">=", 13)` and `("u", "<=", 13)` into `low` and `high`, leaving `"u"` out of `raw_equations`. As a result, `_reduce_equations` saw `u == 2*a + 3*b` with `u` as a free variable and could not substitute `13`.

The updated `_derive` pipeline fixes this and integrates both `solve_linear` and `DifferenceGraph`:

1. **Collect all linear equations:** Combine `raw_equations` (`who == bound`) with every integer pin implied by `low.get(x, 0) == high.get(x)` (and `high.get(x) == 0`).
2. **Run `solve_linear` before and inside the fixed-point loop:**
   - Map `"inconsistent"`, `"divisible"`, and `"negative"` to `Contradiction` with clear messages naming the conflicting constraints.
   - Record `pinned` into `low` and `high`, record `equal_pairs` into `within`, and keep `unit_subs` alongside any nonlinear unit substitutions from `_solve_unit`.
   - When `_derive` later pins another variable through interval/divisor/exclusion tightening, re-run `solve_linear` if any `residuals` remain.
3. **Build `DifferenceGraph` over `_within` and linear equalities:**
   - Extract all difference constraints $x \le y + c$ (covering `name <= other`, `name <= other + c`, `name <= other - c`, and `a == b + c`).
   - Tighten `low` and `high` from `DifferenceGraph` unary bounds, feed newly discovered `equalities()` back into `sub` / `fixed` (while keeping `#224` intact: `Facts.bounds` still keeps the tighter of original and substituted intervals), and store the graph on `Facts` for `Facts.bounds(diff)`.
   - Keep `_swaps(..., depth=2)` for nonlinear bounds such as `k <= n*m`.
4. **Propagate discrete facts over residual `LinearRow`s:**
   - Check each residual $\sum a_i x_i = c$ for parity/divisor consistency (`_form_divisor(lhs, divisors)` must divide $c$, else `Contradiction`) and tighten individual `low[x_i]` / `high[x_i]` from the remaining terms' intervals.

## 4. Integration with `match_shapes` (`src/shaperules/matching.py`)

`match_shapes` preserves its existing fast path and axis-by-axis refusal order while adding three capabilities:

1. **Univariate pure powers in `_step`:**
   - When `rest` (after substituting bound names) has one free variable $x$ and takes the form $c \cdot x^p + k$ with $p \ge 2$ (`len(named) == 1`, single atom $x$ repeated $p$ times, no `Floor`):
     - Check `(value - k) % c == 0` (else `Refused("match-divisible", ...)`).
     - Check `q = (value - k) // c >= 0` (else `Refused("match-negative", ...)`).
     - Compute exact integer $p$-th root `r = _int_root(q, p)` by binary search (reusing the logic in `forms.is_power`). If `r**p != q`, return `Refused("match-size", ...)`. Otherwise bind `sizes[x] = r` and `origin[x] = item.where`.
2. **Multi-equation linear pass on `waiting`:**
   - After the 1-variable `while waiting and bound` loop stops with `waiting` non-empty, extract all linear equations `item.size - item.actual == 0` from `waiting` (using `sizes` already bound).
   - Call `solve_linear` on those equations.
   - If `status` is `"divisible"`, `"negative"`, or `"inconsistent"`, return `Refused` (`"match-divisible"`, `"match-negative"`, or `"match-size"`) citing the first participating waiting axis and `item.sizes` / `origin`.
   - If `pinned` has new bindings for pattern names, record them in `sizes` (with origin naming the axes involved, e.g. `"x axis 0, x axis 1"`) and resume the `_step` loop so newly unlocked nonlinear axes (such as `a*b`) are solved or checked next.
3. **`Facts`-assisted solving:**
   - If `waiting` is still non-empty and `facts is not None`:
     - First run `_broken(facts, sizes, origin, runs, run_origin)` on already-bound names so any violation of `facts` by concrete single-axis bindings is reported directly against that axis.
     - Next, collect linear equations from `facts` (integer pins `x == c`, linear `_fixed` equalities `x == expr`, and residual `LinearRow`s) whose components touch any free variable in `waiting`.
     - Run `solve_linear` over the combined system (`waiting` linear equations + relevant `facts` linear equations).
     - If infeasible, return `Refused("match-facts", ...)`.
     - Bind only variables that appear in `patterns` (never adding unrelated variables from `facts` into `Bindings.dims`), then re-run the `_step` loop and final `_broken` check.
4. **Update `tests/test_matching.py`:** Line 174 (`sr.match_shapes({"x": ("n*n",)}, {"x": (9,)})`) currently asserts `Unknown`; update it to assert `Known(Bindings({"n": 3}))`, while keeping `("a*b",)` and `("n//2",)` as `Unknown`.

## 5. Cross-axis joint solving (`_assemble.py`, `elementwise.py`, `products.py`, `reshaping.py`)

### 5.1 Shared `joint_check` helper in `src/shaperules/_assemble.py`

Replace the narrow `forced` loop and add `joint_check`:

```python
@dataclass(frozen=True, slots=True)
class JointConflict:
    """First equation or constraint that fails once the joint linear system is solved or found infeasible."""
    index: int
    pinned: dict[str, int]
    reason: InfeasibleReason | Literal["constraint"]
    sizes: tuple[Dim, Dim]

def joint_check(
    equations: Sequence[tuple[int, Dim, Dim]],
    *,
    all_constraints: Sequence[tuple[int, Dim, Dim, bool]] = (),
    sizes: Sequence[Dim] = (),
    facts: Facts | None = None,
) -> JointConflict | None: ...
```

- **`equations`:** Unconditional equalities `(id, a, b)` that must hold for the call to succeed.
- **`all_constraints`:** Every axis constraint `(id, a, b, allow_one)` (including broadcast axes where `a` or `b` *could* be `1`).
- **Two-phase proof:**
  1. Seed `solve_linear` with `[a - b for _, a, b in equations]` plus all linear equalities/pins from active `facts` (`ACTIVE.get()`). Ignore any pair containing `ANY`.
  2. If `solve_linear` returns `"inconsistent"`, `"divisible"`, or `"negative"`, find the earliest equation in `equations` whose variables overlap `conflict_vars` (or the last equation if global) and return `JointConflict(..., reason=status)`.
  3. Otherwise, take `V = sol.pinned`. If `V` is non-empty:
     - Check that `facts.holds(V)` holds (ignoring names not in `V` as `Facts.holds` already does); if `False`, return `JointConflict`.
     - Check that substituting `V` into every size in `sizes` leaves no negative size (`substitute` / `never_negative`).
     - Substitute `V` into every `(id, a, b, allow_one)` in `all_constraints`: if `allow_one` is `False` and `unequal(sa, sb)` holds, or if `allow_one` is `True` and `unequal(sa, sb)` and `not can_be(sa, 1)` and `not can_be(sb, 1)`, return `JointConflict(..., reason="constraint")`.
- Upgrade `forced` in `_assemble.py` to use `solve_linear` as well, keeping its existing return contract for `tensordot`'s `_all_fit` likely-reading helper (with `linear=True` vs `linear=False`).

### 5.2 Per-rule equation extraction

| Rule | Unconditional equations | All constraints (for Phase 2 substitution) |
|---|---|---|
| `concatenate`, `stack` | Every `meet` pair `(a, b)` on non-join / all axes | Same pairs (`allow_one=False`) |
| `tensordot` | Every `meet` pair when `not broadcasts`; pairs where `not can_be(a, 1) and not can_be(b, 1)` when `broadcasts` | All summed pairs (`allow_one=broadcasts`) |
| `broadcast`, `broadcast_arrays`, `where`, `clip` | On settled non-run axes, every pair `(a, b)` in a column where `not can_be(a, 1) and not can_be(b, 1)` | All pairs in every non-run column (`allow_one=True`) |
| `broadcast_to` | On settled non-run axes, `(have, want)` where `not can_be(have, 1)` | All settled `(have, want)` pairs (`allow_one=True`) |
| `matmul` | Core `(left[-1], right[-2])` (`allow_one=False`); batch pairs where `not can_be(a, 1) and not can_be(b, 1)` | Core (`allow_one=False`) + all settled batch pairs (`allow_one=True`) |
| `vecdot` | Core (when not `broadcasts_first`) + batch pairs where `not can_be(a, 1) and not can_be(b, 1)` | Core (`allow_one=broadcasts_first`) + all settled batch pairs (`allow_one=True`) |

Two important examples work even **without** `Facts`:

- `sr.matmul(("n", 2, "n"), (3, 4, 5))` (which has `n` at batch axis `-3` against `3` and at core against `4`): batch pair `(n, 3)` has `not can_be(3, 1)` and `not can_be(n, 1)`? Without `Facts`, `n` could be `1`, so `can_be(n, 1)` is `True`—Wait: **the core pair `(n, 4)` is a `meet` (`allow_one=False`), so `n == 4` is unconditional!** Phase 1 pins `n = 4`; Phase 2 substitutes `n = 4` into batch pair `(4, 3)` and proves `Refused`!
- `sr.broadcast(("n", "n + 2"), (2, 2))` (no `Facts`): neither `2` can be `1`, and at axis `-2` if `n != 1` then `n = 2` makes axis `-1` `4 != 2`.Wait: at `n = 1`, `(1, 3)` vs `(2, 2)` also fails (`3 != 2`), so at axis `-1`, `n + 2` is at least `2` (`not can_be("n + 2", 1)`!), hence `n + 2 == 2` is unconditional, Phase 1 pins `n = 0`, and Phase 2 checks `(0, 2)` against `(2, 2)` (`0 != 2` and `0 != 1`, so `Refused`).

### 5.3 Multi-library refusal-class soundness

Checking `_libraries/raises.py` across all supported libraries (`numpy`, `torch`, `jax32`, `jax64`, `mlx`, `array-api-strict`):

| Rule | Refusal kind | NumPy / MLX / array-api-strict | torch | JAX (`jax32` / `jax64`) |
|---|---|---|---|---|
| `broadcast`, `where`, `clip`, `broadcast_arrays` | `broadcast` | `ValueError` (`clip`: `Exception` in JAX? `ValueError` in NumPy) | `RuntimeError` | `ValueError` (`clip`: `Exception`) |
| `broadcast_to` | `broadcast-to` / `broadcast-to-rank` | `ValueError` | `RuntimeError` | `ValueError` |
| `matmul` | `matmul-core` | `ValueError` | `RuntimeError` | `Exception` |
| `matmul` | `matmul-batch` | `ValueError` | `RuntimeError` | `ValueError` |
| `vecdot` | `vecdot-core` / `vecdot-batch` | `ValueError` | `RuntimeError` | `ValueError` |
| `tensordot` | `tensordot-size` | `ValueError` | `RuntimeError` | `Exception` |
| `concatenate`, `stack` family | `join-mismatch` / `stack-mismatch` | `ValueError` | `RuntimeError` | `TypeError` (`join-mismatch`), `ValueError` (`stack-mismatch`) |

In `matmul`, NumPy and JAX check `matmul-core` before `matmul-batch`, whereas torch checks batch/core with `RuntimeError`. In JAX, `matmul-core` maps to `"Exception"` (covering both `TypeError` and `ValueError`) while `matmul-batch` maps to `"ValueError"`. Therefore, whenever a joint conflict in `matmul` involves the core equation (or both core and batch), `general_matmul` MUST emit `matmul-core` (as `checked_first` already does when `core` is the refusal), guaranteeing soundness on JAX as well as NumPy, torch, MLX, and `array-api-strict`.

Similarly, in `broadcast` (and `batch`), when a conflict involves multiple axes, report the axis nearest the back among the conflicting axes if all conflicting axes are unconditionally refused, or the earliest unconditional axis whose pins break a later axis (`_last_refusal_first` ordering preserved when multiple independent axes already failed).

### 5.4 Likely-reading sharpening for broadcast rules

For `broadcast(("n", "n"), (2, 3))` without facts, `n = 1` is valid so the outcome must stay `Unknown`. Under `shaperules`'s likely-reading convention ("no name is 0, 1, or equal to another"), `Unknown.likely` sets `1` aside:

- Running `joint_check` with `equations` taken over all pairs where `1 not in (a, b)` (just as `tensordot` already does in `_equations(..., proof=False)`) finds that setting `1` aside forces `n = 2` and `n = 3`.
- When that `likely` check finds a conflict (and the `Unknown` did not already have a `Refused` likely reading), set `Unknown.likely` to that `Refused`, matching `tensordot(("n", "n"), (2, 3), 2)` under `contracted_one_broadcasts=True` (`tests/test_library.py:1314-1324`).

### 5.5 Fast path, `cases`, and `sr.requires`

- `_fast.py` handles concrete integer shapes only and never runs `joint_check`.
- Rules with 0 or 1 `Unknown` axes skip `joint_check` entirely (fast O(1) guard).
- When `joint_check` returns `Refused`, `sr.requires` sees `Refused` directly instead of building an `Unknown` whose `.cases.valid` simplifies to `False` (`Precondition(guard=FALSE, complete=True)`), keeping `sr.requires` and direct rule calls in agreement.

## 6. Complexity, caps, and edge cases

| Component | Typical cost | Worst-case bound | Degradation when exceeded |
|---|---|---|---|
| `solve_linear` | $O(m \cdot n^2)$ for $m \le 8, n \le 8$ | `max_vars=64`, `max_rows=128`, `MAX_BITS=256` | Stops elimination, returns pins found so far + remaining rows in `residuals`/`skipped` |
| `DifferenceGraph` | $O(V^3)$ for $V \le 10$ (< 50 us) | `max_vars=64` | Falls back to `_interval` + `_swaps` |
| `match_shapes` waiting solver | One `solve_linear` call when `_step` stalls | Same caps | Unsolved equations stay in `waiting` and return `Unknown` |
| `joint_check` | Only called when `>= 2` axes are `Unknown` | Same caps | Returns `None` (`Unknown` stays `Unknown`, always sound) |

Edge cases:

- **`ANY` dimensions:** `extract_linear` only accepts `PolyForm`, so any size containing `ANY` is ignored by `solve_linear` and never triggers a false `Refused` or `Contradiction`.
- **Shapes with `Run`s:** Cross-axis `joint_check` runs only on settled non-run axes (before a lined-up run or after runs). Axes inside or shifting across a run are never equated.
- **Zero-size axes:** Because `solve_linear` enforces $x_i \ge 0$ (not $\ge 1$), pinning `x = 0` from $x + y = 0$ is sound. Checking `Facts.holds(V)` and non-negativity of all operand sizes prevents unsound pins when a formula like `n - 1` appears elsewhere.
- **Bit-length cap:** If `Fraction` denominators or numerators grow past `MAX_BITS = 256` during elimination, `solve_linear` stops reducing and treats the system as unsolved rather than burning CPU or memory.

## 7. Open design decisions

Four small choices are open for review before implementation starts in this pull request:

1. **Sharpening `Unknown.likely` to `Refused` on `broadcast(("n", "n"), (2, 3))` without facts:** Setting `1` aside makes `broadcast(("n", "n"), (2, 3))` have `likely=Refused(...)` (matching `tensordot` when `contracted_one_broadcasts=True`). Confirm we want `broadcast`, `broadcast_to`, `matmul`, and `vecdot` to sharpen `Unknown.likely` the same way (the property tests check `likely` at large sizes where no name is 0, 1, or equal to another, so `Refused` is the exact answer there).
2. **`match_shapes` bindings from `facts` and multi-axis `origin` text:** When `a + b == 5` is solved with `Facts().equal("a", 2)`, should `Bindings.dims` include only names appearing in `patterns` (`a` and `b`), or also auxiliary names only mentioned in `facts`? The design proposes pattern names only, and formats multi-axis `origin` as `"x axis 0, x axis 1"` (or `"... and Facts"` when `facts` contributed).
3. **`DifferenceGraph` edge scope:** Covering `x - y <= c` handles all transitive chains (`a <= b <= c <= d` and offsets `a <= b - 1`) cleanly with exact Floyd-Warshall. Leaving scaled inequalities (`a <= 2*b`) to the existing `_derive` loop keeps the graph simple and exact. Confirm this boundary.
4. **Commit structure in this pull request:** Land implementation in three clean commits on this branch (`_linear.py` + `facts.py`, then `matching.py`, then cross-axis checks in `_assemble.py` / `elementwise.py` / `products.py` / `reshaping.py`) so each layer can be reviewed and bisected independently.

## 8. Verification plan

- **`tests/test_linear.py` (new):** Unit tests for `solve_linear` and `DifferenceGraph` plus Hypothesis property tests checking that every `pinned`, `status != "ok"`, `Contradiction`, and `bounds_of` claim agrees with exhaustive evaluation over small non-negative integer assignments.
- **Expanded rule and `Facts` tests:** Add targeted cases for all reproducers in Section 1 across `tests/test_facts.py`, `tests/test_matching.py`, `tests/test_shape_rules.py`, `tests/test_cases.py`, `tests/test_library.py`, and `tests/test_deciding.py`.
- **Local checks:** Run `uv run ruff check .`, `uv run mypy`, `uv run pytest -n 0 -q tests/test_markdown.py`, and `uv run pytest` (full NumPy suite, deciding sets, and doctests).
- **CI impact:** `src/shaperules/_linear.py` is already covered by `src/shaperules` in `profile_reads` and `properties` `reads` of `.github/workflows/ci.yml`. No new CI job, matrix entry, or JAX/torch workflow step is added. After pushing implementation, monitor all PR CI checks (`JAX`, `torch`, `MLX`, `array-api-strict`, `test`, `lint`) until green and record before/after CI job timings in the pull request body.
