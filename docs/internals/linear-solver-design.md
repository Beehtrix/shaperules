# Shared linear integer solver, transitive facts, and cross-axis checks: design

This design specifies a shared pure-Python linear integer solver and a transitive difference-constraint closure in `src/shaperules/_linear.py` for [issue #263](https://github.com/sofeikov/shaperules/issues/263). It also specifies how `Facts` (`src/shaperules/facts.py`), `match_shapes` (`src/shaperules/matching.py`), and cross-axis rule checks (`src/shaperules/_assemble.py`, `src/shaperules/elementwise.py`, `src/shaperules/products.py`, `src/shaperules/reshaping.py`) use them.

## 1. Problem and current gaps

Four places in the codebase solve linear constraints with separate 1-variable loops or fixed-depth rewrites:

- **`_solve_unit` (`src/shaperules/facts.py`):** Eliminates only a variable with reduced coefficient `1` or `-1` that appears once in an equation. Systems without a unit coefficient, such as `2*a + 3*b == 13` and `3*a + 2*b == 12`, stay unsolved. Inconsistent systems such as `2*a + 3*b == 13` and `4*a + 6*b == 24` do not raise `Contradiction`.
- **`_swaps` (`src/shaperules/facts.py`):** Substitutes `name <= size` bounds only up to `depth=2`. A chain of three or more bounds (`a <= b`, `b <= c`, `c <= d`) does not prove `d - a >= 0`.
- **`_step` (`src/shaperules/matching.py`):** Solves only 1-variable linear axes `a*n + c == value` one axis at a time. Multi-variable linear systems (`a + b == 10, a - b == 2`), single-variable powers (`a*a == 9`), and names pinned by `Facts` (`a == 2` with `a + b == 5`) stay `Unknown`.
- **`forced` (`src/shaperules/_assemble.py`):** Solves only 1-variable equations in a loop for `concatenate`, `stack`, and `tensordot`. Multi-variable contradictions (`tensordot(("a+b", "a-b"), (10, 3), axes=2)`) stay `Unknown`. `broadcast`, `broadcast_to`, `matmul`, and `vecdot` run no cross-axis check at all.

The table below lists verified reproducers on `main` and the target answer for each:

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

All linear equation solving and difference-constraint closure lives in `src/shaperules/_linear.py`. The module uses pure Python and standard-library `fractions.Fraction`, `math.gcd`, and `math.lcm` only.

### 2.1 Data types and entry points

```python
InfeasibleReason = Literal["inconsistent", "divisible", "negative"]

@dataclass(frozen=True, slots=True)
class LinearRow:
    """One primitive integer equation sum(a_i * x_i) == rhs, with gcd(|a_i|) == 1."""
    coeffs: tuple[tuple[str, int], ...]
    rhs: int

@dataclass(frozen=True, slots=True)
class LinearSolution:
    """Result of solving PolyForm equations over non-negative integer names."""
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

- **`extract_linear(diff)`:** Reads a `PolyForm` equation `diff == 0` as $\sum a_i x_i = \text{rhs}$. It accepts a form only when every non-constant monomial has degree 1 and holds a variable name (no products, no powers, no `Floor` atoms). For example, `2*a + 3*b - 13` gives `({"a": 2, "b": 3}, 13)`, while `a*b - 6` and `n//2 - 3` return `None` and go into `skipped`.
- **Size caps (`MAX_VARS = 64`, `MAX_ROWS = 128`, `MAX_BITS = 256`):** Fixed caps prevent slow elimination and huge integer growth on synthetic inputs. Equations past a cap move into `skipped` without guessing or raising.

### 2.2 Exact RREF linear integer solver (`solve_linear`)

Every size variable satisfies $x_i \in \mathbb{Z}_{\ge 0}$. `solve_linear` runs exact rational Gauss-Jordan elimination and applies integer feasibility checks in a loop until no new variable is pinned:

1. **Extract and pre-check:** Split `diffs` into linear rows $\sum a_i x_i = c$ via `extract_linear` and nonlinear forms in `skipped`. Catch immediate contradictions: `0 = c` ($c \neq 0$) returns `"inconsistent"`. A row with all $a_i > 0$ and $c < 0$ (or all $a_i < 0$ and $c > 0$) returns `"negative"`. A row with all $a_i > 0$ (or all $a_i < 0$) and $c = 0$ pins every variable in that row to `0`.
2. **Gauss-Jordan RREF over `Fraction`:** Order variables deterministically. Place names in `preferred_targets` last so elimination keeps them as free variables when possible; sort other names alphabetically. Reduce the matrix to reduced row echelon form (RREF) over `fractions.Fraction`. If any numerator or denominator exceeds `MAX_BITS` bits, stop elimination and keep the pins found so far.
3. **Clear denominators and check integer rows:** Multiply each non-zero RREF row by the LCM of its denominators to get integer coefficients $\sum a_i x_i = c$ with $g = \gcd(|a_i|)$:
   - If no variable remains and $c \neq 0$, return `status="inconsistent"`.
   - If $c \bmod g \neq 0$, return `status="divisible"`.
   - Divide the row by $g$ so $\gcd(|a_i|) = 1$.
   - If all $a_i > 0$ and $c < 0$ (or all $a_i < 0$ and $c > 0$), return `status="negative"`.
   - If all $a_i > 0$ and $c = 0$ (or all $a_i < 0$ and $c = 0$), pin every $x_i$ in the row to `0`.
   - If one variable remains ($a_k x_k = c$), check $c \bmod a_k = 0$ (`"divisible"`) and $c // a_k \ge 0$ (`"negative"`). Otherwise pin $x_k = c // a_k$.
4. **Substitute and repeat:** When Step 3 pins new variables, substitute their values into the remaining rows and repeat Steps 2 and 3. For example, `x + y = 0` pins `x = 0, y = 0`, which then reduces `2*x + z = 4` to `z = 4`.
5. **Extract substitutions and residuals:** From the final primitive rows:
   - Each row $x_i - x_j = 0$ adds `(min(x_i, x_j), max(x_i, x_j))` to `equal_pairs`.
   - Each row with a variable $x_k$ of coefficient $\pm 1$ produces a substitution $x_k \mapsto \text{expr}$ when `len(expr.terms) <= forms.MAX_TERMS`. Elimination prefers names outside `preferred_targets` first, then follows `Facts`'s alphabetical representative rule.
   - All remaining primitive rows stay in `residuals` for bound and divisor checks in `Facts`.

Concrete example: `a + b - 10 == 0` and `a - b - 3 == 0` reduce to `2*a = 13`, which fails $13 \bmod 2 = 0$ and returns `status="divisible"`. By contrast, `2*a + 3*b - 13 == 0` and `3*a + 2*b - 12 == 0` reduce to `a = 2` and `b = 3` and return `pinned={"a": 2, "b": 3}`.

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

- **Graph model:** A difference constraint $x - y \le c$ is a directed edge $y \xrightarrow{+c} x$. An equality $x = y + c$ adds both $y \xrightarrow{+c} x$ and $x \xrightarrow{-c} y$. A virtual zero node `"$0"` holds unary bounds: $0 \le x$ is $x \xrightarrow{0} \text{\$0}$, $x \le \text{upper}[x]$ is $\text{\$0} \xrightarrow{\text{upper}[x]} x$, and $x \ge \text{lower}[x]$ is $x \xrightarrow{-\text{lower}[x]} \text{\$0}$. For example, `a <= b - 1` and `b <= c` add edges `b -> a` (weight `-1`) and `c -> b` (weight `0`), giving path `c -> a` of weight `-1`, which proves `a <= c - 1`.
- **Floyd-Warshall closure:** For at most `MAX_VARS = 64` nodes, Floyd-Warshall computes exact shortest paths `dist[u][v]`, representing the tightest implied bound $v - u \le \text{dist}[u][v]$:
  - **Negative cycles:** Any `dist[v][v] < 0` raises `Contradiction` immediately instead of burning `_ROUNDS = 200` iterations. For example, `a <= b - 1`, `b <= c - 1`, `c <= a` gives `dist[a][a] = -2 < 0`.
  - **Zero cycles:** Any pair with `dist[y][x] + dist[x][y] == 0` proves $x = y + \text{dist}[y][x]$. For example, `a <= b + 1`, `b <= c + 1`, `c <= a - 2` proves `a = c + 2` and `b = c + 1`.
  - **Formula bounds (`bounds_of`):** For a linear `PolyForm` without `Floor`:
    - A pair $k x - k y$ reads `dist[y][x]` and `dist[x][y]` in $O(1)$ time.
    - A multi-term linear sum $\sum c_i x_i + c_0$ pairs positive terms against negative terms along finite `dist` edges. For example, under `a <= b <= c <= d`, `2*d - a - b` pairs into `(d - a) + (d - b)` and bounds to `>= 0`.
    - Unary distances `dist["$0"][x]` and `-dist[x]["$0"]` tighten `high[x]` and `low[x]`.

## 3. Integration with `Facts` (`src/shaperules/facts.py`)

In the current code, `Facts().equal("u", 13)` records `("u", ">=", 13)` and `("u", "<=", 13)` in `low` and `high`, not in `raw_equations`. Because `_reduce_equations` does not read `low` and `high`, it leaves `u == 2*a + 3*b` unsolved even though `u` is pinned to `13`.

The updated `_derive` pipeline connects both `_linear.py` solvers to `Facts`:

1. **Include integer pins in linear reduction:** Combine `raw_equations` (`who == bound`) with every integer pin where `low.get(x, 0) == high.get(x)` (including `high.get(x) == 0`). For example, `u == 2*a + 3*b`, `u == 13`, `v == 3*a + 2*b`, `v == 12` now enters `solve_linear` as one 4-equation system and pins `a = 2, b = 3`.
2. **Run `solve_linear` in the fixed-point loop:**
   - Map `"inconsistent"`, `"divisible"`, and `"negative"` directly to `Contradiction`.
   - Write `pinned` into `low` and `high`, add `equal_pairs` to `within`, and keep `unit_subs` alongside nonlinear unit eliminations from `_solve_unit`.
   - If later bound, divisor, or exclusion tightening pins another variable and `residuals` is non-empty, run `solve_linear` again.
3. **Build `DifferenceGraph` over `_within` and linear equalities:**
   - Extract every difference inequality $x \le y + c$ (from `name <= other + c` and `a == b + c`).
   - Tighten `low` and `high` from unary distances, feed derived `equalities()` back into `fixed`, and store the graph on `Facts` for `Facts.bounds`.
   - Keep `#224` intact: `Facts.bounds` keeps the tighter of the original and substituted intervals. Keep `_swaps(..., depth=2)` for nonlinear bounds such as `k <= n*m`.
4. **Propagate discrete facts on residual `LinearRow`s:**
   - For each residual $\sum a_i x_i = c$, check that `_form_divisor(lhs, divisors)` divides $c$ (else raise `Contradiction`), and tighten each variable's `low`/`high` from the remaining terms' intervals.

## 4. Integration with `match_shapes` (`src/shaperules/matching.py`)

`match_shapes` keeps its fast single-axis pass and existing refusal order, and adds three solver steps:

1. **Univariate pure powers in `_step`:**
   - When `rest` (after substituting bound names) leaves one free variable $x$ and has the form $c \cdot x^p + k$ with $p \ge 2$ (one non-constant monomial of $x$ repeated $p$ times, no `Floor`):
     - If `(value - k) % c != 0`, return `Refused("match-divisible", ...)`.
     - If `q = (value - k) // c < 0`, return `Refused("match-negative", ...)`.
     - Compute the integer $p$-th root `r = _int_root(q, p)` by binary search (sharing the logic of `forms.is_power`). If `r**p != q`, return `Refused("match-size", ...)`. Otherwise bind `sizes[x] = r` with `origin[x] = item.where`.
   - Example: `match_shapes({"x": ("2*n*n + 1",)}, {"x": (19,)})` computes `q = 9`, `r = 3`, and binds `n = 3`.
2. **Multi-equation linear pass on `waiting`:**
   - When the 1-variable `while waiting and bound` loop stops with `waiting` non-empty, pass all linear waiting equations `item.size - item.actual == 0` (after substituting `sizes`) to `solve_linear`.
   - If `status` is `"divisible"`, `"negative"`, or `"inconsistent"`, return `Refused` with `"match-divisible"`, `"match-negative"`, or `"match-size"`, citing the first participating waiting axis.
   - If `pinned` binds new pattern names, record them in `sizes` (with `origin` naming the participating axes, such as `"x axis 0, x axis 1"`) and resume the `_step` loop so nonlinear axes (such as `a*b`) unlock.
3. **`Facts`-assisted solving:**
   - If `waiting` is still non-empty and `facts is not None`:
     - Run `_broken(facts, sizes, origin, runs, run_origin)` on already-bound names first so direct single-axis violations keep their exact axis origin.
     - Gather linear equations from `facts` (integer pins, linear `_fixed` entries, and residual `LinearRow`s) connected to the free names in `waiting`.
     - Call `solve_linear` on the combined waiting and `facts` equations.
     - If infeasible, return `Refused("match-facts", ...)`.
     - Bind only names that appear in `patterns` (never add unrelated names from `facts` to `Bindings.dims`), then resume `_step` and run the final `_broken` check.
   - Example: `match_shapes({"x": ("a+b",)}, {"x": (5,)}, facts=Facts().equal("a", 2))` binds `a = 2, b = 3` and returns `Known(Bindings({'a': 2, 'b': 3}))`.
4. **Existing test update:** `tests/test_matching.py:174` currently asserts `Unknown` for `sr.match_shapes({"x": ("n*n",)}, {"x": (9,)})`. Update it to assert `Known(Bindings({"n": 3}))`, while keeping `("a*b",)` and `("n//2",)` as `Unknown`.

## 5. Cross-axis joint solving (`_assemble.py`, `elementwise.py`, `products.py`, `reshaping.py`)

### 5.1 Shared `joint_check` helper (`src/shaperules/_assemble.py`)

Replace the 1-variable loop in `forced` and add a shared `joint_check` helper:

```python
@dataclass(frozen=True, slots=True)
class JointConflict:
    """First equation or axis constraint that fails under the joint linear system."""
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

- **`equations`:** Required equalities `(id, a, b)` that must hold for every valid assignment.
- **`all_constraints`:** Every axis constraint `(id, a, b, allow_one)`, including broadcast axes where `a` or `b` may be `1`.
- **Two-phase proof:**
  1. **Phase 1 (solve required equalities):** Run `solve_linear` on `[a - b for _, a, b in equations]` plus all linear equalities and integer pins from active `facts` (`ACTIVE.get()`). Skip any pair containing `ANY`. If `solve_linear` returns `"inconsistent"`, `"divisible"`, or `"negative"`, return `JointConflict` pointing to the first equation in `equations` whose variables overlap `conflict_vars`.
  2. **Phase 2 (verify pinned values against all constraints):** When Phase 1 returns non-empty `V = sol.pinned`:
     - Verify `facts.holds(V)` when `facts` is active; if `False`, return `JointConflict`.
     - Verify that substituting `V` into every operand size in `sizes` leaves no negative size.
     - Substitute `V` into every `(id, a, b, allow_one)` in `all_constraints`. Return `JointConflict(..., reason="constraint")` if `allow_one` is `False` and `unequal(sa, sb)` holds, or if `allow_one` is `True` and `unequal(sa, sb)` with `not can_be(sa, 1)` and `not can_be(sb, 1)`.
- Upgrade `forced` in `_assemble.py` to use `solve_linear`, keeping its existing signature and `linear=False` mode for `tensordot`'s `_all_fit` helper.

### 5.2 Per-rule equation extraction

| Rule | Required equations (Phase 1) | All constraints (Phase 2) |
|---|---|---|
| `concatenate`, `stack` | Every `meet` pair `(a, b)` on non-join / all axes | Same pairs (`allow_one=False`) |
| `tensordot` | Every `meet` pair when `not broadcasts`; pairs with `not can_be(a, 1) and not can_be(b, 1)` when `broadcasts` | All summed pairs (`allow_one=broadcasts`) |
| `broadcast`, `broadcast_arrays`, `where`, `clip` | On settled non-run axes, every pair `(a, b)` in a column where `not can_be(a, 1) and not can_be(b, 1)` | All pairs in every settled column (`allow_one=True`) |
| `broadcast_to` | On settled non-run axes, `(have, want)` where `not can_be(have, 1)` | All settled `(have, want)` pairs (`allow_one=True`) |
| `matmul` | Core `(left[-1], right[-2])` (`allow_one=False`) plus settled batch pairs with `not can_be(a, 1) and not can_be(b, 1)` | Core (`allow_one=False`) plus all settled batch pairs (`allow_one=True`) |
| `vecdot` | Core (when not `broadcasts_first`) plus settled batch pairs with `not can_be(a, 1) and not can_be(b, 1)` | Core (`allow_one=broadcasts_first`) plus all settled batch pairs (`allow_one=True`) |

Two concrete examples that resolve to `Refused` even without `Facts`:

- **`sr.matmul(("n", 2, "n"), (3, 4, 5))`:** The inner core pair `(n, 4)` does not broadcast `1`, so `n == 4` is required in Phase 1 and pins `n = 4`. Phase 2 substitutes `n = 4` into the batch pair `(n, 3)`, sees `(4, 3)`, and proves `Refused`.
- **`sr.broadcast(("n", "n + 2"), (2, 2))`:** At axis `-1`, `n + 2` is at least `2` (`not can_be("n + 2", 1)`) and `2 != 1`, so `n + 2 == 2` is required in Phase 1 and pins `n = 0`. Phase 2 substitutes `n = 0` into axis `-2`, sees `(0, 2)`, and proves `Refused`.

### 5.3 Multi-library exception-class soundness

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

In JAX, `matmul-core` maps to `"Exception"` (covering both `TypeError` and `ValueError`), while `matmul-batch` maps to `"ValueError"`. Whenever a joint conflict in `matmul` involves the core equation (or both core and batch), `general_matmul` emits `matmul-core`. That keeps the refusal sound on JAX as well as NumPy, torch, MLX, and `array-api-strict`. Likewise, `vecdot` emits `vecdot-core` when the core axis participates in a joint conflict.

In `broadcast` and `batch`, keep `_last_refusal_first` ordering when single axes already refuse. When a joint conflict spans multiple undecided axes, report the conflicting axis nearest the back among the equations that fail.

### 5.4 Likely-reading sharpening for broadcast rules

Without facts, `broadcast(("n", "n"), (2, 3))` succeeds at `n = 1` and must stay `Unknown`. Under `shaperules`'s likely-reading rule ("no name is 0, 1, or equal to another"), `Unknown.likely` sets `1` aside:

- Run `joint_check` in likely mode, treating every pair with `1 not in (a, b)` as a required equation (matching `tensordot`'s `_equations(..., proof=False)`).
- On `broadcast(("n", "n"), (2, 3))`, likely mode forces `n = 2` and `n = 3`, finds a conflict, and sets `Unknown.likely` to `Refused("broadcast", ...)`. This matches `tensordot(("n", "n"), (2, 3), 2)` under `contracted_one_broadcasts=True` (`tests/test_library.py:1314-1324`).

### 5.5 Fast path, `cases`, and `sr.requires`

- `_fast.py` handles concrete integer shapes only and never calls `joint_check`.
- Rules with 0 or 1 `Unknown` axes skip `joint_check` in $O(1)$ time.
- When `joint_check` proves `Refused`, `sr.requires` drops the branch directly instead of expanding an `Unknown` whose `.cases.valid` already simplifies to `False`.

## 6. Complexity, caps, and edge cases

| Component | Typical cost | Worst-case cap | Fallback past cap |
|---|---|---|---|
| `solve_linear` | $O(m \cdot n^2)$ for $m \le 8, n \le 8$ | `max_vars=64`, `max_rows=128`, `MAX_BITS=256` | Keeps pins found so far; leaves remaining rows in `residuals`/`skipped` |
| `DifferenceGraph` | $O(V^3)$ for $V \le 10$ (< 50 us) | `max_vars=64` | Falls back to `_interval` and `_swaps` |
| `match_shapes` waiting pass | One `solve_linear` call when `_step` stalls | Same caps | Unsolved axes stay in `waiting` and return `Unknown` |
| `joint_check` | Runs only when `>= 2` axes are `Unknown` | Same caps | Returns `None` (`Unknown` stays `Unknown`, always sound) |

Key edge cases:

- **`ANY` sizes:** `extract_linear` accepts only `PolyForm`, so `ANY` never enters `solve_linear` and never causes a false `Refused` or `Contradiction`.
- **Shapes with `Run`s:** `joint_check` inspects only settled non-run axes (before a lined-up run or after runs). It never equates axes inside a run.
- **Zero-size axes:** `solve_linear` assumes $x_i \ge 0$, so pinning `x = 0` from `x + y = 0` is sound. Checking `Facts.holds(V)` and non-negativity of all operand sizes catches conflicts when a formula such as `n - 1` appears on another axis.
- **Bit-length guard:** If `Fraction` numerators or denominators exceed `MAX_BITS = 256`, `solve_linear` stops elimination and leaves the remaining rows unsolved rather than stalling.

## 7. Open design decisions

Four choices are open for review before implementation starts in this pull request:

1. **Sharpening `Unknown.likely` on `broadcast(("n", "n"), (2, 3))` without facts:** Confirm that `broadcast`, `broadcast_to`, `matmul`, and `vecdot` should set `Unknown.likely` to `Refused` when setting `1` aside makes the axes conflict (matching `tensordot` and the large-size property oracle).
2. **`match_shapes` bindings from `facts` and multi-axis `origin` text:** Confirm that `Bindings.dims` includes only names from `patterns` (never unrelated names from `facts`), and confirm formatting multi-axis `origin` as `"x axis 0, x axis 1"` (plus `"and Facts"` when `facts` contributed).
3. **`DifferenceGraph` edge scope:** Confirm keeping `DifferenceGraph` strictly to difference bounds `x - y <= c` (exact Floyd-Warshall) and leaving scaled bounds (`a <= 2*b`) to `_derive`'s fixed-point loop.
4. **Commit structure in this pull request:** Confirm landing implementation in three commits on this branch (`_linear.py` + `facts.py`, then `matching.py`, then cross-axis checks in `_assemble.py` / `elementwise.py` / `products.py` / `reshaping.py`).

## 8. Verification plan

- **New `tests/test_linear.py`:** Unit tests for `solve_linear` and `DifferenceGraph`, plus Hypothesis property tests checking every `pinned`, infeasibility verdict, `Contradiction`, and `bounds_of` result against exhaustive evaluation on small non-negative assignments.
- **Rule and `Facts` tests:** Add targeted tests for every reproducer in Section 1 across `tests/test_facts.py`, `tests/test_matching.py`, `tests/test_shape_rules.py`, `tests/test_cases.py`, `tests/test_library.py`, and `tests/test_deciding.py`.
- **Local checks:** Run `uv run ruff check .`, `uv run mypy`, `uv run pytest -n 0 -q tests/test_markdown.py`, and `uv run pytest` (full NumPy suite, deciding sets, and doctests).
- **CI impact:** `src/shaperules/_linear.py` falls under `src/shaperules` in `profile_reads` and `properties` `reads` of `.github/workflows/ci.yml`. No new CI job, matrix entry, or JAX/torch workflow step is added. After pushing implementation, watch all PR CI checks (`JAX`, `torch`, `MLX`, `array-api-strict`, `test`, `lint`) until green and record before/after job durations in the pull request body.
