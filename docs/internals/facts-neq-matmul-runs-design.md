# Pairwise Facts.not_equal and 1D right-operand runs in matmul: design

This design specifies two targeted extensions from [issue #267](https://github.com/sofeikov/shaperules/issues/267). First, `Facts.not_equal` in `src/shaperules/facts.py` currently accepts only an integer, so callers cannot state `n != m` to prove rules such as `broadcast(("n",), ("m",))` refuse when both axes are at least 2. Second, `matmul(("*B", "k"), ("k",))` in `src/shaperules/elementwise.py` currently returns `Unknown` (even with `Facts().rank_at_least("B", 1)`), although the result is `(*B,)` at every length of `*B` (`len(*B) >= 0`).

## 1. Current gaps and target behavior

The table below lists representative calls on `main` and their target answers under this design.

| Call | Current answer on `main` | Target answer |
|---|---|---|
| `Facts().not_equal("n", "m")` | Raises `TypeError` | `Facts(m != n)` (equal to `Facts().not_equal("m", "n")`) |
| `Facts().not_equal("n", "n")` | Raises `TypeError` | Raises `Contradiction` |
| `Facts().equal("n", "m").not_equal("n", "m")` | Raises `TypeError` | Raises `Contradiction` |
| `dims.unequal("n", "m", Facts().not_equal("n", "m"))` | Raises `TypeError` | `True` |
| `sr.broadcast(("n",), ("m",), facts=Facts().at_least("n", 2).at_least("m", 2).not_equal("n", "m"))` | Raises `TypeError` | `Refused("broadcast", ...)` |
| `sr.broadcast(("n",), ("m",), facts=Facts().not_equal("n", "m"))` | Raises `TypeError` | `Unknown(..., likely=Refused("broadcast", ...))` |
| `sr.matmul(("*B", "k"), ("k",))` | `Unknown(..., likely=None)` | `Known((Run("B"),))` |
| `sr.matmul(("m", "*B", "k"), ("k",))` | `Unknown(..., likely=None)` | `Known((sym("m"), Run("B")))` |
| `sr.matmul(("*B", "k"), (3,))` | `Unknown(..., likely=None)` | `Unknown(..., likely=Known((Run("B"),)))` |
| `sr.matmul(("*B", "k"), ("m",), facts=Facts().not_equal("k", "m"))` | Raises `TypeError` | `Refused("matmul-core", ...)` |

## 2. `Facts.not_equal` between two names

### 2.1 Public API and argument validation (`src/shaperules/facts.py`)

Change the signature of `Facts.not_equal` to accept a size name in addition to an integer:

```python
def not_equal(self, name: DimLike, value: DimLike) -> Facts:
```

Validate arguments in this order:

1. Parse `name` with `_name(name)`. This accepts text, `sym`, or `fresh` (normalized to NFKC) and raises `ValueError` for anything that is not one name.
2. Pass `value` through `as_integer(value)`. This accepts Python `int` and signed or small unsigned NumPy integer scalars, and rejects `bool`, `np.bool_`, `float`, `IntEnum`, and `np.uint64` with `TypeError`.
3. If `type(value) is str or type(value) is PolyForm`, parse it with `_size(value)` to match `Facts.equal`. For example, `"3"` becomes `3`, `"0"` becomes `0`, `"m"` becomes `atom("m")`, `"k#1"` becomes `atom("k#1")`, and `"?"` becomes `ANY`.
4. If `isinstance(value, AnyDim)`, raise `ValueError("a fact cannot compare a name with ANY")`.
5. If `type(value) is int`, keep the existing behavior: a negative integer returns `self`, `0` stores `(who, ">=", 1)`, and a positive integer stores `(who, "!=", value)`.
6. If `type(value) is not PolyForm`, raise `TypeError`.
7. Extract `other = forms.as_name(value)`. If `other is None` (a compound formula such as `"m + 1"`), raise `ValueError`. If `who == other`, raise `Contradiction` because `n != n` has no solution.
8. Order the pair lexicographically: `a, b = (who, other) if who < other else (other, who)`. Store `(a, "!=", forms.atom(b))` in `_stated`.

Canonical pair ordering gives four benefits without extra state. First, `Facts().not_equal("n", "m") == Facts().not_equal("m", "n")` and both have the same hash. Second, pickle round-trips through `_stated` with no change to `__reduce__`. Third, Z3 `lru_cache` keys match regardless of argument order. Fourth, `stated_to_z3` in `src/shaperules/_smt.py` already emits `var != to_z3(bound, env)` for `relation == "!="`, so the SMT bridge needs no edit.

For example, `Facts().not_equal("n", "m")` and `Facts().not_equal("m", "n")` both store `("m", "!=", atom("n"))` and compare equal.

### 2.2 Internal storage and derivation (`src/shaperules/facts.py`)

Add `_neq: frozenset[tuple[str, str]]` to `Facts.__slots__` to hold canonical pairs `(a, b)` with `a < b`. Keep `_excluded: dict[str, frozenset[int]]` strictly for integer exclusions so existing integer-exclusion callers stay unchanged and fast.

In `_derive(stated)`:

- Collect every pairwise entry `(who, "!=", bound)` where `bound` is a `PolyForm` atom into `neq_pairs: set[tuple[str, str]]`. If `who == other`, raise `Contradiction`; this also guards unpickling via `_stated`.
- Add a Tier 1 helper `_propagate_neq` inside the `_ROUNDS` fixed-point loop with two rules:
  - **Pin propagation:** If `a` is pinned (`low.get(a, 0) == high.get(a)`), add `high[a]` to `excluded[b]`. Do the same symmetrically for `b`. For example, `Facts().equal("a", 0).not_equal("a", "b")` excludes `0` from `b` and tightens `low("b")` to `1`.
  - **Strict-inequality tightening:** If `(a, b) in plain` (`a <= b` and `a != b`), tighten `low[b]` to at least `low.get(a, 0) + 1`, and when `b in high`, tighten `high[a]` to at most `high[b] - 1`. Do the same symmetrically for `(b, a) in plain`. If both `(a, b)` and `(b, a)` are in `plain`, raise `Contradiction` immediately. For example, `Facts().at_most("a", "b").not_equal("a", "b")` yields `low("b") == 1`.
- Extend the Tier 2 Z3 gate `needs_smt_check` with `bool(neq_pairs) and (bool(high) or bool(equations) or bool(raw_equations) or bool(within))`, and add both names of every pair in `neq_pairs` to `candidates`.
  - This gate is sound and complete. Without upper bounds (`high`), `within` inequalities, or equations, every name has an infinite allowed domain (`>= low`, `% d == 0`, minus finite `excluded`). Any finite set of distinct-name `!=` constraints over infinite domains is always satisfiable and pins no name. As a result, `Facts().at_least("n", 2).at_least("m", 2).not_equal("n", "m")` makes zero Z3 calls when constructed. Bounded systems such as the pigeonhole contradiction (`a <= 1, b <= 1, c <= 1, a != b, b != c, a != c`) or `a <= 1, b <= 1, a != b, a % 2 == 0` (pinning `a == 0, b == 1`) enter Z3 and settle exactly.
  - When Z3 pins new integer values, propagate those pins through `neq_pairs` into `excluded`, then run discrete tightening and `_check` again.

In `_set` and `_check_fixed`:

- Extend the re-derivation guard from `if equations:` to `if equations or neq_pairs:` so newly pinned integers stay in sync with `_excluded` and `_neq`.
- In `_check_fixed`, substitute `_fixed` into `atom(a)` and `atom(b)` for each `(a, b) in neq_pairs`. If the results are equal (`sa == sb`), raise `Contradiction`. For example, `Facts().equal("a", "c+1").equal("b", "c+1").not_equal("a", "b")` raises `Contradiction`.
- Rewrite `neq_pairs` through `_fixed` into `pruned_neq`. If one side simplifies to an integer `v` and the other to a single name `x`, merge `v` into `excluded[x]` before pruning `_excluded`. If both sides simplify to distinct names `(na, nb)` whose `[low, high]` intervals overlap, keep `(min(na, nb), max(na, nb))` in `pruned_neq`. Drop pairs whose intervals are already disjoint.
- In `_complex_names`, seed both names of every pair in `neq_pairs` and link them in `adj`. Formulas that mention those names then fall back to Tier 2 Z3 when Tier 1 cannot decide.

### 2.3 Assignment checks (`Facts.holds` in `src/shaperules/facts.py`)

In `Facts.holds`, handle `relation == "!="` when `bound` is a `PolyForm` atom. Let `other = forms.as_name(bound)`. If `other` is in `sizes` and `sizes[who] == sizes[other]`, return `False`. If `other` is omitted from `sizes`, skip the check, matching `<=` and `==`.

Also check derived `self._neq` pairs through single-name `_fixed` representatives. Map each `(who, val)` in `sizes` to its single-name `_fixed` representative (or `who` itself). If any `(x, y)` in `self._neq` has both representatives present with equal values, return `False`. For example, given `f = Facts().equal("a", "b").not_equal("a", "c")`, `f.holds({"b": 3, "c": 3})` returns `False` even when `"a"` is omitted, matching how `Facts().equal("n", "m").not_equal("n", 1).holds({"m": 1})` works today.

### 2.4 Predicates, conditions, and shape rules (`dims.py`, `cases.py`, `_assemble.py`)

- **`dims.unequal` (`src/shaperules/dims.py`):** After `_fixed` simplification and `diff = _difference(a, b)`, add a Tier 1 check against `known._neq`. When `diff` has exactly two single-variable linear terms with opposite coefficients and zero constant (`c*x - c*y`), check `(min(x, y), max(x, y)) in known._neq`. This proves `n != m`, `m != n`, `n + 1 != m + 1`, `2*n != 2*m`, and aliased pairs in Tier 1 without calling Z3. For example, `equal("m", "k").not_equal("n", "m")` proves `dims.unequal("n", "k")` in Tier 1. More complex expressions such as `n*k + 1` vs `m*k + 1` with `k >= 1` fall back to Tier 2 Z3 via `_complex_names`.
- **`Compare.under` (`src/shaperules/cases.py`):** Comparisons with `==` or `!=` between two non-integer sides already delegate to `dims.equal` and `dims.unequal`. Comparisons against an integer read the derived `_excluded` and bounds. Comparisons with `<=` or `>=` fall back to Z3 via `_complex_names`. For example, `Compare("n", ">=", "m + 1").under(Facts().at_most("m", "n").not_equal("m", "n"))` returns `True`.
- **`Compare.as_facts` (`src/shaperules/cases.py`):** Extend the `op == "!="` branch to accept two single names (`left is not None and right is not None`) and return `out.not_equal(self.left, self.right)`. For example, `compare("n", "!=", "m").as_facts()` becomes `Facts(m != n)`. Leave `chains._extract_parts` unchanged so `!=` stays in `GuardParts.other`.
- **Shape rules (`_assemble.py` and callers):** `stretch` (`broadcast`, `where`, `clip`, `broadcast_arrays`), `_stretch_to` (`broadcast_to`), `meet` (`matmul`, `vecdot`, `concatenate`, `stack`, `dot`, `inner`, `tensordot`), and `joint_unsat` all pick up pairwise `!=` facts with no rule-specific edits. For example, `broadcast(("n",), ("m",), facts=Facts().at_least("n", 2).at_least("m", 2).not_equal("n", "m"))` returns `Refused("broadcast", ...)` in Tier 1, and `broadcast(("n", "m"), ("m", "k"), facts=Facts().at_least("n", 2).at_least("m", 2).at_least("k", 2).not_equal("n", "k"))` returns `Refused("broadcast", ...)` via `joint_unsat`.

## 3. 1D right-operand runs in `matmul`

### 3.1 Rank-invariance proof

Let `left = (*head, Run(B), k)` so that `left_at = run_at(left)` is not None and `len(left) - left_at == 2` (exactly one size follows the run). Let `right = (r,)` with `run_at(right) is None` and `len(right) == 1`.

Two rank cases cover every non-negative length of `*B`:

1. **`len(*head) + len(*B) == 0` (1D `@` 1D):** `(k,) @ (r,)` checks `k == r` and returns `()`. That equals `left[:-1]`.
2. **`len(*head) + len(*B) >= 1` (ND `@` 1D with $N \ge 2$):** `(*prefix, m, k) @ (r,)` appends `1` to `right`, checks `k == r`, broadcasts `prefix` against `()` (keeping `prefix`), keeps `m`, drops the appended `1`, and returns `(*prefix, m)`. That also equals `left[:-1]`.

For example, `matmul(("*B", "k"), ("k",))` produces `()` when `B = ()`, `(4,)` when `B = (4,)`, and `(2, 4)` when `B = (2, 4)`. In every case the output is `(*B,)`.

The same proof extends directly to a 2D right operand `right = (r, m)` (`run_at(right) is None`, `len(right) == 2`): `(k,) @ (k, m)` yields `(m,)`, `(b, k) @ (k, m)` yields `(b, m)`, and `(b0, b1, k) @ (k, m)` yields `(b0, b1, m)`. In every case the output is `(*head, Run(B), m)`. Section 5 asks whether to include 2D right operands in this PR or defer them.

### 3.2 Logic in `general_matmul` (`src/shaperules/elementwise.py`)

Before the `len(operand) - at < 3` loop (lines 638–649), check whether `left` has one size after its run and `right` has no run and length 1 (or length 1 or 2 if Section 5 decision 3 is accepted):

```python
left_at, right_at = run_at(left), run_at(right)
if left_at is not None and len(left) - left_at == 2 and right_at is None and len(right) == 1:
    core_sizes = [_size(left[-1]), _size(right[0])]
    core = meet(core_sizes, refusal, "the inner sizes of the product")
    result_tail: tuple[Dim, ...] = ()
    return assemble([check_only(core), *left[:-1], *result_tail])
```

With a 2D right operand enabled, `len(right) == 1` becomes `len(right) in (1, 2)` and `result_tail` becomes `() if len(right) == 1 else (_size(right[1]),)`.

Every outcome follows the existing `meet` and `assemble` contracts:

- **Matching inner sizes:** `matmul(("*B", "k"), ("k",))` returns `Known((Run("B"),))`, with no `rank_at_least` fact required. It also works for `ANY_RUN` (`("*?", "k")` gives `Known((ANY_RUN,))`) and leading sizes (`("m", "*B", "k")` gives `Known((sym("m"), Run("B")))`).
- **Provably unequal inner sizes:** `matmul(("*B", 1), (2,))` and `matmul(("*B", "k"), ("m",), facts=Facts().not_equal("k", "m"))` return `Refused("matmul-core", ...)` with `sizes=(...)`.
- **Doubtful inner sizes with an integer:** `matmul(("*B", "k"), (3,))` returns `Unknown(..., likely=Known((Run("B"),)), doubts=(Doubt("matmul-core", ...),), partial=(Run("B"),))`.
- **Doubtful inner sizes apart when large:** `matmul(("*B", "k"), (0,))` returns `Unknown(..., likely=Refused("matmul-core", ...), doubts=(...), partial=(Run("B"),))`.
- **Doubtful inner sizes between two symbolic names:** `matmul(("*B", "k"), ("m",))` returns `Unknown(..., likely=None, doubts=(...), partial=(Run("B"),))`. This matches `matmul(("*B", "n", "k"), ("m",))` and `matmul((2, "k"), ("m",))`, where `meet` returns `likely=None`.

### 3.3 Nearby cases that must stay `Unknown`

The table below lists nearby run shapes that are not rank-invariant and must remain `Unknown`.

| Call | Why it stays `Unknown` |
|---|---|
| `matmul(("*B",), ("k",))` | Empty `*B` raises `matmul-scalar`; non-empty `*B` contracts the last axis of `*B`. |
| `matmul(("k",), ("*B", "k"))` | Empty `*B` contracts `k` and returns `()`; length-1 `*B = (b,)` contracts `b` and returns `(k,)`. |
| `matmul(("*B", "k"), ("d", "k", "m"))` | Length-2 `*B = (b0, b1)` broadcasts `b0` with `d`, which may refuse with `matmul-batch`. |
| `matmul(("*B", "k"), ("*B", "k"))` | Empty `*B` contracts `k == k`; length-1 `*B = (b,)` contracts `k == b`. |

### 3.4 Multi-library compatibility and CI cost

All five supported libraries (NumPy, JAX `jax32`/`jax64`, torch, MLX, and array-api-strict) share the same shape rule for ND `@` 1D and 1D `@` 1D (and for ND/1D `@` 2D). The `matmul-core` exception mappings already live in `src/shaperules/_libraries/raises.py`, so no profile or dialect changes are needed.

This change adds no CI jobs, no matrix entries, and no eager JAX calls. Tier 1 fast paths keep Z3 off hot paths, and `src/shaperules` is already covered by `reads` in `.github/workflows/ci.yml`.

## 4. Files to update during implementation

- **Source:** `src/shaperules/facts.py`, `src/shaperules/dims.py`, `src/shaperules/cases.py`, and `src/shaperules/elementwise.py`.
- **Tests:**
  - `tests/test_facts.py`: unit tests for pairwise `not_equal`, plus extending the `facts()` and `mixed_stated_facts()` Hypothesis strategies with pairwise `not_equal`.
  - `tests/test_dims.py`: tests for Tier 1 and Tier 2 `dims.unequal` with pairwise `not_equal`.
  - `tests/test_cases.py`: update line 302 if `Compare.as_facts` accepts `n != m`, and add tests for `Compare.under` with pairwise `not_equal`.
  - `tests/test_runs.py`: update line 134 (`matmul(("*B", "k"), ("k",))`) and add tests for leading sizes, `ANY_RUN`, doubtful inner sizes, and pairwise-`not_equal` refusals.
- **Golden capture:** Run `uv run python tools/golden.py --check` and regenerate `tests/golden/numpy.json.gz` only if a grid answer changes.
- **Docs:** Update `docs/guide/facts.md`, `docs/guide/runs.md`, `docs/internals/runs.md`, and `docs/internals/limitations.md` to reflect pairwise `not_equal` and 1D (and optional 2D) right-operand runs in `matmul`.

## 5. Open design decisions

Confirm these four choices before implementation starts:

1. **Canonical pair ordering in `Facts._stated`:** Store `(min(a, b), "!=", atom(max(a, b)))` so `Facts().not_equal("n", "m") == Facts().not_equal("m", "n")`, hashes match, and Z3 cache hits improve. The trade-off is that `repr(Facts().not_equal("n", "m"))` prints `Facts(m != n)`. Confirm this approach, or prefer keeping caller order in `repr` with normalized equality and hashing.
2. **`Compare.as_facts` support for `n != m`:** Extend `Compare.as_facts` in `src/shaperules/cases.py` so `compare("n", "!=", "m").as_facts()` returns `Facts().not_equal("n", "m")` (updating `tests/test_cases.py:302`), while leaving `GuardParts.other` unchanged in `src/shaperules/chains.py`. Confirm.
3. **2D right-operand runs in `matmul`:** The same proof and a one-line tail extension handle `matmul(("*B", "k"), ("k", "m")) -> Known((*B, m))` alongside 1D right operands. Confirm whether to include 2D right operands in this PR or keep the scope strictly 1D as written in issue #267.
4. **`Facts.not_equal` argument scope:** Keep `Facts.not_equal` restricted to an integer or a single name, raising `ValueError` for compound formulas such as `"m + 1"`. Confirm.

## 6. Verification plan

- Add targeted unit and Hypothesis property tests in `tests/test_facts.py`, `tests/test_dims.py`, `tests/test_cases.py`, `tests/test_runs.py`, and `tests/test_shape_rules.py`.
- Run `uv run python tools/golden.py --check` (and regenerate `tests/golden/numpy.json.gz` if needed).
- Run local checks: `uv run ruff check .`, `uv run mypy`, `uv run pytest -n 0 -q tests/test_markdown.py`, and `uv run pytest`.
- Run CI checks across NumPy, JAX (`jax32` and `jax64`), torch, MLX, and array-api-strict, and record before/after CI job durations in the pull request body.
