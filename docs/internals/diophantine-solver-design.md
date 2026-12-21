# Bounded linear Diophantine solver for layouts: design

This design extends `layout.overlap` and `layout.in_place` ([issue #266](https://github.com/sofeikov/shaperules/issues/266)) with a three-layer proof pipeline. Layer 1 adds an exact pure-Python bounded linear Diophantine solver (extended Euclidean algorithm plus parameter interval intersection) for 1D and 2D layouts in `src/shaperules/_diophantine.py`, alongside modular block decomposition for symbolic strides. Layer 2 adds a gated quantifier-free linear integer arithmetic (QF_LIA) fallback in `src/shaperules/_smt.py` for small-rank integer-stride layouts. It builds on the Z3 SMT proof layer (`#263`) and strengthens the base primitives used by loop schedule synthesis (`#239`).

## 1. Gaps in current `layout.overlap` and `layout.in_place`

Four gaps leave common strided layouts as `Unknown` on `main`:

- **1D bounded disjointness with coprime strides.** `overlap` checks only bounding spans, a common divisor of all strides, and first-element membership. Coprime strides whose images miss each other inside the box stay `Unknown`.
- **Non-first-element collisions and non-first-step hazards.** `overlap` tests only whether the first offset of one layout lies in the other, and `in_place` tests only a small fixed list of candidate steps. Collisions such as `2*2 == 3*1 + 1`, and parity-switching collisions such as `u[::-2]` against `u[::3]`, stay `Unknown` even with symbolic shapes and facts.
- **2D target injectivity and self-aliasing.** `_once` checks whether each axis steps past the reach of smaller axes, and `_written_twice` checks only whether one stride divides another. Non-dividing coprime strides such as `(2, 3)` stay `Unknown` in both functions.
- **Small-rank multi-dimensional views.** Both symbolic-stride row/column slices (`a[::2]` against `a[1::2]`, `a[:, :2]` against `a[:, 2:]`, `a[:, ::2]` against `a[:, 1::2]`, and `a[::-1] = a[0]`) and general interleaved integer-stride layouts stay `Unknown`.

The table below lists verified reproducers on `main` and their target answers under this design:

| Call | Current answer on `main` | Target answer |
|---|---|---|
| `overlap(Layout((2,), (2,), 0), Layout((2,), (3,), 1))` | `Unknown(..., likely=Known(True))` | `Known(False)` |
| `overlap(Layout(("n",), (2,), 0), Layout(("n",), (3,), 1), facts=Facts().at_least("n", 3))` | `Unknown` | `Known(True)` |
| `overlap(Layout(("n",), (2,), 0), Layout(("n",), (3,), 1), facts=Facts().at_least("n", 2))` | `Unknown` (span reason) | `Unknown` (names offset `4` and `n is at least 3`) |
| `overlap(u[1::2], u[::3], facts=Facts().at_least("n", 4))` | `Unknown` | `Known(True)` |
| `overlap(u[::-2], u[::3], facts=Facts().at_least("n", 3))` | `Unknown` | `Known(True)` (hits offset `0` for odd `n`, `3` for even `n`) |
| `overlap(Layout((3, 2), (6, 2), 0), Layout((3, 2), (6, 3), 1))` | `Unknown` | `Known(False)` |
| `overlap(Layout(("n", "m"), (10, 2), 0), Layout(("n", "m"), (10, 3), 1), facts=Facts().at_least("n", 1).at_least("m", 3))` | `Unknown` | `Known(True)` |
| `overlap(a[::2], a[1::2], facts=Facts().at_least("n", 4).at_least("m", 4))` on `(n, m)` | `Unknown` | `Known(False)` |
| `overlap(a[:, :2], a[:, 2:], facts=Facts().at_least("n", 4).at_least("m", 4))` on `(n, m)` | `Unknown` | `Known(False)` |
| `overlap(a[:, ::2], a[:, 1::2], facts=Facts().at_least("n", 4).at_least("m", 4))` on `(n, m)` | `Unknown` | `Known(False)` |
| `in_place(Layout((2,), (3,), 1), Layout((2,), (2,), 0))` | `Unknown(..., likely=Known(False))` | `Known(True)` |
| `in_place(Layout((3,), (3,), 0), Layout((3,), (2,), 1))` | `Unknown` | `Known(True)` (same-step collision `i = j = 1` only) |
| `in_place(Layout((4,), (3,), 1), Layout((4,), (2,), 0))` | `Unknown` | `Known(False)` (step `2` reads offset `4` written at step `1`) |
| `in_place(Layout(("n",), (3,), 1), Layout(("n",), (2,), 0), facts=Facts().at_least("n", 3))` | `Unknown` | `Known(False)` |
| `in_place(Layout((3, 2), (2, 3), 0), Layout((3, 2), (1, 1), 10))` | `Unknown` | `Known(True)` (`_once` proves target injective) |
| `in_place(Layout((4, 3), (2, 3), 0), Layout((4, 3), (1, 0), 20))` | `Unknown` | `Known(False)` (`_written_twice` finds `(0, 2)` and `(3, 0)`) |
| `in_place(a[::-1], a[0], facts=Facts().at_least("n", 4).at_least("m", 4))` on `(n, m)` | `Unknown` | `Known(True)` |

## 2. Three-layer execution architecture and why Z3 alone is not enough

The solver runs in three layers from cheapest to most general:

1. **Layer 0 (existing fast checks, microseconds).** Keep the empty check, bounding spans (`_span` and `_apart`), stride GCD (`_separated`), and first-element witness (`_shared`) in `overlap`. Keep `_once`, `_reads_own`, `_ahead`, `_shifted_back`, `_written_twice`, and `_steps` in `in_place`.
2. **Layer 1 (pure-Python bounded Diophantine solver in `src/shaperules/_diophantine.py`, microseconds).** Run axis normalization and contiguous coalescing, the exact 1D extended Euclidean algorithm (EEA) with parameter interval intersection (for both `overlap` and `in_place`), exact 2D GCD target injectivity and self-collision, and modular block decomposition for symbolic strides.
3. **Layer 2 (small-rank QF_LIA fallback in `src/shaperules/_smt.py`, milliseconds, gated and cached).** Run only when Layer 1 is undecided, no `AnyDim` appears, total active axes are at most `8`, and all active strides are concrete integers.

Three measured facts on this repository show why Layer 1 is needed alongside Z3:

- **Hot-path speed.** Pure-Python 1D EEA runs in microseconds. A single Z3 query for `Layout((2,), (2,), 0)` against `Layout((2,), (3,), 1)` took 10.10 ms, and `Layout((3, 2), (6, 2), 0)` against `Layout((3, 2), (6, 3), 1)` took 4.39 ms. Keeping 1D and 2D cases out of Z3 keeps property tests and nightly runs fast.
- **Quantifier alternation for symbolic collisions.** Proving `Known(True)` for symbolic shapes is $\forall N\,\exists (i, j)$. On `2*i0 + 10*i1 == 1 + 3*j0 + 10*j1` with `n >= 3` and `m >= 4`, Z3 with `ForAll` returned `unknown` after 81.24 ms. 1D EEA eliminates $(i, j)$ algebraically, and multi-dimensional Layer 2 uses bounded witness search followed by quantifier-free universal verification instead of `ForAll`.
- **Nonlinear symbolic strides.** Symbolic strides produce products of variables and indices such as `2*m*i0 + i1 == m + 2*m*j0 + j1`, which force Z3 into nonlinear integer arithmetic (NIA). In benchmarks, Z3 hit `rlimit` and returned `unknown` on `a[::2]` vs `a[1::2]` (26.33 ms), `a[:, :2]` vs `a[:, 2:]` (27.02 ms), and `a[:, ::2]` vs `a[:, 1::2]` (21.48 ms). Modular block decomposition decides all three in microseconds.

## 3. 1D bounded linear Diophantine solver (`src/shaperules/_diophantine.py`)

Given two 1D layouts with shapes $(d_a,)$, $(d_b,)$, strides $(s_a,)$, $(s_b,)$, and offsets $o_a, o_b$, define $\Delta = o_b - o_a$. The solver asks whether integers $i, j$ exist such that:

$$s_a i - s_b j = \Delta, \qquad 0 \le i \le d_a - 1, \qquad 0 \le j \le d_b - 1.$$

An optional `order` flag controls index ordering: `order="any"` solves `overlap`, and `order="lt"` adds $i \le j - 1$ to test a read-after-write hazard in `in_place` (where step $j$ reads what earlier step $i$ wrote).

### Zero-stride cases

Zero strides reduce directly without EEA:

- **$s_a = 0$ and $s_b = 0$.** No solution when `unequal(o_a, o_b)`. For `order="any"`, a solution exists when `equal(o_a, o_b)` and both `at_least(d_a, 1)` and `at_least(d_b, 1)`. For `order="lt"`, a solution exists when `equal(o_a, o_b)`, `at_least(d_a, 1)`, and `at_least(d_b, 2)` (pick $i = 0, j = 1$).
- **$s_a = 0$ and $s_b \ne 0$.** The equation fixes $j = -\Delta / s_b$ when $s_b$ divides $\Delta$. No solution if divisibility is `False`, if $j < 0$, or if $j > d_b - 1$. A solution exists if divisibility is `True`, $0 \le j \le d_b - 1$, `at_least(d_a, 1)`, and (for `order="lt"`) $j \ge 1$ (using $i = 0$).
- **$s_a \ne 0$ and $s_b = 0$.** The equation fixes $i = \Delta / s_a$ when $s_a$ divides $\Delta$. No solution if divisibility is `False`, if $i < 0$, or if $i > d_a - 1$. A solution exists if divisibility is `True`, $0 \le i \le d_a - 1$, and either `order="any"` with `at_least(d_b, 1)` or `order="lt"` with $i \le d_b - 2$ (using $j = i + 1$).

For example, `Layout((3,), (0,), 4)` against `Layout((3,), (2,), 0)` has $s_a = 0, s_b = 2, \Delta = -4$, so $j = 2$. With `order="lt"`, $i = 0 < j = 2$ proves a hazard.

### Nonzero integer strides ($s_a, s_b \in \mathbb{Z} \setminus \{0\}$)

1. **Extended Euclidean algorithm.** Run EEA on $(s_a, -s_b)$ to obtain $g = \gcd(|s_a|, |s_b|) > 0$ and Bézout coefficients $u, v \in \mathbb{Z}$ such that $s_a u - s_b v = g$.
2. **Divisibility of $\Delta$ by $g$.** When $\Delta$ is an `int`, check $\Delta \bmod g$. When $\Delta$ is symbolic, test `exact_div`, `cases._divides`, or `_smt.prove_divides`. If divisibility is `False`, return no solution immediately. If divisibility is `True`, set $q = \text{floordiv}(\Delta, g)$. If divisibility is `None` (neither proven nor refuted), skip the guaranteed-solution proof and let Layer 2 try to prove disjointness.
3. **Parametric general solution.** Set $\alpha = s_b / g$, $\beta = s_a / g$, $i_0 = u q$, and $j_0 = v q$. Every integer solution is parameterized by $t \in \mathbb{Z}$:

$$i(t) = i_0 + \alpha t, \qquad j(t) = j_0 + \beta t.$$

When $i_0$ is a concrete integer, shift $t$ by a constant so that $0 \le i_0 < |\alpha|$ to keep formulas small.

4. **Box bounds via `dims.floordiv`.** For any integer $k > 0$ and signed formula $X$, $\lceil X / k \rceil = \lfloor (X + k - 1) / k \rfloor$, which matches `forms.floor_div` for all integers (positive, zero, and negative). Collect lower bounds `lows` and upper bounds `highs` on $t$:
   - From $0 \le i_0 + \alpha t \le d_a - 1$: if $\alpha > 0$, append $\lceil -i_0 / \alpha \rceil$ to `lows` and $\lfloor (d_a - 1 - i_0) / \alpha \rfloor$ to `highs`. If $\alpha < 0$, negate and set $k = -\alpha > 0$: append $\lceil (i_0 - (d_a - 1)) / k \rceil$ to `lows` and $\lfloor i_0 / k \rfloor$ to `highs`.
   - From $0 \le j_0 + \beta t \le d_b - 1$: apply the same rule with $(j_0, \beta, d_b)$ to append one lower bound and one upper bound.
5. **Ordering constraint for `order="lt"`.** Require $i(t) \le j(t) - 1$, equivalently $(\alpha - \beta) t \le j_0 - i_0 - 1$. Let $c = \alpha - \beta$ and $r = j_0 - i_0 - 1$:
   - If $c > 0$, append $\lfloor r / c \rfloor$ to `highs`.
   - If $c < 0$, append $\lceil -r / (-c) \rceil$ to `lows`.
   - If $c = 0$ (equal strides), no extra bound is needed on $t$: if `at_most(r, -1)` is `True`, return no solution; if `never_negative(r)` is `False`, do not report a guaranteed solution.
6. **Decision rule.**
   - **No solution:** If any pair $(L, U) \in \text{lows} \times \text{highs}$ satisfies `never_negative(add(sub(L, U), -1))` (that is, $L > U$), return no solution.
   - **Guaranteed solution:** If every pair $(L, U) \in \text{lows} \times \text{highs}$ satisfies `never_negative(sub(U, L))` (that is, $L \le U$, equivalent to $\max(\text{lows}) \le \min(\text{highs})$), return guaranteed solution. This automatically proves $d_a \ge 1$ and $d_b \ge 1$, because any zero length forces its upper bound strictly below its lower bound ($U = L - 1 < L$).
   - **Diagnostic witness when undecided:** When the lower bounds in `lows` are concrete integers, pick $t^* = \max(\text{lows})$, compute $(i^*, j^*) = (i(t^*), j(t^*))$, and format the unproven inequalities with `_unproven` using existing `overlap` and `in_place` reason wording.

Four concrete examples illustrate the 1D solver:

- **Disjoint concrete views:** `overlap(Layout((2,), (2,), 0), Layout((2,), (3,), 1))` has $s_a = 2, s_b = 3, \Delta = 1$, $g = 1$, $i(t) = 2 + 3t$, $j(t) = 1 + 2t$. Shifting $i_0$ into $[0, 2]$ keeps $i_0 = 2, j_0 = 1$. Bounds give $L_a = \lceil -2/3 \rceil = 0$, $U_a = \lfloor (1 - 2)/3 \rfloor = -1$, so $L_a > U_a$ proves `Known(False)`.
- **Symbolic non-first collision:** `overlap(Layout(("n",), (2,), 0), Layout(("n",), (3,), 1), facts=Facts().at_least("n", 3))` gives $L_a = L_b = 0$, $U_a = \lfloor (n - 3) / 3 \rfloor \ge 0$, and $U_b = \lfloor (n - 2) / 2 \rfloor \ge 0$. Every pair satisfies $L \le U$, proving `Known(True)` (offset `4` at $t = 0$). With only `n >= 2`, $U_a$ fails `never_negative`, so it returns `Unknown` naming offset `4` and `n is at least 3`.
- **Parity-switching symbolic collision:** `overlap(u[::-2], u[::3], facts=Facts().at_least("n", 3))` has $s_a = -2, s_b = 3, \Delta = 1 - n$, and $g = 1$. For odd `n` the two views share offset `0`, while for even `n` they share offset `3`. EEA eliminates the parity split and proves every pair $L_p \le U_q$ for all $n \ge 3$, returning `Known(True)`.
- **1D `in_place` same-step safety:** `in_place(Layout((3,), (3,), 0), Layout((3,), (2,), 1))` has only $(i, j) = (1, 1)$ in $[0, 2]^2$. Adding $i \le j - 1$ gives $t \le -1$ against $t \ge 0$, emptying the parameter interval and proving `Known(True)`.

## 4. Normalization, 2D target injectivity, and block decomposition

### Axis normalization and length-0 discipline

Before calling Layer 1 or Layer 2, normalize both layouts while tracking whether any dropped axis can be zero:

- Dropping an axis with `at_most(d, 1)` is sound for proving disjointness or safety, because an array with a length-0 axis is empty and shares nothing.
- Proving a guaranteed collision (`overlap` `Known(True)`) or a guaranteed hazard (`in_place` `Known(False)`) requires `equal(d, 1)` on every dropped axis, or proving `at_least(d, 1)` on every dropped axis that is only `at_most(d, 1)`.
- In `in_place`, never drop a target axis with stride `0` unless `at_most(d, 1)` holds, because a stride-0 target axis can write the same element at two distinct steps from different operand reads.

### Exact contiguous coalescing

Two axes $(d_1, s_1)$ and $(d_2, s_2)$ coalesce into one axis $(d_1 \cdot d_2, s_2)$ when `equal(s_1, mul(d_2, s_2))` holds and `mul(d_1, d_2)` is not `ANY`. In `overlap`, any pair of active axes may coalesce because iteration order does not matter. In `in_place`, only adjacent C-order axes may coalesce, and only when both the target and the broadcast reader satisfy the coalescing condition together (preserving lexicographic order).

For example, shape `(3, 4)` with strides `(4, 1)` coalesces to shape `(12,)` with stride `(1,)`, reducing a 2D view to the 1D EEA solver.

### Exact 2D target injectivity (`_once`) and self-collision (`_written_twice`)

For a target with two active axes $(d_0, s_0)$ and $(d_1, s_1)$ whose strides are nonzero integers, let $g = \gcd(|s_0|, |s_1|)$, $p_0 = |s_1| / g$, and $p_1 = |s_0| / g$. Two distinct indices $(i_0, i_1) \ne (j_0, j_1)$ in $[0, d_0) \times [0, d_1)$ satisfy $s_0(i_0 - j_0) + s_1(i_1 - j_1) = 0$ if and only if $p_0 \le d_0 - 1$ and $p_1 \le d_1 - 1$.

- **Injective (`_once` returns `True`):** `never_negative(sub(p_0, d_0))` (that is, $p_0 \ge d_0$) or `never_negative(sub(p_1, d_1))` (that is, $p_1 \ge d_1$).
- **Self-colliding (`_written_twice` candidate):** The minimal colliding index pair is $((p_0, 0), (0, p_1))$ when $s_0 s_1 > 0$, or $((0, 0), (p_0, p_1))$ when $s_0 s_1 < 0$. Check that both indices are in bounds and that the reader addresses at those two indices differ (`_differ`).

For example, `Layout((3, 2), (2, 3), 0)` has $g = 1, p_0 = 3, p_1 = 2$. Because $p_0 = 3 \ge d_0 = 3$, `_once` proves it injective. By contrast, `Layout((4, 3), (2, 3), 0)` satisfies $p_0 = 3 < 4$ and $p_1 = 2 < 3$, so `_written_twice` names the colliding pair `(0, 2)` and `(3, 0)` (both at offset `6`).

### Modular block (quotient-remainder) decomposition

Let $S$ be a stride candidate proven at least `1` (`never_negative(add(S, -1))`) that divides at least one active stride of `a` or `b` via `exact_div` and leaves at least one non-dividing (inner) axis. Partition each layout's active axes into outer axes (stride divisible by $S$, divided by $S$ to form $Q_a, Q_b$) and inner axes (remaining axes, forming $R_a, R_b$).

Write the offset difference $\Delta = o_b - o_a$ as $\Delta = q_\Delta S + r_\Delta$ using `_quotient` and remainder subtraction. Because the remainder can shift by one block when offsets are negative or shifted, also test $(q_\Delta + 1, r_\Delta - S)$ and $(q_\Delta - 1, r_\Delta + S)$. For a chosen split, compute the inner offset spans $[l_a, h_a]$ and $[l_b, h_b]$ with `_span`. If both spans exist and satisfy:

$$\text{never\_negative}((S - 1) - (h_a - l_b)) \quad\text{and}\quad \text{never\_negative}((S - 1) - (h_b - l_a)),$$

then $|R_b - R_a| \le S - 1$, so the equation $S(Q_a - Q_b) = R_b - R_a$ decouples into two independent equations:

$$Q_a = Q_b \quad\text{and}\quad R_a = R_b.$$

- **For `overlap`.** The layouts are disjoint (`Known(False)`) if either the outer pair or the inner pair is proven disjoint by recursive Layer 0/Layer 1 checks. The layouts overlap (`Known(True)`) if both the outer pair and the inner pair are proven to overlap (and dropped axes are $\ge 1$).
- **For `in_place`.** When the outer axes form a C-order prefix and the inner axes form the C-order suffix, lexicographic step order splits cleanly into $(i_{\text{out}} <_{\text{lex}} j_{\text{out}}) \lor (i_{\text{out}} = j_{\text{out}} \land i_{\text{in}} <_{\text{lex}} j_{\text{in}})$. Target injectivity splits into `_once(outer) and _once(inner)`. A RAW hazard is ruled out when the outer pair has no hazard with $i_{\text{out}} <_{\text{lex}} j_{\text{out}}$ and the inner pair has no hazard with $i_{\text{in}} <_{\text{lex}} j_{\text{in}}$ (or the outer pair never hits the same block at $i_{\text{out}} = j_{\text{out}}$). This lets `in_place` reuse the same decomposition without enumerating row-by-column products.

Four concrete examples on shape `(n, m)` with `n >= 4, m >= 4` and $S = m$:

- `a[::2]` vs `a[1::2]`: outer strides `(2,)` vs `(2,)` with $q_\Delta = 1$ (disjoint by stride GCD `2`); inner spans are `[0, m - 1]`, which satisfy $h - l = m - 1 \le S - 1$. Result: `Known(False)`.
- `a[:, :2]` vs `a[:, 2:]`: outer strides `(1,)` vs `(1,)` with $q_\Delta = 0$; inner strides `(1,)` vs `(1,)` with spans `[0, 1]` and `[2, m - 1]` (disjoint by `_apart`). Result: `Known(False)`.
- `a[:, ::2]` vs `a[:, 1::2]`: outer strides `(1,)` vs `(1,)` with $q_\Delta = 0$; inner strides `(2,)` vs `(2,)` with remainder `1` (disjoint by stride GCD `2`). Result: `Known(False)`.
- `a[::-1] = a[0]`: outer target `(n,)` with stride `(-1,)` and offset `n - 1` writes row `n - 1 - i` at step `i`, while outer reader `(n,)` with stride `(0,)` and offset `0` reads row `0` at every step. Only the last row step (`i = n - 1`) writes row `0`, so the outer pair has no RAW hazard for `i_out < j_out`. The inner target and reader are both `(m,)` with stride `(1,)` and offset `0`, so each element reads itself at `i_out = j_out`. Result: `Known(True)`.

## 5. Small-rank QF_LIA fallback (`src/shaperules/_smt.py`)

When Layer 0 and Layer 1 leave an answer `Unknown`, call Layer 2 only when all four gates pass:

1. No shape size, stride, or offset is `AnyDim`.
2. Total active axes across both layouts is at most `_MAX_DIOPHANTINE_AXES = 8` (up to rank `4` per layout).
3. Every active stride is a concrete Python `int`.
4. All `import z3` usage stays inside `src/shaperules/_smt.py`, with `rlimit = DEFAULT_RLIMIT` and `@lru_cache(maxsize=2048)`.

### Entry point 1: `layout_overlap_smt`

```python
def layout_overlap_smt(
    shape_a: tuple[Dim | int, ...],
    strides_a: tuple[int, ...],
    offset_a: Dim | int,
    shape_b: tuple[Dim | int, ...],
    strides_b: tuple[int, ...],
    offset_b: Dim | int,
    stated: Stated,
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None: ...
```

The solver checks the existential QF_LIA query:

$$\exists N, i, j : N \ge 0 \land \text{stated}(N) \land \bigwedge_k (0 \le i_k < d_{a,k}) \land \bigwedge_l (0 \le j_l < d_{b,l}) \land \text{addr}_a(i) = \text{addr}_b(j).$$

- If Z3 returns `unsat`, return `False` (`Known(False)`).
- If Z3 returns `sat` and neither layout has symbolic names, return `True` (`Known(True)`).
- If Z3 returns `sat` and symbolic names exist, avoid `ForAll` and run two quantifier-free witness steps:
  1. For each axis pair $(k, l)$ where all other axes are proven $\ge 1$, fix the other axes to `0` and call the 1D EEA solver from Section 3. If any slice guarantees a solution, return `True`.
  2. Run a bounded minimal-index witness search over $0 \le i_k < \text{low}(d_{a,k})$ and $0 \le j_l < \text{low}(d_{b,l})$ for axes with $\text{low}(d) \ge 1$ (capped at a small budget, for example 64 candidates). For each candidate $(i, j)$ that satisfies $\text{addr}_a(i) = \text{addr}_b(j)$ at the minimum assignment, verify every bound and the address equality universally with `prove_poly` under `N >= 0` and `stated` alone. If all hold, return `True`.
- Otherwise, return `None` (`Unknown`).

For example, `overlap(Layout(("n", "m"), (4, 6), 0), Layout(("n", "m"), (5, 7), 3), facts=Facts().at_least("n", 2).at_least("m", 2))` checks `4*i0 + 6*i1 == 3 + 5*j0 + 7*j1`. Witness search finds $i = (1, 1), j = (0, 1)$ (offset `10`), and `prove_poly` confirms both indices are in bounds for all $n \ge 2, m \ge 2$, returning `Known(True)`.

### Entry point 2: `layout_in_place_smt`

```python
def layout_in_place_smt(
    shape: tuple[Dim | int, ...],
    strides_t: tuple[int, ...],
    offset_t: Dim | int,
    strides_r: tuple[int, ...],
    offset_r: Dim | int,
    stated: Stated,
    *,
    check_waw: bool,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None: ...
```

Encode strict lexicographic order $i <_{\text{lex}} j$ for active rank $r \le 4$ as a disjunction over the first differing axis $k \in \{0, \dots, r - 1\}$. Check two hazards:

1. **Hazard 1 (read after write, RAW).** $i <_{\text{lex}} j \land \text{target}(i) = \text{reader}(j)$.
2. **Hazard 2 (conflicting double write, WAW).** Run only when `check_waw` is `True` (that is, neither `_once(target)` nor `_same_reads(target, reader)` holds): $i <_{\text{lex}} j \land \text{target}(i) = \text{target}(j) \land \text{reader}(i) \ne \text{reader}(j)$.

- If Hazard 1 is `unsat` and either `not check_waw` or Hazard 2 is `unsat`, return `True` (`Known(True)`).
- If either hazard is `sat` and no symbolic names exist, return `False` (`Known(False)`).
- If symbolic names exist and a hazard is `sat`, run 1D axis-sliced EEA (`order="lt"`) and the bounded minimal-index witness search with quantifier-free `prove_poly` verification. If a witness holds for all `N >= 0` and `stated`, return `False` (`Known(False)`).
- Otherwise, return `None` (`Unknown`).

## 6. Soundness invariants and pitfalls

- **Exclude `AnyDim` from `_smt.py` layout queries.** Strides and offsets can be negative, whereas `_smt.to_z3` constrains every `ANY` variable to `>= 0`. Any layout containing `AnyDim` skips Layer 2 and returns `Unknown`.
- **Keep empty-axis and length-1 rules separate.** Dropping `at_most(d, 1)` is valid only for proving disjointness or safety. Proving a collision or hazard requires `equal(d, 1)` or proving `at_least(d, 1)` on every dropped axis. In `in_place`, never drop a stride-0 target axis unless `at_most(d, 1)`.
- **Prevent vacuous proofs.** Universal verification of a collision or hazard witness conditions only on `N >= 0` and `stated`, not on shape non-negativity assumptions. That way, an inconsistent shape formula cannot forge `Known(True)` in `overlap` or `Known(False)` in `in_place`.
- **Guard double-writes in `in_place`.** `overlap(target, reader) == Known(False)` never implies `in_place == Known(True)` by itself. Either `_once(target)`, `_same_reads(target, reader)`, or Hazard 2 `unsat` must hold too.
- **Fail safe on resource limits and overflow.** If Z3 returns `unknown` or a formula exceeds `forms.MAX_TERMS` (`ANY`), return `None` so `overlap` and `in_place` keep `Unknown` with their safe `likely` readings (`True` for `overlap`, `False` for `in_place`).
- **Keep helpers reusable for `#239`.** Expose direction-aware 1D and 2D helpers in `src/shaperules/_diophantine.py` so loop schedule synthesis (`layout.in_place_schedule`, `#239`) can test permuted and reversed loop schedules directly.

## 7. Files to change, CI impact, and documentation

The implementation pull request will touch these files:

- Add `src/shaperules/_diophantine.py` for axis normalization, coalescing, 1D EEA with parameter interval intersection, 2D GCD target injectivity/self-collision, and modular block decomposition.
- Extend `src/shaperules/_smt.py` with `layout_overlap_smt` and `layout_in_place_smt`.
- Wire Layer 1 and Layer 2 into `overlap`, `in_place`, `_once`, and `_written_twice` in `src/shaperules/layout.py`.
- Add `tests/test_diophantine.py`, and extend `tests/test_overlap.py` (updating line 203 for `a[::2]` vs `a[1::2]` from `Unknown` to `Known(False)` if block decomposition lands in `#266`) and `tests/test_in_place.py`.
- Update `docs/internals/layouts.md` and `docs/guide/layouts.md` to document the new proofs and remove the solved items from "What the proofs miss".

CI impact: `src/shaperules` is already listed in the `plan` job's `reads` in `.github/workflows/ci.yml`. No new CI job or matrix entry is added. `tests/test_overlap.py` and `tests/test_in_place.py` run in the NumPy `test` job and nightly runs; before and after CI durations will be recorded in the implementation pull request.

## 8. Open design decisions

Four decisions are open for review before implementation starts:

1. **Modular block decomposition scope.** Include Section 4's modular block decomposition in `#266` (solving `a[::2]` vs `a[1::2]`, `a[:, :2]` vs `a[:, 2:]`, `a[:, ::2]` vs `a[:, 1::2]`, and `a[::-1] = a[0]`, and updating `tests/test_overlap.py:203` to `Known(False)`), or defer it to a follow-up PR?
2. **Module split.** Put the pure-Python EEA, 1D interval intersection, and 2D GCD helpers in a dedicated private module `src/shaperules/_diophantine.py` (for clarity and `#239` reuse) rather than inlining them in `src/shaperules/layout.py` (2,097 lines). Confirm this split.
3. **Layer 2 rank and stride cap.** Cap QF_LIA fallback at `_MAX_DIOPHANTINE_AXES = 8` total active axes and concrete integer strides only. Confirm this bound.
4. **Diagnostic witness wording.** Emit 1D EEA candidate witnesses in `Unknown.reason` using existing phrasing (for example, `the element at offset 4 is in both if n is at least 3`), while running `_shared` and `_steps` diagnostics first so existing exact-reason tests remain unchanged. Confirm this behavior.

## 9. Verification plan

- **Unit and property tests in `tests/test_diophantine.py`:** Test EEA invariants, zero-stride cases, signed-integer `floordiv` ceiling identities, 1D parameter interval intersection, 2D injectivity/self-collision, and block decomposition directly against exhaustive integer enumeration on small boxes.
- **Layout integration tests in `tests/test_overlap.py` and `tests/test_in_place.py`:** Add every reproducer from Section 1 and confirm that Hypothesis property tests over symbolic views and arbitrary strided layouts agree with `np.shares_memory` and NumPy assignment for every `Known` answer.
- **Local checks:** Run `uv run ruff check .`, `uv run mypy`, `uv run pytest -n 0 -q tests/test_markdown.py`, and `uv run pytest tests/test_diophantine.py tests/test_overlap.py tests/test_in_place.py tests/test_layout.py`.
- **CI timings:** Record before and after durations for the NumPy `test` job from GitHub Actions in the implementation pull request body.
