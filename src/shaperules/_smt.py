"""Isolated Z3-backed SMT proof layer for integer size constraints.

All `import z3` calls live here, loaded lazily on first use with a
thread-local `z3.Context`. Every solver query sets an explicit `rlimit`
and treats `z3.unknown` as inconclusive (`None` or `False` for proofs).

Every symbolic variable is a non-negative integer (`>= 0`). Every
`Floor(inner, div)` atom translates to Z3 integer division `/`, which
is Euclidean division for positive `div > 0` and matches Python `//`
for all integers (positive, zero, and negative). Every `AnyDim`
allocates a fresh non-negative integer variable so two `ANY` values
never alias.
"""
from __future__ import annotations

import itertools
import threading
from collections.abc import Iterable, Sequence
from functools import lru_cache
from math import gcd
from typing import TYPE_CHECKING, Any, Literal

from . import forms
from .forms import Floor, PolyForm

if TYPE_CHECKING:
    from .cases import Condition
    from .dims import Dim

DEFAULT_RLIMIT = 100_000
"""Default Z3 resource limit per solver call."""

_RANK = "rank>="
_DIVIDES = "%"
_LOCAL = threading.local()

TriResult = Literal["sat", "unsat", "unknown"]
Stated = tuple[tuple[str, str, "Dim"], ...]
Equation = tuple["Dim | int", "Dim | int"]
Constraint = tuple[str, "Dim | int", "Dim | int"]


def _z3() -> tuple[Any, Any]:
    """Return `(z3_module, thread_local_context)`, loading `z3` lazily."""
    cached: tuple[Any, Any] | None = getattr(_LOCAL, "pair", None)
    if cached is not None:
        return cached
    import z3

    ctx = z3.Context()
    pair = (z3, ctx)
    _LOCAL.pair = pair
    return pair


def _is_any(value: object) -> bool:
    """Whether `value` is an `AnyDim` without importing `dims` at module load."""
    return not isinstance(value, (int, PolyForm))


class _Env:
    """Maps named size variables and fresh `ANY` slots to Z3 integer expressions."""

    __slots__ = ("z3", "ctx", "vars", "anys")

    def __init__(self, z3: Any, ctx: Any) -> None:
        self.z3 = z3
        self.ctx = ctx
        self.vars: dict[str, Any] = {}
        self.anys: list[Any] = []

    def var(self, name: str) -> Any:
        expr = self.vars.get(name)
        if expr is None:
            # Prefix named variables so they can never collide with fresh ANY slots (`a:0`, ...).
            expr = self.z3.Int(f"v:{name}", ctx=self.ctx)
            self.vars[name] = expr
        return expr

    def fresh_any(self) -> Any:
        expr = self.z3.Int(f"a:{len(self.anys)}", ctx=self.ctx)
        self.anys.append(expr)
        return expr

    def nonneg(self) -> list[Any]:
        out = [expr >= 0 for expr in self.vars.values()]
        out.extend(expr >= 0 for expr in self.anys)
        return out


def _new_solver(z3: Any, ctx: Any, rlimit: int) -> Any:
    solver = z3.Solver(ctx=ctx)
    solver.set("rlimit", rlimit)
    return solver


def _and(z3: Any, ctx: Any, parts: Sequence[Any]) -> Any:
    if not parts:
        return z3.BoolVal(True, ctx=ctx)
    if len(parts) == 1:
        return parts[0]
    return z3.And(*parts)


def _or(z3: Any, ctx: Any, parts: Sequence[Any]) -> Any:
    if not parts:
        return z3.BoolVal(False, ctx=ctx)
    if len(parts) == 1:
        return parts[0]
    return z3.Or(*parts)


def to_z3(expr: Dim | int, env: _Env) -> Any:
    """Translate a `Dim` or `int` into a Z3 `ArithRef`."""
    if isinstance(expr, int):
        return env.z3.IntVal(expr, ctx=env.ctx)
    if _is_any(expr):
        return env.fresh_any()
    assert isinstance(expr, PolyForm)
    if not expr.terms:
        return env.z3.IntVal(0, ctx=env.ctx)
    summands: list[Any] = []
    for mono, coeff in expr.terms:
        if not mono:
            summands.append(env.z3.IntVal(coeff, ctx=env.ctx))
            continue
        factors: list[Any] = []
        if coeff != 1:
            factors.append(env.z3.IntVal(coeff, ctx=env.ctx))
        for atom in mono:
            if isinstance(atom, str):
                factors.append(env.var(atom))
            else:
                assert isinstance(atom, Floor)
                factors.append(to_z3(atom.inner, env) / atom.div)
        if len(factors) == 1:
            summands.append(factors[0])
        else:
            term = factors[0]
            for factor in factors[1:]:
                term = term * factor
            summands.append(term)
    if len(summands) == 1:
        return summands[0]
    total = summands[0]
    for summand in summands[1:]:
        total = total + summand
    return total


def stated_to_z3(stated: Stated, env: _Env) -> list[Any]:
    """Translate `Facts._stated` entries into Z3 constraints, skipping `rank>=`."""
    out: list[Any] = []
    for who, relation, bound in stated:
        if relation == _RANK:
            continue
        var = env.var(who)
        if relation == _DIVIDES:
            assert isinstance(bound, int)
            out.append(var % bound == 0)
        elif relation == ">=":
            out.append(var >= to_z3(bound, env))
        elif relation == "!=":
            out.append(var != to_z3(bound, env))
        elif _is_any(bound):
            continue
        elif relation == "<=":
            out.append(var <= to_z3(bound, env))
        elif relation == "==":
            out.append(var == to_z3(bound, env))
    return out


def condition_to_z3(cond: Condition, env: _Env) -> Any:
    """Translate a `shaperules.cases.Condition` into a Z3 `BoolRef`."""
    cls = cond.__class__.__name__
    if cls == "Compare":
        left = to_z3(cond.left, env)  # type: ignore[attr-defined]
        right = to_z3(cond.right, env)  # type: ignore[attr-defined]
        op: str = cond.op  # type: ignore[attr-defined]
        if op == "==":
            return left == right
        if op == "!=":
            return left != right
        if op == "<=":
            return left <= right
        return left >= right
    if cls == "Divides":
        size = to_z3(cond.size, env)  # type: ignore[attr-defined]
        divisor: int = cond.divisor  # type: ignore[attr-defined]
        negated: bool = cond.negated  # type: ignore[attr-defined]
        return (size % divisor != 0) if negated else (size % divisor == 0)
    if cls == "AllOf":
        return _and(env.z3, env.ctx, [condition_to_z3(part, env) for part in cond.parts])  # type: ignore[attr-defined]
    if cls == "AnyOf":
        return _or(env.z3, env.ctx, [condition_to_z3(part, env) for part in cond.parts])  # type: ignore[attr-defined]
    raise TypeError(f"unsupported condition: {cond!r}")


def has_floor(form: PolyForm) -> bool:
    """Whether `form` contains any `Floor` atom."""
    return any(isinstance(atom, Floor) for mono, _ in form.terms for atom in mono)


def is_nonlinear(form: PolyForm) -> bool:
    """Whether `form` contains a monomial of degree >= 2."""
    return any(len(mono) > 1 for mono, _ in form.terms)


def frobenius_candidate(form: PolyForm) -> bool:
    """Whether `form == 0` has non-unit same-sign variable coefficients and an opposite-sign constant."""
    const = forms.constant(form)
    if const == 0:
        return False
    sign = 0
    for mono, coeff in form.terms:
        if not mono:
            continue
        if abs(coeff) <= 1:
            return False
        term_sign = 1 if coeff > 0 else -1
        if sign == 0:
            sign = term_sign
        elif term_sign != sign:
            return False
    return sign != 0 and ((const < 0) == (sign > 0))


def _check(solver: Any, z3: Any) -> TriResult:
    verdict = solver.check()
    if verdict == z3.sat:
        return "sat"
    if verdict == z3.unsat:
        return "unsat"
    return "unknown"


def _eval_int(model: Any, expr: Any) -> int:
    return int(model.eval(expr, model_completion=True).as_long())


def _collect_names(value: Dim | int, out: set[str]) -> None:
    if isinstance(value, PolyForm):
        out.update(forms.names(value))


@lru_cache(maxsize=2048)
def check_stated_sat(stated: Stated, *, rlimit: int = DEFAULT_RLIMIT) -> bool | None:
    """Return True if `stated` is satisfiable, False if unsatisfiable, None if unknown."""
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    constraints = stated_to_z3(stated, env)
    solver.add(env.nonneg())
    solver.add(constraints)
    verdict = _check(solver, z3)
    if verdict == "unknown":
        return None
    return verdict == "sat"


def _solve_unique_impl(
    stated: Stated,
    equations: tuple[Equation, ...],
    names: tuple[str, ...],
    rlimit: int,
) -> tuple[TriResult, tuple[tuple[str, int], ...]]:
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    for name in names:
        env.var(name)
    constraints = stated_to_z3(stated, env)
    eq_constraints = [to_z3(lhs, env) == to_z3(rhs, env) for lhs, rhs in equations]
    solver.add(env.nonneg())
    solver.add(constraints)
    solver.add(eq_constraints)
    verdict = _check(solver, z3)
    if verdict != "sat":
        return verdict, ()
    if not names:
        return "sat", ()
    m0 = solver.model()
    vals0 = {name: _eval_int(m0, env.var(name)) for name in names}
    remaining = list(names)
    pinned: list[tuple[str, int]] = []
    while remaining:
        name = remaining.pop(0)
        val0 = vals0[name]
        solver.push()
        solver.add(env.var(name) != val0)
        alt = _check(solver, z3)
        if alt == "unsat":
            pinned.append((name, val0))
        elif alt == "sat":
            m1 = solver.model()
            remaining = [other for other in remaining if _eval_int(m1, env.var(other)) == vals0[other]]
        solver.pop()
    return "sat", tuple(pinned)


@lru_cache(maxsize=2048)
def _unique_from_stated_cached(
    stated: Stated, names: tuple[str, ...], rlimit: int
) -> tuple[TriResult, tuple[tuple[str, int], ...]]:
    return _solve_unique_impl(stated, (), names, rlimit)


def unique_from_stated(
    stated: Stated, names: Iterable[str], *, rlimit: int = DEFAULT_RLIMIT
) -> tuple[TriResult, dict[str, int]]:
    """Check satisfiability of `stated` and find candidate names pinned to one unique integer."""
    sorted_names = tuple(sorted(set(names)))
    verdict, pairs = _unique_from_stated_cached(stated, sorted_names, rlimit)
    return verdict, dict(pairs)


@lru_cache(maxsize=4096)
def prove_poly(
    stated: Stated, expr: Dim | int, op: str, rhs: Dim | int = 0, *, rlimit: int = DEFAULT_RLIMIT
) -> bool | None:
    """Prove `expr op rhs` under `stated`.

    Returns True when it holds for all assignments, False when a
    counterexample exists, and None when Z3 returns `unknown`.
    """
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    constraints = stated_to_z3(stated, env)
    left = to_z3(expr, env)
    right = to_z3(rhs, env)
    solver.add(env.nonneg())
    solver.add(constraints)
    if op == "==":
        solver.add(left != right)
    elif op == "!=":
        solver.add(left == right)
    elif op == ">=":
        solver.add(left < right)
    elif op == "<=":
        solver.add(left > right)
    elif op == ">":
        solver.add(left <= right)
    elif op == "<":
        solver.add(left >= right)
    else:
        raise ValueError(f"unsupported operator: {op!r}")
    verdict = _check(solver, z3)
    if verdict == "unknown":
        return None
    return verdict == "unsat"


def _poly_divides_residues(form: PolyForm, divisor: int) -> bool | None:
    """Exact, platform-independent divisibility check for a floor-free polynomial over all non-negative ints."""
    if has_floor(form):
        return None
    names = forms.names(form)
    if not names or divisor ** len(names) > 64:
        return None
    saw_zero = False
    saw_nonzero = False
    for values in itertools.product(range(divisor), repeat=len(names)):
        rem = forms.evaluate(form, dict(zip(names, values, strict=True))) % divisor
        if rem == 0:
            saw_zero = True
        else:
            saw_nonzero = True
        if saw_zero and saw_nonzero:
            return None
    return saw_zero


@lru_cache(maxsize=2048)
def prove_divides(
    stated: Stated, expr: Dim | int, divisor: int, *, rlimit: int = DEFAULT_RLIMIT
) -> bool | None:
    """Return True if `divisor` always divides `expr`, False if never, None otherwise."""
    if _is_any(expr):
        return None
    if isinstance(expr, int):
        return expr % divisor == 0
    if divisor == 1:
        return True
    assert isinstance(expr, PolyForm)
    # Reduce by any factor shared across all coefficients and the divisor (e.g. `2*n*n + 2*n` mod 4 -> `n*n + n` mod 2).
    common = gcd(divisor, *(abs(coeff) for _, coeff in expr.terms))
    if common > 1:
        divisor //= common
        if divisor == 1:
            return True
        expr = PolyForm(tuple((mono, coeff // common) for mono, coeff in expr.terms))
    # Unconditional residue check is exact, fast, and deterministic across Z3 platform builds.
    unconditional = _poly_divides_residues(expr, divisor)
    if unconditional is not None:
        return unconditional
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    constraints = stated_to_z3(stated, env)
    value = to_z3(expr, env)
    solver.add(env.nonneg())
    solver.add(constraints)
    solver.push()
    solver.add(value % divisor != 0)
    never_fails = _check(solver, z3)
    solver.pop()
    if never_fails == "unsat":
        return True
    solver.push()
    solver.add(value % divisor == 0)
    never_holds = _check(solver, z3)
    solver.pop()
    if never_holds == "unsat":
        return False
    return None


@lru_cache(maxsize=2048)
def prove_condition(stated: Stated, cond: Condition, *, rlimit: int = DEFAULT_RLIMIT) -> bool | None:
    """Return True if `cond` always holds under `stated`, False if never, None otherwise."""
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    constraints = stated_to_z3(stated, env)
    expr = condition_to_z3(cond, env)
    solver.add(env.nonneg())
    solver.add(constraints)
    solver.push()
    solver.add(z3.Not(expr))
    always = _check(solver, z3)
    solver.pop()
    if always == "unsat":
        return True
    solver.push()
    solver.add(expr)
    never = _check(solver, z3)
    solver.pop()
    if never == "unsat":
        return False
    return None


@lru_cache(maxsize=2048)
def _solve_unique_cached(
    equations: tuple[Equation, ...],
    names: tuple[str, ...],
    stated: Stated,
    rlimit: int,
) -> tuple[TriResult, tuple[tuple[str, int], ...]]:
    return _solve_unique_impl(stated, equations, names, rlimit)


def solve_unique(
    equations: Sequence[Equation],
    names: Iterable[str],
    *,
    stated: Stated = (),
    rlimit: int = DEFAULT_RLIMIT,
) -> tuple[TriResult, dict[str, int]]:
    """Solve `equations` under `stated` and return names pinned to one unique integer."""
    sorted_names = tuple(sorted(set(names)))
    verdict, pairs = _solve_unique_cached(tuple(equations), sorted_names, stated, rlimit)
    return verdict, dict(pairs)


@lru_cache(maxsize=2048)
def joint_unsat(
    constraints: tuple[Constraint, ...],
    *,
    sizes: tuple[Dim | int, ...] = (),
    stated: Stated = (),
    assume_large: bool = False,
    fixed_low_names: frozenset[str] = frozenset(),
    rlimit: int = DEFAULT_RLIMIT,
) -> bool:
    """Whether `constraints` (under `sizes >= 0` and `stated`) have no solution.

    Each constraint is `(kind, a, b)` where `kind` is `"meet"` (`a == b`),
    `"broadcast"` (`a == b or a == 1 or b == 1`), or `"broadcast_to"`
    (`a == b or a == 1`). When `assume_large` is True, free names not in
    `fixed_low_names` are assumed `>= 2` and non-literal-1 broadcast
    disjunctions collapse to equality (for sharpening `Unknown.likely`).
    """
    if not constraints:
        return False
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    stated_exprs = stated_to_z3(stated, env)
    size_exprs = [to_z3(size, env) >= 0 for size in sizes if not _is_any(size)]
    free_names: set[str] = set()
    if assume_large:
        for _, a, b in constraints:
            _collect_names(a, free_names)
            _collect_names(b, free_names)
        for size in sizes:
            _collect_names(size, free_names)
    def _can_skip_one(side: Dim | int) -> bool:
        if isinstance(side, int):
            return side != 1
        if isinstance(side, PolyForm):
            name = forms.as_name(side)
            return name is not None and name not in fixed_low_names
        return False

    constraint_exprs: list[Any] = []
    for kind, a, b in constraints:
        if kind == "meet":
            za, zb = to_z3(a, env), to_z3(b, env)
            constraint_exprs.append(za == zb)
        elif kind == "broadcast":
            if assume_large and (a == 1 or b == 1):
                continue
            za, zb = to_z3(a, env), to_z3(b, env)
            if assume_large and _can_skip_one(a) and _can_skip_one(b):
                constraint_exprs.append(za == zb)
            else:
                constraint_exprs.append(z3.Or(za == zb, za == 1, zb == 1))
        elif kind == "broadcast_to":
            if assume_large and a == 1:
                continue
            za, zb = to_z3(a, env), to_z3(b, env)
            if assume_large and _can_skip_one(a):
                constraint_exprs.append(za == zb)
            else:
                constraint_exprs.append(z3.Or(za == zb, za == 1))
        else:
            raise ValueError(f"unsupported constraint kind: {kind!r}")
    if assume_large and not constraint_exprs:
        return False
    solver.add(env.nonneg())
    solver.add(stated_exprs)
    solver.add(size_exprs)
    if assume_large:
        large_exprs = [env.var(name) >= 2 for name in sorted(free_names) if name not in fixed_low_names]
        if large_exprs:
            solver.add(large_exprs)
            # Ensure the `>= 2` heuristic itself agrees with `stated` and `sizes` before rejecting `likely`.
            if _check(solver, z3) != "sat":
                return False
    solver.add(constraint_exprs)
    return _check(solver, z3) == "unsat"


def find_model(
    stated: Stated,
    extra_eq: Sequence[Equation] = (),
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> dict[str, int] | None:
    """Return one satisfying assignment for `stated` and `extra_eq`, or None."""
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    constraints = stated_to_z3(stated, env)
    eq_constraints = [to_z3(lhs, env) == to_z3(rhs, env) for lhs, rhs in extra_eq]
    solver.add(env.nonneg())
    solver.add(constraints)
    solver.add(eq_constraints)
    if _check(solver, z3) != "sat":
        return None
    model = solver.model()
    return {name: _eval_int(model, var) for name, var in sorted(env.vars.items())}


def _lex_lt(z3: Any, ctx: Any, xs: Sequence[Any], ys: Sequence[Any]) -> Any:
    """Strict lexicographic order `xs < ys` over integer Z3 expressions."""
    clauses: list[Any] = []
    prefix: list[Any] = []
    for x, y in zip(xs, ys, strict=True):
        clauses.append(_and(z3, ctx, [*prefix, x < y]))
        prefix.append(x == y)
    return _or(z3, ctx, clauses)


def _addr_expr(offset: Dim | int, strides: tuple[int, ...], indices: Sequence[Any], env: _Env) -> Any:
    """Build the Z3 expression `offset + sum(s * idx)`."""
    total = to_z3(offset, env)
    for s, idx in zip(strides, indices, strict=True):
        if s == 0:
            continue
        term = idx if s == 1 else -idx if s == -1 else s * idx
        total = total + term
    return total


def _eval_concrete_addr(offset: Dim | int, strides: tuple[int, ...], values: Sequence[int]) -> Dim | int:
    """Compute `offset + sum(s * v)` as `int` or `PolyForm` without importing `dims`."""
    shift = sum(s * v for s, v in zip(strides, values, strict=True))
    if isinstance(offset, int):
        return offset + shift
    assert isinstance(offset, PolyForm)
    if shift == 0:
        return offset
    out = forms.add(offset, forms.const(shift))
    const = forms.as_constant(out)
    return out if const is None else const


def _verify_bounds_universal(stated: Stated, shape: tuple[Dim | int, ...], indices: Sequence[int], rlimit: int) -> bool:
    for d, idx in zip(shape, indices, strict=True):
        if idx < 0:
            return False
        if isinstance(d, int):
            if idx >= d:
                return False
        elif prove_poly(stated, d, ">", idx, rlimit=rlimit) is not True:
            return False
    return True


def _overlap_witness_universal(
    shape_a: tuple[Dim | int, ...],
    strides_a: tuple[int, ...],
    offset_a: Dim | int,
    shape_b: tuple[Dim | int, ...],
    strides_b: tuple[int, ...],
    offset_b: Dim | int,
    stated: Stated,
    lows_a: tuple[int, ...],
    lows_b: tuple[int, ...],
    rlimit: int,
) -> bool:
    if not all(lo >= 1 for lo in lows_a) or not all(lo >= 1 for lo in lows_b):
        return False
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    ia = [z3.Int(f"wi:{k}", ctx=ctx) for k in range(len(shape_a))]
    ib = [z3.Int(f"wj:{k}", ctx=ctx) for k in range(len(shape_b))]
    stated_exprs = stated_to_z3(stated, env)
    addr_a = _addr_expr(offset_a, strides_a, ia, env)
    addr_b = _addr_expr(offset_b, strides_b, ib, env)
    solver.add(env.nonneg())
    solver.add(stated_exprs)
    for var, lo in zip(ia, lows_a, strict=True):
        solver.add(var >= 0, var < lo)
    for var, lo in zip(ib, lows_b, strict=True):
        solver.add(var >= 0, var < lo)
    solver.add(addr_a == addr_b)
    if _check(solver, z3) != "sat":
        return False
    model = solver.model()
    vals_a = [_eval_int(model, var) for var in ia]
    vals_b = [_eval_int(model, var) for var in ib]
    if not _verify_bounds_universal(stated, shape_a, vals_a, rlimit):
        return False
    if not _verify_bounds_universal(stated, shape_b, vals_b, rlimit):
        return False
    lhs = _eval_concrete_addr(offset_a, strides_a, vals_a)
    rhs = _eval_concrete_addr(offset_b, strides_b, vals_b)
    return prove_poly(stated, lhs, "==", rhs, rlimit=rlimit) is True


@lru_cache(maxsize=2048)
def layout_overlap_smt(
    shape_a: tuple[Dim | int, ...],
    strides_a: tuple[int, ...],
    offset_a: Dim | int,
    shape_b: tuple[Dim | int, ...],
    strides_b: tuple[int, ...],
    offset_b: Dim | int,
    stated: Stated,
    lows_a: tuple[int, ...],
    lows_b: tuple[int, ...],
    all_dropped_nonempty: bool,
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None:
    """Decide overlap for small-rank integer-stride layouts via QF_LIA.

    Returns `False` when no valid collision exists, `True` when a collision is
    guaranteed for every valid assignment, or `None` when undecided.
    """
    if len(shape_a) + len(shape_b) > 8:
        return None
    if _is_any(offset_a) or _is_any(offset_b):
        return None
    if any(_is_any(d) for d in shape_a) or any(_is_any(d) for d in shape_b):
        return None
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    ia = [z3.Int(f"i:{k}", ctx=ctx) for k in range(len(shape_a))]
    ib = [z3.Int(f"j:{k}", ctx=ctx) for k in range(len(shape_b))]
    stated_exprs = stated_to_z3(stated, env)
    bounds_a = [z3.And(var >= 0, var < to_z3(d, env)) for var, d in zip(ia, shape_a, strict=True)]
    bounds_b = [z3.And(var >= 0, var < to_z3(d, env)) for var, d in zip(ib, shape_b, strict=True)]
    addr_a = _addr_expr(offset_a, strides_a, ia, env)
    addr_b = _addr_expr(offset_b, strides_b, ib, env)
    solver.add(env.nonneg())
    solver.add(stated_exprs)
    solver.add(bounds_a)
    solver.add(bounds_b)
    solver.add(addr_a == addr_b)
    verdict = _check(solver, z3)
    if verdict == "unsat":
        return False
    if verdict != "sat":
        return None
    has_sym = any(isinstance(v, PolyForm) for v in (*shape_a, *shape_b, offset_a, offset_b))
    if not has_sym:
        return True if all_dropped_nonempty else None
    if all_dropped_nonempty and _overlap_witness_universal(
        shape_a, strides_a, offset_a, shape_b, strides_b, offset_b, stated, lows_a, lows_b, rlimit
    ):
        return True
    return None


def _in_place_witness_universal(
    shape: tuple[Dim | int, ...],
    strides_t: tuple[int, ...],
    offset_t: Dim | int,
    strides_r: tuple[int, ...],
    offset_r: Dim | int,
    stated: Stated,
    lows: tuple[int, ...],
    hazard: Literal["raw", "waw"],
    rlimit: int,
) -> bool:
    if not all(lo >= 1 for lo in lows):
        return False
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    solver = _new_solver(z3, ctx, rlimit)
    rank = len(shape)
    ix = [z3.Int(f"wi:{k}", ctx=ctx) for k in range(rank)]
    jx = [z3.Int(f"wj:{k}", ctx=ctx) for k in range(rank)]
    stated_exprs = stated_to_z3(stated, env)
    solver.add(env.nonneg())
    solver.add(stated_exprs)
    for vi, vj, lo in zip(ix, jx, lows, strict=True):
        solver.add(vi >= 0, vi < lo, vj >= 0, vj < lo)
    solver.add(_lex_lt(z3, ctx, ix, jx))
    ti = _addr_expr(offset_t, strides_t, ix, env)
    if hazard == "raw":
        rj = _addr_expr(offset_r, strides_r, jx, env)
        solver.add(ti == rj)
    else:
        tj = _addr_expr(offset_t, strides_t, jx, env)
        ri = _addr_expr(offset_r, strides_r, ix, env)
        rj = _addr_expr(offset_r, strides_r, jx, env)
        solver.add(ti == tj, ri != rj)
    if _check(solver, z3) != "sat":
        return False
    model = solver.model()
    vals_i = [_eval_int(model, var) for var in ix]
    vals_j = [_eval_int(model, var) for var in jx]
    if not _verify_bounds_universal(stated, shape, vals_i, rlimit):
        return False
    if not _verify_bounds_universal(stated, shape, vals_j, rlimit):
        return False
    lhs_t = _eval_concrete_addr(offset_t, strides_t, vals_i)
    if hazard == "raw":
        rhs_r = _eval_concrete_addr(offset_r, strides_r, vals_j)
        return prove_poly(stated, lhs_t, "==", rhs_r, rlimit=rlimit) is True
    rhs_t = _eval_concrete_addr(offset_t, strides_t, vals_j)
    lhs_r = _eval_concrete_addr(offset_r, strides_r, vals_i)
    rhs_r = _eval_concrete_addr(offset_r, strides_r, vals_j)
    return (
        prove_poly(stated, lhs_t, "==", rhs_t, rlimit=rlimit) is True
        and prove_poly(stated, lhs_r, "!=", rhs_r, rlimit=rlimit) is True
    )


@lru_cache(maxsize=2048)
def layout_in_place_smt(
    shape: tuple[Dim | int, ...],
    strides_t: tuple[int, ...],
    offset_t: Dim | int,
    strides_r: tuple[int, ...],
    offset_r: Dim | int,
    stated: Stated,
    lows: tuple[int, ...],
    all_dropped_nonempty: bool,
    check_waw: bool,
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> bool | None:
    """Decide C-order `in_place` safety for small-rank integer-stride layouts via QF_LIA.

    Returns `True` when no RAW (or WAW, if `check_waw`) hazard exists,
    `False` when a hazard holds for every valid assignment, or `None` when
    undecided.
    """
    rank = len(shape)
    if rank == 0 or rank > 4:
        return None
    if _is_any(offset_t) or _is_any(offset_r) or any(_is_any(d) for d in shape):
        return None
    z3, ctx = _z3()
    env = _Env(z3, ctx)
    ix = [z3.Int(f"i:{k}", ctx=ctx) for k in range(rank)]
    jx = [z3.Int(f"j:{k}", ctx=ctx) for k in range(rank)]
    stated_exprs = stated_to_z3(stated, env)
    box = [
        z3.And(vi >= 0, vi < to_z3(d, env), vj >= 0, vj < to_z3(d, env))
        for vi, vj, d in zip(ix, jx, shape, strict=True)
    ]
    order = _lex_lt(z3, ctx, ix, jx)
    ti = _addr_expr(offset_t, strides_t, ix, env)
    rj = _addr_expr(offset_r, strides_r, jx, env)
    has_sym = any(isinstance(v, PolyForm) for v in (*shape, offset_t, offset_r))

    raw_solver = _new_solver(z3, ctx, rlimit)
    raw_solver.add(env.nonneg())
    raw_solver.add(stated_exprs)
    raw_solver.add(box)
    raw_solver.add(order)
    raw_solver.add(ti == rj)
    raw_verdict = _check(raw_solver, z3)
    if raw_verdict == "sat":
        if not has_sym:
            return False if all_dropped_nonempty else None
        if all_dropped_nonempty and _in_place_witness_universal(
            shape, strides_t, offset_t, strides_r, offset_r, stated, lows, "raw", rlimit
        ):
            return False

    waw_verdict: TriResult = "unsat"
    if check_waw:
        tj = _addr_expr(offset_t, strides_t, jx, env)
        ri = _addr_expr(offset_r, strides_r, ix, env)
        waw_solver = _new_solver(z3, ctx, rlimit)
        waw_solver.add(env.nonneg())
        waw_solver.add(stated_exprs)
        waw_solver.add(box)
        waw_solver.add(order)
        waw_solver.add(ti == tj, ri != rj)
        waw_verdict = _check(waw_solver, z3)
        if waw_verdict == "sat":
            if not has_sym:
                return False if all_dropped_nonempty else None
            if all_dropped_nonempty and _in_place_witness_universal(
                shape, strides_t, offset_t, strides_r, offset_r, stated, lows, "waw", rlimit
            ):
                return False

    if raw_verdict == "unsat" and waw_verdict == "unsat":
        return True
    return None
