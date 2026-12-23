"""Isolated Z3-backed SMT proof layer for integer size constraints.

All `import z3` calls live here, loaded lazily on first use. An answer
depends only on the question:

- Every query gets a `z3.Context` of its own. In a shared one, earlier
  queries number the terms, and the numbers steer the search.
- `Facts` reach Z3 sorted, since equal `Facts` can be stated in any order.
- `z3.SimpleSolver` runs the SMT core alone. `z3.Solver` first tries
  tactics with wall-clock timeouts, so its answers depend on the load.
- The steps that decide real polynomial systems exactly (`nra`) are off:
  `rlimit` does not count their work, and two variables can take minutes.

Every solver sets an explicit `rlimit`, and `z3.unknown` is inconclusive
(`None` or `False` for proofs).

Every symbolic variable is a non-negative integer (`>= 0`). Every
`Floor(inner, div)` atom translates to Z3 integer division `/`, which
is Euclidean division for positive `div > 0` and matches Python `//`
for all integers (positive, zero, and negative). Every `AnyDim`
allocates a fresh non-negative integer variable so two `ANY` values
never alias.
"""
from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
from functools import lru_cache, wraps
from math import gcd
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeVar

from . import forms
from .forms import Floor, PolyForm

if TYPE_CHECKING:
    from .cases import Condition
    from .dims import Dim

DEFAULT_RLIMIT = 100_000
"""Default Z3 resource limit of the first pass of a query."""

_BASE: Mapping[str, bool] = {"smt.arith.nl.nra": False, "smt.arith.nl.nra_check_assignment": False}
_PASSES: tuple[tuple[Mapping[str, bool], int], ...] = (
    ({}, 1),
    ({"smt.arith.nl.branching": False}, 3),
    ({"smt.arith.nl.grobner": False}, 1),
)
"""What each pass changes and how many times `rlimit` it gets: the next one runs where the last says `unknown`."""

_MAX_BITS = 2048
"""The longest integer Z3 is given: it reads and prints decimal text, which Python limits (4300 digits)."""

_MAX_OPEN_PINS = 3
"""`_solve_unique_impl` stops looking for pinned names after this many it cannot decide."""

_RANK = "rank>="
_DIVIDES = "%"

TriResult = Literal["sat", "unsat", "unknown"]
Stated = tuple[tuple[str, str, "Dim"], ...]
Equation = tuple["Dim | int", "Dim | int"]
Constraint = tuple[str, "Dim | int", "Dim | int"]

_P = ParamSpec("_P")
_R = TypeVar("_R")


class _TooLong(Exception):
    """An integer is too long for Z3, which leaves the question undecided."""


def _or_undecided(answer: Any) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Answer `answer` where an integer is too long for Z3."""

    def wrap(query: Callable[_P, _R]) -> Callable[_P, _R]:
        undecided: _R = answer

        @wraps(query)
        def asked(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            try:
                return query(*args, **kwargs)
            except _TooLong:
                return undecided

        return asked

    return wrap


def _z3() -> tuple[Any, Any]:
    """Return `(z3_module, new_context)`, loading `z3` lazily."""
    import z3

    return z3, z3.Context()


@lru_cache(maxsize=1)
def _known_params() -> frozenset[str]:
    """The names of the SMT core's parameters in the installed Z3: older versions lack some."""
    z3, ctx = _z3()
    found = z3.SimpleSolver(ctx=ctx).param_descrs()
    return frozenset(found.get_name(i).removeprefix("smt.") for i in range(found.size()))


def _fact_key(fact: tuple[str, str, Dim]) -> tuple[object, ...]:
    who, relation, bound = fact
    if isinstance(bound, int):
        return (who, relation, 0, bound)
    if isinstance(bound, PolyForm):
        return (who, relation, 1, forms._poly_key(bound))
    return (who, relation, 2)


@lru_cache(maxsize=2048)
def _canonical(stated: Stated) -> Stated:
    """The facts Z3 reads, each once and sorted: equal `Facts` ask the same question."""
    return tuple(sorted({fact for fact in stated if fact[1] != _RANK}, key=_fact_key))


def _is_any(value: object) -> bool:
    """Whether `value` is an `AnyDim` without importing `dims` at module load."""
    return not isinstance(value, (int, PolyForm))


class _Env:
    """Maps named size variables and fresh `ANY` slots to Z3 integer expressions."""

    __slots__ = ("z3", "ctx", "vars", "anys", "dropped")

    def __init__(self, z3: Any, ctx: Any) -> None:
        self.z3 = z3
        self.ctx = ctx
        self.vars: dict[str, Any] = {}
        self.anys: list[Any] = []
        self.dropped = False

    def int(self, value: int) -> Any:
        if value.bit_length() > _MAX_BITS:
            raise _TooLong
        return self.z3.IntVal(value, ctx=self.ctx)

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


def _new_solver(z3: Any, ctx: Any, rlimit: int, params: Mapping[str, bool] = _BASE) -> Any:
    solver = z3.SimpleSolver(ctx=ctx)
    solver.set("rlimit", rlimit)
    for name, value in params.items():
        if name.removeprefix("smt.") in _known_params():
            solver.set(name, value)
    return solver


def _decide(env: _Env, asserted: Sequence[Any], rlimit: int) -> tuple[TriResult, Any]:
    """Whether `asserted` has a solution, and a model where it has one, over the non-negative `env` variables."""
    for changed, times in _PASSES:
        solver = _new_solver(env.z3, env.ctx, rlimit * times, {**_BASE, **changed})
        solver.add(env.nonneg())
        solver.add(asserted)
        verdict = _check(solver, env.z3)
        if verdict == "unsat":
            return "unsat", None
        if verdict == "sat":
            # A fact left out could still refuse the model.
            return ("unknown", None) if env.dropped else ("sat", solver.model())
    return "unknown", None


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
        return env.int(expr)
    if _is_any(expr):
        return env.fresh_any()
    assert isinstance(expr, PolyForm)
    if not expr.terms:
        return env.z3.IntVal(0, ctx=env.ctx)
    summands: list[Any] = []
    for mono, coeff in expr.terms:
        if not mono:
            summands.append(env.int(coeff))
            continue
        factors: list[Any] = []
        if coeff != 1:
            factors.append(env.int(coeff))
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
    """Translate `Facts._stated` entries into Z3 constraints, skipping `rank>=`.

    A fact with an integer too long for Z3 is left out: what the others prove still holds.
    """
    out: list[Any] = []
    for fact in stated:
        try:
            out.extend(_fact_to_z3(fact, env))
        except _TooLong:
            env.dropped = True
    return out


def _fact_to_z3(fact: tuple[str, str, Dim], env: _Env) -> list[Any]:
    who, relation, bound = fact
    if relation == _RANK or (_is_any(bound) and relation in ("<=", "==")):
        return []
    var = env.var(who)
    value = to_z3(bound, env)
    if relation == _DIVIDES:
        return [var % value == 0]
    if relation == ">=":
        return [var >= value]
    if relation == "!=":
        return [var != value]
    if relation == "<=":
        return [var <= value]
    return [var == value] if relation == "==" else []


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
        rest = size % env.int(divisor)
        return (rest != 0) if negated else (rest == 0)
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
    try:
        return int(model.eval(expr, model_completion=True).as_long())
    except ValueError:
        raise _TooLong from None


def _collect_names(value: Dim | int, out: set[str]) -> None:
    if isinstance(value, PolyForm):
        out.update(forms.names(value))


@lru_cache(maxsize=2048)
def _check_stated_sat_cached(stated: Stated, rlimit: int) -> bool | None:
    env = _Env(*_z3())
    verdict, _ = _decide(env, stated_to_z3(stated, env), rlimit)
    return None if verdict == "unknown" else verdict == "sat"


def check_stated_sat(stated: Stated, *, rlimit: int = DEFAULT_RLIMIT) -> bool | None:
    """Return True if `stated` is satisfiable, False if unsatisfiable, None if unknown."""
    return _check_stated_sat_cached(_canonical(stated), rlimit)


@_or_undecided(("unknown", ()))
def _solve_unique_impl(
    stated: Stated,
    equations: tuple[Equation, ...],
    names: tuple[str, ...],
    rlimit: int,
) -> tuple[TriResult, tuple[tuple[str, int], ...]]:
    env = _Env(*_z3())
    for name in names:
        env.var(name)
    constraints = stated_to_z3(stated, env)
    asserted = constraints + [to_z3(lhs, env) == to_z3(rhs, env) for lhs, rhs in equations]
    verdict, model = _decide(env, asserted, rlimit)
    if verdict == "unknown" and stated and equations:
        if _solve_unique_cached(equations, (), (), rlimit)[0] == "unsat":
            return "unsat", ()
    if verdict != "sat":
        return verdict, ()
    first = {name: _eval_int(model, env.var(name)) for name in names}
    remaining = list(names)
    pinned: list[tuple[str, int]] = []
    undecided = 0
    while remaining and undecided < _MAX_OPEN_PINS:
        name = remaining.pop(0)
        other, model = _decide(env, [*asserted, env.var(name) != env.int(first[name])], rlimit)
        if other == "unsat":
            pinned.append((name, first[name]))
        elif other == "sat":
            remaining = [n for n in remaining if _eval_int(model, env.var(n)) == first[n]]
        else:
            undecided += 1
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
    verdict, pairs = _unique_from_stated_cached(_canonical(stated), sorted_names, rlimit)
    return verdict, dict(pairs)


def _difference(left: Dim | int, right: Dim | int) -> PolyForm | None:
    """`left - right`, None where a side is `ANY`."""
    a = forms.const(left) if isinstance(left, int) else left
    b = forms.const(right) if isinstance(right, int) else right
    return forms.sub(a, b) if isinstance(a, PolyForm) and isinstance(b, PolyForm) else None


def _never_negative_quadratic(form: PolyForm) -> bool:
    """Whether a floor-free quadratic is a sum of squares, so never negative: `n*n + m*m - 2*n*m`.

    Exact, by elimination in the symmetric matrix of the form: every pivot is
    positive, or zero with a row of zeros.
    """
    if has_floor(form) or any(len(mono) > 2 for mono, _ in form.terms):
        return False
    index: dict[object, int] = {None: 0, **{name: i for i, name in enumerate(forms.names(form), 1)}}
    if len(index) > 9:
        return False
    rows = [[Fraction(0)] * len(index) for _ in index]
    for mono, coeff in form.terms:
        i, j = (index[atom] for atom in (*mono, None, None)[:2])
        rows[i][j] += Fraction(coeff, 2)
        rows[j][i] += Fraction(coeff, 2)
    # Names first, the constant last: a linear term alone then fails at its zero pivot.
    while rows:
        *rows, last = rows
        pivot = last[-1]
        if pivot < 0 or (pivot == 0 and any(last)):
            return False
        rows = [
            [x - row[-1] * y / pivot if pivot else x for x, y in zip(row[:-1], last[:-1], strict=True)] for row in rows
        ]
    return True


def _proved_by_squares(left: Dim | int, op: str, right: Dim | int) -> bool:
    """Whether a sum of squares proves `left op right`: Z3 leaves many of these open."""
    diff = _difference(left, right)
    if diff is None or not is_nonlinear(diff):
        return False
    below = forms.neg(diff)
    one = forms.const(1)
    if op == ">=":
        return _never_negative_quadratic(diff)
    if op == "<=":
        return _never_negative_quadratic(below)
    return (op in (">", "!=") and _never_negative_quadratic(forms.sub(diff, one))) or (
        op in ("<", "!=") and _never_negative_quadratic(forms.sub(below, one))
    )


def _unequal_by_factor(stated: Stated, left: Dim | int, right: Dim | int, rlimit: int) -> bool:
    """Whether a stated `a != b` proves `left != right`: `n*n - m*m` is `(n - m)*(n + m)`, not 0 where `n != m`."""
    diff = _difference(left, right)
    if diff is None or not is_nonlinear(diff):
        return False
    for who, relation, bound in stated:
        if relation == "!=":
            apart = _difference(forms.atom(who), bound)
            rest = forms.exact_div(diff, apart) if apart is not None else None
            if rest is not None and _prove_poly_cached(stated, rest, "!=", 0, rlimit) is True:
                return True
    return False


@lru_cache(maxsize=4096)
@_or_undecided(None)
def _prove_poly_cached(
    stated: Stated, expr: Dim | int, op: str, rhs: Dim | int, rlimit: int
) -> bool | None:
    if _proved_by_squares(expr, op, rhs):
        return True
    env = _Env(*_z3())
    constraints = stated_to_z3(stated, env)
    left = to_z3(expr, env)
    right = to_z3(rhs, env)
    if op == "==":
        negated = left != right
    elif op == "!=":
        negated = left == right
    elif op == ">=":
        negated = left < right
    elif op == "<=":
        negated = left > right
    elif op == ">":
        negated = left <= right
    elif op == "<":
        negated = left >= right
    else:
        raise ValueError(f"unsupported operator: {op!r}")
    verdict, _ = _decide(env, [*constraints, negated], rlimit)
    if verdict == "unknown":
        if stated and _prove_poly_cached((), expr, op, rhs, rlimit) is True:
            return True
        return True if op == "!=" and _unequal_by_factor(stated, expr, rhs, rlimit) else None
    return verdict == "unsat"


def prove_poly(
    stated: Stated, expr: Dim | int, op: str, rhs: Dim | int = 0, *, rlimit: int = DEFAULT_RLIMIT
) -> bool | None:
    """Prove `expr op rhs` under `stated`.

    Returns True when it holds for all assignments, False when a
    counterexample exists, and None when Z3 returns `unknown`.
    """
    return _prove_poly_cached(_canonical(stated), expr, op, rhs, rlimit)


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
@_or_undecided(None)
def _prove_divides_cached(
    stated: Stated, expr: Dim | int, divisor: int, rlimit: int
) -> bool | None:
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
    env = _Env(*_z3())
    constraints = stated_to_z3(stated, env)
    rest = to_z3(expr, env) % env.int(divisor)
    never_fails, _ = _decide(env, [*constraints, rest != 0], rlimit)
    if never_fails == "unsat":
        return True
    never_holds, _ = _decide(env, [*constraints, rest == 0], rlimit)
    if never_holds == "unsat":
        return False
    if stated and "unknown" in (never_fails, never_holds):
        return _prove_divides_cached((), expr, divisor, rlimit)
    return None


def prove_divides(
    stated: Stated, expr: Dim | int, divisor: int, *, rlimit: int = DEFAULT_RLIMIT
) -> bool | None:
    """Return True if `divisor` always divides `expr`, False if never, None otherwise."""
    return _prove_divides_cached(_canonical(stated), expr, divisor, rlimit)


@lru_cache(maxsize=2048)
@_or_undecided(None)
def _prove_condition_cached(stated: Stated, cond: Condition, rlimit: int) -> bool | None:
    env = _Env(*_z3())
    constraints = stated_to_z3(stated, env)
    holds = condition_to_z3(cond, env)
    always, _ = _decide(env, [*constraints, env.z3.Not(holds)], rlimit)
    if always == "unsat":
        return True
    never, _ = _decide(env, [*constraints, holds], rlimit)
    if never == "unsat":
        return False
    if stated and "unknown" in (always, never):
        return _prove_condition_cached((), cond, rlimit)
    return None


def prove_condition(stated: Stated, cond: Condition, *, rlimit: int = DEFAULT_RLIMIT) -> bool | None:
    """Return True if `cond` always holds under `stated`, False if never, None otherwise."""
    return _prove_condition_cached(_canonical(stated), cond, rlimit)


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
    verdict, pairs = _solve_unique_cached(tuple(equations), sorted_names, _canonical(stated), rlimit)
    return verdict, dict(pairs)


@lru_cache(maxsize=4096)
@_or_undecided(False)
def _joint_unsat_cached(
    constraints: tuple[Constraint, ...],
    sizes: tuple[Dim | int, ...],
    stated: Stated,
    assume_large: bool,
    fixed_low_names: frozenset[str],
    rlimit: int,
) -> bool:
    if not constraints:
        return False
    env = _Env(*_z3())
    z3 = env.z3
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
    asserted = [*stated_exprs, *size_exprs]
    if assume_large:
        large_exprs = [env.var(name) >= 2 for name in sorted(free_names) if name not in fixed_low_names]
        if large_exprs:
            asserted += large_exprs
            # Ensure the `>= 2` heuristic itself agrees with `stated` and `sizes` before rejecting `likely`.
            if _decide(env, asserted, rlimit)[0] != "sat":
                return False
    verdict, _ = _decide(env, [*asserted, *constraint_exprs], rlimit)
    if verdict == "unsat":
        return True
    if verdict == "unknown" and stated:
        return _joint_unsat_cached(constraints, sizes, (), assume_large, fixed_low_names, rlimit)
    return False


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
    sizes = tuple(dict.fromkeys(sizes))
    return _joint_unsat_cached(constraints, sizes, _canonical(stated), assume_large, fixed_low_names, rlimit)


@_or_undecided(None)
def find_model(
    stated: Stated,
    extra_eq: Sequence[Equation] = (),
    *,
    rlimit: int = DEFAULT_RLIMIT,
) -> dict[str, int] | None:
    """Return one satisfying assignment for `stated` and `extra_eq`, or None."""
    env = _Env(*_z3())
    asserted = stated_to_z3(_canonical(stated), env)
    asserted += [to_z3(lhs, env) == to_z3(rhs, env) for lhs, rhs in extra_eq]
    verdict, model = _decide(env, asserted, rlimit)
    if verdict != "sat":
        return None
    return {name: _eval_int(model, var) for name, var in sorted(env.vars.items())}
