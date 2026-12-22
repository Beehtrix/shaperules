"""Bounded linear Diophantine helpers for `shaperules.layout`.

Provides exact pure-Python solvers for 1D bounded linear Diophantine
equations (extended Euclidean algorithm plus parameter interval
intersection), exact 2D GCD target injectivity/self-collision checks,
axis normalization and coalescing, and modular block decomposition for
symbolic strides.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import gcd
from typing import Literal

from . import cases
from ._context import ACTIVE
from .dims import (
    AnyDim,
    Dim,
    Sizes,
    add,
    at_least,
    at_most,
    equal,
    exact_div,
    floordiv,
    mul,
    neg,
    never_negative,
    never_positive,
    sub,
    unequal,
)
from .facts import Facts
from .forms import PolyForm

Stride = Dim | int
OverlapAxis = tuple[Dim, Stride]
InPlaceAxis = tuple[Dim, Stride, Stride]

MAX_DIOPHANTINE_AXES = 8
"""Most active axes combined across both layouts for the Layer 2 QF_LIA fallback."""

_EMPTY_FACTS = Facts()


@dataclass(frozen=True, slots=True)
class Diophantine1D:
    """Result of solving a bounded 1D linear Diophantine equation.

    Attributes:
        verdict: `True` when a solution exists for every valid assignment,
            `False` when no solution exists for any valid assignment, or
            `None` when undecided.
        witness: Optional `(i, j)` candidate or proven witness indices.
    """

    verdict: bool | None
    witness: tuple[Stride, Stride] | None = None


def extgcd(a: int, b: int) -> tuple[int, int, int]:
    """Return `(g, x, y)` with `g = gcd(|a|, |b|) > 0` and `a * x + b * y == g`."""
    if a == 0 and b == 0:
        raise ValueError("extgcd requires at least one nonzero integer")
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def _active_facts(facts: Facts | None) -> Facts | None:
    return facts if facts is not None else ACTIVE.get()


def _divides_stride(value: Stride, divisor: int, facts: Facts | None) -> bool | None:
    """Whether `divisor > 0` divides `value` at every assignment (True), none (False), or neither."""
    if divisor == 1:
        return True
    if isinstance(value, AnyDim):
        return None
    if isinstance(value, int):
        return value % divisor == 0
    return cases._divides(value, divisor, facts if facts is not None else _EMPTY_FACTS)


def _signed_floordiv(value: Stride, divisor: int) -> Stride:
    """Floor-divide a signed `Dim | int` by a positive integer `divisor > 0`."""
    if divisor <= 0:
        raise ValueError(f"divisor must be positive: {divisor}")
    if isinstance(value, AnyDim):
        return value
    if isinstance(value, int):
        return value // divisor
    return floordiv(value, divisor)


def _signed_ceildiv(value: Stride, divisor: int) -> Stride:
    """Ceil-divide a signed `Dim | int` by a positive integer `divisor > 0`."""
    return _signed_floordiv(add(value, divisor - 1), divisor)


def _interval_for_linear(
    base: Stride, step: int, length: Dim
) -> tuple[Stride, Stride]:
    """Return `(low, high)` bounds on integer `t` for `0 <= base + step * t <= length - 1`."""
    hi_index = add(length, -1)
    if step > 0:
        return _signed_ceildiv(neg(base), step), _signed_floordiv(sub(hi_index, base), step)
    k = -step
    return _signed_ceildiv(sub(base, hi_index), k), _signed_floordiv(base, k)


def _solve_zero_stride(
    d_a: Dim,
    s_a: int,
    o_a: Stride,
    d_b: Dim,
    s_b: int,
    o_b: Stride,
    order: Literal["any", "lt"],
    active: Facts | None,
) -> Diophantine1D:
    if s_a == 0 and s_b == 0:
        if unequal(o_a, o_b, active):
            return Diophantine1D(False)
        if equal(o_a, o_b, active):
            if order == "any":
                if at_least(d_a, 1, active) and at_least(d_b, 1, active):
                    return Diophantine1D(True, (0, 0))
                return Diophantine1D(None, (0, 0))
            if at_most(d_b, 1, active):
                return Diophantine1D(False)
            if at_least(d_a, 1, active) and at_least(d_b, 2, active):
                return Diophantine1D(True, (0, 1))
            return Diophantine1D(None, (0, 1))
        return Diophantine1D(None)

    if s_a == 0:
        rhs = sub(o_a, o_b)
        div = _divides_stride(rhs, abs(s_b), active)
        if div is False:
            return Diophantine1D(False)
        if div is None:
            return Diophantine1D(None)
        j = _signed_floordiv(rhs, s_b) if s_b > 0 else _signed_floordiv(neg(rhs), -s_b)
        if isinstance(j, AnyDim):
            return Diophantine1D(None)
        min_j = 1 if order == "lt" else 0
        if at_most(j, min_j - 1, active) or never_negative(sub(j, d_b), active):
            return Diophantine1D(False)
        if at_least(d_a, 1, active) and never_negative(add(j, -min_j), active) and never_negative(
            add(sub(d_b, j), -1), active
        ):
            return Diophantine1D(True, (0, j))
        return Diophantine1D(None, (0, j))

    # s_a != 0 and s_b == 0
    rhs = sub(o_b, o_a)
    div = _divides_stride(rhs, abs(s_a), active)
    if div is False:
        return Diophantine1D(False)
    if div is None:
        return Diophantine1D(None)
    i = _signed_floordiv(rhs, s_a) if s_a > 0 else _signed_floordiv(neg(rhs), -s_a)
    if isinstance(i, AnyDim):
        return Diophantine1D(None)
    if never_positive(add(i, 1), active) or never_negative(sub(i, d_a), active):
        return Diophantine1D(False)
    if order == "any":
        if at_least(d_b, 1, active) and never_negative(i, active) and never_negative(add(sub(d_a, i), -1), active):
            return Diophantine1D(True, (i, 0))
        return Diophantine1D(None, (i, 0))
    if never_negative(add(sub(i, d_b), 1), active):
        return Diophantine1D(False)
    witness_j = add(i, 1)
    if (
        never_negative(i, active)
        and never_negative(add(sub(d_a, i), -1), active)
        and never_negative(add(sub(d_b, i), -2), active)
    ):
        return Diophantine1D(True, (i, witness_j))
    return Diophantine1D(None, (i, witness_j))


def solve_1d(
    d_a: Dim,
    s_a: int,
    o_a: Stride,
    d_b: Dim,
    s_b: int,
    o_b: Stride,
    *,
    order: Literal["any", "lt"] = "any",
    facts: Facts | None = None,
) -> Diophantine1D:
    """Solve `s_a * i - s_b * j == o_b - o_a` on `0 <= i < d_a`, `0 <= j < d_b`.

    When `order="lt"`, also requires `i < j` (read-after-write hazard check).
    """
    active = _active_facts(facts)
    if (
        isinstance(d_a, AnyDim)
        or isinstance(o_a, AnyDim)
        or isinstance(d_b, AnyDim)
        or isinstance(o_b, AnyDim)
    ):
        return Diophantine1D(None)
    if at_most(d_a, 0, active) or at_most(d_b, 0, active):
        return Diophantine1D(False)
    if s_a == 0 or s_b == 0:
        return _solve_zero_stride(d_a, s_a, o_a, d_b, s_b, o_b, order, active)

    g, u, v = extgcd(s_a, -s_b)
    delta = sub(o_b, o_a)
    if isinstance(delta, AnyDim):
        return Diophantine1D(None)
    if g > 1:
        div = _divides_stride(delta, g, active)
        if div is False:
            return Diophantine1D(False)
        if div is None:
            return Diophantine1D(None)
        q = _signed_floordiv(delta, g)
    else:
        q = delta

    alpha = s_b // g
    beta = s_a // g
    i0 = mul(u, q)
    j0 = mul(v, q)
    if isinstance(i0, AnyDim) or isinstance(j0, AnyDim):
        return Diophantine1D(None)
    if isinstance(i0, int) and isinstance(j0, int):
        shift = ((i0 % abs(alpha)) - i0) // alpha
        i0 += alpha * shift
        j0 += beta * shift

    lo_a, hi_a = _interval_for_linear(i0, alpha, d_a)
    lo_b, hi_b = _interval_for_linear(j0, beta, d_b)
    lows: list[Stride] = [lo_a, lo_b]
    highs: list[Stride] = [hi_a, hi_b]

    order_ok = True
    if order == "lt":
        c = alpha - beta
        rhs = add(sub(j0, i0), -1)
        if c == 0:
            if at_most(rhs, -1, active):
                return Diophantine1D(False)
            order_ok = never_negative(rhs, active)
        elif c > 0:
            highs.append(_signed_floordiv(rhs, c))
        else:
            lows.append(_signed_ceildiv(neg(rhs), -c))

    if any(isinstance(b, AnyDim) for b in lows) or any(isinstance(b, AnyDim) for b in highs):
        return Diophantine1D(None)

    for lo in lows:
        for hi in highs:
            if never_negative(add(sub(lo, hi), -1), active):
                return Diophantine1D(False)

    witness: tuple[Stride, Stride] | None = None
    int_lows = [lo for lo in lows if isinstance(lo, int)]
    if len(int_lows) == len(lows):
        t_star = max(int_lows)
        cand_i = add(i0, alpha * t_star)
        cand_j = add(j0, beta * t_star)
        if not isinstance(cand_i, AnyDim) and not isinstance(cand_j, AnyDim):
            witness = (cand_i, cand_j)

    if order_ok and all(
        never_negative(sub(hi, lo), active)
        for lo in lows
        for hi in highs
    ):
        return Diophantine1D(True, witness)
    return Diophantine1D(None, witness)


def normalize_overlap_axes(
    shape: Sizes,
    strides: tuple[Stride, ...],
    *,
    facts: Facts | None = None,
) -> tuple[list[OverlapAxis], bool]:
    """Drop length-<=1 and stride-0 axes and coalesce any pair of contiguous axes.

    Returns `(axes, all_dropped_nonempty)` where `all_dropped_nonempty` is `True`
    only if every dropped axis is proven to have length at least 1.
    """
    active = _active_facts(facts)
    axes: list[OverlapAxis] = []
    all_nonempty = True
    for d, s in zip(shape, strides, strict=True):
        if at_most(d, 1, active):
            if not equal(d, 1, active):
                all_nonempty = False
            continue
        if equal(s, 0, active):
            if not at_least(d, 1, active):
                all_nonempty = False
            continue
        axes.append((d, s))

    changed = True
    while changed and len(axes) > 1:
        changed = False
        for i in range(len(axes)):
            d1, s1 = axes[i]
            if isinstance(d1, AnyDim) or isinstance(s1, AnyDim):
                continue
            for j in range(len(axes)):
                if i == j:
                    continue
                d2, s2 = axes[j]
                if isinstance(d2, AnyDim) or isinstance(s2, AnyDim):
                    continue
                if equal(s1, mul(d2, s2), active):
                    merged_d = mul(d1, d2)
                    if not isinstance(merged_d, AnyDim):
                        axes[i] = (merged_d, s2)
                        axes.pop(j)
                        changed = True
                        break
            if changed:
                break
    return axes, all_nonempty


def normalize_in_place_axes(
    shape: Sizes,
    strides_t: tuple[Stride, ...],
    strides_r: tuple[Stride, ...],
    *,
    facts: Facts | None = None,
) -> tuple[list[InPlaceAxis], bool]:
    """Drop length-<=1 axes and coalesce adjacent C-order axes sharing both strides.

    Never drops a stride-0 target axis unless its length is at most 1, because
    distinct steps along a stride-0 target axis can write the same element from
    different operand reads.
    """
    active = _active_facts(facts)
    axes: list[InPlaceAxis] = []
    all_nonempty = True
    for d, st, sr in zip(shape, strides_t, strides_r, strict=True):
        if at_most(d, 1, active):
            if not equal(d, 1, active):
                all_nonempty = False
            continue
        axes.append((d, st, sr))

    k = len(axes) - 2
    while k >= 0:
        d1, t1, r1 = axes[k]
        d2, t2, r2 = axes[k + 1]
        if (
            not isinstance(d1, AnyDim)
            and not isinstance(d2, AnyDim)
            and equal(t1, mul(d2, t2), active)
            and equal(r1, mul(d2, r2), active)
        ):
            merged_d = mul(d1, d2)
            if not isinstance(merged_d, AnyDim):
                axes[k] = (merged_d, t2, r2)
                axes.pop(k + 1)
                if k >= len(axes) - 1:
                    k -= 1
                continue
        k -= 1
    return axes, all_nonempty


def is_2d_injective(
    d0: Dim,
    s0: int,
    d1: Dim,
    s1: int,
    *,
    facts: Facts | None = None,
) -> bool:
    """Whether a 2D layout with nonzero integer strides `(s0, s1)` holds each element once."""
    if s0 == 0 or s1 == 0:
        return False
    active = _active_facts(facts)
    g = gcd(abs(s0), abs(s1))
    p0 = abs(s1) // g
    p1 = abs(s0) // g
    return never_negative(sub(p0, d0), active) or never_negative(sub(p1, d1), active)


def self_collision_2d(s0: int, s1: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """Minimal distinct index pair `((i0, i1), (j0, j1))` where `s0*i0 + s1*i1 == s0*j0 + s1*j1`."""
    g = gcd(abs(s0), abs(s1))
    p0 = abs(s1) // g
    p1 = abs(s0) // g
    if (s0 > 0) == (s1 > 0):
        return (0, p1), (p0, 0)
    return (0, 0), (p0, p1)


def _axes_span(axes: Sequence[OverlapAxis], offset: Stride, active: Facts | None) -> tuple[Stride, Stride] | None:
    low = high = offset
    if isinstance(offset, AnyDim):
        return None
    for d, s in axes:
        if isinstance(d, AnyDim) or isinstance(s, AnyDim):
            return None
        if s == 0 or at_most(d, 1, active):
            continue
        reach = mul(add(d, -1), s)
        if never_negative(s, active):
            high = add(high, reach)
        elif never_positive(s, active):
            low = add(low, reach)
        else:
            return None
        if isinstance(low, AnyDim) or isinstance(high, AnyDim):
            return None
    return low, high


def _unit_candidates(strides: Sequence[Stride], active: Facts | None) -> list[Stride]:
    sym_units: list[Stride] = []
    int_units: list[Stride] = []
    seen: set[Stride] = set()

    def push(unit: Stride, symbolic: bool) -> None:
        if isinstance(unit, AnyDim) or unit == 0 or unit == 1 or unit in seen:
            return
        if not never_negative(add(unit, -1), active):
            return
        seen.add(unit)
        if symbolic:
            sym_units.append(unit)
        else:
            int_units.append(unit)

    for s in strides:
        if isinstance(s, AnyDim) or s == 0:
            continue
        if isinstance(s, int):
            push(abs(s), False)
            continue
        abs_s: Stride | None = (
            s if never_negative(add(s, -1), active)
            else neg(s) if never_positive(add(s, 1), active)
            else None
        )
        if abs_s is None or isinstance(abs_s, AnyDim):
            continue
        if isinstance(abs_s, PolyForm):
            content = 0
            for _, c in abs_s.terms:
                content = gcd(content, abs(c))
            if content > 1:
                prim = PolyForm(tuple((m, c // content) for m, c in abs_s.terms))
                push(prim, True)
        push(abs_s, True)
    return sym_units + int_units


def _split_delta(
    delta: Stride,
    unit: Stride,
    quotient_fn: Callable[[Stride, Stride], Stride],
) -> list[tuple[Stride, Stride]]:
    if isinstance(delta, AnyDim) or isinstance(unit, AnyDim):
        return []
    q = quotient_fn(delta, unit)
    if isinstance(q, AnyDim):
        return []
    r = sub(delta, mul(q, unit))
    out: list[tuple[Stride, Stride]] = []
    seen: set[tuple[Stride, Stride]] = set()
    for dq in (0, 1, -1):
        cq = add(q, dq) if dq else q
        cr = sub(r, mul(dq, unit)) if dq else r
        if isinstance(cq, AnyDim) or isinstance(cr, AnyDim):
            continue
        pair = (cq, cr)
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def _inner_nonwrapping(
    span_a: tuple[Stride, Stride],
    span_b: tuple[Stride, Stride],
    unit: Stride,
    active: Facts | None,
) -> bool:
    limit_ab = add(sub(unit, sub(span_a[1], span_b[0])), -1)
    limit_ba = add(sub(unit, sub(span_b[1], span_a[0])), -1)
    return never_negative(limit_ab, active) and never_negative(limit_ba, active)


def block_decompose_overlap(
    axes_a: Sequence[OverlapAxis],
    axes_b: Sequence[OverlapAxis],
    delta: Stride,
    quotient_fn: Callable[[Stride, Stride], Stride],
    *,
    facts: Facts | None = None,
) -> tuple[
    tuple[list[OverlapAxis], list[OverlapAxis], Stride],
    tuple[list[OverlapAxis], list[OverlapAxis], Stride],
] | None:
    """Split two layouts into decoupled `(outer, inner)` overlap subproblems along a stride unit."""
    active = _active_facts(facts)
    all_strides = [s for _, s in axes_a] + [s for _, s in axes_b]
    for unit in _unit_candidates(all_strides, active):
        out_a: list[OverlapAxis] = []
        in_a: list[OverlapAxis] = []
        for d, s in axes_a:
            q = None if isinstance(s, AnyDim) or isinstance(unit, AnyDim) else exact_div(s, unit)
            if q is not None:
                out_a.append((d, q))
            else:
                in_a.append((d, s))
        out_b: list[OverlapAxis] = []
        in_b: list[OverlapAxis] = []
        for d, s in axes_b:
            q = None if isinstance(s, AnyDim) or isinstance(unit, AnyDim) else exact_div(s, unit)
            if q is not None:
                out_b.append((d, q))
            else:
                in_b.append((d, s))
        if not (out_a or out_b) or not (in_a or in_b):
            continue
        span_a = _axes_span(in_a, 0, active)
        if span_a is None:
            continue
        for q_d, r_d in _split_delta(delta, unit, quotient_fn):
            span_b = _axes_span(in_b, r_d, active)
            if span_b is None:
                continue
            if _inner_nonwrapping(span_a, span_b, unit, active):
                return (out_a, out_b, q_d), (in_a, in_b, r_d)
    return None


def block_decompose_in_place(
    axes: Sequence[InPlaceAxis],
    delta: Stride,
    quotient_fn: Callable[[Stride, Stride], Stride],
    *,
    facts: Facts | None = None,
) -> tuple[list[InPlaceAxis], Stride, list[InPlaceAxis], Stride, bool] | None:
    """Split a C-order `in_place` problem into `(outer, q_d, inner, r_d, target_nonwrapping)`."""
    active = _active_facts(facts)
    if len(axes) < 2:
        return None
    for p in range(len(axes) - 1, 0, -1):
        outer = axes[:p]
        inner = list(axes[p:])
        outer_strides = [s for _, st, sr in outer for s in (st, sr) if s != 0]
        if not outer_strides:
            continue
        span_t = _axes_span([(d, st) for d, st, _ in inner], 0, active)
        if span_t is None:
            continue
        for unit in _unit_candidates(outer_strides, active):
            if isinstance(unit, AnyDim):
                continue
            scaled: list[InPlaceAxis] = []
            ok = True
            for d, st, sr in outer:
                qt: Stride | None = 0 if st == 0 else (None if isinstance(st, AnyDim) else exact_div(st, unit))
                qr: Stride | None = 0 if sr == 0 else (None if isinstance(sr, AnyDim) else exact_div(sr, unit))
                if qt is None or qr is None:
                    ok = False
                    break
                scaled.append((d, qt, qr))
            if not ok:
                continue
            target_nonwrapping = never_negative(add(sub(unit, sub(span_t[1], span_t[0])), -1), active)
            for q_d, r_d in _split_delta(delta, unit, quotient_fn):
                span_r = _axes_span([(d, sr) for d, _, sr in inner], r_d, active)
                if span_r is None:
                    continue
                if _inner_nonwrapping(span_t, span_r, unit, active):
                    return scaled, q_d, inner, r_d, target_nonwrapping
    return None
