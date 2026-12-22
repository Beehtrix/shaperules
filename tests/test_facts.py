"""Facts about names: what they let the rules prove, held against NumPy.

The property tests draw facts with the shapes. A rule given the facts is
checked for every assignment of small sizes that satisfies them, and a
`Known` or `Refused` it gives without facts stays the same with them.
"""
from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Refused, Unknown
from shaperules.dims import sub

from .oracle import NAMES, SIZES, check, empty, formulas, integers, seen, shapes, xp
from .test_shape_rules import (
    RUNS,
    axis_arguments,
    counts,
    keys,
    kths,
    pad_widths,
    partition_axes,
    reps,
    reshape_targets,
    tensordot_axes,
)


@st.composite
def facts(draw: st.DrawFn) -> sr.Facts:
    """Facts about the names the shapes use: bounds, `name <= other`, `name != c/other`, divisors and equalities."""
    out = sr.Facts()
    for name in NAMES:
        kind = draw(
            st.sampled_from(
                [
                    "none",
                    "none",
                    "low",
                    "low",
                    "high",
                    "both",
                    "within",
                    "fixed",
                    "same",
                    "neq",
                    "neq_name",
                    "div",
                    "formula",
                ]
            )
        )
        try:
            if kind == "fixed":
                out = out.equal(name, draw(st.integers(0, 2)))
            if kind == "same":
                out = out.equal(name, draw(st.sampled_from([n for n in NAMES if n != name])))
            if kind in ("low", "both"):
                out = out.at_least(name, draw(st.sampled_from([1, 1, 2, 3])))
            if kind in ("high", "both"):
                out = out.at_most(name, draw(st.integers(0, 3)))
            if kind == "within":
                other = draw(st.sampled_from([n for n in NAMES if n != name]))
                shift = draw(st.sampled_from(["", "", "-1", "+1", "*2"]))
                out = out.at_most(name, f"{other}{shift}")
            if kind == "neq":
                out = out.not_equal(name, draw(st.integers(0, 3)))
            if kind == "neq_name":
                out = out.not_equal(name, draw(st.sampled_from([n for n in NAMES if n != name])))
            if kind == "div":
                out = out.multiple_of(name, draw(st.sampled_from([2, 3, 4])))
            if kind == "formula":
                other = draw(st.sampled_from([n for n in NAMES if n != name]))
                expr = draw(st.sampled_from([f"2*{other}", f"{other}+1", f"{other}-1", f"2*{other}+1"]))
                out = out.equal(name, expr)
        except ValueError:
            assume(False)
    return out


def same_proof(
    plain: sr.Outcome[Any], answer: sr.Outcome[Any], f: sr.Facts, inputs: Sequence[Sequence[str]] = ()
) -> None:
    """Facts add knowledge, so a proof without them stands with them.

    The shape proven may be written otherwise: with `m <= 0`, `m` is 0.
    The rule also knows that each size of `inputs` is at least 0, which
    `dims.equal` does not: with `k <= 1`, an axis `k-1` is 0 (#228). Where
    `dims.equal` cannot prove two sizes equal, they agree wherever the facts
    hold and no size of the inputs is negative.
    """
    if isinstance(plain, Known):
        assert isinstance(answer, Known), (plain, answer)
        assert len(answer.value) == len(plain.value), (plain, answer)
        for a, b in zip(answer.value, plain.value, strict=True):
            assert a is b or sr.dims.equal(a, b, f) or agree(a, b, f, inputs), (plain, answer)
    elif isinstance(plain, Refused):
        assert (
            (isinstance(answer, Refused) and answer.refusal.raises == plain.refusal.raises)
            or vacuous(f, inputs)
        ), (plain, answer)


def vacuous(f: sr.Facts, inputs: Sequence[Sequence[str]]) -> bool:
    """Whether no non-negative assignment satisfies `f` and keeps every input size non-negative."""
    from shaperules import _smt

    sizes: list[Any] = []
    for shape in inputs:
        for d in shape:
            s = sr.dims.dim_or_int(d)
            if isinstance(s, int) and s < 0:
                return True
            if isinstance(s, sr.forms.PolyForm):
                sizes.append(s)
    if not sizes:
        return False
    return _smt.joint_unsat((("meet", sizes[0], sizes[0]),), sizes=tuple(sizes), stated=f._stated)


def _value(size: Any, sizes: dict[str, int]) -> int | None:
    """A size under an assignment of `NAMES`, or None where it is not a formula in them."""
    size = sr.dim(size) if isinstance(size, str) else size
    if isinstance(size, int):
        return size
    if not isinstance(size, sr.forms.PolyForm) or not set(sr.dims.names(size)) <= set(NAMES):
        return None
    return sr.forms.evaluate(size, sizes)


def agree(a: Any, b: Any, f: sr.Facts, inputs: Sequence[Sequence[str]]) -> bool:
    """Whether two sizes are equal wherever the facts hold and no size of the inputs is negative.

    Sizes of the names up to 7, and every assignment with no such sizes counts as agreeing: then the facts and
    the inputs cannot both hold.
    """
    for values in itertools.product(range(8), repeat=len(NAMES)):
        sizes = dict(zip(NAMES, values, strict=True))
        if not f.holds(sizes):
            continue
        given = [_value(d, sizes) for shape in inputs for d in shape]
        if any(value is not None and value < 0 for value in given):
            continue
        x, y = _value(a, sizes), _value(b, sizes)
        if x is None or y is None or x != y:
            return False
    return True


def held(
    rule: Callable[..., sr.Outcome[Any]],
    f: sr.Facts,
    inputs: list[tuple[str, ...]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    likely: bool = True,
) -> sr.Outcome[Any]:
    """Ask the rule with and without the facts, and hold both answers to their claims."""
    answer = rule(facts=f)
    same_proof(rule(), answer, f, inputs)
    check(answer, inputs, numpy_call, likely=likely, facts=f)
    return answer


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=1, max_size=3), facts())
# The facts fix k to 0, so k-1 is the integer -1: it once crashed apart_when_large.
@example([("0", "0", "h1"), ("k-1",)], sr.Facts().at_most("k", 0))
# With m == 0, m-2 is negative (vacuous input); without facts, m-2 >= 0 proves refusal on axis -1.
@example([("m-2", "m"), ("0", "k", "0")], sr.Facts().at_most("m", 0))
def test_broadcast(operands: list[tuple[str, ...]], f: sr.Facts) -> None:
    held(lambda **kw: sr.broadcast(*[seen(s) for s in operands], **kw), f, operands,
         lambda real: np.broadcast_shapes(*real))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_broadcast_to(shape: tuple[str, ...], target: tuple[str, ...], f: sr.Facts) -> None:
    held(lambda **kw: sr.broadcast_to(seen(shape), seen(target), **kw), f, [shape, target],
         lambda real: np.broadcast_to(empty(real[0]), real[1]))


@RUNS
@given(st.sampled_from(NAMES), st.sampled_from([*NAMES, 0, 1, 2, 3]), facts())
def test_broadcast_pair(a: str, b: str | int, f: sr.Facts) -> None:
    answer = sr.broadcast_pair(a, b, facts=f)
    plain = sr.broadcast_pair(a, b)
    if not isinstance(plain, Unknown):
        assert type(answer) is type(plain), (plain, answer)
    for sizes in itertools.product(SIZES, repeat=len(NAMES)):
        values = dict(zip(NAMES, sizes, strict=True))
        if not f.holds(values):
            continue
        x, y = values[a], b if isinstance(b, int) else values[b]
        fits = x == y or 1 in (x, y)
        if isinstance(answer, Known):
            assert fits and sr.dims.substitute(answer.value, values) == (y if x == 1 else x), (a, b, f, values)
        elif isinstance(answer, Refused):
            assert not fits, (a, b, f, values)


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_matmul(a: tuple[str, ...], b: tuple[str, ...], f: sr.Facts) -> None:
    held(lambda **kw: sr.matmul(seen(a), seen(b), **kw), f, [a, b],
         lambda real: np.matmul(empty(real[0]), empty(real[1])))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_dot(a: tuple[str, ...], b: tuple[str, ...], f: sr.Facts) -> None:
    held(lambda **kw: sr.dot(seen(a), seen(b), **kw), f, [a, b],
         lambda real: np.dot(empty(real[0]), empty(real[1])))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_inner(a: tuple[str, ...], b: tuple[str, ...], f: sr.Facts) -> None:
    held(lambda **kw: sr.inner(seen(a), seen(b), **kw), f, [a, b],
         lambda real: np.inner(empty(real[0]), empty(real[1])))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), integers(-4, 3), facts())
# Core (k*m == k+1) holds at k=1, m=2 while batch fails, so both plain and with m>=1 stay Unknown (Issue #150).
@example(("0", "k*m", "0"), ("m+1", "k+1", "0"), 1, sr.Facts().at_least("m", 1))
def test_vecdot(a: tuple[str, ...], b: tuple[str, ...], axis: int, f: sr.Facts) -> None:
    held(lambda **kw: sr.vecdot(seen(a), seen(b), axis, **kw), f, [a, b],
         lambda real: np.vecdot(empty(real[0]), empty(real[1]), axis=axis))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), tensordot_axes, facts())
@example(("0", "k//3+1", "0"), ("3",), 2, sr.Facts())  # k//3 + 1 and 3 meet at k = 7 (#231)
def test_tensordot(a: tuple[str, ...], b: tuple[str, ...], axes: object, f: sr.Facts) -> None:
    plain = sr.tensordot(seen(a), seen(b), axes)  # type: ignore[arg-type]
    if isinstance(plain, Unknown) and "depends on the NumPy version" in plain.reason:
        return
    held(lambda **kw: sr.tensordot(seen(a), seen(b), axes, **kw), f, [a, b],  # type: ignore[arg-type]
         lambda real: np.tensordot(empty(real[0]), empty(real[1]), axes))  # type: ignore[arg-type]


@RUNS
@given(shapes(), axis_arguments, st.booleans(), facts())
def test_reduce_that_needs_elements(shape: tuple[str, ...], axis: Any, keepdims: bool, f: sr.Facts) -> None:
    held(lambda **kw: sr.reduce(seen(shape), axis, keepdims, needs_elements=True, **kw), f, [shape],
         lambda real: np.max(empty(real[0]), axis=axis, keepdims=keepdims))


@RUNS
@given(shapes(max_rank=3), st.one_of(st.none(), st.integers(-3, 3)), facts())
def test_squeeze(shape: tuple[str, ...], axis: int | None, f: sr.Facts) -> None:
    held(lambda **kw: sr.squeeze(seen(shape), axis, **kw), f, [shape],
         lambda real: np.squeeze(empty(real[0]), axis=axis))


@RUNS
@given(shapes(), keys, facts())
# One stretch of sizes, 1 and 2, where the length's formula is 0 at both: the answer is 0, as without facts.
@example(("m+1",), slice(-1, 0, 2), sr.Facts().at_most("m", 1))
# With k <= 1 the axis k-1 is 0, since it is a size: the rule says 0, which dims.equal cannot prove is k-1 (#228).
@example(("k-1",), slice(None), sr.Facts().at_most("k", 1))
@example(("0", "k+1", "n-1", "0"), (slice(None), 0, slice(None)), sr.Facts().at_most("n", 1))
def test_index(shape: tuple[str, ...], key: Any, f: sr.Facts) -> None:
    held(lambda **kw: sr.index(seen(shape), key, **kw), f, [shape], lambda real: empty(real[0])[key], likely=False)


@RUNS
@given(shapes(max_rank=3), reshape_targets(), facts())
def test_reshape(shape: tuple[str, ...], target: tuple[str | int, ...], f: sr.Facts) -> None:
    asked = [-1 if d == -1 else seen([d])[0] for d in target]
    named = [d for d in target if d != -1]

    def numpy_call(real: list[tuple[int, ...]]) -> object:
        rest = iter(real[1])
        return np.reshape(empty(real[0]), tuple(-1 if d == -1 else next(rest) for d in target))

    held(lambda **kw: sr.reshape(seen(shape), asked, **kw), f, [shape, tuple(named)], numpy_call)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=1, max_size=3), st.integers(-3, 3), facts())
# Adding k >= 1 pushed Z3's nonlinear search past rlimit=100_000, losing the refusal without facts (#273).
@example([("k*n+1", "k*m+1", "0"), ("m", "n//2*n", "0")], -1, sr.Facts().at_least("k", 1))
def test_concatenate(operands: list[tuple[str, ...]], axis: int, f: sr.Facts) -> None:
    held(lambda **kw: sr.concatenate([seen(s) for s in operands], axis, **kw), f, operands,
         lambda real: np.concatenate([empty(s) for s in real], axis=axis))


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=1, max_size=3), st.integers(-4, 4), facts())
# Default vs. explicit rlimit split joint_unsat's lru_cache key on Z3 fallback (#276).
@example([("n//2*k", "m*n", "h1"), ("n//2*k", "m*n", "h1"), ("2*m", "k*k+1", "k")], 0, sr.Facts().at_least("n", 1))
def test_stack(operands: list[tuple[str, ...]], axis: int, f: sr.Facts) -> None:
    held(lambda **kw: sr.stack([seen(s) for s in operands], axis, **kw), f, operands,
         lambda real: np.stack([empty(s) for s in real], axis=axis))


@RUNS
@given(
    st.lists(shapes(max_rank=3), min_size=1, max_size=3),
    st.sampled_from(["hstack", "vstack", "column_stack", "dstack"]),
    facts(),
)
def test_the_stacks(operands: list[tuple[str, ...]], name: str, f: sr.Facts) -> None:
    held(lambda **kw: getattr(sr, name)([seen(s) for s in operands], **kw), f, operands,
         lambda real: getattr(np, name)([empty(s) for s in real]))


@RUNS
@given(shapes(min_rank=1, max_rank=3), st.integers(0, 3), st.integers(-1, 0), facts())
def test_diff(shape: tuple[str, ...], n: int, axis: int, f: sr.Facts) -> None:
    held(lambda **kw: sr.diff(seen(shape), n, axis, **kw), f, [shape],
         lambda real: np.diff(empty(real[0]), n=n, axis=axis), likely=False)


@RUNS
@given(shapes(), st.one_of(st.none(), integers(-4, 3)), st.booleans(), facts())
def test_arg_reduce(shape: tuple[str, ...], axis: int | None, keepdims: bool, f: sr.Facts) -> None:
    held(lambda **kw: sr.arg_reduce(seen(shape), axis, keepdims, **kw), f, [shape],
         lambda real: np.argmax(empty(real[0]), axis=axis, keepdims=keepdims))  # type: ignore[call-overload]


@RUNS
@given(shapes(max_rank=3), reps, facts())
@example(  # n == k - 1 made k*n + 1 provably at least 0, not 1, so the refusal without facts was lost (#224)
    ("k*n+1", "k"), (-1, 0), sr.Facts().at_least("k", 1).at_most("k", 2).equal("n", "k-1")
)
# k <= 0 and the axis k-1 cannot both hold: no sizes to compare the answers at (#228).
@example(("0", "k-1", "0"), -1, sr.Facts().at_most("k", 0))
def test_tile(shape: tuple[str, ...], repetitions: object, f: sr.Facts) -> None:
    held(lambda **kw: sr.tile(seen(shape), repetitions, **kw), f, [shape],  # type: ignore[arg-type]
         lambda real: np.tile(empty(real[0]), repetitions))  # type: ignore[arg-type]


@RUNS
@given(shapes(max_rank=3), counts, st.one_of(st.none(), integers(-3, 2)), facts())
def test_repeat(shape: tuple[str, ...], repeats: object, axis: int | None, f: sr.Facts) -> None:
    held(lambda **kw: sr.repeat(seen(shape), repeats, axis, **kw), f, [shape],  # type: ignore[arg-type]
         lambda real: np.repeat(empty(real[0]), repeats, axis=axis))  # type: ignore[call-overload]


@RUNS
@given(shapes(max_rank=3), pad_widths, st.sampled_from(["constant", "edge", "reflect", "wrap", "empty"]), facts())
def test_pad(shape: tuple[str, ...], pad_width: object, mode: str, f: sr.Facts) -> None:
    held(lambda **kw: sr.pad(seen(shape), pad_width, mode, **kw), f, [shape],  # type: ignore[arg-type]
         lambda real: np.pad(empty(real[0]), pad_width, mode=mode))  # type: ignore[call-overload]


@RUNS
@given(formulas(), facts())
def test_bounds_hold_for_every_assignment(text: str, f: sr.Facts) -> None:
    size = seen([text])[0]
    assume(not isinstance(size, sr.AnyDim))
    low, high = sr.dims.bounds(size, f)
    names = sorted(set(sr.dims.names(size)) | set(NAMES))
    for values in itertools.product(SIZES, repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        if not f.holds(sizes):
            continue
        value = size if isinstance(size, int) else sr.forms.evaluate(size, sizes)
        assert low is None or value >= low, (size, f, sizes, low)
        assert high is None or value <= high, (size, f, sizes, high)


@RUNS
@given(formulas(), formulas(), st.integers(1, 3), facts())
def test_the_bounds_and_signs_of_a_difference_hold_for_every_assignment(
    left: str, right: str, divisor: int, f: sr.Facts
) -> None:
    # Issue #187: a division relaxed to its range, and each name written as its least size plus a new name.
    a, b = seen([left, right])
    assume(not isinstance(a, sr.AnyDim) and not isinstance(b, sr.AnyDim))
    for difference in (sub(a, b), sub(a, sr.dims.floordiv(b, divisor)), sub(sr.dims.floordiv(a, divisor), b)):
        if isinstance(difference, sr.AnyDim):
            continue
        low, high = sr.dims.bounds(difference, f)
        above, below = sr.dims.never_negative(difference, f), sr.dims.never_positive(difference, f)
        names = sorted(set(sr.forms.names(difference)) | set(NAMES))
        for values in itertools.product(SIZES, repeat=len(names)):
            sizes = dict(zip(names, values, strict=True))
            if not f.holds(sizes):
                continue
            value = difference if isinstance(difference, int) else sr.forms.evaluate(difference, sizes)
            assert low is None or value >= low, (difference, f, sizes, low)
            assert high is None or value <= high, (difference, f, sizes, high)
            assert not above or value >= 0, (difference, f, sizes)
            assert not below or value <= 0, (difference, f, sizes)


def test_a_lower_bound_proves_what_names_can_be_zero_did_not() -> None:
    f = sr.Facts().at_least("n", 1)
    assert isinstance(sr.index(("n", 4), 0), Unknown)
    assert sr.index(("n", 4), 0, facts=f) == Known((4,))
    assert sr.index(("n", 4), -1, facts=f) == Known((4,))
    assert sr.fmt_shape(sr.index(("n", 4), slice(1, None), facts=f).unwrap()) == "(n-1, 4)"
    assert sr.reduce_shape("max", ("n", 3), 0, False, facts=f) == Known((3,))
    assert sr.arg_reduce(("n",), facts=f) == Known(())
    assert sr.reshape(("n", 4), ("n", -1), facts=f) == Known((sr.sym("n"), 4))


def test_an_upper_bound() -> None:
    k = sr.fresh("k")
    assert isinstance(sr.index((k,), slice(0, 5)), Unknown)
    assert sr.index((k,), slice(0, 5), facts=sr.Facts().at_most(k, 5)) == Known((k,))
    assert sr.squeeze(("n", 3), facts=sr.Facts().at_least("n", 2)) == Known((sr.sym("n"), 3))
    assert isinstance(sr.broadcast(("n",), (3,), facts=sr.Facts().at_least("n", 4)), Refused)


def test_a_name_at_most_another() -> None:
    n = sr.sym("n")
    mask = sr.Mask((n,))
    f = sr.Facts().at_most(mask.length, n)
    rest = sr.index((n,), ~mask).unwrap()[0]
    assert sr.dims.bounds(rest) == (None, None)
    assert sr.dims.bounds(rest, f) == (0, None)
    g = f.at_least(n, 5).at_most(mask.length, 3)
    assert sr.index((sub(n, mask.length), 4), 1, facts=g) == Known((4,))
    assert sr.Facts().at_least("k", 3).at_most("k", "n").low("n") == 3


@pytest.mark.parametrize(
    "build",
    [
        lambda: sr.Facts().at_least("n", 3).at_most("n", 1),
        lambda: sr.Facts().at_most("n", -1),
        lambda: sr.Facts().at_least("k", 3).at_most("k", "n").at_most("n", 2),
        lambda: sr.Facts().at_most("k", "n - 1").at_most("n", "k"),
    ],
)
def test_facts_that_contradict_each_other(build: Callable[[], sr.Facts]) -> None:
    with pytest.raises(ValueError, match="contradict"):
        build()


def test_what_a_fact_can_be_about() -> None:
    k = sr.fresh("k")
    assert sr.Facts().at_least(k, 2).low(k) == 2
    assert sr.Facts().at_least("pkg.N", 2).low("pkg.N") == 2
    with pytest.raises(ValueError, match="one name"):
        sr.Facts().at_least("n + 1", 1)
    with pytest.raises(ValueError, match="by itself"):
        sr.Facts().at_most("n", "2*n")
    with pytest.raises(ValueError, match="ANY"):
        sr.Facts().at_most("n", sr.ANY)
    with pytest.raises(TypeError):
        sr.Facts().at_least("n", 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Facts object"):
        sr.reduce(("n",), facts="n >= 1")  # type: ignore[arg-type]


def test_facts_are_values() -> None:
    f = sr.Facts().at_least("n", 1).at_most("k", "n")
    assert f == sr.Facts().at_most("k", "n").at_least("n", 1)
    assert hash(f) == hash(sr.Facts().at_most("k", "n").at_least("n", 1))
    assert f != sr.Facts()
    assert repr(f) == "Facts(n >= 1, k <= n)"
    assert sr.Facts().at_least("n", 1) is not sr.Facts().at_least("n", 1).at_least("n", 1)
    with pytest.raises(AttributeError):
        f.extra = 1  # type: ignore[attr-defined]
    assert f.holds({"n": 2, "k": 2}) and not f.holds({"n": 2, "k": 3}) and not f.holds({"n": 0})


def test_no_facts_are_left_behind() -> None:
    f = sr.Facts().at_least("n", 1)
    assert sr.index(("n",), 0, facts=f) == Known(())
    assert isinstance(sr.index(("n",), 0), Unknown)
    assert not sr.dims.at_least(sr.sym("n"), 1)
    assert sr.dims.at_least(sr.sym("n"), 1, f)


@RUNS
@given(st.sampled_from(["partition", "argpartition"]), shapes(max_rank=3), kths, partition_axes, facts())
def test_partition_given_facts(name: str, shape: tuple[str, ...], kth: object, axis: int | None, f: sr.Facts) -> None:
    answer = getattr(sr, name)(seen(shape), kth, axis, facts=f)
    check(answer, [shape], lambda real: getattr(xp, name)(empty(real[0]), kth, axis=axis), facts=f)


def test_a_name_fixed_to_one_value_is_that_value() -> None:
    n, m = sr.sym("N"), sr.sym("M")
    one = sr.Facts().at_least(n, 1).at_most(n, 1)
    nm = sr.parse("N*M")
    assert not sr.dims.equal(nm, m)
    assert sr.dims.equal(nm, m, facts=one)
    assert not sr.dims.unequal(nm, m, facts=one)
    assert sr.dims.bounds(sub(nm, m), one) == (0, 0)
    assert isinstance(sr.broadcast((nm,), (m,)), Unknown)
    assert sr.broadcast((nm,), (m,), facts=one) == Known((m,))
    assert sr.broadcast((m,), (nm,), facts=one) == Known((m,))
    # A size the facts were not needed for stays as it is written.
    assert sr.broadcast((nm, 3), (nm, 1), facts=one) == Known((nm, 3))
    assert sr.reshape((nm,), (m,), facts=one) == Known((m,))
    assert sr.concatenate([(nm, 2), (m, 3)], 1, facts=one) == Known((m, 5))
    assert sr.matmul((3, nm), (m, 4), facts=one) == Known((3, 4))
    assert sr.index((n,), 0, facts=one) == Known(())
    assert sr.Facts().equal(n, 1) == one
    zero = sr.Facts().at_most(n, 0)
    assert sr.broadcast((sr.parse("N+M"),), (m,), facts=zero) == Known((m,))


def test_a_name_fixed_to_another_name_is_that_name() -> None:
    n, m, k = sr.sym("n"), sr.sym("m"), sr.sym("k")
    same = sr.Facts().equal(n, m)
    assert same == sr.Facts().at_most(n, m).at_most(m, n)
    assert sr.Facts().equal(n, n) == sr.Facts()
    nk, mk = sr.parse("n*k"), sr.parse("m*k")
    assert sr.dims.equal(nk, mk, facts=same)
    assert sr.broadcast((nk,), (mk,), facts=same) == Known((mk,))
    assert sr.matmul((3, n), (m, 4), facts=same) == Known((3, 4))
    assert sr.reshape((n, k), (mk,), facts=same) == Known((mk,))
    assert not sr.dims.can_be(sr.parse("n+m"), 3, facts=same)
    assert sr.dims.unequal(n, sr.parse("m+1"), facts=same)
    # The condition `n == m` of a case is the same fact.
    assert sr.cases.compare(n, "==", m).as_facts() == same
    # Other facts about the names carry over: with k <= n and n == m, k <= m.
    assert sr.dims.bounds(sr.parse("m - k"), same.at_most(k, n)) == (0, None)
    # Names fixed to one another are written as the first of them.
    chain = sr.Facts().equal("c", "b").equal("b", "a")
    assert chain.simplify("a + b + c") == sr.parse("3*a")


def test_simplify() -> None:
    one = sr.Facts().equal("n", 1)
    assert one.simplify("n*m + n") == sr.parse("m + 1")
    assert one.simplify("n") == 1
    assert one.simplify(4) == 4
    assert one.simplify(sr.ANY) is sr.ANY
    assert sr.Facts().simplify("n*m") == sr.parse("n*m")
    assert sr.Facts().equal("n", 2).simplify("(m + n)//2") == sr.parse("(m + 2)//2")


def test_a_name_fixed_twice() -> None:
    with pytest.raises(ValueError, match="contradict"):
        sr.Facts().equal("n", 1).equal("n", 2)
    with pytest.raises(ValueError, match="contradict"):
        sr.Facts().equal("n", "m").at_least("n", 3).at_most("m", 2)
    with pytest.raises(ValueError, match="in terms of itself"):
        sr.Facts().equal("n", "n + 1")
    with pytest.raises(ValueError, match="ANY"):
        sr.Facts().equal("n", sr.ANY)


def test_a_size_the_facts_pin_to_one_stretches() -> None:
    # sofeikov/shaperules#130: broadcast_to and broadcast_pair checked a 1 as it was written.
    one = sr.Facts().equal("n", 1)
    assert np.broadcast_to(np.zeros(1), (3,)).shape == (3,)
    assert sr.broadcast(("n",), (3,), facts=one) == Known((3,))
    assert sr.broadcast_to(("n",), (3,), facts=one) == Known((3,))
    assert sr.broadcast_pair("n", 3, facts=one) == Known(3)
    assert sr.matmul(("n", 2, 3), (4, 3, 5), facts=one) == Known((4, 2, 5))
    assert sr.broadcast_to(("n", 3), ("*B", 3), facts=one.rank_at_least("B", 1)) == Known((sr.Run("B"), 3))
    # A size the facts keep from 1 and from the target is still refused.
    other = sr.broadcast_to(("n",), (3,), facts=sr.Facts().equal("n", 2))
    assert isinstance(other, Refused) and other.refusal.kind == "broadcast-to"


def test_bounds_that_leave_only_sizes_that_stretch() -> None:
    n = sr.sym("n")
    zero = sr.Facts().equal("n", 0).at_most("m", 1)
    assert {np.broadcast_shapes((0,), (m,)) for m in (0, 1)} == {(0,)}
    assert sr.broadcast(("n",), ("m",), facts=zero) == Known((n,))
    assert sr.broadcast_pair("n", "m", facts=zero) == Known(n)
    assert sr.broadcast_to(("m",), ("n",), facts=zero) == Known((n,))
    two = sr.Facts().at_least("m", 1).at_most("m", 2)
    assert sr.broadcast(("m",), (2,), facts=two) == Known((2,))
    assert sr.broadcast_to(("m", 3), (2, 3), facts=two) == Known((2, 3))
    # A third size within the bounds may not stretch.
    assert isinstance(sr.broadcast(("m",), (2,), facts=sr.Facts().at_least("m", 1).at_most("m", 3)), Unknown)
    assert isinstance(sr.broadcast_to(("m",), (0,), facts=sr.Facts().at_most("m", 2)), Unknown)


def test_a_contradiction_through_a_difference_of_names() -> None:
    # sofeikov/shaperules#130: n <= m - k and m <= k make n at most 0.
    with pytest.raises(ValueError, match="n would be at least 1 and at most 0"):
        sr.Facts().at_least("n", 1).at_most("n", "m - k").at_most("m", "k")
    with pytest.raises(ValueError, match="contradict"):
        sr.Facts().at_least("n", 5).at_most("n", "m + k").at_most("m", 2).at_most("k", "n - 4")
    f = sr.Facts().at_most("n", "m - k").at_most("m", "k")
    assert f.bounds("n") == (0, 0)
    assert sr.index(("n",), 0, facts=f).refusal.kind == "index-out-of-bounds"  # type: ignore[union-attr]


@st.composite
def stated_facts(draw: st.DrawFn) -> list[tuple[str, str, str | int]]:
    """Facts as stated, some of them bounds over a sum or a difference of two other names."""
    out: list[tuple[str, str, str | int]] = []
    for name in NAMES:
        for _ in range(draw(st.integers(0, 2))):
            kind = draw(st.sampled_from([">=", "<=", "within"]))
            if kind != "within":
                out.append((name, kind, draw(st.integers(0, 3))))
                continue
            a, b = draw(st.permutations([n for n in NAMES if n != name]))
            shape = draw(st.sampled_from(["{a}", "{a} - 1", "{a} + {b}", "{a} - {b}", "{a} - {b} + 1", "2*{a} - {b}"]))
            out.append((name, "<=", shape.format(a=a, b=b)))
    return out


@RUNS
@given(stated_facts())
def test_facts_contradict_only_where_nothing_satisfies_them(stated: list[tuple[str, str, str | int]]) -> None:
    def satisfied(sizes: dict[str, int]) -> bool:
        for who, relation, bound in stated:
            value = bound if isinstance(bound, int) else sr.forms.evaluate(sr.parse(bound), sizes)
            if (sizes[who] < value) if relation == ">=" else (sizes[who] > value):
                return False
        return True

    every = [dict(zip(NAMES, values, strict=True)) for values in itertools.product(range(9), repeat=len(NAMES))]
    f = sr.Facts()
    try:
        for who, relation, bound in stated:
            f = f.at_least(who, bound) if relation == ">=" else f.at_most(who, bound)  # type: ignore[arg-type]
    except ValueError:
        # Sizes up to 8 satisfy any of these facts that some sizes satisfy.
        assert not any(satisfied(sizes) for sizes in every), stated
        return
    for name in NAMES:
        low, high = f.bounds(name)
        assert low is None or high is None or low <= high, (stated, name, low, high)
    for sizes in every:
        if satisfied(sizes):
            for name in NAMES:
                low, high = f.bounds(name)
                assert (low is None or sizes[name] >= low) and (high is None or sizes[name] <= high), (stated, sizes)


def test_a_size_the_facts_fix_settles_the_answer() -> None:
    # Issue #152: with `k == 4`, 1 element never fills `(-1, 4, 1)`, as NumPy says.
    four = sr.Facts().equal("k", 4)
    answer = sr.reshape((), (-1, "k", 1), facts=four)
    assert isinstance(answer, Refused) and answer.refusal.kind == "reshape-size"
    with pytest.raises(ValueError):
        np.empty(()).reshape(-1, 4, 1)
    # Without the fact, 1 element fills `(-1, k, 1)` only at `k == 1`: likely refused.
    assert isinstance(sr.reshape((), (-1, "k", 1)).likely, Refused)
    # With `n <= 0` the axis is empty: a reduction with no identity is refused, and a negative count or
    # repetition of nothing makes nothing.
    empty_n = sr.Facts().at_most("n", 0)
    for answer in (
        sr.reduce(("n",), None, needs_elements=True, facts=empty_n),
        sr.reduce(("n", 3), 0, needs_elements=True, facts=empty_n),
        sr.reduce_shape("max", ("n", 3), 0, facts=empty_n),
        sr.arg_reduce(("n", 3), 0, facts=empty_n),
        sr.reduce(("*B", "n"), None, needs_elements=True, facts=empty_n),
    ):
        assert isinstance(answer, Refused) and answer.refusal.kind == "reduce-empty", answer
    with pytest.raises(ValueError):
        np.max(np.empty((0, 3)), axis=0)
    assert sr.repeat(("n",), -1, facts=empty_n) == Known((0,))
    assert sr.repeat(("n", 3), "k - 1", axis=0, facts=empty_n) == Known((0, 3))
    assert sr.tile(("n",), (-1,), facts=empty_n) == Known((0,))
    assert sr.tile(("n", 2), ("k - 1", 1), facts=empty_n) == Known((0, 2))
    assert np.repeat(np.empty(0), -1).shape == (0,)
    assert np.tile(np.empty((0, 2)), (-1, 1)).shape == (0, 2)


def test_a_size_the_facts_fix_settles_a_call_that_fits() -> None:
    # Issue #166: with `k == 3`, 6 elements fill `(k, -1)` as `(k, 2)`; with `k == 4` they fill nothing.
    three = sr.Facts().equal("k", 3)
    assert sr.reshape((6,), ("k", -1), facts=three) == Known((sr.dim("k"), 2))
    assert np.zeros(6).reshape(3, -1).shape == (3, 2)
    assert isinstance(sr.reshape((6,), ("k", -1), facts=sr.Facts().equal("k", 4)), Refused)
    assert sr.reshape(("2*n",), ("k", -1), facts=sr.Facts().equal("k", 2)) == Known((sr.dim("k"), sr.dim("n")))
    # `pad` reflects no axis the facts make empty, whatever the widths.
    answer = sr.pad(("n",), 2, mode="reflect", facts=sr.Facts().equal("n", 0))
    assert isinstance(answer, Refused) and answer.refusal.kind == "pad-empty-axis"
    with pytest.raises(ValueError):
        np.pad(np.zeros(0), 2, mode="reflect")
    assert isinstance(sr.pad(("n",), ("k", 1), mode="reflect", facts=sr.Facts().at_most("n", 0)), Refused)
    assert isinstance(sr.pad(("n",), "k", mode="reflect", facts=sr.Facts().equal("n", 0)), Unknown)
    assert np.pad(np.zeros(0), 0, mode="reflect").shape == (0,)


def test_facts_take_a_name_parse_refuses_without_reading_it_as_text() -> None:
    # Issue #164: a fresh name, `k#1`, is kept without failing when read back as text.
    k = sr.fresh("k")
    name = sr.fmt(k)
    f = sr.Facts().equal("m", k)
    assert f == sr.Facts().at_most("m", k).at_most(k, "m")
    assert f.holds({"m": 3, name: 3}) and not f.holds({"m": 3, name: 4})
    assert f.simplify(sr.dims.sub(k, "m")) == 0
    assert sr.Facts().at_least(k, 2).equal("m", k).low("m") == 2
    assert sr.Facts().at_most("m", name) == sr.Facts().at_most("m", k)
    # At `k#1 = 2` and `m = 4`, NumPy gives one element, not `m`: the answer is not `Known((m,))`.
    answer = sr.index((sub(k, 1),), slice(None, sr.dim("m")), facts=sr.Facts().equal("m", 4))
    assert np.zeros(2 - 1)[:4].shape == (1,)
    assert isinstance(answer, Unknown), answer
    assert type(sr.index(("k-1",), slice(None, sr.dim("m")), facts=sr.Facts().equal("m", 4))) is Unknown


def test_facts_read_an_integer_written_as_text_as_the_integer() -> None:
    # Issue #164: `"3"` is the integer 3, as `dim("3")` and `at_most("m", "3")` read it, not a name.
    assert sr.dim("3") == 3
    f = sr.Facts().equal("m", "3")
    assert f == sr.Facts().equal("m", 3)
    assert f.low("m") == 3 and f.high("m") == 3 and not f.holds({"m": 0})
    assert sr.reduce(("m",), 0, needs_elements=True, facts=f) == Known(())
    assert sr.Facts().at_most("m", "3") == sr.Facts().at_most("m", 3)
    # A fact is about a name: the text `"3"` is no more one than the integer 3 is.
    for value in ("3", 3, " 3 ", "?"):
        with pytest.raises(ValueError, match="one name"):
            sr.Facts().at_least(value, 1)
    with pytest.raises(ValueError, match="one name"):
        sr.Facts().equal("3", "m")


def test_a_name_spelled_as_digits_is_refused() -> None:
    for bad in ("3", "4", "if", "None", "k#1"):
        with pytest.raises(ValueError, match="not a size name"):
            sr.sym(bad)


def test_a_contradiction_is_told_from_an_argument_the_facts_refuse() -> None:
    from shaperules.facts import Contradiction

    with pytest.raises(Contradiction):
        sr.Facts().at_least("n", 3).at_most("n", 2)
    # Still a `ValueError`, as the facts document it.
    assert issubclass(Contradiction, ValueError)
    with pytest.raises(ValueError) as refused:
        sr.Facts().at_most("m", "n+")
    assert not isinstance(refused.value, Contradiction)


def test_not_equal() -> None:
    import pickle

    from shaperules.facts import Contradiction

    n, m = sr.sym("n"), sr.sym("m")
    # `n != 0` is stored as the bound `n >= 1`, and negative values change nothing.
    assert sr.Facts().not_equal("n", 0) == sr.Facts().at_least("n", 1)
    assert repr(sr.Facts().not_equal("n", 0)) == "Facts(n >= 1)"
    assert sr.Facts().not_equal("n", -1) == sr.Facts()

    # Bounds tighten past excluded integers.
    assert sr.Facts().at_least("n", 1).not_equal("n", 1).low("n") == 2
    assert sr.Facts().not_equal("n", 1).at_least("n", 1).low("n") == 2
    assert sr.Facts().at_most("n", 2).not_equal("n", 2).high("n") == 1
    assert sr.Facts().at_most("n", 1).not_equal("n", 1).bounds("n") == (0, 0)

    # `squeeze`, `broadcast`, and `dims` read `n != 1`.
    f = sr.Facts().not_equal("n", 1)
    assert repr(f) == "Facts(n != 1)"
    assert pickle.loads(pickle.dumps(f)) == f
    assert f.holds({"n": 0}) and not f.holds({"n": 1}) and f.holds({"n": 2})
    assert sr.squeeze(("n", 3), facts=f) == Known((n, 3))
    assert isinstance(sr.squeeze(("n", 3), 0, facts=f), Refused)
    assert not sr.dims.can_be("n", 1, f) and sr.dims.can_be("n", 0, f)
    assert sr.dims.unequal("n", 1, f) and sr.dims.unequal("2*n + 1", 3, f)
    assert isinstance(sr.broadcast(("n",), (3,), facts=f.not_equal("n", 3)), Refused)

    # Shared across equal names and checked against fixed integers.
    same = sr.Facts().equal("n", "m").not_equal("n", 1)
    assert sr.squeeze(("m", 3), facts=same) == Known((m, 3))
    assert not same.holds({"m": 1})
    assert sr.dims.unequal("n", "m", sr.Facts().equal("n", 1).not_equal("m", 1))

    # Contradictions and argument checks.
    with pytest.raises(Contradiction):
        sr.Facts().equal("n", 1).not_equal("n", 1)
    with pytest.raises(Contradiction):
        sr.Facts().at_least("n", 1).at_most("n", 2).not_equal("n", 1).not_equal("n", 2)
    with pytest.raises(TypeError):
        sr.Facts().not_equal("n", 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.Facts().not_equal("n", True)
    k = sr.fresh("k")
    assert sr.squeeze((k, 3), facts=sr.Facts().not_equal(k, 1)) == Known((k, 3))


def test_not_equal_between_names() -> None:
    import pickle

    from shaperules.facts import Contradiction

    n, m, k = sr.sym("n"), sr.sym("m"), sr.sym("k")
    f = sr.Facts().not_equal("n", "m")
    g = sr.Facts().not_equal("m", "n")
    assert f == g
    assert hash(f) == hash(g)
    assert repr(f) == "Facts(m != n)"
    assert pickle.loads(pickle.dumps(f)) == f
    assert sr.Facts().not_equal("µ", "n") == sr.Facts().not_equal("μ", "n")
    assert sr.Facts().not_equal("n", "3") == sr.Facts().not_equal("n", 3)
    assert sr.Facts().not_equal("n", "0") == sr.Facts().at_least("n", 1)
    assert sr.Facts().not_equal(n, m) == f

    # `fresh` names work in pairwise `not_equal`.
    a_fresh = sr.fresh("a")
    b_fresh = sr.fresh("b")
    f_fresh = sr.Facts().not_equal(a_fresh, b_fresh)
    assert f_fresh.holds({a_fresh: 2, b_fresh: 3}) and not f_fresh.holds({a_fresh: 2, b_fresh: 2})

    # `holds` checks direct, omitted, and aliased pairs.
    assert f.holds({"n": 1, "m": 2}) and not f.holds({"n": 2, "m": 2})
    assert f.holds({"n": 2})
    aliased = sr.Facts().equal("a", "b").not_equal("a", "c")
    assert not aliased.holds({"b": 3, "c": 3}) and aliased.holds({"b": 3, "c": 4})

    # Tier 1 pin propagation and strict-inequality tightening.
    assert sr.Facts().equal("a", 0).not_equal("a", "b").low("b") == 1
    assert sr.squeeze(("b", 3), facts=sr.Facts().equal("a", 1).not_equal("a", "b")) == Known((sr.sym("b"), 3))
    assert sr.Facts().at_most("a", "b").not_equal("a", "b").low("b") == 1
    assert sr.Facts().at_most("a", "b").at_most("b", 2).not_equal("a", "b").high("a") == 1

    # Tier 2 Z3 pigeonhole contradiction and pinning.
    with pytest.raises(Contradiction):
        (
            sr.Facts()
            .at_most("a", 1)
            .at_most("b", 1)
            .at_most("c", 1)
            .not_equal("a", "b")
            .not_equal("b", "c")
            .not_equal("a", "c")
        )
    pinned = sr.Facts().at_most("a", 1).at_most("b", 1).not_equal("a", "b").multiple_of("a", 2)
    assert pinned.bounds("a") == (0, 0) and pinned.bounds("b") == (1, 1)

    # Contradictions.
    for bad in (
        lambda: sr.Facts().not_equal("n", "n"),
        lambda: sr.Facts().equal("n", "m").not_equal("n", "m"),
        lambda: sr.Facts().not_equal("n", "m").equal("n", "m"),
        lambda: sr.Facts().equal("a", "b").equal("b", "c").not_equal("a", "c"),
        lambda: sr.Facts().equal("a", "c+1").equal("b", "c+1").not_equal("a", "b"),
        lambda: sr.Facts().at_most("a", "b").at_most("b", "a").not_equal("a", "b"),
    ):
        with pytest.raises(Contradiction):
            bad()

    # Argument validation.
    for bad_val in ("m + 1", sr.ANY, "?"):
        with pytest.raises(ValueError):
            sr.Facts().not_equal("n", bad_val)
    for bad_type in (1.5, True, None):
        with pytest.raises(TypeError):
            sr.Facts().not_equal("n", bad_type)  # type: ignore[arg-type]

    # Rules use pairwise `not_equal`.
    large_neq = sr.Facts().at_least("n", 2).at_least("m", 2).not_equal("n", "m")
    assert isinstance(sr.broadcast((n,), (m,), facts=large_neq), Refused)
    no_one_neq = sr.Facts().not_equal("n", 1).not_equal("m", 1).not_equal("n", "m")
    assert isinstance(sr.broadcast((n,), (m,), facts=no_one_neq), Refused)
    plain_bc = sr.broadcast((n,), (m,), facts=f)
    assert isinstance(plain_bc, Unknown) and isinstance(plain_bc.likely, Refused)
    assert plain_bc.likely.refusal.kind == "broadcast"
    chain_neq = sr.Facts().at_least("n", 2).at_least("m", 2).at_least("k", 2).not_equal("n", "k")
    assert isinstance(sr.broadcast((n, m), (m, k), facts=chain_neq), Refused)
    mm_refused = sr.matmul((2, n), (m, 3), facts=f)
    assert isinstance(mm_refused, Refused) and mm_refused.refusal.kind == "matmul-core"


def test_multiple_of() -> None:
    import pickle

    from shaperules.facts import Contradiction

    n, b, s, d = sr.sym("n"), sr.sym("b"), sr.sym("s"), sr.sym("d")
    f = sr.Facts().multiple_of("n", 4)
    assert repr(f) == "Facts(n % 4 == 0)"
    assert pickle.loads(pickle.dumps(f)) == f
    assert sr.Facts().multiple_of("n", 1) == sr.Facts()
    assert f.holds({"n": 0}) and f.holds({"n": 4}) and not f.holds({"n": 2})

    # `reshape` with `-1` reads a divisor, including with a symbolic common factor.
    assert sr.reshape(("n",), (4, -1), facts=f) == Known((4, sr.dims.floordiv(n, 4)))
    assert sr.reshape(("n",), (2, -1), facts=f) == Known((2, sr.dims.floordiv(n, 2)))
    assert isinstance(sr.reshape(("n + 1",), (4, -1), facts=f), Refused)
    assert isinstance(sr.reshape(("n",), (6, -1), facts=f), Unknown)
    assert sr.reshape(("n",), (6, -1), facts=sr.Facts().multiple_of("n", 2).multiple_of("n", 3)) == Known(
        (6, sr.dims.floordiv(n, 6))
    )
    attn = sr.Facts().multiple_of("d", 4).at_least("b", 1).at_least("s", 1)
    assert sr.reshape(("b", "s", "d"), ("b", "s", 4, -1), facts=attn) == Known((b, s, 4, sr.dims.floordiv(d, 4)))
    assert isinstance(sr.reshape(("b", "s", "d + 1"), ("b", "s", 4, -1), facts=sr.Facts().multiple_of("d", 4)), Refused)

    # `squeeze`, `broadcast` and `dims` use divisibility too.
    assert sr.squeeze(("n", 3), facts=f) == Known((n, 3))
    assert isinstance(sr.broadcast(("n",), (3,), facts=f), Refused)
    assert sr.dims.unequal("n", "2*m + 1", sr.Facts().multiple_of("n", 2))
    assert not sr.dims.can_be("n", 1, f)

    # Bounds tighten to multiples of the divisor, and impossible intervals contradict.
    assert sr.Facts().at_least("n", 1).multiple_of("n", 4).low("n") == 4
    assert sr.Facts().at_most("n", 3).multiple_of("n", 4).bounds("n") == (0, 0)
    with pytest.raises(Contradiction):
        sr.Facts().equal("n", 6).multiple_of("n", 4)
    with pytest.raises(Contradiction):
        sr.Facts().at_least("n", 5).at_most("n", 7).multiple_of("n", 4)
    with pytest.raises(ValueError, match="positive"):
        sr.Facts().multiple_of("n", 0)
    with pytest.raises(ValueError, match="positive"):
        sr.Facts().multiple_of("n", -2)
    with pytest.raises(TypeError):
        sr.Facts().multiple_of("n", True)
    with pytest.raises(TypeError):
        sr.Facts().multiple_of("n", 2.5)  # type: ignore[arg-type]


def test_equal_to_formula() -> None:
    import pickle

    from shaperules.facts import Contradiction

    b, c = sr.sym("b"), sr.sym("c")
    f = sr.Facts().equal("b", "2*c")
    assert repr(f) == "Facts(b == 2*c)"
    assert pickle.loads(pickle.dumps(f)) == f
    assert f.simplify("b") == sr.parse("2*c")
    assert f.holds({"b": 6, "c": 3}) and not f.holds({"b": 5, "c": 3}) and not f.holds({"b": 3})
    assert sr.dims.equal("b", "2*c", f)
    assert sr.dims.unequal("b", "2*m + 1", f)
    assert sr.squeeze(("b", 3), facts=f) == Known((b, 3))
    assert sr.reshape(("b",), (2, -1), facts=f) == Known((2, sr.dims.floordiv(b, 2)))
    assert sr.reshape(("b",), ("c", -1), facts=f.at_least("c", 1)) == Known((c, 2))
    assert sr.broadcast(("b",), ("2*c",), facts=f) == Known((sr.parse("2*c"),))

    # Chains settle in either order, and bounds propagate both ways.
    assert sr.Facts().equal("a", "b + 1").equal("b", "2*c").simplify("a") == sr.parse("2*c + 1")
    assert sr.Facts().equal("b", "2*c").equal("a", "b + 1").simplify("a") == sr.parse("2*c + 1")
    g = f.at_least("b", 3)
    assert g.low("c") == 2 and g.low("b") == 4
    h = sr.Facts().equal("n", "m - 1")
    assert h.low("m") == 1 and h.bounds("n*k") == (0, None) and not sr.dims.can_be("n*n", 5, h)

    # Two equations can pin a name; consistent cycles stay valid and settle quickly.
    pinned = sr.Facts().equal("a", "b + 1").equal("a", "2*b")
    assert pinned.bounds("b") == (1, 1) and pinned.bounds("a") == (2, 2)
    cycle = sr.Facts().equal("a", "b + 1").equal("b", "a - 1")
    assert cycle.holds({"a": 3, "b": 2}) and not cycle.holds({"a": 3, "b": 3})
    zero_cycle = sr.Facts().equal("k", "2*m").equal("m", "2*k")
    assert zero_cycle.bounds("k") == (0, 0) and zero_cycle.bounds("m") == (0, 0)
    same_cycle = sr.Facts().equal("k", "2*m").equal("m", "k")
    assert same_cycle.bounds("k") == (0, 0) and same_cycle.bounds("m") == (0, 0)
    quad = sr.Facts().equal("k", "n").equal("m", "n").equal("n", "k*m")
    assert quad.holds({"k": 0, "m": 0, "n": 0}) and quad.holds({"k": 1, "m": 1, "n": 1})

    # Contradictions.
    for bad in (
        lambda: sr.Facts().equal("b", "2*c").equal("b", 3),
        lambda: sr.Facts().equal("b", "2*c").equal("b", "2*c + 1"),
        lambda: sr.Facts().equal("a", "b + 1").equal("b", "a + 1"),
        lambda: sr.Facts().equal("b", "2*c + 1").multiple_of("b", 2),
        lambda: sr.Facts().equal("b", "2*c").at_most("b", "2*c - 1"),
        lambda: sr.Facts().equal("k", "n + 1").equal("m", "n + 1").equal("n", "k*m"),
        lambda: quad.at_least("n", 2),
    ):
        with pytest.raises(Contradiction):
            bad()


@st.composite
def mixed_stated_facts(draw: st.DrawFn) -> list[tuple[str, str, str | int]]:
    """Stated facts across all kinds: bounds, `name <= formula`, `name != c/other`, divisors and `name == formula`."""
    out: list[tuple[str, str, str | int]] = []
    for name in NAMES:
        for _ in range(draw(st.integers(0, 2))):
            kind = draw(st.sampled_from([">=", "<=", "within", "!=", "!=name", "%", "=="]))
            if kind in (">=", "<=", "!="):
                out.append((name, kind, draw(st.integers(0, 3))))
            elif kind == "!=name":
                other = draw(st.sampled_from([n for n in NAMES if n != name]))
                out.append((name, "!=", other))
            elif kind == "%":
                out.append((name, "%", draw(st.sampled_from([2, 3, 4]))))
            elif kind == "==":
                other = draw(st.sampled_from([n for n in NAMES if n != name]))
                expr = draw(st.sampled_from([other, f"2*{other}", f"{other}+1", f"{other}-1", f"2*{other}+1"]))
                out.append((name, "==", expr))
            else:
                a, b = draw(st.permutations([n for n in NAMES if n != name]))
                shape = draw(st.sampled_from(["{a}", "{a} - 1", "{a} + {b}", "{a} - {b}"]))
                out.append((name, "<=", shape.format(a=a, b=b)))
    return out


@RUNS
@given(mixed_stated_facts())
def test_extended_facts_contradict_only_where_nothing_satisfies_them(
    stated: list[tuple[str, str, str | int]],
) -> None:
    def satisfied(sizes: dict[str, int]) -> bool:
        for who, relation, bound in stated:
            if relation == "%":
                assert isinstance(bound, int)
                if sizes[who] % bound != 0:
                    return False
                continue
            value = bound if isinstance(bound, int) else sr.forms.evaluate(sr.parse(bound), sizes)
            if (
                (relation == ">=" and sizes[who] < value)
                or (relation == "<=" and sizes[who] > value)
                or (relation == "!=" and sizes[who] == value)
                or (relation == "==" and sizes[who] != value)
            ):
                return False
        return True

    every = [dict(zip(NAMES, values, strict=True)) for values in itertools.product(range(9), repeat=len(NAMES))]
    f = sr.Facts()
    try:
        for who, relation, bound in stated:
            if relation == ">=":
                f = f.at_least(who, bound)  # type: ignore[arg-type]
            elif relation == "<=":
                f = f.at_most(who, bound)
            elif relation == "!=":
                f = f.not_equal(who, bound)  # type: ignore[arg-type]
            elif relation == "%":
                f = f.multiple_of(who, bound)  # type: ignore[arg-type]
            else:
                f = f.equal(who, bound)
    except ValueError:
        assert not any(satisfied(sizes) for sizes in every), stated
        return
    for sizes in every:
        assert f.holds(sizes) == satisfied(sizes), (stated, f, sizes)
        if satisfied(sizes):
            for name in NAMES:
                low, high = f.bounds(name)
                assert (low is None or sizes[name] >= low) and (high is None or sizes[name] <= high), (stated, sizes)
