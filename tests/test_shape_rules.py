"""Every shape rule, held against NumPy for every assignment of small sizes."""
from __future__ import annotations

import itertools
import os
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from . import supported
from .oracle import (
    LIBRARY,
    REDUCED_TYPES,
    assignments,
    at,
    at_most_elements,
    by_design,
    call,
    check,
    concrete_shapes,
    empty,
    formulas,
    integers,
    numpy_only,
    refused_as,
    seen,
    shapes,
    xp,
)
from .oracle import rules as sr

# SHAPERULES_EXAMPLES=20000 makes a long run; the default keeps the suite to seconds.
RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "400")), deadline=None)
axes = integers(-5, 5)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=0, max_size=3))
def test_broadcast(operands: list[tuple[str, ...]]) -> None:
    answer = sr.broadcast(*[seen(s) for s in operands])
    check(answer, operands, lambda real: xp.broadcast_shapes(*real))


@RUNS
@given(st.lists(concrete_shapes(max_rank=3), min_size=0, max_size=4))
def test_broadcast_of_known_sizes(operands: list[tuple[int, ...]]) -> None:
    check(sr.broadcast(*operands), operands, lambda real: xp.broadcast_shapes(*real))


@RUNS
@given(shapes(max_rank=4), shapes(max_rank=4))
def test_matmul(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    answer = sr.matmul(seen(a), seen(b))
    check(answer, [a, b], lambda real: xp.matmul(empty(real[0]), empty(real[1])))


@RUNS
@given(concrete_shapes(max_rank=4), concrete_shapes(max_rank=4))
def test_matmul_of_known_sizes(a: tuple[int, ...], b: tuple[int, ...]) -> None:
    check(sr.matmul(a, b), [a, b], lambda real: xp.matmul(empty(real[0]), empty(real[1])))


axis_arguments = st.one_of(st.none(), axes, st.lists(axes, max_size=3).map(tuple))


@RUNS
@given(shapes(), axis_arguments, st.booleans())
def test_reduce(shape: tuple[str, ...], axis: object, keepdims: bool) -> None:
    answer = sr.reduce(seen(shape), axis, keepdims)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.sum(empty(real[0]), axis=axis, keepdims=keepdims))  # type: ignore[call-overload]


@RUNS
@given(shapes(), axis_arguments, st.booleans())
def test_reduce_that_needs_elements(shape: tuple[str, ...], axis: object, keepdims: bool) -> None:
    answer = sr.reduce(seen(shape), axis, keepdims, needs_elements=True)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.max(empty(real[0]), axis=axis, keepdims=keepdims))  # type: ignore[call-overload]


@RUNS
@given(shapes(), axis_arguments, st.booleans())
def test_reduce_that_refuses_an_axis_for_a_scalar(shape: tuple[str, ...], axis: object, keepdims: bool) -> None:
    answer = sr.reduce(seen(shape), axis, keepdims, scalar_axis=False)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.mean(empty(real[0]), axis=axis, keepdims=keepdims))  # type: ignore[call-overload]


_QUANTILES = {"quantile": 0.5, "percentile": 50, "nanquantile": 0.5, "nanpercentile": 50}


def _check_named_reduction(name: str, shape: tuple[str | int, ...], axis: object, keepdims: bool) -> None:
    """Hold `reduce_shape` against the NumPy function of that name.

    The answer is for any element type, so it is held against a float
    array and an integer one: the nan* reductions take another path for
    an array that cannot hold a NaN.
    """
    answer = sr.reduce_shape(name, seen(shape), axis, keepdims)  # type: ignore[arg-type]
    function = getattr(xp, name)
    if name in _QUANTILES:
        # One quantile: the rule is for `q` a number.
        whole, q = getattr(xp, name), _QUANTILES[name]

        def function(a: object, **keywords: object) -> object:  # noqa: F811
            return whole(a, q, **keywords)

    if name in ("nanargmax", "nanargmin") and isinstance(axis, tuple) and isinstance(answer, sr.Unknown):
        # Axes that are not valid: AxisError or ValueError for a float
        # array, TypeError for an integer one. It raises either way.
        for dtype in (np.float64, np.int8):
            for sizes in assignments(shape):
                real = at(shape, sizes)
                if real is not None:
                    with pytest.raises((TypeError, ValueError)):
                        function(np.zeros(real, dtype), axis=axis, keepdims=keepdims)
        return
    if name in ("nanmean", "nanstd", "nanvar") and shape == () and axis in (0, -1) and LIBRARY == "numpy":
        # The one case with no answer for known sizes: the element type
        # decides. NumPy takes the axis for floats and refuses it for integers.
        assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known(())
        assert np.shape(function(np.zeros((), np.float64), axis=axis, keepdims=keepdims)) == ()
        with pytest.raises(np.exceptions.AxisError):
            function(np.zeros((), np.int8), axis=axis, keepdims=keepdims)
        return
    quirk = ("median", "quantile", "percentile", "nanquantile", "nanpercentile")
    old_numpy = isinstance(answer, sr.Unknown) and "before NumPy 2.5" in answer.reason
    if name in quirk and isinstance(axis, tuple) and len(axis) != 1 and old_numpy:
        # NumPy 2.1 to 2.4 raise for these over several axes or none when
        # an axis that stays is empty, and 2.5 does not: no answer holds
        # for every version. The likely reading is the newer one, held
        # against NumPy where NumPy is new enough.
        assert isinstance(answer, sr.Unknown)
        if np.lib.NumpyVersion(np.__version__) >= "2.5.0" and answer.likely is not None:
            for dtype in (np.float64, np.int8):
                check(
                    answer.likely, [shape],
                    lambda real, dtype=dtype: function(xp.zeros(real[0], dtype), axis=axis, keepdims=keepdims),  # type: ignore[misc]
                )
        return
    for dtype in REDUCED_TYPES:
        check(
            answer, [shape],
            lambda real, dtype=dtype: function(xp.zeros(real[0], dtype), axis=axis, keepdims=keepdims),  # type: ignore[misc]
        )


@RUNS
@given(st.sampled_from(sr.reduce_shape_names()), shapes(), axis_arguments, st.booleans())
def test_reduce_shape_by_name(name: str, shape: tuple[str, ...], axis: object, keepdims: bool) -> None:
    # Each reduction by its own NumPy function: which of them refuse an
    # empty axis, `axis=0` for a scalar, several axes, an empty result.
    _check_named_reduction(name, shape, axis, keepdims)


@RUNS
@given(st.sampled_from(sr.reduce_shape_names()), concrete_shapes(), axis_arguments, st.booleans())
def test_reduce_shape_by_name_of_known_sizes(
    name: str, shape: tuple[int, ...], axis: object, keepdims: bool
) -> None:
    _check_named_reduction(name, shape, axis, keepdims)


def test_reduce_shape_of_a_name_not_covered() -> None:
    assert isinstance(sr.reduce_shape("no_such_reduction", (3,)), sr.Unknown)
    assert "sum" in sr.reduce_shape_names() and "cumsum" not in sr.reduce_shape_names()


def _check_partial(answer: sr.Outcome[sr.Shape], inputs: list[tuple[str, ...]], numpy_call: object) -> None:
    """Hold the proven axes of an `Unknown` against NumPy, and its doubts against the inputs.

    Where NumPy accepts the call, every axis of `partial` that is not a
    `Doubt` is the size NumPy gives, and a `Doubt` stands for one axis.
    """
    if not isinstance(answer, sr.Unknown) or answer.partial is None:
        return
    for doubt in answer.doubts:
        # Two sizes at least. A size nothing is known of may be there twice.
        assert len(doubt.sizes) >= 2, doubt
    assert all(part in answer.doubts for part in answer.partial if isinstance(part, sr.Doubt))
    for sizes in assignments(*inputs):
        actual = [at(shape, sizes) for shape in inputs]
        if any(shape is None for shape in actual):
            continue
        real = call(lambda actual=actual: numpy_call(actual))  # type: ignore[misc,operator]
        if isinstance(real, BaseException):
            continue
        assert len(real) == len(answer.partial), (answer, real)
        for part, got in zip(answer.partial, real, strict=True):
            if isinstance(part, sr.Doubt):
                # NumPy's size there is one of the sizes that met.
                if all(size is not sr.ANY for size in part.sizes):
                    assert got in {sr.substitute(size, sizes) for size in part.sizes}, (part, got)
            elif part is not sr.ANY:
                assert sr.substitute(part, sizes) == got, (answer, sizes, real)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=2, max_size=3))
def test_broadcast_says_which_axes_are_in_doubt(operands: list[tuple[str, ...]]) -> None:
    answer = sr.broadcast(*[seen(s) for s in operands])
    _check_partial(answer, operands, lambda real: xp.broadcast_shapes(*real))


@RUNS
@given(shapes(min_rank=1, max_rank=4), shapes(min_rank=1, max_rank=4))
def test_matmul_says_which_axes_are_in_doubt(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    answer = sr.matmul(seen(a), seen(b))
    _check_partial(answer, [a, b], lambda real: xp.matmul(empty(real[0]), empty(real[1])))


@RUNS
@given(st.integers(1, 3).flatmap(lambda rank: st.lists(shapes(rank, rank), min_size=2, max_size=3)), axes)
def test_concatenate_says_which_axes_are_in_doubt(operands: list[tuple[str, ...]], axis: int) -> None:
    answer = sr.concatenate([seen(s) for s in operands], axis)
    _check_partial(answer, operands, lambda real: xp.concatenate([empty(s) for s in real], axis=axis))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=4))
def test_broadcast_to_says_which_axes_are_in_doubt(shape: tuple[str, ...], target: tuple[str, ...]) -> None:
    answer = sr.broadcast_to(seen(shape), seen(target))
    _check_partial(answer, [shape, target], lambda real: xp.broadcast_to(empty(real[0]), real[1]))


def test_doubts_of_a_broadcast() -> None:
    answer = sr.broadcast(("m", 2), ("n",), ("k", "n"))
    assert isinstance(answer, sr.Unknown)
    first, last = answer.partial  # type: ignore[misc]
    assert isinstance(first, sr.Doubt) and first.axis == -2 and first.sizes == (sr.dim("m"), sr.dim("k"))
    assert first.likely is None  # two names: no best reading
    assert isinstance(last, sr.Doubt) and last.axis == -1 and last.sizes == (2, sr.dim("n"))
    assert last.likely == sr.Known(2)
    assert answer.doubts == (first, last)
    # 2 and `n + 1` fit only where `n` is 0 or 1: the likely reading of that axis is the refusal.
    small = sr.broadcast(("m", 2), ("n + 1",), ("k", "n + 1"))
    assert isinstance(small.doubts[1].likely, sr.Refused)  # type: ignore[union-attr]
    # Sizes that are never equal fit only when one of them is 1: the
    # likely reading of that axis is the refusal, with the sizes in it.
    never = sr.broadcast(("n",), ("n - 1",))
    refusal = never.doubts[0].likely.refusal  # type: ignore[union-attr]
    assert refusal.kind == "broadcast" and refusal.axis == -1 and refusal.sizes == (sr.dim("n"), sr.dim("n - 1"))


@numpy_only
def test_a_call_that_fits_only_where_a_name_is_0_or_1_is_likely_refused() -> None:
    # Issue #152: each call fits at `n` of 0 or 1 at most, and NumPy raises at every `n` from 2 up.
    for answer, made in [
        (sr.broadcast((0,), ("n",)), lambda n: np.broadcast_shapes((0,), (n,))),
        (sr.matmul((2, 1), ("n", 5)), lambda n: np.matmul(np.zeros((2, 1)), np.zeros((n, 5)))),
        (sr.vecdot((1,), ("n",)), lambda n: np.vecdot(np.zeros(1), np.zeros(n))),
        (sr.vstack([(0,), ("n",)]), lambda n: np.vstack([np.zeros(0), np.zeros(n)])),
        (sr.squeeze(("n", 3), 0), lambda n: np.squeeze(np.zeros((n, 3)), 0)),
        (sr.broadcast_to(("n",), (0,)), lambda n: np.broadcast_to(np.zeros(n), (0,))),
        (sr.broadcast_to(("2*n",), ("n",)), lambda n: np.broadcast_to(np.zeros(2 * n), (n,))),
        (sr.reshape(("n",), ("n", "n")), lambda n: np.zeros(n).reshape(n, n)),
        (sr.reshape((), ("n", -1)), lambda n: np.zeros(()).reshape(n, -1)),
        (sr.reshape(("n",), (-1, "n", "n")), lambda n: np.zeros(n).reshape(-1, n, n)),
        (sr.index(("2*n",), sr.Mask((2,))), lambda n: np.zeros(2 * n)[np.zeros(2, bool)]),
    ]:
        assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), answer
        for n in range(2, 6):
            with pytest.raises((ValueError, IndexError)):
                made(n)
    # Where the sizes may fit at an `n` that is not 0 or 1, the call is taken to fit.
    assert sr.matmul((2, 3), ("n", 5)).likely == sr.Known((2, 5))
    assert sr.squeeze(("n - 1", 3), 0).likely == sr.Known((3,))
    assert sr.broadcast((0,), ("n - 2",)).likely == sr.Known((0,))
    assert sr.reshape(("n",), ("m", "k")).likely == sr.Known((sr.dim("m"), sr.dim("k")))


@numpy_only
def test_more_checks_that_fit_only_where_a_name_is_0_or_1_are_likely_refused() -> None:
    # Issue #166: an axis of `2 - m` is a size where no name is 0 or 1 only at `m = 2`, where it is empty.
    for answer, made in [
        (sr.reduce(("2 - m",), None, needs_elements=True), lambda m: np.max(np.zeros(2 - m))),
        (sr.arg_reduce(("2 - m",), 0), lambda m: np.argmax(np.zeros(2 - m), axis=0)),
        (sr.index(("2 - m",), 0), lambda m: np.zeros(2 - m)[0]),
        (sr.index(("2 - m",), sr.IntArray((3,))), lambda m: np.zeros(2 - m)[np.zeros(3, np.intp)]),
        (sr.pad(("2 - m",), 2, mode="reflect"), lambda m: np.pad(np.zeros(2 - m), 2, mode="reflect")),
    ]:
        assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), answer
        with pytest.raises((ValueError, IndexError)):
            made(2)
    assert sr.squeeze(("2 - m",), 0).likely.refusal.kind == "squeeze-size"  # type: ignore[union-attr]
    # No counts fit an axis of `n` only at `n = 0`, and `n*m` is 7 only where `n` or `m` is 1.
    for answer, made in [
        (sr.repeat(("n",), []), lambda n: np.repeat(np.zeros(n), [], axis=0)),
        (sr.repeat(("2*n",), [1, 2]), lambda n: np.repeat(np.zeros(2 * n), [1, 2], axis=0)),
    ]:
        assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), answer
        for n in range(2, 6):
            with pytest.raises(ValueError):
                made(n)
    answer = sr.broadcast(("n*m",), (7,))
    assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), answer
    for n, m in itertools.product(range(2, 8), repeat=2):
        with pytest.raises(ValueError):
            np.broadcast_shapes((n * m,), (7,))
    # Where the check holds at a size of 2 or more, the call is taken to fit.
    assert sr.reduce(("n - 2",), None, needs_elements=True).likely == sr.Known(())
    assert sr.broadcast(("n*m",), (8,)).likely == sr.Known((8,))
    assert sr.repeat(("n",), [1, 2]).likely == sr.Known((3,))


@numpy_only
def test_every_check_of_an_empty_size_reads_2_minus_m_alike() -> None:
    # Issue #187: an axis of `2 - m` is empty at `m = 2`, the one size where no name is 0 or 1, whichever rule reads it.
    # A check that needs an element is likely refused, beside a run too, as NumPy refuses at `m = 2`.
    for answer, made in [
        (sr.reduce_shape("max", ("2 - m",)), lambda: np.max(np.zeros(0))),
        (sr.reduce_shape("max", ("*B", "2 - m")), lambda: np.max(np.zeros((3, 0)))),
    ]:
        assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), answer
        with pytest.raises((ValueError, TypeError)):
            made()
    # A check that refuses unless the array is empty reads it the other way: a negative count of `repeat` and
    # `tile` is likely taken, beside an axis of `2 - m`, and NumPy gives the likely shape at `m = 2`.
    for answer, made in [
        (sr.repeat(("2 - m",), -1, axis=0), lambda n: np.repeat(np.zeros(0), -1, axis=0)),
        (sr.tile(("2 - m",), -1), lambda n: np.tile(np.zeros(0), -1)),
        (sr.tile(("n", "2 - m"), (1, -1)), lambda n: np.tile(np.zeros((n, 0)), (1, -1))),
    ]:
        assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Known), answer
        for n in range(2, 5):
            likely = tuple(sr.dims.substitute(d, {"n": n, "m": 2}) for d in answer.likely.value)
            assert made(n).shape == likely
    # Beside an axis of `n`, a negative count is likely refused.
    for answer, made in [
        (sr.repeat(("n",), -1, axis=0), lambda n: np.repeat(np.zeros(n), -1, axis=0)),
        (sr.tile(("n",), -1), lambda n: np.tile(np.zeros(n), -1)),
        (sr.tile(("2 - m", "n"), (1, -1)), lambda n: np.tile(np.zeros((0, n)), (1, -1))),
    ]:
        assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), answer
        for n in range(2, 5):
            with pytest.raises(ValueError):
                made(n)


@numpy_only
def test_facts_that_hold_a_name_below_2_leave_no_likely_proof() -> None:
    # Issue #187: the likely reading takes no name to be 0 or 1, which a name the facts hold below 2 must be.
    held = sr.Facts().at_most("k", 1)
    assert sr.reshape((1,), (-1, "k")).likely.refusal.kind == "reshape-size"  # type: ignore[union-attr]
    assert sr.reshape((1,), (-1, "k"), facts=held).likely == sr.Known((sr.ANY, sr.dim("k")))
    assert sr.reshape((1,), (-1, "k"), facts=sr.Facts().at_least("k", 2)).likely.refusal.kind == "reshape-size"  # type: ignore[union-attr]
    # A name the facts fix is read as its value: with `k == 3`, `2 - m + k` is not empty wherever `m` is 2.
    assert sr.reduce_shape("max", ("2 - m + k",), facts=sr.Facts().equal("k", 3)).likely == sr.Known(())


@numpy_only
def test_sizes_of_another_parity_never_fit() -> None:
    # Issue #166: `2*n` is never `2*m + 1`, and neither of `2*n` and `2*m + 3` can be 1.
    assert sr.dims.unequal("2*n", "2*m+1") and sr.dims.unequal("n + 1", "n//2") and not sr.dims.unequal("n", "n//2")
    a, b = "2*n", "2*m + 1"
    for answer, made in [
        (sr.broadcast((a,), ("2*m + 3",)), lambda n, m: np.broadcast_shapes((2 * n,), (2 * m + 3,))),
        (sr.matmul((3, a), (b, 4)), lambda n, m: np.zeros((3, 2 * n)) @ np.zeros((2 * m + 1, 4))),
        (sr.stack([(a,), (b,)]), lambda n, m: np.stack([np.zeros(2 * n), np.zeros(2 * m + 1)])),
        (sr.concatenate([(a, 2), (b, 3)], 1), lambda n, m: np.concatenate([np.zeros((2 * n, 2)),
                                                                            np.zeros((2 * m + 1, 3))], 1)),
        (sr.dot((3, a), (b, 4)), lambda n, m: np.dot(np.zeros((3, 2 * n)), np.zeros((2 * m + 1, 4)))),
        (sr.inner((a,), (b,)), lambda n, m: np.inner(np.zeros(2 * n), np.zeros(2 * m + 1))),
        (sr.vecdot((a,), (b,)), lambda n, m: np.vecdot(np.zeros(2 * n), np.zeros(2 * m + 1))),
        (sr.tensordot((a,), (b,), 1), lambda n, m: np.tensordot(np.zeros(2 * n), np.zeros(2 * m + 1), 1)),
        (sr.broadcast_to((a,), (b,)), lambda n, m: np.broadcast_to(np.zeros(2 * n), (2 * m + 1,))),
        (sr.reshape((a,), (b,)), lambda n, m: np.zeros(2 * n).reshape(2 * m + 1)),
        (sr.index((a,), sr.Mask((b,))), lambda n, m: np.zeros(2 * n)[np.zeros(2 * m + 1, bool)]),
        (sr.reshape((3,), ("n - 1", 2, -1)), lambda n, m: np.zeros(3).reshape(n - 1, 2, -1)),
    ]:
        assert isinstance(answer, sr.Refused), answer
        for n, m in itertools.product(range(5), repeat=2):
            with pytest.raises((ValueError, IndexError)):
                made(n, m)
    # `2*m + 1` is 1 at `m = 0`, where it broadcasts: likely refused.
    for answer in (sr.broadcast((a,), (b,)), sr.where((a,), (b,), (1,))):
        assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), answer
    # `n//2` is `n` only at `n = 0`.
    answer = sr.reshape(("n",), ("n//2",))
    assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused)
    for n in range(1, 8):
        with pytest.raises(ValueError):
            np.zeros(n).reshape(n // 2)


def test_doubts_of_a_broadcast_to() -> None:
    # Issue #94: each axis in doubt names the array's size and the target's.
    n, m = sr.sym("N"), sr.sym("M")
    answer = sr.broadcast_to((n, 2), (m, 2))
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known((m, 2))
    (doubt,) = answer.doubts
    assert (doubt.kind, doubt.axis, doubt.sizes, doubt.likely) == ("broadcast-to", -2, (n, m), sr.Known(m))
    assert answer.partial == (doubt, 2)
    # One axis in doubt each, and the axes the array does not have are the target's.
    answer = sr.broadcast_to(("a", 1, "b"), ("k", "c", 4, "d"))
    assert isinstance(answer, sr.Unknown)
    a, b, c, d = (sr.dim(name) for name in "abcd")
    assert [(doubt.axis, doubt.sizes) for doubt in answer.doubts] == [(-3, (a, c)), (-1, (b, d))]
    assert answer.partial == (sr.dim("k"), answer.doubts[0], 4, answer.doubts[1])
    # Sizes that are never equal fit only where the array's is 1: the likely reading is the refusal.
    never = sr.broadcast_to(("n",), ("n + 1",))
    assert isinstance(never, sr.Unknown) and isinstance(never.likely, sr.Refused)
    refusal = never.doubts[0].likely.refusal  # type: ignore[union-attr]
    assert refusal.kind == "broadcast-to" and refusal.axis == -1 and refusal.sizes == (sr.dim("n"), sr.dim("n + 1"))
    assert never.likely == never.doubts[0].likely


def test_doubts_of_a_matmul() -> None:
    answer = sr.matmul(("b", "n", "k"), ("c", "m", "p"))
    assert isinstance(answer, sr.Unknown)
    core, batch = answer.doubts
    # The inner sizes leave no axis in the result: a doubt, not a place.
    assert core.kind == "matmul-core" and core.axis is None and core.sizes == (sr.dim("k"), sr.dim("m"))
    assert batch.kind == "matmul-batch" and batch.axis == -1
    assert answer.partial == (batch, sr.dim("n"), sr.dim("p"))


def test_refusal_names_the_sizes_that_never_fit() -> None:
    refusal = sr.broadcast((2, 3), (4, 1)).refusal
    assert refusal.axis == -2 and refusal.sizes == (2, 4)
    inner = sr.matmul((2, 3), (4, 5)).refusal
    assert inner.kind == "matmul-core" and inner.axis is None and inner.sizes == (3, 4)
    joined = sr.concatenate([(2, 3), (2, 4)], axis=0).refusal
    assert joined.kind == "join-mismatch" and joined.axis == 1 and joined.sizes == (3, 4)
    stacked = sr.stack([(2, 3), (5, 3)]).refusal
    assert stacked.kind == "stack-mismatch" and stacked.axis == 0 and stacked.sizes == (2, 5)


def test_an_unknown_of_another_sort_has_no_doubts() -> None:
    answer = sr.reduce_shape("max", ("n",), axis=0)
    assert isinstance(answer, sr.Unknown) and answer.doubts == () and answer.partial is None


def test_reshape_where_one_axis_never_agrees() -> None:
    # (n + 1, m) into (n, m): the element counts have no form to compare,
    # and they differ all the same, except where m is 0.
    answer = sr.reshape(("n + 1", "m"), ("n", "m"))
    assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused)
    assert answer.likely.refusal.kind == "reshape-size"
    for sizes in ({"n": 2, "m": 3}, {"n": 5, "m": 1}):
        with pytest.raises(ValueError):
            np.reshape(np.zeros((sizes["n"] + 1, sizes["m"])), (sizes["n"], sizes["m"]))
    assert np.reshape(np.zeros((3, 0)), (2, 0)).shape == (2, 0)
    # Two axes that differ may make up for one another: no such reading.
    swapped = sr.reshape(("n + 1", "m"), ("n", "m + 1"))
    assert isinstance(swapped, sr.Unknown) and isinstance(swapped.likely, sr.Known)


def test_reshape_into_a_multiple_of_the_elements() -> None:
    # `p` elements into `(2 * p, -1)`: NumPy raises for every p, also 0.
    for target in (("2 * p", -1), ("3 * p", -1)):
        answer = sr.reshape(("p",), target)
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "reshape-size", target
    assert isinstance(sr.reshape(("n", "m"), ("2 * n * m", -1)), sr.Refused)
    for p in (0, 1, 2, 5):
        with pytest.raises(ValueError):
            np.reshape(np.zeros(p), (2 * p, -1))
    # The same count is not a multiple greater than 1: p rows of one.
    assert not isinstance(sr.reshape(("p",), ("p", -1)), sr.Refused)
    assert not isinstance(sr.reshape(("2 * p",), ("p", -1)), sr.Refused)


def test_ufunc_arity() -> None:
    from shaperules.dtypes import ufunc_arity, ufunc_names

    for name in ufunc_names():
        ufunc = getattr(np, name)
        assert ufunc_arity(name) == (ufunc.nin, ufunc.nout), name
    assert ufunc_arity("matmul") is None


@numpy_only
def test_refusal_names_the_axis_at_fault() -> None:
    out_of_range = sr.reduce((2, 3), axis=(0, -5))
    assert out_of_range.refusal.kind == "axis-out-of-range" and out_of_range.refusal.axis == -5
    repeated = sr.reduce((2, 3), axis=(1, -1))
    assert repeated.refusal.kind == "axis-repeated" and repeated.refusal.axis == -1
    not_one = sr.squeeze((2, 3), axis=-1)
    assert not_one.refusal.kind == "squeeze-size" and not_one.refusal.axis == 1
    assert sr.matmul((2, 3), (4, 5)).refusal.axis is None


@RUNS
@given(shapes(), st.one_of(st.none(), axes), st.booleans())
def test_arg_reduce(shape: tuple[str, ...], axis: int | None, keepdims: bool) -> None:
    answer = sr.arg_reduce(seen(shape), axis, keepdims)
    check(answer, [shape], lambda real: xp.argmax(empty(real[0]), axis=axis, keepdims=keepdims))


@RUNS
@given(shapes(), st.one_of(st.none(), axes))
def test_cumulative(shape: tuple[str, ...], axis: int | None) -> None:
    answer = sr.cumulative(seen(shape), axis)
    check(answer, [shape], lambda real: xp.cumsum(empty(real[0]), axis=axis))


@RUNS
@given(shapes(), st.one_of(st.none(), st.lists(axes, max_size=5).map(tuple), st.permutations(range(4)).map(tuple)))
def test_transpose(shape: tuple[str, ...], order: tuple[int, ...] | None) -> None:
    answer = sr.transpose(seen(shape), order)
    check(answer, [shape], lambda real: xp.transpose(empty(real[0]), order))


@RUNS
@given(shapes(), axes, axes)
def test_swapaxes(shape: tuple[str, ...], first: int, second: int) -> None:
    answer = sr.swapaxes(seen(shape), first, second)
    check(answer, [shape], lambda real: xp.swapaxes(empty(real[0]), first, second))


axis_lists = st.one_of(axes, st.lists(axes, max_size=3).map(tuple))


@RUNS
@given(shapes(), axis_lists, axis_lists)
def test_moveaxis(shape: tuple[str, ...], source: object, destination: object) -> None:
    answer = sr.moveaxis(seen(shape), source, destination)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.moveaxis(empty(real[0]), source, destination))  # type: ignore[arg-type]


@RUNS
@given(shapes(), axis_arguments)
@example(("0", "0", "k", "0"), (2, 2, 4))  # MLX brings every axis into range first: IndexError for axis 4
def test_squeeze(shape: tuple[str, ...], axis: object) -> None:
    answer = sr.squeeze(seen(shape), axis)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.squeeze(empty(real[0]), axis=axis))  # type: ignore[arg-type]


@RUNS
@given(shapes(max_rank=3), axis_lists)
def test_expand_dims(shape: tuple[str, ...], axis: object) -> None:
    answer = sr.expand_dims(seen(shape), axis)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.expand_dims(empty(real[0]), axis))  # type: ignore[arg-type]


@st.composite
def reshape_targets(draw: st.DrawFn) -> tuple[str | int, ...]:
    target = list(draw(shapes(max_rank=3)))
    holes = draw(st.sampled_from([0, 0, 1, 1, 1, 2]))
    for _ in range(holes):
        target.insert(draw(st.integers(0, len(target))), -1)
    return tuple(target)


@RUNS
@given(shapes(max_rank=3), reshape_targets())
def test_reshape(shape: tuple[str, ...], target: tuple[str | int, ...]) -> None:
    asked = [-1 if d == -1 else seen([d])[0] for d in target]
    answer = sr.reshape(seen(shape), asked)
    named = [d for d in target if d != -1]

    def numpy_call(real: list[tuple[int, ...]]) -> object:
        rest = iter(real[1])
        return xp.reshape(empty(real[0]), tuple(-1 if d == -1 else next(rest) for d in target))

    check(answer, [shape, tuple(named)], numpy_call)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=0, max_size=3), st.one_of(st.none(), integers(-4, 4)))
def test_concatenate(operands: list[tuple[str, ...]], axis: int | None) -> None:
    answer = sr.concatenate([seen(s) for s in operands], axis)
    check(answer, operands, lambda real: xp.concatenate([empty(s) for s in real], axis=axis))


@numpy_only
@pytest.mark.parametrize(("name", "rule", "numpy_call", "kind", "axis"), [
    # An axis out of range is found before one named twice, in the sources and then in the destinations.
    ("moveaxis", lambda: sr.moveaxis((2, 3, 4), (0, 0, 5), (0, 1, 2)),
     lambda: np.moveaxis(empty((2, 3, 4)), (0, 0, 5), (0, 1, 2)), "axis-out-of-range", 5),
    ("moveaxis", lambda: sr.moveaxis((2, 3, 4), (1, -2, 5), (0, 1, 2)),
     lambda: np.moveaxis(empty((2, 3, 4)), (1, -2, 5), (0, 1, 2)), "axis-out-of-range", 5),
    ("moveaxis", lambda: sr.moveaxis((2, 3, 4), (0, 1, 2), (0, 0, -4)),
     lambda: np.moveaxis(empty((2, 3, 4)), (0, 1, 2), (0, 0, -4)), "axis-out-of-range", -4),
    ("moveaxis", lambda: sr.moveaxis((2, 3, 4), (0, 0, 1), (0, 1, 5)),
     lambda: np.moveaxis(empty((2, 3, 4)), (0, 0, 1), (0, 1, 5)), "axis-repeated", 0),
    ("expand_dims", lambda: sr.expand_dims((2, 3), (0, 0, 5)),
     lambda: np.expand_dims(empty((2, 3)), (0, 0, 5)), "axis-out-of-range", 5),
    # concatenate brings the axis into range for the first array, then compares each other array with it in
    # turn, its rank and then its sizes; an array with no axes after the first has another rank.
    ("concatenate", lambda: sr.concatenate([(3,), (3, 4)], 5),
     lambda: np.concatenate([empty((3,)), empty((3, 4))], 5), "axis-out-of-range", 5),
    ("concatenate", lambda: sr.concatenate([(3,), ()], 1),
     lambda: np.concatenate([empty((3,)), empty(())], 1), "axis-out-of-range", 1),
    ("concatenate", lambda: sr.concatenate([(3,), ()], 0),
     lambda: np.concatenate([empty((3,)), empty(())], 0), "join-rank", None),
    ("concatenate", lambda: sr.concatenate([(2, 3), (2, 4), (2,)], 0),
     lambda: np.concatenate([empty((2, 3)), empty((2, 4)), empty((2,))], 0), "join-mismatch", 1),
    ("concatenate", lambda: sr.concatenate([(1, 1, 1), (1, 1, 2), (2, 1, 1)], 1),
     lambda: np.concatenate([empty((1, 1, 1)), empty((1, 1, 2)), empty((2, 1, 1))], 1), "join-mismatch", 2),
    ("hstack", lambda: sr.hstack([(1, 1), (2, 1), ()]),
     lambda: np.hstack([empty((1, 1)), empty((2, 1)), empty(())]), "join-mismatch", 0),
    # Issue #150: the reductions and `normalize_axes` bring every axis into range before they look for one named
    # twice; `squeeze` meets the axes in turn. `repeat` compares the number of counts with the axis first.
    ("reduce", lambda: sr.reduce((3, 1), (0, 0, 5)),
     lambda: np.sum(empty((3, 1)), axis=(0, 0, 5)), "axis-out-of-range", 5),
    ("reduce_shape", lambda: sr.reduce_shape("median", (3, 4), (0, 0, 5)),
     lambda: np.median(empty((3, 4)), axis=(0, 0, 5)), "axis-out-of-range", 5),
    ("normalize_axes", lambda: sr.normalize_axes((0, 0, 5), 2),
     lambda: np.lib.array_utils.normalize_axis_tuple((0, 0, 5), 2), "axis-out-of-range", 5),
    ("squeeze", lambda: sr.squeeze((1, 1), (0, 0, 5)),
     lambda: np.squeeze(empty((1, 1)), (0, 0, 5)), "axis-repeated", 0),
    ("repeat", lambda: sr.repeat((3,), [1, -3], 0),
     lambda: np.repeat(empty((3,)), [1, -3], axis=0), "repeat-count", None),
    ("repeat", lambda: sr.repeat((0,), [-1, -3], 0),
     lambda: np.repeat(empty((0,)), [-1, -3], axis=0), "repeat-count", None),
])
def test_a_call_with_two_errors_is_refused_for_numpys(
    name: str, rule: Any, numpy_call: Any, kind: str, axis: int | None
) -> None:
    answer = rule()
    assert isinstance(answer, sr.Refused), answer
    assert (answer.refusal.kind, answer.refusal.axis) == (kind, axis), answer
    raised = call(numpy_call)
    assert refused_as(raised, answer.refusal.raises), raised
    # NumPy's AxisError for the axis out of range, and ValueError, not AxisError, for the others.
    assert (type(raised).__name__ == "AxisError") == (kind == "axis-out-of-range"), raised


@numpy_only
@pytest.mark.parametrize("name", sr.reduce_shape_names())
def test_a_reduction_brings_every_axis_into_range_before_it_looks_for_one_named_twice(name: str) -> None:
    # Issue #150: NumPy raises AxisError for axis 5, by every reduction that takes several axes.
    whole = getattr(np, name)
    q = () if name not in _QUANTILES else (_QUANTILES[name],)
    raised = call(lambda: whole(empty((3, 4)), *q, axis=(0, 0, 5)))
    answer = sr.reduce_shape(name, (3, 4), (0, 0, 5))
    if type(raised).__name__ != "AxisError":
        # A reduction that takes one axis refuses the tuple first.
        assert not isinstance(answer, sr.Refused) or answer.refusal.kind == "axis-not-integer", (name, answer)
        return
    assert isinstance(answer, sr.Refused), (name, answer)
    assert (answer.refusal.kind, answer.refusal.axis, answer.refusal.raises) == ("axis-out-of-range", 5, "AxisError")


@numpy_only
def test_with_a_run_two_axes_in_range_that_name_one_entry_are_refused() -> None:
    # Every axis is in range at every length of the run, so NumPy raises for the axis named twice.
    for axis in [(-1, -1, 0), (0, -1, -1)]:
        answer = sr.reduce(("*B", 3), axis)
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "axis-repeated", (axis, answer)
    # Axis 5 is out of range while the run is short: AxisError there, the axis named twice elsewhere.
    assert isinstance(sr.reduce(("*B", 3), (-1, -1, 5)), sr.Unknown)


# What NumPy's message says for each refusal of the calls below, to tell two ValueErrors apart.
_SAID = {
    "join-mismatch": "must match exactly", "join-rank": "same number of dimensions",
    "stack-mismatch": "same shape", "axis-out-of-range": "out of bounds",
    "vecdot-core": "core dimension", "vecdot-batch": "broadcast", "matmul-core": "core dimension",
    "matmul-batch": "broadcast", "repeat-count": "broadcast", "negative-size": "negative",
}


@numpy_only
@pytest.mark.parametrize(("rule", "numpy_call", "shapes", "name", "elsewhere", "at_one"), [
    # Issue #150: with a size in doubt, the refusal NumPy raises depends on it. Where the sizes in doubt differ,
    # at every value but one, the earlier check refuses, and that is the likely reading; where they are equal,
    # the later one.
    (lambda s: sr.concatenate(s, axis=1), lambda s: np.concatenate([empty(x) for x in s], axis=1),
     [(1, 1), ("m", 1), (1,)], "m", ("join-mismatch", 2), ("join-rank", 1)),
    (lambda s: sr.stack(s, axis=5), lambda s: np.stack([empty(x) for x in s], axis=5),
     [(1,), ("n",)], "n", ("stack-mismatch", 2), ("axis-out-of-range", 1)),
    (lambda s: sr.vecdot(*s), lambda s: np.vecdot(empty(s[0]), empty(s[1])),
     [(2, 4), (3, "m")], "m", ("vecdot-core", 3), ("vecdot-batch", 4)),
    (lambda s: sr.matmul(*s), lambda s: np.matmul(empty(s[0]), empty(s[1])),
     [(2, 1, 4), (3, "m", 5)], "m", ("matmul-core", 2), ("matmul-batch", 4)),
    (lambda s: sr.repeat(s[0], [1, -3], 0), lambda s: np.repeat(empty(s[0]), [1, -3], axis=0),
     [("n",)], "n", ("repeat-count", 3), ("negative-size", 2)),
])
def test_a_size_in_doubt_decides_which_refusal(
    rule: Any, numpy_call: Any, shapes: list[tuple[Any, ...]], name: str,
    elsewhere: tuple[str, int], at_one: tuple[str, int],
) -> None:
    answer = rule(shapes)
    assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), answer
    assert answer.likely.refusal.kind == elsewhere[0], answer
    for kind, value in (elsewhere, at_one):
        real = [tuple(value if d == name else d for d in s) for s in shapes]
        known = rule(real)
        assert isinstance(known, sr.Refused) and known.refusal.kind == kind, (real, known)
        raised = call(lambda real=real: numpy_call(real))
        assert refused_as(raised, known.refusal.raises), (real, raised)
        assert _SAID[kind] in str(raised), (real, kind, raised)


@numpy_only
@pytest.mark.parametrize(("rule", "numpy_call", "shapes", "likely"), [
    # The summed size and the leading axes are both in doubt: NumPy checks the summed size first, and raises for it
    # wherever it differs (#163).
    (lambda s: sr.vecdot(*s), lambda s: np.vecdot(empty(s[0]), empty(s[1])), [(2, 3), ("n+2", "m")], "vecdot-core"),
    (lambda s: sr.matmul(*s), lambda s: np.matmul(empty(s[0]), empty(s[1])), [(2, 2, 3), ("n+2", "m", 4)],
     "matmul-core"),
    # A summed size in doubt before an axis out of range: NumPy compares the sizes of each pair in turn. `n` and 0
    # differ wherever `n` is not 0; `n` and 3 have no likely reading, since they may meet (#231).
    (lambda s: sr.tensordot(*s, ([0, 1], [0, 5])), lambda s: np.tensordot(empty(s[0]), empty(s[1]), ([0, 1], [0, 5])),
     [("n", 3), (0, 4)], "tensordot-size"),
    # The sizes at axis 0 are in doubt, those at axis 2 differ at every size: NumPy names axis 0 wherever n is not 2.
    (lambda s: sr.concatenate(s, axis=1), lambda s: np.concatenate([empty(x) for x in s], axis=1),
     [("n", 1, 0), (2, 1, 1)], "join-mismatch"),
])
def test_the_likely_refusal_is_the_one_numpy_raises_at_large_sizes(
    rule: Any, numpy_call: Any, shapes: list[tuple[Any, ...]], likely: str,
) -> None:
    answer = rule(shapes)
    found = answer.likely if isinstance(answer, sr.Unknown) else answer
    assert isinstance(found, sr.Refused) and found.refusal.kind == likely, answer
    real = [tuple(sr.substitute(sr.dim(d), {"n": 9, "m": 8}) for d in s) for s in shapes]
    known = rule(real)
    assert isinstance(known, sr.Refused) and known.refusal.kind == likely, (real, known)
    raised = call(lambda: numpy_call(real))
    assert refused_as(raised, known.refusal.raises), (real, raised)
    assert _SAID.get(likely, "shape-mismatch for sum") in str(raised), (real, raised)
    check(answer, shapes, numpy_call)


@numpy_only
def test_concatenate_names_the_axis_numpy_names_at_most_sizes() -> None:
    # Issue #163: refused at every n, at axis 0 wherever n is not 2 and at axis 2 where it is.
    answer = sr.concatenate([("n", 1, 0), (2, 1, 1)], axis=1)
    assert isinstance(answer, sr.Refused) and (answer.refusal.axis, answer.refusal.sizes) == (0, (sr.dim("n"), 2))
    assert "axis 2" in answer.refusal.message
    for n, axis in ((3, 0), (2, 2)):
        assert sr.concatenate([(n, 1, 0), (2, 1, 1)], axis=1).refusal.axis == axis  # type: ignore[union-attr]
        with pytest.raises(ValueError, match=f"along dimension {axis},"):
            np.concatenate([empty((n, 1, 0)), empty((2, 1, 1))], axis=1)
    # Sizes that differ at every size before it are named as they were.
    assert sr.concatenate([(3, 1, 0), (2, "n", 1)], axis=2).refusal.axis == 0  # type: ignore[union-attr]
    assert sr.concatenate([(2, 3), ("n", 4), (2,)]).refusal.axis == 1  # type: ignore[union-attr]


@numpy_only
def test_tensordot_with_an_axis_named_twice_and_one_out_of_range() -> None:
    # NumPy 2.5 refuses the axis named twice first and 2.1 indexes the shapes first, so the answer is likely the
    # newest version's.
    answer = sr.tensordot((2, 3), (2, 3), ([0, 0], [0, 5]))
    assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused)
    assert answer.likely.refusal.kind == "tensordot-axes"
    with pytest.raises((ValueError, IndexError)):
        np.tensordot(empty((2, 3)), empty((2, 3)), ([0, 0], [0, 5]))


@numpy_only
def test_tensordot_with_two_formulas_summed_before_an_axis_out_of_range_has_no_likely_reading() -> None:
    # Found by Hypothesis. NumPy compares the sizes of each pair before it indexes the next: `k + n` and `2*m` raise
    # ValueError where they differ, and axis 1 IndexError where they are equal, as at k=7, m=8 and n=9.
    axes = ([0, 1, -1], [0, 1, -1])
    answer = sr.tensordot(("k+n",), ("2*m",), axes)
    assert isinstance(answer, sr.Unknown) and answer.likely is None, answer
    with pytest.raises(IndexError):
        np.tensordot(empty((16,)), empty((16,)), axes)
    with pytest.raises(ValueError, match="shape-mismatch"):
        np.tensordot(empty((16,)), empty((18,)), axes)
    check(answer, [("k+n",), ("2*m",)], lambda s: np.tensordot(empty(s[0]), empty(s[1]), axes))
    # An integer a formula reaches only where a name is 0 or 1 is apart at large sizes: its refusal stays the likely
    # reading (#163).
    sized = sr.tensordot(("n",), (0,), axes)
    assert isinstance(sized, sr.Unknown) and isinstance(sized.likely, sr.Refused)
    assert sized.likely.refusal.kind == "tensordot-size"


@numpy_only
@pytest.mark.parametrize(("a", "b", "axes"), [
    (("k-3", 0, 0), (4,), 3),
    ((0, "k//3+1", 0), (3,), 2),
    (("n",), (3,), ([0, 1, -1], [0, 1, -1])),
])
def test_tensordot_with_a_formula_that_may_meet_an_integer_before_an_axis_out_of_range_has_no_likely_reading(
    a: tuple[str | int, ...], b: tuple[int, ...], axes: Any,
) -> None:
    # `k - 3` and 4 differ at most sizes, where NumPy raises ValueError, and meet at k = 7, where it goes on to the
    # axis out of range and raises IndexError: the exception depends on k, and the rule bets on neither (#231).
    answer = sr.tensordot(a, b, axes)
    assert isinstance(answer, sr.Unknown) and answer.likely is None, answer
    check(answer, [a, b], lambda s: np.tensordot(empty(s[0]), empty(s[1]), axes))


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=0, max_size=3), integers(-4, 4))
def test_stack(operands: list[tuple[str, ...]], axis: int) -> None:
    answer = sr.stack([seen(s) for s in operands], axis)
    check(answer, operands, lambda real: xp.stack([empty(s) for s in real], axis=axis))


bounds = st.one_of(st.none(), st.integers(-6, 6))
# A step of 0 is NumPy's ValueError, which `index` refuses as `slice-step-zero`.
steps = st.one_of(st.none(), st.integers(-3, 3))
items = st.one_of(
    st.integers(-5, 5),
    st.builds(slice, bounds, bounds, steps),
    st.none(),
    st.just(Ellipsis),
)
keys = st.one_of(items, st.lists(items, max_size=5).map(tuple))


@RUNS
@given(shapes(), keys)
@example(("0", "k", "0", "0"), (slice(None), -4))  # MLX takes -4 of an axis of 2 as 0: into range twice (#249)
def test_index(shape: tuple[str, ...], key: object) -> None:
    answer = sr.index(seen(shape), key)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.index(empty(real[0]), key), likely=False)  # type: ignore[index]


@RUNS
@given(concrete_shapes(), keys)
def test_index_of_known_sizes(shape: tuple[int, ...], key: object) -> None:
    check(sr.index(shape, key), [shape], lambda real: xp.index(empty(real[0]), key))  # type: ignore[arg-type, index]


def _fields(answer: sr.Outcome[sr.Shape]) -> tuple[str, int | None, tuple[object, ...]]:
    assert isinstance(answer, sr.Refused), answer
    return answer.refusal.kind, answer.refusal.axis, answer.refusal.sizes


def _numpy_error(shape: tuple[int, ...], key: tuple[object, ...]) -> BaseException:
    try:
        np.empty(shape)[key]  # type: ignore[index]
    except (IndexError, ValueError) as error:
        return error
    raise AssertionError(f"NumPy takes {key} on {shape}")


@numpy_only
def test_a_slice_of_step_0_is_refused() -> None:
    # Issue #109: NumPy's ValueError, answered as `Refused` like its other index errors.
    zero = slice(None, None, 0)
    for shape, key in [
        ((3, 4), (zero,)),
        ((3, 4), (slice(None), zero)),
        (("N",), (zero,)),
        (("N", 4), (zero, 5)),
        ((3, 4, 5), (1, zero)),
        (("*B", 4), (..., zero)),
        ((3, 4), (sr.IntArray((2,)), zero)),
        ((3, 4, 5), ([0, 1], zero, [0, 1, 2])),
        ((0, 4), (sr.IntArray((2,)), zero)),
    ]:
        answer = sr.index(shape, key)  # type: ignore[arg-type]
        assert _fields(answer) == ("slice-step-zero", None, ()), (shape, key)
        assert answer.refusal.raises == "ValueError"  # type: ignore[union-attr]
    # NumPy checks the masks first, then the integers and the steps in the order written.
    assert _fields(sr.index((3, 4), (5, zero)))[0] == "index-out-of-bounds"
    assert _fields(sr.index((3, 4), (zero, sr.Mask((5,)))))[0] == "index-mask-shape"
    assert _fields(sr.index((0, 4), (sr.IntArray(()), zero)))[0] == "index-out-of-bounds"
    assert _fields(sr.index((3, 4), (zero, 0, 0)))[0] == "index-too-many"
    for shape, key in [
        ((3, 4), (5, zero)), ((3, 4), (zero, 5)), ((3, 4), (zero, [True] * 5)), ((0, 4), (np.intp(0), zero)),
    ]:
        real = _numpy_error(shape, key)
        assert sr.index(shape, key).refusal.raises == type(real).__name__, (shape, key, real)  # type: ignore[union-attr, arg-type]
    # An integer before the step that may be out of bounds: NumPy's error depends on the size.
    answer = sr.index(("n", 4), (5, zero))
    assert isinstance(answer, sr.Unknown) and _fields(answer.likely)[0] == "slice-step-zero"  # type: ignore[arg-type]
    assert answer.cases is not None
    assert _fields(answer.cases.at({"n": 3}))[0] == "index-out-of-bounds"
    assert _fields(answer.cases.at({"n": 6}))[0] == "slice-step-zero"
    with pytest.raises(ValueError, match="slice step cannot be zero"):
        sr.slice_length(3, zero)


@numpy_only
def test_a_step_that_is_a_size_may_be_0_before_a_refusal() -> None:
    # Issue #150: at step 0 NumPy raises the step's ValueError before the integer, or the arrays, after it.
    from shaperules import dim
    from shaperules import layout as L

    by_k = slice(None, None, dim("k"))
    for shape, key in [
        ((4, 4), (by_k, 9)),
        ((4, 4, 4), (by_k, [0, 1], [0, 1, 2])),
        ((4, 4, 4), (by_k, 9, slice(None, None, 0))),
        ((4, 4), (..., by_k, 9)),
    ]:
        answer = sr.index(shape, key)  # type: ignore[arg-type]
        assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused), (shape, key, answer)
        assert answer.likely.refusal.raises == "IndexError"
        for k in (0, 1):
            step = slice(None, None, k)
            real = tuple(step if item is by_k else item for item in key)
            raised = _numpy_error(shape, real)
            if answer.cases is not None:
                assert answer.cases.at({"k": k}).refusal.raises == type(raised).__name__, (key, k)  # type: ignore[union-attr]
            assert type(raised).__name__ == ("ValueError" if k == 0 else "IndexError"), (key, k, raised)
    assert sr.index((4, 4), (by_k, 9)).cases is not None  # type: ignore[union-attr]
    # On a shape with a run of axes too, and in `layout.index`, which reads the shape rule.
    assert isinstance(sr.index(("*B", 4), (..., by_k, 9)), sr.Unknown)
    viewed = L.index(L.Layout((4, 4), (4, 1)), (by_k, 9))
    assert isinstance(viewed, sr.Unknown) and _fields(viewed.likely)[0] == "index-out-of-bounds"  # type: ignore[arg-type]
    # A step of 0 anywhere before raises the same: a step that is a size changes nothing then.
    assert _fields(sr.index((4, 4), (by_k, slice(None, None, 0)))) == ("slice-step-zero", None, ())
    # Integers before the step are checked first, and a step never 0 is not a doubt.
    assert _fields(sr.index((4, 4), (9, by_k)))[:2] == ("index-out-of-bounds", 0)
    assert _fields(sr.index((4, 4), (slice(None, None, dim("k + 1")), 9)))[:2] == ("index-out-of-bounds", 1)


@numpy_only
def test_an_array_of_no_axes_is_checked_where_it_is_written() -> None:
    # Issue #150: NumPy reads a 0-d integer array as an integer, in the order written.
    shape, key = (0, 1, 0), (sr.IntArray(()), 1)
    assert _fields(sr.index(shape, key)) == ("index-out-of-bounds", 0, (0,))
    raised = _numpy_error(shape, (np.zeros((), np.intp), 1))
    assert "axis 0" in str(raised), raised
    assert _fields(sr.index((2, 1), (5, sr.IntArray(()))))[:2] == ("index-out-of-bounds", 0)


@numpy_only
def test_an_index_out_of_bounds_carries_its_axis_and_sizes() -> None:
    # Issue #110: the axis as the message counts it, then the size of the axis and the integer as written.
    for shape, key, axis, sizes in [
        ((3, 4), (5,), 0, (3, 5)),
        ((3, 4), (0, -5), 1, (4, -5)),
        ((3, 4, 5), (..., 7), 2, (5, 7)),
        ((3, 4, 5), (..., -6, slice(None)), 1, (4, -6)),
        ((2, 3, 4), (5, slice(None), [0, 1]), 0, (2, 5)),
    ]:
        assert _fields(sr.index(shape, key)) == ("index-out-of-bounds", axis, sizes)  # type: ignore[arg-type]
        message = f"index {sizes[1]} is out of bounds for axis {axis} with size {sizes[0]}"
        assert message in str(_numpy_error(shape, key))
    # After `...` on a shape with a run, the axis is counted from the back; before it, from the front.
    assert _fields(sr.index(("*B", 2), (..., 2))) == ("index-out-of-bounds", -1, (2, 2))
    assert _fields(sr.index(("*B", 4, 2), (..., -5, slice(None)))) == ("index-out-of-bounds", -2, (4, -5))
    assert _fields(sr.index((2, "*B", 4), (3, ...))) == ("index-out-of-bounds", 0, (2, 3))
    # An array of positions on an axis of size 0: the size alone.
    assert _fields(sr.index((0, 3), sr.IntArray((2,)))) == ("index-out-of-bounds", 0, (0,))
    assert _fields(sr.index((3, 0), (slice(None), sr.IntArray((2,))))) == ("index-out-of-bounds", 1, (0,))
    assert _fields(sr.index((3, 0), (slice(None), sr.IntArray(())))) == ("index-out-of-bounds", 1, (0,))
    # A named size is given as written, in the cases and the likely reading.
    n = sr.sym("n")
    answer = sr.index((n, 4), 5)
    assert isinstance(answer, sr.Unknown) and answer.cases is not None
    assert _fields(answer.cases.at({"n": 2})) == ("index-out-of-bounds", 0, (n, 5))
    assert _fields(sr.index((n, 4), (slice(None), 4))) == ("index-out-of-bounds", 1, (4, 4))


@RUNS
@given(shapes(max_rank=4), shapes(max_rank=4))
def test_dot(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    check(sr.dot(seen(a), seen(b)), [a, b], lambda real: xp.dot(empty(real[0]), empty(real[1])))


@RUNS
@given(concrete_shapes(max_rank=4), concrete_shapes(max_rank=4))
def test_dot_of_known_sizes(a: tuple[int, ...], b: tuple[int, ...]) -> None:
    check(sr.dot(a, b), [a, b], lambda real: xp.dot(empty(real[0]), empty(real[1])))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3))
def test_inner(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    check(sr.inner(seen(a), seen(b)), [a, b], lambda real: xp.inner(empty(real[0]), empty(real[1])))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3))
def test_outer(a: tuple[str, ...], b: tuple[str, ...]) -> None:
    check(sr.outer(seen(a), seen(b)), [a, b], lambda real: xp.outer(empty(real[0]), empty(real[1])))


tensordot_axes = st.one_of(
    integers(-1, 4),
    st.tuples(st.lists(st.integers(-4, 3), max_size=3), st.lists(st.integers(-4, 3), max_size=3)),
    st.tuples(st.integers(-3, 2), st.integers(-3, 2)),
)


def _check_tensordot(
    answer: sr.Outcome[sr.Shape], a: tuple[str | int, ...], b: tuple[str | int, ...], axes: object
) -> None:
    if isinstance(answer, sr.Unknown) and "depends on the NumPy version" in answer.reason:
        # A repeated axis and one out of range: NumPy 2.5 raises
        # ValueError, older versions IndexError.
        for sizes in assignments(a, b):
            real_a, real_b = at(a, sizes), at(b, sizes)
            if real_a is not None and real_b is not None:
                with pytest.raises((ValueError, IndexError)):
                    np.tensordot(empty(real_a), empty(real_b), axes)  # type: ignore[arg-type]
        return
    check(answer, [a, b], lambda real: xp.tensordot(empty(real[0]), empty(real[1]), axes))  # type: ignore[arg-type]


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), tensordot_axes)
@example(("k-3", "0", "0"), ("4",), 3)  # k - 3 and 4 meet at k = 7, so NumPy raises IndexError there (#231)
def test_tensordot(a: tuple[str, ...], b: tuple[str, ...], axes: object) -> None:
    _check_tensordot(sr.tensordot(seen(a), seen(b), axes), a, b, axes)  # type: ignore[arg-type]


@RUNS
@given(concrete_shapes(max_rank=3), concrete_shapes(max_rank=3), tensordot_axes)
def test_tensordot_of_known_sizes(a: tuple[int, ...], b: tuple[int, ...], axes: object) -> None:
    _check_tensordot(sr.tensordot(a, b, axes), a, b, axes)  # type: ignore[arg-type]


@pytest.mark.parametrize("axes", [True, False, ([True], [False]), ([1], [True])], ids=repr)
def test_tensordot_of_a_bool(axes: object) -> None:
    # A bool is not an integer the rules support, as a count or among the axes listed (#186).
    with pytest.raises(sr.UnsupportedArgument, match="tensordot: axes must be"):
        sr.tensordot((2, 3), (3, 2), axes)  # type: ignore[arg-type]


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), integers(-4, 3))
def test_vecdot(a: tuple[str, ...], b: tuple[str, ...], axis: int) -> None:
    answer = sr.vecdot(seen(a), seen(b), axis)
    check(answer, [a, b], lambda real: xp.vecdot(empty(real[0]), empty(real[1]), axis=axis))


@RUNS
@given(concrete_shapes(max_rank=3), concrete_shapes(max_rank=3), integers(-4, 3))
def test_vecdot_of_known_sizes(a: tuple[int, ...], b: tuple[int, ...], axis: int) -> None:
    check(sr.vecdot(a, b, axis), [a, b], lambda real: xp.vecdot(empty(real[0]), empty(real[1]), axis=axis))


@numpy_only
def test_dot_differs_from_matmul() -> None:
    assert sr.dot((2, 3, 4), (5, 4, 6)) == sr.Known((2, 3, 5, 6))
    assert sr.matmul((2, 3, 4), (5, 4, 6)).refusal.kind == "matmul-batch"  # type: ignore[union-attr]
    assert sr.dot((), (3, 4)) == sr.Known((3, 4))
    assert sr.matmul((), (3, 4)).refusal.kind == "matmul-scalar"  # type: ignore[union-attr]
    assert sr.dot((2, 3), (4,)).refusal.kind == "dot-core"  # type: ignore[union-attr]


operand_lists = st.lists(shapes(max_rank=3), min_size=0, max_size=3)


@RUNS
@given(operand_lists, st.sampled_from(["hstack", "vstack", "dstack", "column_stack"]))
def test_the_stacks(operands: list[tuple[str, ...]], name: str) -> None:
    answer = getattr(sr, name)([seen(s) for s in operands])
    check(answer, operands, lambda real: getattr(xp, name)([empty(s) for s in real]))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=4))
def test_broadcast_to(shape: tuple[str, ...], target: tuple[str, ...]) -> None:
    answer = sr.broadcast_to(seen(shape), seen(target))
    check(answer, [shape, target], lambda real: xp.broadcast_to(empty(real[0]), real[1]))


@RUNS
@given(concrete_shapes(max_rank=3), st.one_of(st.lists(st.integers(-1, 4), max_size=4).map(tuple), st.integers(-1, 4)))
def test_broadcast_to_of_known_sizes(shape: tuple[int, ...], target: object) -> None:
    answer = sr.broadcast_to(shape, target)  # type: ignore[arg-type]
    real = call(lambda: xp.broadcast_to(empty(shape), target))  # type: ignore[call-overload]
    if by_design(answer):
        return
    if isinstance(answer, sr.Known):
        assert real == answer.value, (answer, real)
    else:
        assert isinstance(answer, sr.Refused) and refused_as(real, answer.refusal.raises), (answer, real)


@RUNS
@given(operand_lists)
def test_broadcast_arrays(operands: list[tuple[str, ...]]) -> None:
    answer = sr.broadcast_arrays(*[seen(s) for s in operands])
    check(answer, operands, lambda real: xp.broadcast_arrays(*[empty(s) for s in real])[0] if real else empty(()))


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), shapes(max_rank=3))
def test_where(condition: tuple[str, ...], x: tuple[str, ...], y: tuple[str, ...]) -> None:
    answer = sr.where(seen(condition), seen(x), seen(y))
    check(
        answer, [condition, x, y],
        lambda real: xp.where(empty(real[0], "bool"), empty(real[1]), empty(real[2])),
    )


@RUNS
@given(shapes(max_rank=3), st.one_of(st.none(), shapes(max_rank=3)), st.one_of(st.none(), shapes(max_rank=3)))
def test_clip(a: tuple[str, ...], low: tuple[str, ...] | None, high: tuple[str, ...] | None) -> None:
    answer = sr.clip(seen(a), None if low is None else seen(low), None if high is None else seen(high))
    given_ = [s for s in (a, low, high) if s is not None]

    def real_call(real: list[tuple[int, ...]]) -> object:
        values = iter(real)
        first = empty(next(values))
        lo = None if low is None else empty(next(values))
        hi = None if high is None else empty(next(values))
        return xp.clip(first, lo, hi)

    check(answer, given_, real_call)


@RUNS
@given(shapes(max_rank=3), st.one_of(st.none(), shapes(max_rank=3), st.integers(-1, 3)))
def test_like(shape: tuple[str, ...], new_shape: object) -> None:
    answer = sr.like(seen(shape), new_shape if not isinstance(new_shape, tuple) else seen(new_shape))  # type: ignore[arg-type]
    inputs = [shape] + ([new_shape] if isinstance(new_shape, tuple) else [])

    def real_call(real: list[tuple[int, ...]]) -> object:
        wanted = real[1] if isinstance(new_shape, tuple) else new_shape
        return xp.zeros_like(empty(real[0]), shape=wanted)  # type: ignore[call-overload]

    check(answer, inputs, real_call)


widths = st.integers(0, 2)
pad_widths = st.one_of(
    widths,
    st.integers(-1, 2),
    st.tuples(widths, widths),
    st.lists(st.tuples(widths, widths), min_size=1, max_size=4),
    st.lists(st.tuples(widths), min_size=1, max_size=4),
    st.lists(widths, min_size=1, max_size=3),
)


@RUNS
@given(shapes(max_rank=3), pad_widths, st.sampled_from(["constant", "edge", "reflect", "wrap", "empty", "maximum"]))
def test_pad(shape: tuple[str, ...], pad_width: object, mode: str) -> None:
    answer = sr.pad(seen(shape), pad_width, mode)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.pad(empty(real[0]), pad_width, mode=mode))  # type: ignore[call-overload]


@RUNS
@given(concrete_shapes(max_rank=3), pad_widths, st.sampled_from(["constant", "edge", "reflect", "wrap", "empty"]))
def test_pad_of_known_sizes(shape: tuple[int, ...], pad_width: object, mode: str) -> None:
    answer = sr.pad(shape, pad_width, mode)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.pad(empty(real[0]), pad_width, mode=mode))  # type: ignore[call-overload]


optional_shapes = st.one_of(st.none(), shapes(max_rank=3))


@RUNS
@given(shapes(max_rank=3), st.integers(-1, 3), integers(-3, 2), optional_shapes, optional_shapes)
def test_diff(
    shape: tuple[str, ...], n: int, axis: int, prepend: tuple[str, ...] | None, append: tuple[str, ...] | None
) -> None:
    answer = sr.diff(
        seen(shape), n, axis, None if prepend is None else seen(prepend), None if append is None else seen(append)
    )
    inputs = [s for s in (shape, prepend, append) if s is not None]

    def real_call(real: list[tuple[int, ...]]) -> object:
        values = iter(real)
        first = empty(next(values))
        keywords = {}
        if prepend is not None:
            keywords["prepend"] = empty(next(values))
        if append is not None:
            keywords["append"] = empty(next(values))
        return xp.diff(first, n=n, axis=axis, **keywords)

    # The likely length is `size - n`, as a slice's is `size - 1`: it
    # assumes the axis is long enough, whatever `n` is.
    check(answer, inputs, real_call, likely=False)


reps = st.one_of(st.integers(-1, 3), st.lists(st.integers(-1, 3), max_size=4).map(tuple))


@RUNS
@given(shapes(max_rank=3), reps)
def test_tile(shape: tuple[str, ...], repetitions: object) -> None:
    answer = sr.tile(seen(shape), repetitions)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.tile(empty(real[0]), repetitions))  # type: ignore[arg-type]


@RUNS
@given(concrete_shapes(max_rank=3), reps)
def test_tile_of_known_sizes(shape: tuple[int, ...], repetitions: object) -> None:
    check(sr.tile(shape, repetitions), [shape], lambda real: xp.tile(empty(real[0]), repetitions))  # type: ignore[arg-type]


counts = st.one_of(st.integers(-1, 3), st.lists(st.integers(-1, 3), max_size=4))


@RUNS
@given(shapes(max_rank=3), counts, st.one_of(st.none(), integers(-3, 2)))
def test_repeat(shape: tuple[str, ...], repeats: object, axis: int | None) -> None:
    answer = sr.repeat(seen(shape), repeats, axis)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.repeat(empty(real[0]), repeats, axis=axis))  # type: ignore[call-overload]


@RUNS
@given(concrete_shapes(max_rank=3), counts, st.one_of(st.none(), integers(-3, 2)))
def test_repeat_of_known_sizes(shape: tuple[int, ...], repeats: object, axis: int | None) -> None:
    answer = sr.repeat(shape, repeats, axis)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: xp.repeat(empty(real[0]), repeats, axis=axis))  # type: ignore[call-overload]


# Counts that are sizes, of issue #95: a formula among integers, some negative.
size_counts = st.one_of(formulas(), st.integers(-1, 3))


def _counts_seen(counts: object) -> object:
    """Counts as a rule is given them: each formula a size, each integer as it is."""
    if isinstance(counts, str):
        return seen([counts])[0]
    if isinstance(counts, (list, tuple)):
        return type(counts)(_counts_seen(c) for c in counts)
    return counts


def _formulas_in(counts: object) -> tuple[str, ...]:
    """The formulas among counts, in order, as a shape the oracle assigns sizes to."""
    if isinstance(counts, str):
        return (counts,)
    if isinstance(counts, (list, tuple)):
        return tuple(f for c in counts for f in _formulas_in(c))
    return ()


def _counts_at(counts: object, sizes: tuple[int, ...]) -> object:
    """Counts with each formula replaced by its value, taken from `sizes` in order."""
    values = iter(sizes)

    def replaced(value: object) -> object:
        if isinstance(value, str):
            return next(values)
        if isinstance(value, (list, tuple)):
            return type(value)(replaced(c) for c in value)
        return value

    return replaced(counts)


def _tiled(shape: tuple[int, ...], repetitions: object) -> object:
    counts = [repetitions] if isinstance(repetitions, int) else list(repetitions)  # type: ignore[call-overload]
    at_most_elements(*shape, *counts)
    return xp.tile(empty(shape), repetitions)  # type: ignore[arg-type]


@RUNS
@given(shapes(max_rank=3), st.one_of(formulas(), st.lists(size_counts, max_size=4).map(tuple)))
# An array empty at every size, -1 beside a size of 0 and k-1 beside k: NumPy only reshapes it, once likely refused.
@example(("0", "k", "0"), ("0", -1, "k-1", 0))
def test_tile_by_sizes(shape: tuple[str, ...], repetitions: object) -> None:
    answer = sr.tile(seen(shape), _counts_seen(repetitions))  # type: ignore[arg-type]
    check(answer, [shape, _formulas_in(repetitions)], lambda real: _tiled(real[0], _counts_at(repetitions, real[1])))


@RUNS
@given(
    shapes(max_rank=3),
    st.one_of(formulas(), st.lists(size_counts, max_size=4)),
    st.one_of(st.none(), integers(-3, 2)),
)
def test_repeat_by_sizes(shape: tuple[str, ...], repeats: object, axis: int | None) -> None:
    answer = sr.repeat(seen(shape), _counts_seen(repeats), axis)  # type: ignore[arg-type]
    check(
        answer,
        [shape, _formulas_in(repeats)],
        lambda real: xp.repeat(empty(real[0]), _counts_at(repeats, real[1]), axis=axis),  # type: ignore[call-overload]
    )


size_widths = st.one_of(
    formulas(),
    st.tuples(size_counts, size_counts),
    st.lists(st.tuples(size_counts, size_counts), min_size=1, max_size=4),
    st.lists(st.tuples(size_counts), min_size=1, max_size=4),
)


@RUNS
@given(shapes(max_rank=3), size_widths, st.sampled_from(["constant", "edge", "reflect", "wrap", "empty", "maximum"]))
def test_pad_by_sizes(shape: tuple[str, ...], pad_width: object, mode: str) -> None:
    answer = sr.pad(seen(shape), _counts_seen(pad_width), mode)  # type: ignore[arg-type]
    check(
        answer,
        [shape, _formulas_in(pad_width)],
        lambda real: xp.pad(empty(real[0]), _counts_at(pad_width, real[1]), mode=mode),  # type: ignore[call-overload]
    )


@numpy_only
def test_counts_that_are_sizes() -> None:
    # The calls of issue #95: a count of size K, as code passes one.
    n, k = sr.sym("N"), sr.sym("K")
    assert sr.tile((n,), k) == sr.Known((sr.dim("K*N"),))
    assert sr.repeat((n,), k, 0) == sr.Known((sr.dim("K*N"),))
    assert sr.pad((n,), k) == sr.Known((sr.dim("N + 2*K"),))
    assert sr.tile(("n", 3), ("k", 2)) == sr.Known((sr.dim("k*n"), 6))
    assert sr.repeat((2, 3), ["k", 1], 0) == sr.Known((sr.dim("k+1"), 3))
    assert sr.pad(("h", "w"), ((0, 0), ("k", 1))) == sr.Known((sr.dim("h"), sr.dim("w+k+1")))
    assert sr.tile((n,), sr.ANY) == sr.Known((sr.ANY,))
    # A count that may be negative: Unknown, likely the answer where it is not.
    km1 = sr.dims.sub(k, 1)
    for answer in (sr.tile((n,), km1), sr.repeat((n,), km1, 0), sr.pad((n,), km1)):
        assert isinstance(answer, sr.Unknown) and "may be negative" in answer.reason, answer
        assert isinstance(answer.likely, sr.Known)
    # Facts can settle it.
    assert sr.tile((n,), km1, facts=sr.Facts().at_least("K", 1)) == sr.Known((sr.dim("K*N - N"),))
    # A count negative whatever its names are is refused as a negative integer is.
    negative = sr.dims.add(sr.dims.neg(k), -1)
    assert sr.tile((3,), negative).refusal.kind == "negative-size"  # type: ignore[union-attr]
    assert sr.repeat((3,), negative, 0).refusal.kind == "negative-size"  # type: ignore[union-attr]
    assert sr.repeat((3,), [negative, 1, 2], 0).refusal.kind == "negative-size"  # type: ignore[union-attr]
    assert sr.pad((3,), negative).refusal.kind == "pad-width"  # type: ignore[union-attr]
    # On an empty array NumPy reads no repetition, as for an integer.
    assert sr.tile((0,), negative) == sr.Known((0,))
    assert sr.repeat((0,), km1, 0) == sr.Known((0,))


@numpy_only
def test_like_with_a_size_that_may_be_negative() -> None:
    # Issue #126: NumPy refuses `zeros_like(a, shape=(-1,))`, so `(n-1,)` holds only where n is at least 1.
    answer = sr.like((3,), ("n-1",))
    assert isinstance(answer, sr.Unknown) and "may be negative" in answer.reason, answer
    assert answer.likely == sr.Known((sr.dim("n-1"),))
    assert isinstance(sr.like((3,), "2, n-1"), sr.Unknown)
    assert sr.like((3,), ("n-1",), facts=sr.Facts().at_least("n", 1)) == sr.Known((sr.dim("n-1"),))
    assert sr.like((3,), ("n-1",), facts=sr.Facts().at_most("n", 0)).refusal.kind == "negative-size"  # type: ignore[union-attr]
    assert sr.like((3,), ("n", "k+1")) == sr.Known((sr.dim("n"), sr.dim("k+1")))
    assert sr.like((3,), -1).refusal.kind == "negative-size"  # type: ignore[union-attr]


@numpy_only
def test_broadcast_to_a_size_that_may_be_negative() -> None:
    # Issue #147: as `like` does, NumPy refuses `broadcast_to(a, (-1,))`, so `(n-1,)` holds only where n is at least 1.
    for shape, target in [((1,), ("n-1",)), ((), ("n-m", 2)), (("*B", 1), ("*B", "n-1"))]:
        answer = sr.broadcast_to(shape, target)
        assert isinstance(answer, sr.Unknown) and "may be negative" in answer.reason, answer
    assert sr.broadcast_to((1,), ("n-1",)).likely == sr.Known((sr.dim("n-1"),))  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="non-negative"):
        np.broadcast_to(np.zeros(1), (-1,))
    assert sr.broadcast_to((1,), ("n-1",), facts=sr.Facts().at_least("n", 1)) == sr.Known((sr.dim("n-1"),))
    assert sr.broadcast_to((1,), ("n+1",)) == sr.Known((sr.dim("n+1"),))
    # A size negative whatever its names are is refused as -1 is.
    negative = sr.dims.add(sr.dims.neg(sr.dim("k")), -1)
    assert sr.broadcast_to((1,), (negative,)).refusal.kind == "broadcast-to-negative"  # type: ignore[union-attr]


@numpy_only
@pytest.mark.parametrize(("shape", "target", "kind"), [
    ((0, 0), ("n-1",), "broadcast-to-rank"),
    ((2, 3), ("n-1",), "broadcast-to-rank"),
    ((3,), ("n-1", 2), "broadcast-to"),
])
def test_broadcast_to_refused_whatever_the_sign_of_a_size(
    shape: tuple[int, ...], target: tuple[str, ...], kind: str
) -> None:
    # Issue #163: refused where the size is a size, and where it is negative, as `reshape` proves for the same doubt.
    answer = sr.broadcast_to(shape, target)
    assert isinstance(answer, sr.Refused) and answer.refusal.kind == kind, answer
    check(answer, [shape, target], lambda real: np.broadcast_to(np.zeros(real[0]), real[1]))
    assert sr.reshape((5,), ("n-1", 2)).refusal.kind == "reshape-size"  # type: ignore[union-attr]


RESHAPED_NEGATIVE = [
    (("a",), ("a-1",)),
    ((3, 0, 3), ("a-1", 0, 1)),
    (("b",), (0, "a-1", 0)),
    ((6,), ("a-1", 3)),
    ((6,), ("a-1", -1)),
    ((6,), ("a-1", "b-1")),
    (("a", "b"), ("a-b",)),
    ((4,), ("2*a-1",)),
    ((0,), ("a-2", 0)),
]


@numpy_only
@pytest.mark.parametrize(("shape", "newshape"), RESHAPED_NEGATIVE)
def test_reshape_a_size_that_may_be_negative(shape: tuple[Any, ...], newshape: tuple[Any, ...]) -> None:
    # Issue #147: NumPy reads a negative size as -1, to be worked out, so `a - 1` is that at a = 0.
    answer = sr.reshape(shape, newshape)
    for a in range(5):
        for b in range(5):
            sizes = {"a": a, "b": b}
            real = [sr.substitute(sr.dim(d), sizes) for d in shape]
            # A size of the new shape may be negative, which `substitute` refuses: Python works it out.
            asked = tuple(d if isinstance(d, int) else eval(d, {}, dict(sizes)) for d in newshape)
            try:
                made: object = np.zeros(real).reshape(asked).shape
            except ValueError:
                made = ValueError
            if isinstance(answer, sr.Known):
                assert made == tuple(sr.substitute(d, sizes) for d in answer.value), (sizes, answer)
            elif isinstance(answer, sr.Refused):
                assert made is ValueError, (sizes, made)
            elif answer.cases is not None:
                # No cases where a reading has none: `n` elements into `(m, -1)`.
                got = answer.cases.at(sizes)
                assert made == (got.value if isinstance(got, sr.Known) else ValueError), (sizes, answer)


@numpy_only
def test_reshape_where_a_size_may_be_negative_answers_by_its_signs() -> None:
    first = sr.reshape(("a",), ("a-1",))
    assert isinstance(first, sr.Unknown) and "may be negative" in first.reason
    assert first.likely.refusal.kind == "reshape-size"  # type: ignore[union-attr]
    assert np.zeros(0).reshape(-1).shape == (0,)
    assert first.cases.at({"a": 0}) == sr.Known((0,))  # type: ignore[union-attr]
    unfilled = sr.reshape((3, 0, 3), ("a-1", 0, 1))
    assert isinstance(unfilled, sr.Unknown) and unfilled.likely == sr.Known((sr.dim("a-1"), 0, 1))
    assert unfilled.cases.at({"a": 0}).refusal.kind == "reshape-size"  # type: ignore[union-attr]
    assert sr.reshape(("b",), (0, "a-1", 0)).cases.at({"a": 0, "b": 0}).refusal.kind == "reshape-size"  # type: ignore[union-attr]
    # Where every reading refuses, so does the call; facts that settle the sign leave one reading.
    assert sr.reshape((3,), ("n-1", 2)).refusal.kind == "reshape-size"  # type: ignore[union-attr]
    assert sr.reshape((3,), ("n-1", 2), facts=sr.Facts().at_least("n", 1)).refusal.kind == "reshape-size"  # type: ignore[union-attr]
    assert sr.reshape(("n",), ("n-1",), facts=sr.Facts().at_most("n", 0)) == sr.Known((sr.dim("n"),))


@RUNS
@given(shapes(max_rank=2), shapes(max_rank=3))
def test_searchsorted(a: tuple[str, ...], v: tuple[str, ...]) -> None:
    answer = sr.searchsorted(seen(a), seen(v))
    check(answer, [a, v], lambda real: xp.searchsorted(empty(real[0]), empty(real[1])))


kth_lists = st.lists(integers(-5, 5), max_size=3)
kths = st.one_of(integers(-5, 5), kth_lists, kth_lists.map(tuple))
partition_axes = st.one_of(st.none(), integers(-3, 2))


@RUNS
@given(st.sampled_from(["partition", "argpartition"]), shapes(max_rank=3), kths, partition_axes)
def test_partition(name: str, shape: tuple[str, ...], kth: object, axis: int | None) -> None:
    answer = getattr(sr, name)(seen(shape), kth, axis)
    check(answer, [shape], lambda real: getattr(xp, name)(empty(real[0]), kth, axis=axis))


@RUNS
@given(st.sampled_from(["partition", "argpartition"]), concrete_shapes(max_rank=3), kths, partition_axes)
def test_partition_of_known_sizes(name: str, shape: tuple[int, ...], kth: object, axis: int | None) -> None:
    answer = getattr(sr, name)(shape, kth, axis)
    check(answer, [shape], lambda real: getattr(xp, name)(empty(real[0]), kth, axis=axis))
    if isinstance(answer, sr.Refused) and answer.refusal.kind == "kth-out-of-bounds":
        # The refusal carries what NumPy's message says: the kth, after adding the size to a negative one, and the size.
        real = call(lambda: getattr(np, name)(np.zeros(shape or (1,)), kth, axis=axis))
        assert isinstance(real, ValueError)
        size, k = answer.refusal.sizes
        assert str(real) == f"kth(={k + size if k < 0 else k}) out of bounds ({size})", (answer, real)
        assert answer.refusal.axis == (None if axis is None else int(axis))


@pytest.mark.parametrize("name", ["partition", "argpartition"])
@pytest.mark.parametrize(
    "kth",
    [
        2, -5, 5, -6, (1, 3), [4, -1], [], [1, True], True, [True, False], 1.5, [1, 1.5], None, "a", [[1]], [(1,)],
        np.int64(2), np.uint8(2), np.array(2), np.array([1, 2]), np.array([], int), np.array([1, 2.0]),
        np.array([[1]]), np.True_, np.array([True]), 2**62, 2**63, 2**64 - 1, 2**64, -2**63, -2**63 - 1, 2**70,
    ],
    ids=repr,
)
@pytest.mark.parametrize("shape", [(4, 5), (0, 5), (5, 0), (), (1,), (3,)])
@pytest.mark.parametrize("axis", [-1, 0, 2, None])
def test_partition_reads_kth_as_numpy_does(name: str, kth: object, shape: tuple[int, ...], axis: int | None) -> None:
    if not supported.kth(kth):
        # A bool, a float, text, None, nested positions or a float array: no form of kth the rules support (#186).
        with pytest.raises(sr.UnsupportedArgument, match="kth must be"):
            getattr(sr, name)(shape, kth, axis)
        return
    answer = getattr(sr, name)(shape, kth, axis)
    real = call(lambda: getattr(np, name)(np.zeros(shape), kth, axis=axis))
    if isinstance(answer, sr.Known):
        assert real == answer.value, (answer, real)
    else:
        assert isinstance(answer, sr.Refused) and refused_as(real, answer.refusal.raises), (answer, real)


def test_partition_of_named_sizes() -> None:
    # The calls of issue #66.
    assert sr.partition(("n", 5), 2) == sr.Known((sr.dim("n"), 5))
    assert sr.argpartition(("n", 5), (1, 3)) == sr.Known((sr.dim("n"), 5))
    assert sr.partition(("n", 5), 2, axis=None) == sr.Known((sr.dim("5*n"),))
    unsure = sr.partition(("k",), 2)
    assert isinstance(unsure, sr.Unknown) and unsure.likely == sr.Known((sr.dim("k"),))
    assert sr.partition(("k",), 2, facts=sr.Facts().at_least("k", 3)) == sr.Known((sr.dim("k"),))
    few = sr.Facts().at_least("k", 1).at_most("k", 2)
    assert sr.partition(("k",), 2, facts=few).refusal.kind == "kth-out-of-bounds"  # type: ignore[union-attr]
    # Out of bounds wherever the array holds an element.
    assert sr.partition(("n", 5), 7).likely.refusal.kind == "kth-out-of-bounds"  # type: ignore[union-attr]
    assert sr.partition(("n + 1", 5), 7).refusal.raises == "ValueError"  # type: ignore[union-attr]
    assert sr.partition((), 0).refusal.raises == "AxisError"  # type: ignore[union-attr]
    assert sr.argpartition((), 0) == sr.Known((1,))
    with pytest.raises(TypeError):
        sr.partition((4, 5), 2, axis=True)  # type: ignore[arg-type]


def test_a_kth_out_of_bounds_carries_the_kth_the_axis_and_its_size() -> None:
    # The call of issue #81: the axis as written, and (size, kth) with the kth as written.
    refusal = sr.partition((5,), 7, 0).refusal  # type: ignore[union-attr]
    assert (refusal.kind, refusal.axis, refusal.sizes) == ("kth-out-of-bounds", 0, (5, 7))
    refusal = sr.argpartition((4, 5), (1, -6, 9), -1).refusal  # type: ignore[union-attr]
    assert (refusal.axis, refusal.sizes) == (-1, (5, -6))
    refusal = sr.partition((4, 5), [3, 4], axis=np.int64(-2)).refusal  # type: ignore[union-attr]
    assert (refusal.axis, refusal.sizes) == (-2, (4, 4))
    assert type(refusal.axis) is int
    # With axis=None, no axis, and the size of the flattened array.
    refusal = sr.partition((3, 5), 19, None).refusal  # type: ignore[union-attr]
    assert (refusal.axis, refusal.sizes) == (None, (15, 19))
    refusal = sr.argpartition((), 1, None).refusal  # type: ignore[union-attr]
    assert (refusal.axis, refusal.sizes) == (None, (1, 1))
    # A named size, in a proof from the facts, in the likely reading and in the cases.
    few = sr.Facts().at_least("k", 1).at_most("k", 2)
    refusal = sr.partition(("n + 1", "k"), 2, facts=few).refusal  # type: ignore[union-attr]
    assert (refusal.axis, refusal.sizes) == (-1, (sr.dim("k"), 2))
    unsure = sr.partition(("n", 5), 7, 1)
    assert isinstance(unsure, sr.Unknown) and isinstance(unsure.likely, sr.Refused)
    assert (unsure.likely.refusal.axis, unsure.likely.refusal.sizes) == (1, (5, 7))
    # Of several out of bounds, the first in the order written that is out at every size the refusal covers.
    several = sr.partition(("n",), (1, 3)).cases  # type: ignore[union-attr]
    assert several is not None and several.at({"n": 1}) == several.at({"n": 3})
    assert several.at({"n": 1}).refusal.sizes == (sr.dim("n"), 3)  # type: ignore[union-attr]
    cases = sr.partition(("k",), 2).cases  # type: ignore[union-attr]
    assert cases is not None
    refused = cases.at({"k": 1})
    assert isinstance(refused, sr.Refused)
    assert (refused.refusal.axis, refused.refusal.sizes) == (-1, (sr.dim("k"), 2))


@numpy_only
def test_tensordot_of_one_name_summed_against_two_sizes() -> None:
    n = sr.sym("n")
    # The call of issue #79: n must be 2 and 3 at once, so NumPy raises whatever n is.
    answer = sr.tensordot((n, n), (2, 3), ((0, 1), (0, 1)))
    assert isinstance(answer, sr.Refused) and answer.refusal.kind == "tensordot-size"
    assert answer.refusal.sizes == (n, 3) and answer.refusal.message.endswith("make n = 2")
    for value in range(6):
        with pytest.raises(ValueError):
            np.tensordot(np.zeros((value, value)), np.zeros((2, 3)), ((0, 1), (0, 1)))
    # Through another name, through a formula, and either way round.
    assert sr.tensordot(("n", "m", "m"), (2, "n", 3), 3).refusal.kind == "tensordot-size"  # type: ignore[union-attr]
    assert sr.tensordot(("n", "n+1"), (2, 4), 2).refusal.kind == "tensordot-size"  # type: ignore[union-attr]
    assert sr.tensordot((3, 2), ("n", "n"), 2).refusal.kind == "tensordot-size"  # type: ignore[union-attr]
    # The pair that cannot fit comes before an axis out of range: NumPy raises ValueError before it gets there.
    beyond = sr.tensordot(("n", "n"), (2, 3, 4), ([0, 1, 5], [0, 1, 2]))
    assert beyond.refusal.kind == "tensordot-size"  # type: ignore[union-attr]
    # Facts can make the sizes fit or not.
    bounded = sr.tensordot(("n", "m"), (2, 3), 2, facts=sr.Facts().at_least("m", 4))
    assert bounded.refusal.kind == "tensordot-size"  # type: ignore[union-attr]


@numpy_only
def test_tensordot_of_a_formula_summed_against_two_sizes() -> None:
    # A pair whose sizes differ by a multiple of one name fixes it: n + 1 against 2 makes n 1.
    # Through a formula of two names too: 2*n against 4 makes n 2, then n + m against 5 makes m 3, not 2.
    calls = [
        (("n+1", "n+1"), (2, 3)), (("2*n", "2*n"), (2, 4)), (("n+1", "n+2"), (2, 2)), (("2*n", "n+m", "m"), (4, 5, 2))
    ]
    for a, b in calls:
        answer = sr.tensordot(a, b, len(a))
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "tensordot-size", (a, b, answer)
        for n in range(5):
            for m in range(5):
                sizes = {"n": n, "m": m}
                with pytest.raises(ValueError):
                    np.tensordot(np.zeros(at(a, sizes)), np.zeros(at(b, sizes)), len(a))  # type: ignore[arg-type]
    # A whole value that fits them all: Unknown, with no likely reading taken from a formula's value, as `meet`
    # takes none; or none that fits one pair.
    fits = sr.tensordot(("2*n", "m"), (4, "n+1"), 2)
    assert isinstance(fits, sr.Unknown) and fits.likely is None
    assert sr.tensordot(("2*n", "2*n"), (3, 3), 2).refusal.kind == "tensordot-size"  # type: ignore[union-attr]
    # Values that make another size negative (`m - 3` at `m = 2`) contradict `m >= 3`, so Z3 proves refusal.
    negative = sr.tensordot(("m-3", "n", "n"), ("m", 2), 2)
    assert isinstance(negative, sr.Refused) and negative.refusal.kind == "tensordot-size"


def test_tensordot_of_names_that_some_size_fits() -> None:
    # One value fits every pair: Unknown, and the likely reading is the result where it does.
    for a, b in [(("n", "n"), (2, 2)), (("n", "m"), (2, 3)), (("n", "2*n"), (3, 6)), (("n", "n"), ("n+0", 2))]:
        answer = sr.tensordot(a, b, 2)
        assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known(()), (a, b, answer)
    answer = sr.tensordot(("n", "n", 4), (2, "m"), ((0, 1), (0, 1)))
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known((4,))
    # An axis out of range after the pairs that may fit: refused only if they fit, so Unknown.
    late = sr.tensordot(("n", "n"), (2, 2, 4), ([0, 1, 5], [0, 1, 2]))
    assert isinstance(late, sr.Unknown) and late.reason.endswith("unless sizes summed before it differ")


@numpy_only
def test_stack_of_one_name_equal_to_two_sizes() -> None:
    # The calls of issue #98: axis 0 needs M to be 2 and axis 1 needs it to be 3, so NumPy raises whatever M is.
    m, a, b = sr.sym("M"), sr.sym("A"), sr.sym("B")
    answer = sr.stack([(m, 3), (2, m)])
    assert isinstance(answer, sr.Refused) and answer.refusal.kind == "stack-mismatch"
    assert answer.refusal.axis == 1 and answer.refusal.sizes == (3, m)
    assert answer.refusal.message.endswith("make M = 2")
    joined = sr.concatenate([(a, m, 3), (b, 2, m)])
    assert isinstance(joined, sr.Refused) and joined.refusal.kind == "join-mismatch"
    assert joined.refusal.axis == 2 and joined.refusal.sizes == (3, m)
    for value in range(6):
        with pytest.raises(ValueError):
            np.stack([np.zeros((value, 3)), np.zeros((2, value))])
        with pytest.raises(ValueError):
            np.concatenate([np.zeros((1, value, 3)), np.zeros((1, 2, value))])
    # The stacks built on concatenate, runs of axes, a formula, another name and a third operand.
    assert isinstance(sr.vstack([(1, "m", 3), (1, 2, "m")]), sr.Refused)
    assert isinstance(sr.stack([("*B", "m", 3), ("*B", 2, "m")]), sr.Refused)
    assert isinstance(sr.concatenate([("*B", "a", "m", 3), ("*B", "b", 2, "m")], -3), sr.Refused)
    assert isinstance(sr.stack([("m+1", 3), (2, "2*m")]), sr.Refused)
    assert isinstance(sr.stack([("m", "n"), ("n", 2), (3, "k")]), sr.Refused)
    # One value that fits every axis is no refusal, nor is an axis joined.
    assert sr.stack([("m", 3), (3, "m")]).likely == sr.Known((2, 3, 3))  # type: ignore[union-attr]
    assert isinstance(sr.concatenate([("m", 3), (2, "m")], 0), sr.Unknown)
    assert isinstance(sr.stack([("m", "n"), (2, 3)]), sr.Unknown)
    # A refusal of its own comes first, with its own message.
    own = sr.stack([("m", "n+1"), (2, "n")])
    assert isinstance(own, sr.Refused) and "once" not in own.refusal.message


@numpy_only
@pytest.mark.parametrize("kind", [np.int64, np.intp, np.int32, np.uint8])
def test_an_axis_of_any_integer_kind(kind: object) -> None:
    # NumPy reads an axis with `operator.index`; the calls of issue #65.
    one, zero, two = kind(1), kind(0), kind(2)  # type: ignore[operator]
    calls = [
        (sr.arg_reduce((3, 4), one), np.argmax(np.zeros((3, 4)), axis=one)),
        (sr.reduce((3, 4), one), np.sum(np.zeros((3, 4)), axis=one)),
        (sr.reduce_shape("sum", (3, 4), one), np.sum(np.zeros((3, 4)), axis=one)),
        (sr.reduce_shape("argmax", (3, 4), one), np.argmax(np.zeros((3, 4)), axis=one)),
        (sr.reduce_shape("nanargmax", (3, 4), one), np.nanargmax(np.zeros((3, 4)), axis=one)),
        (sr.reduce_shape("median", (3, 4), one), np.median(np.zeros((3, 4)), axis=one)),
        (sr.reduce((), zero), np.sum(np.zeros(()), axis=zero)),
        (sr.squeeze((3, 1), one), np.squeeze(np.zeros((3, 1)), axis=one)),
        (sr.squeeze((), zero), np.squeeze(np.zeros(()), axis=zero)),
        (sr.expand_dims((3, 4), one), np.expand_dims(np.zeros((3, 4)), one)),
        (sr.moveaxis((2, 3, 4), zero, two), np.moveaxis(np.zeros((2, 3, 4)), zero, two)),
        (sr.tensordot((2, 3), (3, 4), zero), np.tensordot(np.zeros((2, 3)), np.zeros((3, 4)), zero)),
    ]
    for answer, real in calls:
        assert answer.unwrap() == np.shape(real)
    assert sr.normalize_axes(one, 3) == (1,)
    assert isinstance(sr.reduce_shape("nanmean", (), zero), sr.Unknown)
    with pytest.raises(TypeError):
        sr.reduce((3, 4), True)
    assert sr.arg_reduce((3, 4), (0, 1)).refusal.kind == "axis-not-integer"  # type: ignore[union-attr]
