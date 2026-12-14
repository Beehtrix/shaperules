"""Indexing by arrays of integers and boolean masks, held against NumPy for every assignment."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from shaperules import Known, Refused, Unknown

from .oracle import (
    LIBRARY,
    assignments,
    at,
    by_design,
    call,
    concrete_shapes,
    empty,
    formulas,
    kept_by_guard,
    matches,
    numpy_only,
    refused_as,
    satisfiable,
    seen,
    shapes,
    takes_masks,
    takes_numpy_keys,
    unmeasured,
    xp,
)
from .oracle import rules as sr
from .test_facts import facts
from .test_shape_rules import RUNS, items

# The number of elements every mask of a key selects, a name of its own.
LENGTH = "j"


@st.composite
def advanced_keys(draw: st.DrawFn, concrete: bool = False) -> list[tuple[Any, ...]]:
    """A key as a list of specs: a basic item, an array of positions, a mask, or a list."""
    some_shape = concrete_shapes(max_rank=2) if concrete else shapes(max_rank=2)
    spec: list[tuple[Any, ...]] = []
    for _ in range(draw(st.integers(1, 4))):
        kind = draw(st.sampled_from(["basic", "array", "mask", "bool", "list"]))
        if kind == "basic":
            spec.append(("basic", draw(items)))
        elif kind == "array":
            spec.append(("array", draw(some_shape)))
        elif kind == "mask":
            spec.append(("mask", draw(some_shape), draw(st.booleans())))
        elif kind == "bool":
            spec.append(("basic", draw(st.booleans())))
        else:
            spec.append(("list", draw(st.integers(1, 3))))
    return spec


def rule_key(spec: list[tuple[Any, ...]], length: object) -> tuple[Any, ...]:
    key: list[Any] = []
    for entry in spec:
        if entry[0] == "basic":
            key.append(entry[1])
        elif entry[0] == "array":
            key.append(sr.IntArray(seen(entry[1])))
        elif entry[0] == "mask":
            mask = sr.Mask(seen(entry[1]), length)
            key.append(~mask if entry[2] else mask)
        else:
            key.append([0] * entry[1])
    return tuple(key)


def real_key(spec: list[tuple[Any, ...]], sizes: dict[str, int]) -> tuple[Any, ...] | None:
    key: list[Any] = []
    for entry in spec:
        if entry[0] == "basic":
            key.append(entry[1])
        elif entry[0] == "array":
            shape = at(entry[1], sizes)
            if shape is None:
                return None
            key.append(np.zeros(shape, np.intp))
        elif entry[0] == "mask":
            shape = at(entry[1], sizes)
            if shape is None or sizes[LENGTH] > int(np.prod(shape)):
                return None
            mask = np.arange(int(np.prod(shape))).reshape(shape) < sizes[LENGTH]
            key.append(~mask if entry[2] else mask)
        else:
            key.append([0] * entry[1])
    return tuple(key)


def check_advanced(
    shape: tuple[Any, ...],
    spec: list[tuple[Any, ...]],
    length: object,
    facts: sr.Facts | None = None,
) -> None:
    answer = sr.index(seen(shape), rule_key(spec, length), facts=facts)
    inputs = [shape, (length,)] + [entry[1] for entry in spec if entry[0] in ("array", "mask")]
    cases = answer.cases if isinstance(answer, Unknown) else None
    for sizes in assignments(*inputs):
        sizes.setdefault(LENGTH, length if isinstance(length, int) else 0)
        # `holds` passes a fact over a name the sizes leave out; `satisfiable` asks for some size of it (#222).
        if facts is not None and not (facts.holds(sizes) and satisfiable(facts, sizes)):
            continue
        real_shape = at(shape, sizes)
        key = real_key(spec, sizes)
        if real_shape is None or key is None:
            continue
        real = call(lambda real_shape=real_shape, key=key: xp.index(empty(real_shape), key))  # type: ignore[misc]
        if unmeasured(real):
            continue
        where = f"at {sizes}, shape {real_shape}, key {key}: numpy gave {real!r}, rule said {answer}"
        if cases is not None:
            for split in cases.splits:
                for case in split.cases:
                    held = case.when.holds(sizes)
                    assert eval(str(case.when), {}, dict(sizes)) == held, f"{case.when} printed differs at {sizes}"
                holding = [case for case in split.cases if case.when.holds(sizes)]
                assert len(holding) == 1, f"at {sizes}: {len(holding)} cases of {split} hold"
            claimed = cases.at(sizes)
            where_cases = f"at {sizes}, shape {real_shape}, key {key}: numpy gave {real!r}, cases said {claimed}"
            if isinstance(claimed, Known):
                assert not isinstance(real, BaseException), where_cases
                assert matches(claimed.value, sizes, real), where_cases
            else:
                assert refused_as(real, claimed.refusal.raises), where_cases
        if isinstance(answer, Known):
            assert not isinstance(real, BaseException), where
            assert matches(answer.value, sizes, real), where
        elif isinstance(answer, Refused):
            assert refused_as(real, answer.refusal.raises), where


@RUNS
@given(shapes(max_rank=4), advanced_keys())
def test_index_by_arrays_and_masks(shape: tuple[str, ...], spec: list[tuple[Any, ...]]) -> None:
    check_advanced(shape, spec, LENGTH)


@RUNS
@given(shapes(max_rank=4), advanced_keys(), facts())
@example(  # k == n == m: at k = 0, m = 2 NumPy refuses, and the facts rule that out (#222)
    ("0", "0"),
    [("array", ("k+k", "0")), ("array", ("k+m", "k")), ("basic", False)],
    sr.Facts().at_most("k", "n").at_most("n", "k").at_most("n", "m").at_most("m", "n"),
)
@example(("k", "j"), [("basic", -4)], sr.Facts())  # MLX takes -4 of an axis of 2 as 0: into range twice (#249)
def test_index_by_arrays_and_masks_with_facts(
    shape: tuple[str, ...], spec: list[tuple[Any, ...]], given: sr.Facts
) -> None:
    check_advanced(shape, spec, LENGTH, facts=given)


@RUNS
@given(concrete_shapes(max_rank=4), advanced_keys(concrete=True), st.integers(0, 4))
@example((0, 0), [("array", ())], 0)  # MLX's gather from an empty axis: Unknown by its profile
@example((2, 0), [("basic", -4)], 0)  # MLX takes -4 of an axis of 2 as 0: into range twice (#249)
@example((3,), [("basic", slice(None, 5, 0))], 0)  # MLX's step of 0 ends its process on x86-64 (#249)
def test_index_by_arrays_and_masks_of_known_sizes(
    shape: tuple[int, ...], spec: list[tuple[Any, ...]], length: int
) -> None:
    for entry in spec:
        if entry[0] == "mask" and length > int(np.prod(entry[1])):
            return
    answer = sr.index(shape, rule_key(spec, length))
    if isinstance(answer, Unknown) and "from NumPy 2.3" in answer.reason:
        # Positions on an empty axis, in a result with no elements: NumPy
        # 2.3 raises IndexError, older versions let them pass with a
        # DeprecationWarning. No answer holds for both; the likely reading
        # is the newer one.
        assert isinstance(answer.likely, Refused), answer
        key = real_key(spec, {LENGTH: length})
        if np.lib.NumpyVersion(np.__version__) >= "2.3.0" and key is not None:
            real = call(lambda: xp.index(empty(shape), key))
            assert isinstance(real, IndexError), (shape, key, real)
        return
    if not kept_by_guard(answer) and not by_design(answer):
        # Another library's rules answer Unknown for known sizes only where a guard keeps a bug of the library,
        # or where its profile leaves the answer open, as torch's several `...`.
        assert not isinstance(answer, Unknown), answer
    check_advanced(shape, spec, length)


@takes_masks
def test_one_mask_one_length() -> None:
    n = sr.sym("n")
    mask = sr.Mask((n,))
    x, y = sr.index((n, 3), mask).unwrap(), sr.index((n,), mask).unwrap()
    assert x[0] == y[0] == mask.length
    assert sr.concatenate([sr.index((n,), mask).unwrap(), sr.index((n,), ~mask).unwrap()]) == Known((n,))
    assert sr.index((n,), sr.Mask((n,))).unwrap() != y


@numpy_only
def test_where_the_advanced_axes_go() -> None:
    i = sr.IntArray((5,))
    assert sr.index((2, 3, 4), (0, slice(None), [0, 1])) == Known((2, 3))
    assert sr.index((2, 3, 4), (slice(None), i, i)) == Known((2, 5))
    assert sr.index((2, 3, 4), (i, ..., i)) == Known((5, 3))
    assert sr.index((2, 3, 4), (slice(None), i, ..., i)) == Known((5, 2))
    assert sr.index((2, 3, 4), (True,)) == Known((1, 2, 3, 4))
    assert sr.index((2, 3), [True, False]) == Known((1, 3))
    assert sr.index((2, 3), sr.Mask((3,))).refusal.kind == "index-mask-shape"  # type: ignore[union-attr]
    assert sr.index((2, 3), ([0, 1], [0, 1, 2])).refusal.kind == "index-broadcast"  # type: ignore[union-attr]
    assert sr.index((0, 3), sr.IntArray((2,))).refusal.kind == "index-out-of-bounds"  # type: ignore[union-attr]
    assert sr.index((0, 3), sr.IntArray((0,))) == Known((0, 3))


def test_nonzero_flatnonzero_argwhere() -> None:
    mask = sr.Mask(("n", 3))
    k = mask.length
    assert sr.nonzero(mask) == Known((k,))
    assert sr.flatnonzero(mask) == Known((k,))
    assert sr.argwhere(mask) == Known((k, 2))
    assert sr.nonzero(sr.Mask((), 1)).refusal.kind == "nonzero-scalar"  # type: ignore[union-attr]
    real = np.ones((2, 3), bool)
    real[0, 0] = False
    assert len(np.nonzero(real)) == 2 and np.nonzero(real)[0].shape == (5,)
    assert np.argwhere(real).shape == (5, 2) and np.flatnonzero(real).shape == (5,)
    assert sr.argwhere(sr.Mask((2, 3), 5)) == Known((5, 2))


# Doubts where a mask or index arrays meet sizes that may differ (issue #94).


@numpy_only
def test_a_mask_that_may_not_fit_names_its_axis() -> None:
    n, k = sr.sym("n"), sr.sym("k")
    mask = sr.Mask((k,))
    answer = sr.index((n, 3), mask)
    assert isinstance(answer, Unknown)
    assert answer.likely == Known((mask.length, 3))
    (doubt,) = answer.doubts
    assert (doubt.kind, doubt.axis, doubt.sizes, doubt.likely) == ("index-mask-shape", 0, (k, n), Known(n))
    assert answer.partial == (mask.length, 3)
    # An integer among the sizes is the likely size, as `meet` gives it.
    (doubt,) = sr.index((n,), [True, False]).doubts  # type: ignore[union-attr]
    assert doubt.likely == Known(2)
    facts = sr.Facts().at_least("k", 1)
    answer = sr.index((n, 3), mask, facts=facts)
    assert isinstance(answer, Unknown) and answer.likely == Known((mask.length, 3)) and len(answer.doubts) == 1


def test_index_arrays_that_may_not_broadcast_name_their_axes() -> None:
    n, m, k, p = (sr.sym(x) for x in "nmkp")
    answer = sr.index((n, m), (sr.IntArray((k,)), sr.IntArray((p,))))
    assert isinstance(answer, Unknown)
    assert answer.likely == Known((k,))
    (doubt,) = answer.doubts
    assert (doubt.kind, doubt.axis, doubt.sizes, doubt.likely) == ("index-broadcast", -1, (k, p), Known(k))
    answer = sr.index((4, 5), (sr.IntArray((2, k)), sr.IntArray((p, 3))))
    assert isinstance(answer, Unknown)
    assert [(d.axis, d.sizes, d.likely) for d in answer.doubts] == [(-2, (2, p), Known(2)), (-1, (k, 3), Known(3))]
    assert answer.likely == Known((2, 3))
    assert answer.partial == answer.doubts
    # Sizes never equal fit only where one is 1: the likely reading is the refusal.
    answer = sr.index((n, m), (sr.IntArray((n,)), sr.IntArray((sr.dim("n + 1"),))))
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused)
    assert answer.doubts[0].kind == "index-broadcast"


# Runs of axes beside index arrays and masks (issue #92).


@takes_masks
@takes_numpy_keys
def test_index_arrays_beside_a_run() -> None:
    run, k, n = sr.Run("B"), sr.sym("k"), sr.sym("n")
    assert sr.index((7, run), (sr.IntArray((k,)),)) == Known((k, run))
    answer = sr.index((run, n, n), (..., sr.IntArray((3,)), sr.IntArray((3,))))
    assert isinstance(answer, Unknown) and answer.likely == Known((run, 3))
    assert answer.reason == sr.index((n, n), (sr.IntArray((3,)), sr.IntArray((3,)))).reason.replace(  # type: ignore[union-attr]
        "axis 0", "axis -2"
    ).replace("axis 1", "axis -1")
    assert sr.index((run, 5, 5), (..., sr.IntArray((3,)), [0, 1, 2])) == Known((run, 3))
    # Separated by `...`, the arrays' result goes in front. torch keeps them together where the `...` stands for no
    # axis, so where it stands for the run alone the answer depends on the run's length.
    apart = sr.index((4, run, 5), (sr.IntArray((3,)), ..., sr.IntArray((3,))))
    assert isinstance(apart, Unknown) if LIBRARY == "torch" else apart == Known((3, run))
    assert sr.index((4, run, 5), (sr.Mask((4,), 2), ..., 0)) == Known((2, run))
    refusal = sr.index((run, 2), (..., sr.Mask((3,))))
    assert isinstance(refusal, Refused) and refusal.refusal.axis == -1
    # An array that takes an axis of the run depends on its length.
    assert isinstance(sr.index((run, 5), (sr.IntArray((3,)), 0)), Unknown)
    assert isinstance(sr.index((run,), sr.IntArray((3,))), Unknown)
    assert sr.index((run,), True) == Known((1, run))


# Slice bounds that are sizes (issue #93).


@takes_numpy_keys
def test_a_slice_bound_that_is_a_size() -> None:
    n, k = sr.sym("n"), sr.sym("k")
    answer = sr.index((n,), slice(None, k))
    assert isinstance(answer, Unknown) and answer.likely == Known((k,))
    assert answer.cases is not None and [str(c.when) for c in answer.cases.expanded()] == ["k <= n", "k >= n+1"]
    facts = sr.Facts().at_most("k", "n")
    assert sr.index((n,), slice(None, k), facts=facts) == Known((k,))
    assert sr.index((n,), slice(None, sr.dim("n + 1"))) == Known((n,))
    assert sr.index((n,), slice(sr.dim("n + 2"), None)) == Known((0,))
    assert sr.slice_length(n, slice(None, sr.dim("n - 1"))).likely == Known(sr.dim("n - 1"))  # type: ignore[union-attr]
    assert sr.slice_length(n, slice(None, sr.dims.neg(k))).likely == Known(sr.dim("n - k"))  # type: ignore[union-attr]
    assert sr.slice_length(n, slice(None, None, k)).likely == Known(sr.ANY)  # type: ignore[union-attr]
    # A name is large beside an axis of known size, so the stop is likely past its end (issue #166).
    assert sr.slice_length(10, slice(None, k)).likely == Known(10)  # type: ignore[union-attr]
    for bad in ("k", 1.0):
        with pytest.raises(TypeError):
            sr.index((n,), slice(None, bad))


def _bound_value(bound: Any, sizes: dict[str, int]) -> Any:
    if bound is None or isinstance(bound, int):
        return bound
    return int(sr.forms.evaluate(bound, sizes))


sized_bounds = st.one_of(
    st.none(),
    st.integers(-4, 4),
    formulas(hidden=()).map(sr.dim),
    formulas(hidden=()).map(lambda f: sr.dims.neg(sr.dim(f))),
)


@RUNS
@given(
    shapes(max_rank=2),
    st.lists(st.tuples(sized_bounds, sized_bounds, st.sampled_from([None, 1, 2, 3, -1, -2])), min_size=1, max_size=2),
)
def test_slices_by_sizes(shape: tuple[str, ...], spec: list[tuple[Any, Any, Any]]) -> None:
    key = tuple(slice(*parts) for parts in spec)
    answer = sr.index(seen(shape), key)
    cases = answer.cases if isinstance(answer, Unknown) else None
    names = [tuple(sr.dims.names(b)) for parts in spec for b in parts[:2] if b is not None and not isinstance(b, int)]
    for sizes in assignments(shape, *names):
        real_shape = at(shape, sizes)
        if real_shape is None:
            continue
        real_key = tuple(slice(*(_bound_value(b, sizes) for b in parts)) for parts in spec)
        real = call(lambda real_shape=real_shape, real_key=real_key: xp.index(empty(real_shape), real_key))  # type: ignore[misc]
        where = f"at {sizes}, shape {real_shape}, key {real_key}: numpy gave {real!r}, rule said {answer}"
        claimed = cases.at(sizes) if cases is not None else answer
        if isinstance(claimed, Known):
            assert not isinstance(real, BaseException), where
            assert matches(claimed.value, sizes, real), where
        elif isinstance(claimed, Refused):
            assert refused_as(real, claimed.refusal.raises), where


# Slices with one length at every size, and likely lengths that are never negative (issue #130).


def _length(size: str, item: slice, sizes: dict[str, int]) -> int:
    """The length NumPy gives a slice of an axis, at one assignment of the names."""
    start, stop = (_bound_value(b, sizes) for b in (item.start, item.stop))
    return int(np.empty(_bound_value(sr.dim(size), sizes))[start:stop:item.step].shape[0])


@numpy_only
@pytest.mark.parametrize(
    ("size", "item", "length"),
    [
        ("n", slice(5, 2), 0),
        ("n", slice(-1, None, -1), "n"),
        ("n", slice(-1, None, -2), "(n+1)//2"),
        ("n", slice(None, -1, 2), "n//2"),
        ("n + 2", slice(None, 3, 3), 1),
        ("n", slice(sr.dim("n + 1"), 6), 0),
        ("n", slice(sr.dim("k"), sr.dim("k")), 0),
        ("n", slice(sr.dim("k"), sr.dim("k + 2"), -1), 0),
        ("n + m", slice(sr.dim("m // 2"), None), "n + m - m // 2"),
        ("0", slice(None, sr.dim("n - 1")), 0),
        ("0", slice(sr.dims.neg(sr.dim("k")), sr.dim("n")), 0),
        ("0", slice(sr.dim("k"), None, -1), 0),
    ],
)
def test_a_slice_with_one_length_is_known(size: str, item: slice, length: int | str) -> None:
    assert sr.slice_length(size, item) == Known(sr.dim(length))
    assert sr.index((size,), item) == Known((sr.dim(length),))
    for n in range(12):
        for other in range(6):
            sizes = {"n": n, "m": other, "k": other}
            assert _length(size, item, sizes) == _bound_value(sr.dim(length), sizes), (sizes, item)


@numpy_only
@pytest.mark.parametrize(
    ("item", "likely"),
    [
        (slice(-2, 5), 0),
        (slice(sr.dims.neg(sr.dim("k")), 5), 0),
        (slice(sr.dim("k"), 2), 0),
        (slice(5, None, -1), 6),
        (slice(-7, 2, -1), "n - 9"),
        (slice(1, None), "n - 1"),
        (slice(sr.dim("1 - k"), None), "k - 1"),
        (slice(sr.dim("k - n"), None), "n - k"),
        (slice(None, sr.dim("n + 1 - k")), "n + 1 - k"),
        # Backward, with a bound that is a size (issue #190).
        (slice(sr.dim("k"), None, -1), "k + 1"),
        (slice(sr.dim("k"), None, -2), "(k + 2)//2"),
        (slice(None, sr.dim("k"), -1), "n - 1 - k"),
        (slice(sr.dim("n - k"), sr.dim("k"), -1), "n - 2*k"),
    ],
)
def test_a_likely_length_is_the_length_on_a_long_axis(item: slice, likely: int | str) -> None:
    answer = sr.slice_length("n", item)
    assert isinstance(answer, Unknown) and answer.likely == Known(sr.dim(likely)), answer
    sizes = {"n": 1000, "k": 37}
    assert _length("n", item, sizes) == _bound_value(sr.dim(likely), sizes)


@numpy_only
def test_a_likely_length_counts_from_no_start_before_the_axis() -> None:
    # Issue #152: `(n-1)[-n:2]` starts at 0, not at -1.
    answer = sr.slice_length("n - 1", slice(sr.dim("-n"), 2))
    assert isinstance(answer, Unknown) and answer.likely == Known(2), answer
    for n in range(3, 12):
        assert _length("n - 1", slice(sr.dim("-n"), 2), {"n": n}) == 2


@numpy_only
def test_a_slice_whose_bound_is_a_size_reads_it_as_numpy_does() -> None:
    # Issue #166: one formula at every size is Known, and a likely length holds wherever no name is 0 or 1.
    n, m = sr.dim("n"), sr.dim("m")
    known = [
        ("n - m", slice(sr.dims.neg(n), None), "n - m"),
        ("(m + 2)//3", slice(None, m), "(m + 2)//3"),
        ("n", slice(sr.dims.neg(sr.dim("2*n")), None), "n"),
        ("n", slice(sr.dims.neg(sr.dim("n + 1")), None), "n"),
    ]
    for size, item, length in known:
        assert sr.slice_length(size, item) == Known(sr.dim(length)), (size, item)
        for sizes in ({"n": a, "m": b} for a in range(8) for b in range(8)):
            if _bound_value(sr.dim(size), sizes) >= 0:
                assert _length(size, item, sizes) == _bound_value(sr.dim(length), sizes), (size, item, sizes)
    answer = sr.slice_length(3, slice(None, m))
    assert isinstance(answer, Unknown) and answer.likely == Known(3), answer
    for value in range(3, 9):
        assert _length("3", slice(None, m), {"m": value}) == 3
    # With `a >= 1` the slice starts at the end of an axis of 1: nothing is selected.
    a, b = sr.dim("a"), sr.dim("b")
    assert sr.slice_length(1, slice(a, b), facts=sr.Facts().at_least("a", 1)) == Known(0)
    assert sr.slice_length(1, slice(a, b)).likely == Known(0)  # type: ignore[union-attr]
    for start in range(1, 4):
        for stop in range(4):
            assert np.empty(1)[start:stop].shape == (0,)


@numpy_only
def test_a_bound_past_intp_is_unsupported() -> None:
    with pytest.raises(sr.UnsupportedArgument):
        sr.partition(("n",), 2**63)
    assert sr.partition(("n",), 2).likely == Known((sr.dim("n"),))  # type: ignore[union-attr]


@numpy_only
def test_positions_on_an_empty_axis_are_likely_refused() -> None:
    answer = sr.index((0,), sr.IntArray(("n",)))
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused), answer
    assert answer.likely.refusal.raises == "IndexError"
    assert np.empty(0)[np.zeros(0, int)].shape == (0,)
    for n in range(1, 4):
        with pytest.raises(IndexError):
            np.empty(0)[np.zeros(n, int)]
    # An axis that may be empty is likely not.
    assert sr.index(("p",), sr.IntArray(("n",))).likely == Known((sr.dim("n"),))  # type: ignore[union-attr]


@numpy_only
def test_a_mask_with_no_elements_selects_none() -> None:
    assert sr.Mask((0,)).length == 0 and sr.Mask(("n", 0)).length == 0
    assert sr.index((4, 3), sr.Mask((0,))) == Known((0, 3))
    assert np.empty((4, 3))[np.zeros(0, bool)].shape == (0, 3)
    assert sr.nonzero(sr.Mask((0, 3))) == Known((0,))
    assert sr.argwhere(sr.Mask((2, 0))) == Known((0, 2))


INDEX_LIMITS = [
    ((), (True,) * 63),
    ((), (True,) * 64),
    ((2,), (True,) * 64),
    ((1,), (True,) * 64),
    ((0,), (True,) * 64),
    ((2,), (True,) * 64 + (slice(0, 1),)),
    ((2,), (True,) * 64 + (slice(0, 0),)),
    ((2,), (True,) * 65),
    ((3, 4), (True,) * 64 + (Ellipsis,)),
    ((1, 2), (True,) * 63 + ([0, 1], slice(None))),
    ((1,), (True,) * 63 + ([0],)),
    ((2, 1), ([True, True],) + (True,) * 63),
    ((2, 1), ([True, True],) + (True,) * 62),
    ((1,) * 64, (0,) * 64 + (None,) * 64),
    ((1,) * 64, (0,) * 64 + (None,) * 64 + (Ellipsis,)),
    ((), (None,) * 129),
    ((2,), (True,) * 64 + (None,)),
    ((1,), (True,) * 64 + (None,)),
]


@numpy_only
@pytest.mark.parametrize(("shape", "key"), INDEX_LIMITS)
def test_index_holds_numpys_limits_of_a_key(shape: tuple[int, ...], key: tuple[Any, ...]) -> None:
    # Issue #147: more than 128 items in a key, or more than 64 index arrays (63 where the axes left hold one element).
    answer = sr.index(shape, key)
    real = tuple(np.array(item) if isinstance(item, list) else item for item in key)
    try:
        made: object = np.zeros(shape)[real].shape
    except IndexError:
        made = IndexError
    if isinstance(answer, Known):
        assert made == answer.value
    else:
        assert isinstance(answer, Refused) and answer.refusal.raises == "IndexError" and made is IndexError, answer


@numpy_only
def test_index_arrays_where_the_axes_left_may_hold_one_element() -> None:
    answer = sr.index(("n",), (True,) * 64)
    assert isinstance(answer, Unknown) and answer.likely == Known((1, sr.dim("n")))
    assert answer.cases is not None
    assert isinstance(answer.cases.at({"n": 1}), Refused) and answer.cases.at({"n": 2}) == Known((1, 2))
    assert answer.cases.at({"n": 0}) == Known((1, 0))
    assert sr.index(("*B", 2), (True,) * 64) == Known((1, sr.Run("B"), 2))
    assert isinstance(sr.index(("*B",), (True,) * 64), Unknown)
    assert sr.index((), (True,) * 64).refusal.kind == "index-arrays"  # type: ignore[union-attr]
    assert sr.index((), (None,) * 129).refusal.kind == "index-too-many"  # type: ignore[union-attr]
    # NumPy reads the steps of the slices first.
    assert sr.index((2,), (True,) * 65 + (slice(None, None, 0),)).refusal.kind == "slice-step-zero"  # type: ignore[union-attr]
    # A step that is a size may be 0, where NumPy raises its ValueError first: likely the IndexError (issue #190).
    doubted = sr.index((5,), (True,) * 65 + (slice(None, None, sr.dim("k")),))
    assert isinstance(doubted, Unknown) and isinstance(doubted.likely, Refused), doubted
    assert doubted.likely.refusal.kind == "index-arrays" and doubted.cases is not None
    for k, kind in ((0, "slice-step-zero"), (1, "index-arrays"), (2, "index-arrays")):
        got = doubted.cases.at({"k": k})
        assert isinstance(got, Refused) and got.refusal.kind == kind, (k, got)
        with pytest.raises(ValueError if k == 0 else IndexError):
            np.zeros(5)[(True,) * 65 + (slice(None, None, k),)]


# The fault NumPy meets first: masks, then integers, then the broadcast, then each array's positions (issue #163).


def numpy_key(key: tuple[Any, ...]) -> tuple[Any, ...]:
    """The key NumPy is given for a key of the rule: an array of zeros, a mask of as many true elements as given."""
    real: list[Any] = []
    for item in key:
        if isinstance(item, sr.Mask):
            count = item.length if isinstance(item.length, int) else 0
            real.append(np.arange(int(np.prod(item.shape))).reshape(item.shape) < count)
        elif isinstance(item, sr.IntArray):
            real.append(np.zeros(item.shape, np.intp))
        else:
            real.append(item)
    return tuple(real)


def numpy_answer(shape: tuple[int, ...], key: tuple[Any, ...]) -> object:
    try:
        return np.zeros(shape)[numpy_key(key)].shape
    except (IndexError, ValueError) as error:
        return error


ONE_MASK = sr.Mask((1,) * 64, 1)


@numpy_only
@pytest.mark.parametrize(
    ("shape", "key", "expected"),
    [
        # A mask alone, of all the array's axes and elements, is one index: no limit of index arrays.
        ((1,) * 64, (ONE_MASK,), (1,)),
        ((2,) + (1,) * 63, (sr.Mask((2,) + (1,) * 63, 2),), (2,)),
        ((0,) + (1,) * 63, (sr.Mask((0,) + (1,) * 63),), (0,)),
        # Anything beside it, or another number of elements, makes it an index array per axis.
        ((1,) * 64, (ONE_MASK, Ellipsis), "index-arrays"),
        ((1,) * 64, (ONE_MASK, None), "index-arrays"),
        ((2,) + (1,) * 63, (sr.Mask((0,) + (1,) * 63),), "index-arrays"),
        # A mask that does not fit is refused for that first.
        ((2,) + (1,) * 63, (ONE_MASK,), "index-mask-shape"),
    ],
)
def test_a_mask_of_every_element_is_one_index(shape: tuple[int, ...], key: tuple[Any, ...], expected: object) -> None:
    answer = sr.index(shape, key)
    real = numpy_answer(shape, key)
    if isinstance(expected, tuple):
        assert answer == Known(expected) and real == expected, (answer, real)
    else:
        assert isinstance(answer, Refused) and answer.refusal.kind == expected, answer
        assert isinstance(real, IndexError), real
    assert sr.index((1,) * 64, ONE_MASK) == Known((1,))


@numpy_only
def test_a_mask_of_every_element_with_sizes_in_doubt() -> None:
    n = sr.sym("n")
    assert sr.index((n,) + (1,) * 63, sr.Mask((n,) + (1,) * 63, "j")) == Known((sr.dim("j"),))
    # Equal elements only at n = 0: likely an index array per axis, 64 of them.
    answer = sr.index((n,) + (1,) * 63, sr.Mask((0,) + (1,) * 63))
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused), answer
    assert answer.likely.refusal.kind == "index-arrays"


@numpy_only
@pytest.mark.parametrize(
    ("shape", "key", "kind", "axis"),
    [
        # The masks before the integers, wherever they stand.
        ((2, 2), (-5, sr.Mask((1,))), "index-mask-shape", 1),
        ((0, 0), (0, sr.Mask((3,))), "index-mask-shape", 1),
        ((3, 3), (sr.Mask((2,)), sr.Mask((4,))), "index-mask-shape", 0),
        # The integers before the broadcast, wherever they stand.
        ((1, 1, 1), (sr.IntArray((3,)), 4, sr.IntArray((2,))), "index-out-of-bounds", 1),
        ((3, 3, 3), (sr.IntArray((2,)), sr.IntArray((3,)), 7), "index-out-of-bounds", 2),
        ((0, 2, 2), (sr.IntArray(()), sr.IntArray((2,)), sr.IntArray((3,))), "index-out-of-bounds", 0),
        # The masks before the broadcast.
        ((2, 2, 3), (sr.IntArray((2,)), sr.IntArray((3,)), sr.Mask((2,))), "index-mask-shape", 2),
        # The masks before a step of 0, and the integers and steps in the order written.
        ((3, 3), (sr.Mask((5,)), slice(None, None, 0)), "index-mask-shape", 0),
        ((3, 3, 3), (slice(None, None, 0), sr.Mask((5,))), "index-mask-shape", 1),
        ((3, 3, 3), (7, slice(None, None, 0), sr.IntArray((2,))), "index-out-of-bounds", 0),
        ((3, 3, 3), (slice(None, None, 0), 7), "slice-step-zero", None),
        # The positions of each array in turn, in the order written.
        ((1, 0), ([5, 0], [0]), "index-out-of-bounds", 0),
        ((0, 1), ([0], [5, 0]), "index-out-of-bounds", 0),
        ((2, 2), ([0, 5], [7, 0]), "index-out-of-bounds", 0),
        ((1, 0), ([0, 5], sr.IntArray((2,))), "index-out-of-bounds", 0),
    ],
)
def test_index_names_the_fault_numpy_meets_first(
    shape: tuple[int, ...], key: tuple[Any, ...], kind: str, axis: int | None
) -> None:
    answer = sr.index(shape, key)
    assert isinstance(answer, Refused) and (answer.refusal.kind, answer.refusal.axis) == (kind, axis), answer
    real = numpy_answer(shape, key)
    assert type(real).__name__ == answer.refusal.raises, real
    if kind == "index-mask-shape":
        assert f"along axis {axis};" in str(real), real
    elif kind == "index-out-of-bounds":
        assert f"for axis {axis} " in str(real), real


@numpy_only
def test_a_size_in_doubt_before_a_fault_at_every_size() -> None:
    # NumPy reads the mask first: it does not fit at every n but 0 and 3, where the integer is out of bounds.
    answer = sr.index((3, 3), (sr.Mask(("n",)), 7))
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused), answer
    assert (answer.likely.refusal.kind, answer.likely.refusal.axis) == ("index-mask-shape", 0)
    for n in range(6):
        concrete = sr.index((3, 3), (sr.Mask((n,)), 7))
        real = numpy_answer((3, 3), (sr.Mask((n,)), 7))
        assert isinstance(concrete, Refused) and isinstance(real, IndexError)
        assert concrete.refusal.kind == ("index-out-of-bounds" if n in (0, 3) else "index-mask-shape")
        assert ("boolean index" in str(real)) == (concrete.refusal.kind == "index-mask-shape"), (n, real)
    # A mask in doubt before a step of 0 is likely the mask's refusal, as NumPy reads it first.
    answer = sr.index((3, 3), (sr.Mask(("n",)), slice(None, None, 0)))
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused), answer
    assert answer.likely.refusal.kind == "index-mask-shape"
    assert isinstance(numpy_answer((3, 3), (sr.Mask((5,)), slice(None, None, 0))), IndexError)
    assert isinstance(numpy_answer((3, 3), (sr.Mask((3,)), slice(None, None, 0))), ValueError)
    # The axes of one mask in turn: axis 0 in doubt, axis 1 never fits.
    answer = sr.index(("n", 1), sr.Mask((2, 3)))
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused), answer
    assert (answer.likely.refusal.kind, answer.likely.refusal.axis) == ("index-mask-shape", 0)
    assert "along axis 0;" in str(numpy_answer((5, 1), (sr.Mask((2, 3)),)))
    assert "along axis 1;" in str(numpy_answer((2, 1), (sr.Mask((2, 3)),)))
    # An integer that is in bounds on a long axis, before arrays that never broadcast: likely their refusal.
    answer = sr.index((1, "n", 1), (sr.IntArray((3,)), 4, sr.IntArray((2,))))
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused), answer
    assert answer.likely.refusal.kind == "index-broadcast"
    assert "shape mismatch" in str(numpy_answer((1, 9, 1), (sr.IntArray((3,)), 4, sr.IntArray((2,)))))
    assert "index 4" in str(numpy_answer((1, 2, 1), (sr.IntArray((3,)), 4, sr.IntArray((2,)))))


@numpy_only
def test_index_arrays_in_doubt_are_likely_numpys_index_error() -> None:
    answer = sr.index((5, 5), (sr.IntArray(("n",)), sr.IntArray(("n+1",))))
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused), answer
    assert (answer.likely.refusal.kind, answer.likely.refusal.raises) == ("index-broadcast", "IndexError")
    (doubt,) = answer.doubts
    assert isinstance(doubt.likely, Refused) and doubt.likely.refusal.raises == "IndexError"
    assert isinstance(numpy_answer((5, 5), (sr.IntArray((2,)), sr.IntArray((3,)))), IndexError)


@numpy_only
def test_a_bool_selects_one_element_or_none_beside_index_arrays() -> None:
    # An empty array of positions beside a bool is empty for either bool.
    assert sr.index((5, 5), (sr.IntArray((0,)), sr.Mask(()))) == Known((0, 5))
    assert sr.index((5, 5), (sr.IntArray((0,)), True)) == sr.index((5, 5), (sr.IntArray((0,)), False)) == Known((0, 5))
    for length in (0, 1):
        assert numpy_answer((5, 5), (sr.IntArray((0,)), sr.Mask((), length))) == (0, 5)
    # Two positions beside it are taken by True alone.
    answer = sr.index((5, 5), (sr.IntArray((2,)), sr.Mask(())))
    assert isinstance(answer, Unknown) and answer.likely == Known((2, 5)), answer
    assert numpy_answer((5, 5), (sr.IntArray((2,)), sr.Mask((), 1))) == (2, 5)
    assert isinstance(numpy_answer((5, 5), (sr.IntArray((2,)), sr.Mask((), 0))), IndexError)
