"""The library contract, NumPy's profile and the variable that carries it.

NumPy's profile is checked against the rules: each value is what the rules
do today, found by asking them. The carrier defaults to NumPy, the cases of
an `Unknown` are written without reading it, and no library module imports
the engine.
"""
from __future__ import annotations

import ast
import dataclasses
import importlib.util
import pkgutil
import re
import sys
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import shaperules as sr
from shaperules import IntArray, Mask, _context, _libraries, layout
from shaperules._cases import holding
from shaperules._libraries import NUMPY, Library, records
from shaperules._libraries.array_api_strict import ARRAY_API_STRICT
from shaperules._libraries.records import (
    Arguments,
    Axes,
    AxesSpelling,
    AxesTaken,
    CheckOrder,
    Decision,
    Empty,
    EmptyOperand,
    EmptyTuple,
    Functions,
    Indexing,
    IntRole,
    Joins,
    MaskAxis,
    PadNegative,
    Products,
    Promotion,
    Reduction,
    RepeatedAxisOrder,
    ScalarRepeat,
    SeveralAxes,
    SqueezeOther,
    ZeroDAxis,
)
from shaperules.dims import as_shape
from shaperules.functions import PAD_MODES

ROOT = Path(__file__).resolve().parent.parent


def kind(answer: sr.Outcome[Any]) -> str:
    return answer.refusal.kind if isinstance(answer, sr.Refused) else type(answer).__name__


def decided(answer: sr.Outcome[Any]) -> Decision:
    if isinstance(answer, sr.Known):
        return Decision.ACCEPT
    return Decision.REFUSE if isinstance(answer, sr.Refused) else Decision.DEPENDS


# --- the contract --------------------------------------------------------

RECORDS = [
    value for value in vars(records).values()
    if isinstance(value, type) and dataclasses.is_dataclass(value) and value.__module__ == records.__name__
]


def test_the_records_are_found() -> None:
    names = {"Library", "Indexing", "Reduction", "Axes", "Joins", "Products", "Functions", "ElementTypes", "IntValues"}
    assert {r.__name__ for r in RECORDS} >= names


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r.__name__)
def test_no_decision_has_a_default(record: type) -> None:
    for field in dataclasses.fields(record):
        assert field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING, (
            f"{record.__name__}.{field.name} has a default: every library must choose it"
        )


@pytest.mark.parametrize("record", RECORDS, ids=lambda r: r.__name__)
def test_every_record_is_frozen(record: type) -> None:
    assert record.__dataclass_params__.frozen  # type: ignore[attr-defined]


def test_a_profile_cannot_be_changed() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        NUMPY.name = "torch"  # type: ignore[misc]
    with pytest.raises(TypeError):
        NUMPY.reductions["sum"] = NUMPY.reductions["max"]  # type: ignore[index]
    given = dataclasses.replace(NUMPY, reductions={"sum": NUMPY.reductions["sum"]})
    with pytest.raises(TypeError):
        given.reductions["max"] = NUMPY.reductions["max"]  # type: ignore[index]


def test_a_profile_is_compared_and_hashed_as_itself() -> None:
    assert {NUMPY: 1}[NUMPY] == 1
    assert dataclasses.replace(NUMPY) != NUMPY


def test_the_versions_are_those_tested() -> None:
    floor = re.search(r'"numpy>=(\d+)\.(\d+)"', (ROOT / "pyproject.toml").read_text())
    pinned = re.search(r"^numpy==(\d+)\.(\d+)", (ROOT / "tools" / "libraries-pinned.txt").read_text(), re.M)
    assert floor and pinned
    assert NUMPY.versions.oldest == (int(floor[1]), int(floor[2]))
    assert NUMPY.versions.newest == (int(pinned[1]), int(pinned[2]))


# --- NumPy's profile, against the rules ----------------------------------


def test_every_reduction_has_a_record() -> None:
    assert sorted(NUMPY.reductions) == list(sr.reduce_shape_names())


def measured_reduction(name: str) -> Reduction:
    """A reduction's record as the rules answer for it today."""
    reduce = sr.reduce_shape
    if kind(reduce(name, (2, 3), axis=(0, 1))) == "axis-not-integer":
        bad = reduce(name, (2, 3), axis=(0, 5))
        axes = AxesTaken.ONE_BY_DTYPE if isinstance(bad, sr.Unknown) else AxesTaken.ONE
    else:
        axes = AxesTaken.ANY
    empty = {
        "reduce-empty": Empty.REFUSE, "quantile-empty": Empty.REFUSE_INDEX, "Known": Empty.FINE,
        "reduce-empty-array": Empty.REFUSE_ANY_EMPTY,
    }[kind(reduce(name, (0, 3), axis=0))]
    if empty is Empty.REFUSE and kind(reduce(name, (0, 3))) == "Known":
        empty = Empty.REFUSE_ON_AN_AXIS
    if empty is Empty.REFUSE_ANY_EMPTY:
        assert kind(reduce(name, (0, 3), axis=1)) == "reduce-empty-array"
    if kind(reduce(name, (3, 0), axis=0)) == "average-empty":
        assert empty is Empty.FINE
        empty = Empty.RESULT_ZERO_DIVISION
    every = reduce(name, (2, 3), axis=())
    several_kept = reduce(name, (2, 0, 3), axis=(0, 2))
    if axes is not AxesTaken.ANY:
        # Not read: a tuple is refused first. The profile holds NumPy's values for every other reduction.
        assert kind(every) == kind(several_kept) == "axis-not-integer"
        empty_tuple, several = EmptyTuple.NONE, Decision.ACCEPT
    else:
        assert every in (sr.Known((2, 3)), sr.Known(()))
        empty_tuple = EmptyTuple.NONE if every == sr.Known((2, 3)) else EmptyTuple.ALL
        if (empty, kind(several_kept)) in ((Empty.RESULT_ZERO_DIVISION, "average-empty"),
                                           (Empty.REFUSE_ANY_EMPTY, "reduce-empty-array")):
            # An axis kept that is empty leaves no element, refused for that when this is taken.
            several = Decision.ACCEPT
        else:
            several = decided(several_kept)
    repeated_axis = None
    if axes is AxesTaken.ANY:
        order = {"axis-repeated": RepeatedAxisOrder.REPEATED_FIRST, "axis-out-of-range": RepeatedAxisOrder.RANGE_FIRST}
        found = order[kind(reduce(name, (2, 3), axis=(0, 0, 5)))]
        if found is not _context.LIBRARY.get().axes.reduce_repeated_axis:
            repeated_axis = found
    return Reduction(
        axes=axes,
        empty=empty,
        scalar_axis=decided(reduce(name, (), axis=0)),
        empty_tuple=empty_tuple,
        keepdims_scalar_one=reduce(name, (), keepdims=True) == sr.Known((1,)),
        keepdims_needs_an_axis=kind(reduce(name, (2, 3), keepdims=True)) == "keepdims-no-axis",
        keepdims_taken=not isinstance(reduce(name, (2, 3), axis=0, keepdims=True), sr.Unknown),
        several_axes_empty_kept=several,
        repeated_axis=repeated_axis,
    )


@pytest.mark.parametrize("name", sr.reduce_shape_names())
def test_each_reduction_is_as_the_rules_answer(name: str) -> None:
    assert NUMPY.reductions[name] == measured_reduction(name)


def read(record: Reduction) -> bool:
    """Whether every field of a record changes an answer: a tuple refused leaves two unread, and no keepdims two."""
    if not record.keepdims_taken and (record.keepdims_scalar_one or record.keepdims_needs_an_axis):
        return False
    if record.axes is not AxesTaken.ANY:
        return (record.empty_tuple is EmptyTuple.NONE and record.several_axes_empty_kept is Decision.ACCEPT
                and record.repeated_axis is None)
    # The library's own order, written out, is read as None is.
    return record.repeated_axis is not NUMPY.axes.reduce_repeated_axis


def variants() -> Iterator[Reduction]:
    """Each of NumPy's records with one field changed to each other value it can take."""
    values: dict[str, list[object]] = {
        "axes": list(AxesTaken), "empty": list(Empty), "scalar_axis": list(Decision), "empty_tuple": list(EmptyTuple),
        "keepdims_scalar_one": [False, True], "keepdims_needs_an_axis": [False, True], "keepdims_taken": [False, True],
        "several_axes_empty_kept": list(Decision),
        "repeated_axis": [None, RepeatedAxisOrder.REPEATED_FIRST, RepeatedAxisOrder.RANGE_FIRST],
    }
    assert set(values) == {field.name for field in dataclasses.fields(Reduction)}
    seen: set[Reduction] = set()
    for record in NUMPY.reductions.values():
        for field, options in values.items():
            for value in options:
                changed = dataclasses.replace(record, **{field: value})
                if changed not in seen and read(changed):
                    seen.add(changed)
                    yield changed


@pytest.mark.parametrize("record", list(variants()), ids=repr)
def test_a_reduction_answers_by_its_record(record: Reduction) -> None:
    """Under a profile whose `sum` has the record, the rules answer as it says, values NumPy never takes included."""
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, reductions={"sum": record}))
    try:
        assert sr.reduce_shape_names() == ("sum",)
        assert isinstance(sr.reduce_shape("mean", (2,)), sr.Unknown)
        assert measured_reduction("sum") == record
    finally:
        _context.LIBRARY.reset(token)


def under(**fields: object) -> Callable[..., sr.Outcome[Any]]:
    """`reduce_shape` for `sum` under a profile whose record for it is NumPy's with these fields."""
    profile = dataclasses.replace(NUMPY, reductions={"sum": dataclasses.replace(NUMPY.reductions["sum"], **fields)})

    def answer(*args: Any, **kwargs: Any) -> sr.Outcome[Any]:
        token = _context.LIBRARY.set(profile)
        try:
            return sr.reduce_shape("sum", *args, **kwargs)
        finally:
            _context.LIBRARY.reset(token)

    return answer


def test_refusing_several_axes_with_an_empty_axis_kept() -> None:
    reduce = under(several_axes_empty_kept=Decision.REFUSE)
    answer = reduce((2, 0, 3), axis=(0, 2))
    assert isinstance(answer, sr.Refused) and answer.refusal.raises == "ValueError"
    assert answer.refusal.kind == "reduce-empty-kept"
    maybe = reduce((2, "n", 3), axis=(0, 2))
    assert isinstance(maybe, sr.Unknown) and maybe.likely == sr.reduce_shape("sum", (2, "n", 3), axis=(0, 2))
    assert reduce((2, 4, 3), axis=(0, 2)) == sr.Known((4,))
    assert reduce((2, 0, 3), axis=1) == sr.Known((2, 3))


def test_a_scalar_kept_as_one_axis() -> None:
    reduce = under(keepdims_scalar_one=True)
    assert reduce((), keepdims=True) == reduce((), axis=0, keepdims=True) == sr.Known((1,))
    assert reduce((), axis=0) == sr.Known(()) and reduce((2,), axis=0, keepdims=True) == sr.Known((1,))
    depends = under(keepdims_scalar_one=True, scalar_axis=Decision.DEPENDS)((), axis=0, keepdims=True)
    assert isinstance(depends, sr.Unknown) and depends.likely == sr.Known((1,))


def test_the_likely_answer_where_axis_zero_on_no_axes_depends() -> None:
    answer = sr.reduce_shape("nanmean", (), axis=-1)
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known(())
    empty = under(scalar_axis=Decision.DEPENDS, empty=Empty.RESULT_ZERO_DIVISION)((), axis=0)
    assert isinstance(empty, sr.Unknown) and empty.likely == sr.Known(())


def test_every_axis_for_an_empty_tuple() -> None:
    reduce = under(empty_tuple=EmptyTuple.ALL)
    assert reduce((2, 3), axis=()) == sr.Known(())
    # Under NumPy, a list of axes for a reduction is turned away at the gate.
    with pytest.raises(sr.UnsupportedArgument):
        reduce((2, 3), axis=[])
    assert reduce((2, 3), axis=(), keepdims=True) == sr.Known((1, 1))
    assert reduce((2, 3), axis=(1,)) == sr.Known((2,))


def test_a_message_names_its_reduction() -> None:
    answer = under(empty=Empty.RESULT_ZERO_DIVISION)((3, 0), axis=0)
    assert isinstance(answer, sr.Refused) and answer.refusal.message.startswith("sum:")


def test_the_integer_bound_is_as_the_rules_answer() -> None:
    needs = NUMPY.indexing.int_needs
    for position in range(-5, 5):
        for size in range(6):
            refused = isinstance(sr.index((size,), position), sr.Refused)
            assert refused == (size < needs(position)), (position, size)


POSITIONS = range(-5, 5)


def measured_indexing() -> dict[str, object]:
    """The indexing decisions as the rules answer for them, each the same on every path that meets it.

    `int_needs` is the least size each position in `POSITIONS` is taken on, out of 0 to 8.
    """
    index = sr.index

    def least(answer: Callable[[int, int], sr.Outcome[Any]]) -> tuple[int, ...]:
        # The least size from which every larger one is taken: MLX also takes some shorter (`negative_doubled`).
        def fits(n: int, p: int) -> bool:
            return all(not isinstance(answer(m, p), sr.Refused) for m in range(n, 9))

        return tuple(next((n for n in range(9) if fits(n, p)), 9) for p in POSITIONS)

    # The bound on each path that reads it: basic, a run, and beside an index array. In a tuple: an integer alone
    # may be read otherwise (`lone_key_taken`).
    needs = least(lambda n, p: index((n,), (p,)))
    # A boolean index: a mask, and a bool, refused alike before the rest of the key; then no mask is measured
    # below, and the record's values stand.
    boolean = index((2,), (Mask((2,)),))
    booleans: object = None
    if isinstance(boolean, sr.Refused) and boolean.refusal.kind == "index-boolean":
        booleans = boolean.refusal
        assert index((2,), (True,)) == index((2, 3), (0, 9, Mask((3,)))) == boolean
    record = _context.LIBRARY.get().indexing
    standard = measured_standard_keys(booleans)
    if any(value is not None for value in standard.values()):
        # NumPy's probes below name fewer axes than their arrays have, which such a key is refused for: the record's
        # other values stand.
        return {**stated(record), **standard}
    assert least(lambda n, p: index(("*B", n), (..., p))) == needs
    assert least(lambda n, p: index((n, 2), (p, IntArray((1,))))) == needs
    assert least(lambda n, p: index((2, n), (IntArray((1,)), p))) == needs
    backward = [
        index((3,), slice(None, None, -1)),
        index((3, 4), (0, slice(None, None, -2))),
        index((3, 4), (slice(None), slice(None, None, -1))),
        index(("n",), slice(None, None, -1)),
        index(("*B", 3), (..., slice(None, None, -1))),
        index((3, 4), (IntArray((2,)), slice(None, None, -1))),
    ]
    if all(isinstance(answer, sr.Refused) for answer in backward):
        refusals = {cast(sr.Refused, answer).refusal for answer in backward}
        assert len(refusals) == 1
        negative_step: object = refusals.pop()
    else:
        assert all(isinstance(answer, sr.Known) for answer in backward), backward
        negative_step = None
    beside = index((2, 3, 4), (0, slice(None), IntArray((2,))))
    role = {sr.Known((2, 3)): IntRole.ADVANCED, sr.Known((3, 2)): IntRole.APPLIED_FIRST}[beside]
    # A position, on an empty axis where nothing is picked: taken, as the arrays' positions are.
    if role is IntRole.ADVANCED and index((0, 3, 4), (IntArray(()), slice(None), IntArray((0,)))) == sr.Known((0, 3)):
        role = IntRole.POSITION
        assert index((0, 3, 4), (0, slice(None), IntArray((0,)))) == sr.Known((0, 3))
        assert kind(index((0, 3, 4), (0, slice(None), IntArray((2,))))) == "index-out-of-bounds"
        assert index((2, 3, 4), (5, slice(None), IntArray((2,)))) == sr.Known((2, 3))
        # Gathered, an array of no axes is positions alone too: none is read where the result holds no element.
        if not isinstance(index((0, 0), (IntArray(()),)), sr.Refused):
            role = IntRole.GATHERED
            assert kind(index((0, 3), (IntArray(()),))) == "index-out-of-bounds"
            assert kind(index((0, 0), (0,))) == "index-out-of-bounds"
    # Applied first, the int leaves one array, whose axis stays in place after the two slices.
    assert index((2, 3, 4, 5), (slice(None), 0, slice(None), IntArray((7,)))) == (
        sr.Known((2, 4, 7)) if role is IntRole.APPLIED_FIRST else sr.Known((7, 2, 4))
    )
    # An array of no axes is an int; and an int between two arrays leaves them side by side either way.
    assert index((2, 3, 4), (IntArray(()), slice(None), IntArray((2,)))) == (
        sr.Known((3, 2)) if role is IntRole.APPLIED_FIRST else sr.Known((2, 3))
    )
    assert index((2, 3, 4, 5), (slice(None), IntArray((7,)), 0, IntArray((7,)))) == sr.Known((2, 7))
    mask = index((2, 3), Mask((0,), 0))
    mask_axis = MaskAxis.EMPTY_FITS_ANY if mask == sr.Known((0, 3)) else MaskAxis.MUST_MATCH
    if booleans is not None:
        mask_axis = record.mask_axis
    elif mask_axis is MaskAxis.MUST_MATCH:
        assert kind(mask) == "index-mask-shape"
    ellipses = [index((2, 3), (..., ...)), index(("*B", 3), (..., 0, ...)), index((2, 3), (..., IntArray((1,)), ...))]
    if all(isinstance(answer, sr.Refused) for answer in ellipses):
        refusals = {cast(sr.Refused, answer).refusal for answer in ellipses}
        assert len(refusals) == 1
        several: object = refusals.pop()
    else:
        assert all(isinstance(answer, sr.Unknown) and answer.likely is None for answer in ellipses), ellipses
        several = None
    # An empty result, and one that holds an element: only the first is a decision. In a tuple, as above.
    assert isinstance(index((0, 3), (IntArray((2,)),)), sr.Refused)
    empty = decided(index((0, 0), (IntArray((2,)),)))
    # One integer or index array alone, not in a tuple, read as a take: unchecked, and refused on an empty axis.
    taken = index((1,), 2) != index((1,), (2,)) or index((0, 0), IntArray((2,))) != index((0, 0), (IntArray((2,)),))
    if taken:
        assert index((1,), 2) == sr.Known(()) and kind(index((0,), 0)) == "index-out-of-bounds"
        assert kind(index((0, 0), IntArray((2,)))) == "index-out-of-bounds"
    else:
        assert index((1,), 2) == index((1,), (2,))
    # A slice of step 0: refused, or Unknown for the reason the record gives.
    zero = index((3,), (slice(None, None, 0),))
    zero_step_unknown = zero.reason if isinstance(zero, sr.Unknown) else None
    if zero_step_unknown is not None:
        assert index((3, 4), (0, slice(None, None, 0))) == zero
        assert index((3,), (slice(None, None, sr.dim("k")),)) == zero
    else:
        assert kind(zero) == "slice-step-zero"
    # A negative integer of a tuple brought into range twice: -4 of an axis of 2 taken as 0.
    doubled, below = index((2, 3), (-4,)), index((2, 3), (-3,))
    negative_doubled = doubled == sr.Known((3,)) and isinstance(below, sr.Refused)
    if negative_doubled:
        assert kind(below) == kind(index((2, 3), (-5,))) == "index-out-of-bounds"
        assert index((3, 2), (slice(None), -4)) == sr.Known((3,))
        assert "twice" in str(index(("k",), (-4,))) and "twice" not in str(index(("k",), (-3,)))
    else:
        assert type(doubled) is type(below)
    listed = index((3,), [0, 1])
    if isinstance(listed, sr.Refused):
        assert index((3,), ([0, 1],)) == sr.Known((2,)) and index((3,), [True, False, True]) == listed
        list_key: object = listed.refusal
    else:
        assert listed == sr.Known((2,))
        list_key = None
    apart = index((4, 5, 6), (slice(None), IntArray((2,)), slice(None), True))
    scalar_bool_adjacency = apart == sr.Known((2, 4, 6))
    if booleans is not None:
        scalar_bool_adjacency = record.scalar_bool_adjacency
    elif scalar_bool_adjacency:
        assert index((4, 5, 6), (slice(None), 0, True, IntArray((2,)))) == sr.Known((4, 2))
    else:
        assert apart == sr.Known((4, 2, 6))
        assert index((4, 5, 6), (slice(None), 0, True, IntArray((2,)))) == sr.Known((2, 4))
        assert index((3, 0, 2), (slice(None), False, Ellipsis, IntArray((3, 0)))) == sr.Known((3, 3, 0, 0))
        assert index((4, 5, 6), (slice(None), True, slice(None), True)) == sr.Known((4, 1, 5, 6))
    empty_apart = index((2, 3, 4), (slice(None), IntArray((5,)), Ellipsis, IntArray((5,))))
    empty_ellipsis_separates = empty_apart == sr.Known((5, 2))
    if not empty_ellipsis_separates:
        assert empty_apart == sr.Known((2, 5))
        if booleans is None:
            assert index((1,), (slice(None), False, Ellipsis, True)) == sr.Known((1, 0))
        assert isinstance(index((2, 3, "*B", 4), (slice(None), IntArray((5,)), Ellipsis, IntArray((5,)))), sr.Unknown)
    # A `...` that stands for an axis keeps them apart either way.
    assert index((2, 3, 4, 5), (slice(None), IntArray((5,)), Ellipsis, IntArray((5,)))) == sr.Known((5, 2, 4))
    unfit = index((2, 3), (IntArray((3,)), Mask((2,), 2)))
    masks_before_broadcast = kind(unfit) == "index-mask-shape"
    if booleans is not None:
        masks_before_broadcast = record.masks_before_broadcast
    else:
        if not masks_before_broadcast:
            assert kind(unfit) == "index-broadcast"
        assert kind(index((2, 3), (IntArray((3,)), Mask((3,), 2)))) == "index-broadcast"
    # Nested or empty lists, lists holding slices/`None`/`...`/`IntArray`, `np.bool_` and 0-d bool arrays
    # are turned away at the gate under every library.
    for key in (
        ([],), ([[], []],), [[0], [1]], [0, slice(None)], [0, None], [0, Ellipsis], [IntArray(()), 1],
        np.True_, (slice(None), np.False_), np.array(True), (range(2),), (0, range(2)),
        slice(np.True_, None), slice(True, None), ([np.True_, np.False_],),
    ):
        with pytest.raises(sr.UnsupportedArgument):
            index((5, 4), key)
    if list_key is None:
        assert index((5, 4), [0, 1]) == sr.Known((2, 4))
        assert booleans is not None or index((5,), [True, False] * 2 + [True]) == sr.Known((3,))
    # A Python int past the default integer is checked where the default integer is narrower than `intp` (JAX32).
    dtypes = _context.LIBRARY.get().dtypes
    bound = 1 << (8 * dtypes.DTYPE_INFO[dtypes.WEAK_DEFAULT[int]][1] - 1)
    if bound < 2**63:
        past = index((5,), bound)
        default_int_key = isinstance(past, sr.Refused) and "default integer" in past.refusal.message
    else:
        with pytest.raises(sr.UnsupportedArgument):
            index((5,), bound)
        default_int_key = _context.LIBRARY.get().indexing.default_int_key
    # Written positions out of bounds of an axis with elements, where the result has none; unseen where they clamp.
    beyond = index((1, 0), ([0, 1],))
    written: Decision | None
    if needs[POSITIONS.index(1)] <= 1:
        written = None
    elif isinstance(beyond, sr.Unknown):
        assert kind(cast(Any, beyond.likely)) == "index-out-of-bounds"
        written = Decision.DEPENDS
    elif isinstance(beyond, sr.Refused):
        written = Decision.REFUSE
    else:
        assert beyond == sr.Known((2, 0))
        written = Decision.ACCEPT
    # The longest key: the least number of `None` refused, whatever the array, less one.
    longest = next((n for n in range(1, 300) if isinstance(index((), (None,) * n), sr.Refused)), None)
    if longest is not None:
        assert kind(index((), (None,) * longest)) == "index-too-many"
        assert kind(index((2,), (0,) + (None,) * (longest - 1))) == "index-too-many"
        assert not isinstance(index((), (None,) * (longest - 1)), sr.Refused)
    # The most index arrays, a mask one for each of its axes: one fewer where the axes left hold one element.
    # A `...` beside the mask, since NumPy reads a mask alone of all the array's elements as one index.
    def masked(n: int, left: tuple[int, ...]) -> sr.Outcome[Any]:
        return index((1,) * n + left, (Mask((1,) * n, 1), Ellipsis))

    arrays = next((n for n in range(1, 300) if isinstance(masked(n, (2,)), sr.Refused)), None)
    if booleans is not None:
        arrays = None if record.max_index_arrays is None else record.max_index_arrays + 1
    elif arrays is not None:
        assert kind(masked(arrays, (2,))) == "index-arrays"
        assert kind(masked(arrays - 1, ())) == kind(masked(arrays - 1, (1,))) == "index-arrays"
        assert masked(arrays - 2, ()) == sr.Known((1,)) and masked(arrays - 1, (0,)) == sr.Known((1, 0))
        # A bool is one index array too.
        assert kind(index((2,), (True,) * arrays)) in {"index-arrays", "index-too-many"}
    return {
        "max_key": None if longest is None else longest - 1,
        "max_index_arrays": None if arrays is None else arrays - 1,
        "int_needs": needs, "negative_step": negative_step, "int_beside_arrays": role, "mask_axis": mask_axis,
        "several_ellipses": several, "empty_axis_positions": empty, "list_key": list_key,
        "scalar_bool_adjacency": scalar_bool_adjacency, "empty_ellipsis_separates": empty_ellipsis_separates,
        "masks_before_broadcast": masks_before_broadcast,
        "empty_nested_list": _context.LIBRARY.get().indexing.empty_nested_list,
        "list_as_tuple": _context.LIBRARY.get().indexing.list_as_tuple,
        "numpy_bool": _context.LIBRARY.get().indexing.numpy_bool,
        "written_positions": written, "default_int_key": default_int_key,
        "lone_key_taken": taken, "zero_step_unknown": zero_step_unknown,
        "negative_doubled": negative_doubled, "booleans": booleans, **standard,
    }


def measured_standard_keys(booleans: object) -> dict[str, object]:
    """The keys the Array API leaves out, as the rules refuse each, or None: a probe each that NumPy answers.

    Each is refused before the rest of the key is read, so a probe meets
    the one refusal; a library that takes no boolean index (`booleans`)
    refuses the probes of bools and masks for that.
    """
    index = sr.index

    def refusal(answer: sr.Outcome[Any]) -> object:
        if isinstance(answer, sr.Refused) and answer.refusal != booleans:
            return answer.refusal
        assert not isinstance(answer, sr.Refused) or booleans is not None, answer
        return None

    bool_items = refusal(index((2,), True))
    if bool_items is not None:
        assert index((2,), (None, False)) == index((2, 3), (0, ..., True)) == sr.Refused(cast(sr.Refusal, bool_items))
        assert index((), Mask((), 1)) == sr.Known((1,))
    sequence_items = refusal(index((3,), ([0, 1],)))
    if sequence_items is not None:
        assert index((3,), [0, 1]) == index((3, 2), (0, [1])) == sr.Refused(cast(sr.Refusal, sequence_items))
    every_axis = refusal(index((2, 3), (0,)))
    if every_axis is not None:
        assert index((2,), None) == index((2, 3), ()) == sr.Refused(cast(sr.Refusal, every_axis))
        assert index((2, 3), (0, ...)) == sr.Known((3,)) and index((), None) == sr.Known((1,))
        assert isinstance(index(("*B", 3), (0,)), sr.Unknown) and index(("*B", 3), (..., 0)) == sr.Known((sr.Run("B"),))
    arrays_beside_integers = refusal(index((2, 3), (IntArray((2,)), slice(None))))
    if arrays_beside_integers is not None:
        refused = sr.Refused(cast(sr.Refusal, arrays_beside_integers))
        assert index((2, 3), (IntArray(()), slice(None))) == index((2, 3), (IntArray((2,)), ...)) == refused
        assert index((2, 3), (IntArray((2,)), 0)) == sr.Known((2,))
        assert index((2, 3), (IntArray((2,)), None, IntArray((2,)))) == sr.Known((2, 1))
    mask_alone = refusal(index((2, 3), (Mask((2,), 1), slice(None))))
    if mask_alone is not None:
        assert index((2, 3), (Mask((2,), 1), ...)) == sr.Refused(cast(sr.Refusal, mask_alone))
        assert index((2, 3), Mask((2, 3), 1)) == index((2, 3), (Mask((2, 3), 1),)) == sr.Known((1,))
        # Paired with no axis, past the last one, a mask is not checked: NumPy's rules answer.
        assert index((2, 3), (0, 0, Mask((), 1))) == sr.Known((1,))
    slice_bounds = refusal(index((3,), (slice(0, 5),)))
    if slice_bounds is not None:
        refused = sr.Refused(cast(sr.Refusal, slice_bounds))
        assert index((3,), slice(-4, None)) == index((2, 3), (..., slice(4))) == refused
        assert index((3,), slice(-3, 3)) == sr.Known((3,)) and index((3,), slice(3, None)) == sr.Known((0,))
        maybe = index(("n",), slice(0, 5))
        assert isinstance(maybe, sr.Unknown) and maybe.likely == sr.Known((5,))
        assert index(("n+5",), slice(0, 5)) == sr.Known((5,))
    return {
        "bool_items": bool_items, "sequence_items": sequence_items, "every_axis": every_axis,
        "arrays_beside_integers": arrays_beside_integers, "mask_alone": mask_alone, "slice_bounds": slice_bounds,
    }


def stated(ix: Indexing) -> dict[str, object]:
    """A record as `measured_indexing` reads one."""
    fields = {field.name: getattr(ix, field.name) for field in dataclasses.fields(Indexing)}
    fields["int_needs"] = tuple(ix.int_needs(p) for p in POSITIONS)
    if ix.int_needs(1) <= 1:
        fields["written_positions"] = None  # Positions clamp into their axis: none is out of bounds.
    return fields


def test_the_indexing_decisions_are_as_the_rules_answer() -> None:
    assert stated(NUMPY.indexing) == measured_indexing()


TORCH_STEP = sr.Refusal("index-negative-step", "step must be greater than zero", "ValueError")
JAX_LIST = sr.Refusal("index-list", "a list is not a key", "TypeError")
JAX_FLOATS = sr.Refusal("index-float-list", "a list of empty lists is floats", "TypeError")
MLX_BOOLEANS = sr.Refusal("index-boolean", "MLX takes no boolean index: no mask, and no bool", "ValueError")
STANDARD_KEYS = {
    name: getattr(ARRAY_API_STRICT.indexing, name)
    for name in ("bool_items", "sequence_items", "every_axis", "arrays_beside_integers", "mask_alone", "slice_bounds")
}
"""array-api-strict's refusals of the keys the Array API leaves out, each the value of a field of `Indexing`."""


def indexing_variants() -> Iterator[Indexing]:
    """NumPy's indexing record with one field changed to each other value it can take."""
    values: dict[str, list[object]] = {
        "int_needs": [lambda p: 1, lambda p: 0],
        "negative_step": [TORCH_STEP],
        "int_beside_arrays": [IntRole.APPLIED_FIRST],
        "mask_axis": [MaskAxis.MUST_MATCH],
        "several_ellipses": [None],
        "empty_axis_positions": [Decision.ACCEPT, Decision.REFUSE],
        "written_positions": [Decision.ACCEPT, Decision.REFUSE],
        "list_key": [JAX_LIST],
        "scalar_bool_adjacency": [False],
        "empty_ellipsis_separates": [False],
        "masks_before_broadcast": [False],
        "empty_nested_list": [JAX_FLOATS],
        "list_as_tuple": [True],
        "numpy_bool": [False],
        # At least 64, the longest key the fast path answers without reading the record.
        "max_key": [None, 100],
        "max_index_arrays": [None, 8],
        "default_int_key": [True],
        "lone_key_taken": [True],
        "zero_step_unknown": ["index: a step of 0 gives no answer here"],
        "negative_doubled": [True],
        "booleans": [MLX_BOOLEANS],
        **{name: [STANDARD_KEYS[name]] for name in STANDARD_KEYS},
    }
    assert set(values) == {field.name for field in dataclasses.fields(Indexing)}
    for field, options in values.items():
        for value in options:
            yield dataclasses.replace(NUMPY.indexing, **{field: value})
    # A position is clamped, so it goes with an integer alone needing one element.
    yield dataclasses.replace(NUMPY.indexing, int_beside_arrays=IntRole.POSITION, int_needs=lambda p: 1)
    # Gathered, as MLX's, where the positions are unchecked too.
    yield dataclasses.replace(NUMPY.indexing, int_beside_arrays=IntRole.GATHERED, int_needs=lambda p: 1)


def indexed(ix: Indexing) -> Callable[..., sr.Outcome[Any]]:
    """`index` under a profile with this indexing record."""
    profile = dataclasses.replace(NUMPY, indexing=ix)

    def answer(*args: Any) -> sr.Outcome[Any]:
        token = _context.LIBRARY.set(profile)
        try:
            return sr.index(*args)
        finally:
            _context.LIBRARY.reset(token)

    return answer


@pytest.mark.parametrize("ix", list(indexing_variants()), ids=lambda ix: str(stated(ix)))
def test_index_answers_by_its_record(ix: Indexing) -> None:
    """Under a profile with the record, the rules answer as it says, values NumPy never takes included."""
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, indexing=ix))
    try:
        assert measured_indexing() == stated(ix)
    finally:
        _context.LIBRARY.reset(token)


def test_which_refusal_a_negative_step_meets_first() -> None:
    """Too many indices is refused before the step, as torch counts first; several `...` taken do not hide it."""
    step = dataclasses.replace(NUMPY.indexing, negative_step=TORCH_STEP)
    backward = slice(None, None, -1)
    taken = dataclasses.replace(step, several_ellipses=None)
    for ix in (step, taken, dataclasses.replace(taken, int_needs=lambda p: 0)):
        index = indexed(ix)
        assert kind(index((3,), (backward, 0))) == "index-too-many"
        assert kind(index((3, 4), (IntArray((2,)), backward, 0))) == "index-too-many"
        several = "index-ellipsis" if ix.several_ellipses is not None else "index-negative-step"
        assert kind(index((2, 3), (..., ..., backward))) == several
        assert kind(index(("*B", 3), (..., ..., backward))) == several
        assert kind(index((2, 3), (..., IntArray((2,)), ..., backward))) == several
        # Too many where the run is empty, the step's otherwise.
        assert isinstance(index(("*B", 3), (IntArray((2,)), backward)), sr.Unknown)
        assert kind(index(("*B", 3, 4), (..., IntArray((2,)), backward))) == "index-negative-step"
        if ix.several_ellipses is None:
            too_many = index((), (backward, ..., ...))
            assert kind(too_many) == kind(index((2,), (backward, 0, ..., ...))) == "index-too-many"
            assert isinstance(index(("*B",), (backward, 0, ..., ...)), sr.Unknown)
        # A slice alone, not in a tuple, is read before the array.
        assert kind(index((), backward)) == "index-negative-step"
        assert kind(index((), slice(None, None, 0))) == "slice-step-zero"
        assert kind(index((), (backward,))) == "index-too-many"
    assert kind(sr.index((), backward)) == kind(sr.index((), slice(None, None, 0))) == "index-too-many"
    assert kind(sr.index((2, 3), (..., ..., backward))) == "index-ellipsis"
    assert isinstance(sr.index(("*B", 3), (IntArray((2,)), backward)), sr.Unknown)
    # A step that is a size: refused where it is provably negative, as `-k - 1` is, and not where it may be 0.
    assert kind(indexed(step)(("n",), slice(None, None, sr.dims.neg(sr.dim("k + 1"))))) == "index-negative-step"
    assert isinstance(indexed(step)(("n",), slice(None, None, sr.dim("-k"))), sr.Unknown)


def test_an_integer_applied_first_is_still_checked() -> None:
    index = indexed(dataclasses.replace(NUMPY.indexing, int_beside_arrays=IntRole.APPLIED_FIRST))
    assert kind(index((2, 3, 4), (5, slice(None), IntArray((2,))))) == "index-out-of-bounds"
    assert kind(index((0, 3, 4), (IntArray(()), slice(None), IntArray((2,))))) == "index-out-of-bounds"
    assert index((2, 3, 4), (1, slice(None), IntArray((2,)))) == sr.Known((3, 2))


def test_a_clamped_integer_needs_one_element() -> None:
    """JAX clamps an integer out of range, and refuses it on an empty axis: `(n, 3)[5]` depends on `n` being 0."""
    index = indexed(dataclasses.replace(NUMPY.indexing, int_needs=lambda p: 1))
    assert index((2, 3), 5) == sr.Known((3,))
    answer = index(("n", 3), 5)
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known((3,))
    assert sr.index(("n", 3), 5).cases != answer.cases
    assert "op='>=', right=1)" in str(answer.cases) and "op='>=', right=6)" in str(sr.index(("n", 3), 5).cases)


def test_positions_on_an_empty_axis_that_may_pick_nothing() -> None:
    accept = indexed(dataclasses.replace(NUMPY.indexing, empty_axis_positions=Decision.ACCEPT))
    assert accept((0, 0), IntArray((2,))) == sr.Known((2, 0))
    maybe = accept((0, "n"), IntArray((2,)))
    assert isinstance(maybe, sr.Unknown) and kind(cast(Any, maybe.likely)) == "index-out-of-bounds"
    assert "pass only when the result has no elements" in maybe.reason
    refuse = indexed(dataclasses.replace(NUMPY.indexing, empty_axis_positions=Decision.REFUSE))
    assert kind(refuse((0, 0), IntArray((2,)))) == "index-out-of-bounds"
    assert refuse((3, 0), (IntArray((0,)), IntArray((0,)))) == sr.Known((0,))


def test_a_mask_that_must_match_an_axis_of_unknown_size() -> None:
    index = indexed(dataclasses.replace(NUMPY.indexing, mask_axis=MaskAxis.MUST_MATCH))
    assert sr.index(("n", 3), Mask((0,), 0)) == sr.Known((0, 3))
    assert isinstance(index(("n", 3), Mask((0,), 0)), sr.Unknown)
    assert index((0, 3), Mask((0,), 0)) == sr.Known((0, 3))


def measured_axes() -> Axes:
    """The axis decisions as the rules answer for them, each checked in every rule that reads it."""
    # One axis each, as MLX's `moveaxis` takes them: a sequence is refused before anything else is read.
    moveaxis_one_axis = kind(sr.moveaxis((2, 3, 4), (0,), (1,))) == "moveaxis-one-axis"
    if moveaxis_one_axis:
        assert kind(sr.moveaxis((), [0], [-1])) == kind(sr.moveaxis((2, 3), 0, [1])) == "moveaxis-one-axis"
        assert sr.moveaxis((2, 3, 4), 0, 1) == sr.Known((3, 2, 4))
    zero = {
        "sum": sr.reduce_shape("sum", (), axis=0),
        "sum (0,)": sr.reduce_shape("sum", (), axis=(0,)),
        "sum (-1,) keepdims": sr.reduce_shape("sum", (), axis=(-1,), keepdims=True),
        "mean": sr.reduce_shape("mean", (), axis=0, keepdims=True),
        "nanmean": sr.reduce_shape("nanmean", (), axis=-1),
        "reduce": sr.reduce((), 0),
        "argmax": sr.arg_reduce((), 0, keepdims=True),
        "cumsum": sr.cumulative((), 0),
        "squeeze": sr.squeeze((), 0),
        "squeeze (0,)": sr.squeeze((), (0,)),
        "swapaxes": sr.swapaxes((), 0, -1),
        "moveaxis": sr.moveaxis((), 0, -1),
        "moveaxis [0]": sr.moveaxis((), [0], [-1]),
    }
    if moveaxis_one_axis:
        del zero["moveaxis [0]"]
    if zero["mean"] == sr.Known(()):
        zero_d = ZeroDAxis.RANK_ONE
        assert all(answer == sr.Known(()) for answer in zero.values()), zero
    elif kind(zero["sum"]) == "axis-out-of-range":
        zero_d = ZeroDAxis.REFUSE
        assert all(kind(answer) == "axis-out-of-range" for answer in zero.values()), zero
    else:
        zero_d = ZeroDAxis.PER_FUNCTION
        expected = {
            "sum": sr.Known(()), "sum (0,)": "axis-out-of-range", "sum (-1,) keepdims": "axis-out-of-range",
            "mean": "axis-out-of-range", "nanmean": zero["nanmean"], "reduce": sr.Known(()), "argmax": sr.Known(()),
            "cumsum": sr.Known((1,)), "squeeze": sr.Known(()), "squeeze (0,)": "axis-out-of-range",
            "swapaxes": "axis-out-of-range", "moveaxis": "axis-out-of-range", "moveaxis [0]": "axis-out-of-range",
        }
        if moveaxis_one_axis:
            del expected["moveaxis [0]"]
        assert {name: kind(answer) if isinstance(answer, sr.Refused) else answer for name, answer in zero.items()} == (
            expected
        )
        assert isinstance(zero["nanmean"], sr.Unknown)
    # An axis that one axis does not have is refused whatever the library.
    for answer in (sr.reduce_shape("sum", (), axis=1), sr.cumulative((), 1), sr.squeeze((), 1), sr.swapaxes((), 0, 1),
                   sr.moveaxis((), 1, 0), sr.reduce_shape("sum", (), axis=(0, -1))):
        assert isinstance(answer, sr.Refused), answer
    # Read as one axis, the counts are compared first, as torch does; with none, the axes are out of range.
    count = "moveaxis-count" if zero_d is ZeroDAxis.RANK_ONE else "axis-out-of-range"
    assert kind(sr.moveaxis((), [0, 0], [0])) == ("moveaxis-one-axis" if moveaxis_one_axis else count)

    other = sr.squeeze((2, 1), axis=(0, 1))
    squeeze_other = {"squeeze-size": SqueezeOther.REFUSE, "Known": SqueezeOther.IGNORE}[kind(other)]
    if squeeze_other is SqueezeOther.IGNORE:
        assert other == sr.Known((2,))
        maybe = sr.squeeze(("n", 3), axis=0)
        assert isinstance(maybe, sr.Unknown) and maybe.likely == cast(Any, sr.squeeze(("n", 3))).likely
    else:
        maybe = sr.squeeze(("n - 1", 3), axis=0)
        assert isinstance(maybe, sr.Unknown) and maybe.likely == sr.Known((3,))
        # `n` is 1 only where a name is: the likely reading is the refusal.
        assert isinstance(cast(Any, sr.squeeze(("n", 3), axis=0)).likely, sr.Refused)
        assert kind(sr.squeeze((2, "n"), axis=0)) == "squeeze-size"

    order = {"stack-mismatch": CheckOrder.SHAPES_FIRST, "axis-out-of-range": CheckOrder.AXIS_FIRST}
    check_order = order[kind(sr.stack([(2,), (3,)], axis=5))]
    assert order[kind(sr.stack([(2,), (2, 3)], axis=5))] is check_order
    beside_run = sr.stack([(2,), ("*B", 2)], axis=5)
    assert kind(beside_run) == ("axis-out-of-range" if check_order is CheckOrder.AXIS_FIRST else "Unknown")
    on_run = sr.stack([("*B", 2), ("*B", 3)], axis=5)
    if check_order is CheckOrder.AXIS_FIRST:
        assert isinstance(on_run, sr.Unknown) and kind(cast(Any, on_run.likely)) == "stack-mismatch"
    else:
        assert kind(on_run) == "stack-mismatch"
    assert kind(sr.stack([("*B", 2), ("*B", 3)], axis=0)) == "stack-mismatch"
    repeated = {"axis-repeated": RepeatedAxisOrder.REPEATED_FIRST, "axis-out-of-range": RepeatedAxisOrder.RANGE_FIRST}
    reduce_repeated_axis = repeated[kind(sr.reduce_shape("mean", (2,), (-1, 0, 1)))]
    assert repeated[kind(sr.reduce_shape("sum", (2, 3), (0, 0, 2)))] is reduce_repeated_axis
    assert kind(sr.reduce_shape("sum", (2, 3), (0, 0))) == "axis-repeated"
    on_run = sr.reduce_shape("sum", ("*B", 2), (-1, -1, 5))
    if reduce_repeated_axis is RepeatedAxisOrder.RANGE_FIRST:
        assert isinstance(on_run, sr.Unknown)
    else:
        assert kind(on_run) == "axis-repeated"
    mixed = sr.moveaxis((2, 3, 4), 0, (1,))
    moveaxis_alike = kind(mixed) == "moveaxis-alike"
    if moveaxis_one_axis:
        moveaxis_alike = _context.LIBRARY.get().axes.moveaxis_alike
    elif moveaxis_alike:
        assert kind(sr.moveaxis((2, 3, 4), (0,), 1)) == kind(sr.moveaxis((), 0, ())) == "moveaxis-alike"
        assert cast(sr.Refused, mixed).refusal.raises == "TypeError"
    else:
        assert mixed == sr.Known((3, 2, 4))
    if not moveaxis_one_axis:
        assert sr.moveaxis((2, 3, 4), (0,), [1]) == sr.moveaxis((2, 3, 4), 0, 1) == sr.Known((3, 2, 4))
    transpose_repeated_axis = repeated[kind(sr.transpose((3, 1, 2), (0, 0, 5)))]
    assert repeated[kind(sr.transpose((3, 1, 2), (-2, -2, -4)))] is transpose_repeated_axis
    assert kind(sr.transpose((3, 1, 2), (0, 0, 1))) == "axis-repeated"
    assert kind(sr.transpose((3, 1, 2), (5, 0, 1))) == "axis-out-of-range"
    squeeze_repeated_axis = repeated[kind(sr.squeeze((0, 0, 1, 0), (2, 2, 4)))]
    assert repeated[kind(sr.squeeze((1, 1), (-1, -1, -3)))] is squeeze_repeated_axis
    assert kind(sr.squeeze((1, 1), (0, 0))) == "axis-repeated"
    # No axis: every axis of size 1 removed, or refused before the sizes are read, as the Array API's squeeze is.
    whole = sr.squeeze((1, 2))
    squeeze_needs_an_axis = whole.refusal if isinstance(whole, sr.Refused) else None
    if squeeze_needs_an_axis is not None:
        assert sr.squeeze(("n", "*B")) == sr.squeeze((), None) == whole
        assert sr.squeeze((1, 2), 0) == sr.Known((2,))
    else:
        assert whole == sr.Known((2,))
    return Axes(
        zero_d=zero_d, squeeze_other=squeeze_other, check_order=check_order, reduce_repeated_axis=reduce_repeated_axis,
        moveaxis_alike=moveaxis_alike, moveaxis_one_axis=moveaxis_one_axis,
        transpose_repeated_axis=transpose_repeated_axis, squeeze_repeated_axis=squeeze_repeated_axis,
        squeeze_needs_an_axis=squeeze_needs_an_axis,
    )


def test_the_axis_decisions_are_as_the_rules_answer() -> None:
    assert NUMPY.axes == measured_axes()


def axes_variants() -> Iterator[Axes]:
    """NumPy's axis record with one field changed to each other value it can take."""
    values: dict[str, list[object]] = {
        "zero_d": list(ZeroDAxis), "squeeze_other": list(SqueezeOther), "check_order": list(CheckOrder),
        "reduce_repeated_axis": [RepeatedAxisOrder.REPEATED_FIRST, RepeatedAxisOrder.RANGE_FIRST],
        "moveaxis_alike": [False, True],
        "moveaxis_one_axis": [False, True],
        "transpose_repeated_axis": [RepeatedAxisOrder.REPEATED_FIRST, RepeatedAxisOrder.RANGE_FIRST],
        "squeeze_repeated_axis": [RepeatedAxisOrder.REPEATED_FIRST, RepeatedAxisOrder.RANGE_FIRST],
        "squeeze_needs_an_axis": [None, sr.Refusal("squeeze-no-axis", "squeeze needs its axes named", "ValueError")],
    }
    assert set(values) == {field.name for field in dataclasses.fields(Axes)}
    for field, options in values.items():
        for value in options:
            if value != getattr(NUMPY.axes, field):
                yield dataclasses.replace(NUMPY.axes, **{field: value})


@pytest.mark.parametrize("axes", list(axes_variants()), ids=repr)
def test_the_axis_rules_answer_by_their_record(axes: Axes) -> None:
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, axes=axes))
    try:
        assert measured_axes() == axes
    finally:
        _context.LIBRARY.reset(token)


def axes_under(**fields: object) -> Callable[[Callable[[], Any]], Any]:
    """Run a call under a profile whose axis record is NumPy's with these fields."""
    profile = dataclasses.replace(NUMPY, axes=dataclasses.replace(NUMPY.axes, **fields))

    def run(call: Callable[[], Any]) -> Any:
        token = _context.LIBRARY.set(profile)
        try:
            return call()
        finally:
            _context.LIBRARY.reset(token)

    return run


def test_an_array_with_no_axes_read_as_one_axis() -> None:
    run = axes_under(zero_d=ZeroDAxis.RANK_ONE)
    for call in (lambda: sr.swapaxes((), 1, 0), lambda: sr.moveaxis((), 0, 1), lambda: sr.moveaxis((), [0], [2])):
        assert kind(run(call)) == "axis-out-of-range"
    for call in (lambda: sr.moveaxis((), [0, -1], [0, -1]), lambda: sr.moveaxis((), [0, 1 - 1], [-1, 0])):
        assert kind(run(call)) == "axis-repeated"
    assert run(lambda: sr.swapaxes((), -1, -1)) == run(lambda: sr.moveaxis((), [-1], [0])) == sr.Known(())


def test_squeeze_keeping_an_axis_whose_size_is_not_one() -> None:
    run = axes_under(squeeze_other=SqueezeOther.IGNORE)
    assert run(lambda: sr.squeeze((2, 1, 1), axis=(0, 1))) == sr.Known((2, 1))
    maybe = run(lambda: sr.squeeze(("n", 3, 1), axis=0))
    assert isinstance(maybe, sr.Unknown)
    one = sr.Facts().at_most("n", 1).at_least("n", 1)
    assert run(lambda: sr.squeeze(("n", 3, 1), axis=0, facts=one)) == sr.Known((3, 1))
    two = sr.Facts().at_least("n", 2)
    assert run(lambda: sr.squeeze(("n", 3, 1), axis=0, facts=two)) == sr.Known(as_shape(("n", 3, 1)))
    assert maybe.cases.at({"n": 1}) == sr.Known((3, 1)) and maybe.cases.at({"n": 4}) == sr.Known((4, 3, 1))
    # The layout drops the axes the shape rule drops, and no other.
    view = run(lambda: layout.squeeze(layout.c_order((2, 1, 3)), axis=(0, 1)))
    assert isinstance(view, sr.Known) and view.value.shape == (2, 3) and list(view.value.strides) == [3, 1]


def test_stack_checking_the_axis_first() -> None:
    run = axes_under(check_order=CheckOrder.AXIS_FIRST)
    # The bound is the first array's rank and one more, counted from either end.
    for axis, expected in ((1, "stack-mismatch"), (-2, "stack-mismatch"), (2, "axis-out-of-range"),
                           (-3, "axis-out-of-range")):
        assert kind(run(lambda axis=axis: sr.stack([(2,), (3,)], axis=axis))) == expected, axis
    assert kind(run(lambda: sr.stack([(2, 3), (2,)], axis=2))) == "stack-mismatch"
    assert kind(run(lambda: sr.stack([(2,), (2, 3)], axis=2))) == "axis-out-of-range"
    # With a run, an axis in range for the fewest axes is in range for every length.
    for axis in (0, 1, -1, -2):
        assert kind(run(lambda axis=axis: sr.stack([("*B", 2), ("*B", 3)], axis=axis))) == "stack-mismatch", axis
    for axis in (2, -3):
        assert isinstance(run(lambda axis=axis: sr.stack([("*B", 2), ("*B", 3)], axis=axis)), sr.Unknown), axis
    # Shapes that agree keep NumPy's answer, an axis that may fall in the run included.
    for axis in (-1, 2, -4):
        same = [("*B", 2), ("*B", 2)]
        assert run(lambda axis=axis, same=same: sr.stack(same, axis=axis)) == sr.stack(same, axis=axis), axis


def measured_joins() -> Joins:
    """The join decisions as the rules answer for them, each checked in every rule that reads it."""
    alone = sr.concatenate([(0,), (2, 3)], axis=0)
    if alone == sr.Known((2, 3)):
        empty = EmptyOperand.DROPPED
        # Left out wherever it falls, even with no other operand, and the axis is then not checked.
        assert sr.concatenate([(2, 3), (0,), (2, 1)], axis=1) == sr.Known((2, 4))
        assert sr.concatenate([(0,)], axis=1) == sr.concatenate([(0,), (0,)], axis=5) == sr.Known((0,))
        assert sr.hstack([(0,), (0, 0)]) == sr.hstack([(0, 0), (0,)]) == sr.Known((0, 0))
    else:
        empty = EmptyOperand.JOINED
        assert kind(alone) == kind(sr.concatenate([(2, 3), (0,), (2, 1)], axis=1)) == "join-rank"
        assert kind(sr.concatenate([(0,)], axis=1)) == kind(sr.concatenate([(0,), (0,)], axis=5)) == "axis-out-of-range"
        assert kind(sr.hstack([(0,), (0, 0)])) == kind(sr.hstack([(0, 0), (0,)])) == "join-rank"
    # An array with no axes after the first: refused for that before the axis is read, or the axis read for the
    # first array, and then the later one's rank.
    scalars_first = kind(sr.concatenate([(2,), ()], axis=5)) == "join-scalar"
    if scalars_first:
        assert kind(sr.concatenate([(2,), (2, 3), ()], axis=0)) == "join-scalar"
    else:
        assert kind(sr.concatenate([(2,), ()], axis=5)) == "axis-out-of-range"
        assert kind(sr.concatenate([(2,), (2, 3), ()], axis=0)) == "join-rank"
    # Whatever the library: a first array with no axes, or an axis out of range for the first, is refused before
    # the ranks are compared, and each later array is compared with the first in turn, its rank and then its
    # sizes; with no axis every array is flattened; the stacks that give each array two axes or more see no (0,);
    # and diff, which torch refuses a (0,) for, keeps NumPy's join.
    assert kind(sr.concatenate([(), (0,)], axis=0)) == "join-scalar"
    assert kind(sr.concatenate([(3,), (3, 4)], axis=5)) == "axis-out-of-range"
    assert kind(sr.concatenate([(2, 3), (2, 4), (2,)], axis=0)) == "join-mismatch"
    assert isinstance(sr.concatenate([(0,), (2, 3)], axis=5), sr.Refused)
    flat = sr.concatenate([(0,), (2,)], axis=None)
    flat_axis = isinstance(flat, sr.Known)
    if flat_axis:
        assert flat == sr.Known((2,))
    else:
        # No counterpart: Unknown, with no likely reading, before the operands are read.
        assert isinstance(flat, sr.Unknown) and flat.likely is None
        assert isinstance(sr.concatenate([(), (2, 3)], axis=None), sr.Unknown)
    assert kind(sr.vstack([(0,), (2, 3)])) == kind(sr.column_stack([(0,), (2, 3)])) == "join-mismatch"
    assert kind(sr.diff((2, 3), axis=0, prepend=(0,))) == "join-rank"
    return Joins(empty_1d_operand=empty, scalars_first=scalars_first, flat_axis=flat_axis)


def test_the_join_decisions_are_as_the_rules_answer() -> None:
    assert measured_joins() == NUMPY.joins


def joins_variants() -> Iterator[Joins]:
    """NumPy's join record with one field changed to each other value it can take."""
    values: dict[str, list[object]] = {
        "empty_1d_operand": list(EmptyOperand), "scalars_first": [False, True], "flat_axis": [False, True],
    }
    assert set(values) == {field.name for field in dataclasses.fields(Joins)}
    for field, options in values.items():
        for value in options:
            if value != getattr(NUMPY.joins, field):
                yield dataclasses.replace(NUMPY.joins, **{field: value})


@pytest.mark.parametrize("joins", list(joins_variants()), ids=repr)
def test_the_joins_answer_by_their_record(joins: Joins) -> None:
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, joins=joins))
    try:
        assert measured_joins() == joins
    finally:
        _context.LIBRARY.reset(token)


def dropping(call: Callable[[], Any]) -> Any:
    """Run a call under a profile that leaves out each operand of shape (0,)."""
    joins = dataclasses.replace(NUMPY.joins, empty_1d_operand=EmptyOperand.DROPPED)
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, joins=joins))
    try:
        return call()
    finally:
        _context.LIBRARY.reset(token)


def test_an_operand_that_may_be_left_out() -> None:
    maybe = dropping(lambda: sr.concatenate([("n",), (2, 3)], axis=0))
    assert isinstance(maybe, sr.Unknown) and kind(maybe.likely) == "join-rank"
    written_unreadable([maybe])
    assert maybe.cases.at({"n": 0}) == sr.Known((2, 3)) and kind(maybe.cases.at({"n": 2})) == "join-rank"
    zero = sr.Facts().at_most("n", 0)
    assert dropping(lambda: sr.concatenate([("n",), (2, 3)], axis=0, facts=zero)) == sr.Known((2, 3))
    some = sr.Facts().at_least("n", 1)
    assert kind(dropping(lambda: sr.concatenate([("n",), (2, 3)], axis=0, facts=some))) == "join-rank"
    # Joined with its size 0, an operand gives what leaving it out gives, so its size does not matter.
    assert dropping(lambda: sr.concatenate([(0,), ("n",)], axis=0)) == sr.Known(as_shape(("n",)))
    for shapes in ([("n",), ("m",)], [("n",), (0,), ("m",)]):
        assert dropping(lambda shapes=shapes: sr.concatenate(shapes, axis=0)) == sr.concatenate(shapes, axis=0), shapes
    # A size settled without facts is settled here too; `ANY` may be 0, and no case can be written on it.
    assert kind(dropping(lambda: sr.concatenate([("n + 1",), (2, 3)], axis=0))) == "join-rank"
    for call in (lambda: sr.concatenate([("?",), (2, 3)], axis=0), lambda: sr.hstack([(2, 3), ("?",)])):
        anything = dropping(call)
        assert isinstance(anything, sr.Unknown) and kind(anything.likely) == "join-rank" and anything.cases is None
    # With no axis every array is flattened, so none is left out and their number does not matter.
    many = [("a",), ("b",), ("c",), ("d",)]
    assert dropping(lambda: sr.concatenate(many, axis=None)) == sr.concatenate(many, axis=None)
    # Two that may be left out on an axis one axis lacks: refused unless both are, and no cases are written.
    both = dropping(lambda: sr.concatenate([("n",), ("m",)], axis=1))
    assert isinstance(both, sr.Unknown) and kind(both.likely) == "axis-out-of-range" and both.cases is None
    some = sr.Facts().at_least("n", 1).at_least("m", 1)
    assert kind(dropping(lambda: sr.concatenate([("n",), ("m",)], axis=1, facts=some))) == "axis-out-of-range"
    # Past three that may be left out, their readings are not compared.
    assert dropping(lambda: sr.concatenate(many, axis=0)) == sr.Unknown(
        "concatenate: (a,) (b,) (c,) (d,) may have shape (0,), and an operand of that shape is left out",
        sr.concatenate(many, axis=0),
    )
    assert dropping(lambda: sr.concatenate(many[:3], axis=0)) == sr.concatenate(many[:3], axis=0)


def test_a_run_that_may_be_left_out() -> None:
    # A run makes a shape (0,) only where it may leave one axis that may be 0.
    assert isinstance(dropping(lambda: sr.concatenate([("*B",), (2, 3)], axis=0)), sr.Unknown)
    assert isinstance(dropping(lambda: sr.concatenate([("*B", "n"), (2, 3)], axis=0)), sr.Unknown)
    for shapes in ([("*B", 3), ("*B", 3)], [("*B", 2, 3), (2, 3)], [("*B", 0, 0), ("*B", 0, 0)]):
        answer = dropping(lambda shapes=shapes: sr.concatenate(shapes, axis=-1))
        assert answer == sr.concatenate(shapes, axis=-1), shapes
    # A case holds a shape of sizes, so none is written where a reading holds a run or is not settled.
    for axis in (0, -1):
        mixed = dropping(lambda axis=axis: sr.concatenate([("n",), ("*B", 3)], axis=axis))
        assert isinstance(mixed, sr.Unknown) and mixed.cases is None, axis
    # Read as (0,), a run loses its length, so a reading that would agree for every length is not seen to.
    runs = [("*B", 0), ("*B", 2)]
    maybe = dropping(lambda: sr.concatenate(runs, axis=-1))
    assert isinstance(maybe, sr.Unknown) and maybe.likely == sr.concatenate(runs, axis=-1)


class Index:
    """An integer that is not an `int`, as a NumPy integer is not."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value

    def __neg__(self) -> Index:
        return Index(-self.value)


def measured_products() -> Products:
    """The product decisions as the rules answer for them, each checked in every rule that reads it."""
    one = sr.tensordot((2, 1), (3, 4), axes=([1], [0]))
    broadcasts = one == sr.Known((2, 4))
    if broadcasts:
        assert sr.tensordot((0,), (1,), 1) == sr.tensordot((1, 1), (3, 4), 2) == sr.Known(())
    else:
        for answer in (one, sr.tensordot((0,), (1,), 1), sr.tensordot((1, 1), (3, 4), 2)):
            assert kind(answer) == "tensordot-size", answer
    # Sizes that are neither equal nor 1 are refused, and an axis named twice with every axis in range, whatever the
    # library.
    assert kind(sr.tensordot((2, 3), (4, 5), axes=([1], [0]))) == "tensordot-size"
    assert kind(sr.tensordot((2, 2), (2, 2), axes=([0, 0], [1, 1]))) == "tensordot-axes"

    repeated = sr.tensordot((2, 2), (2, 2), axes=([0, 0], [0, 5]))
    if isinstance(repeated, sr.Unknown):
        order = RepeatedAxisOrder.DEPENDS
        # Likely the newest NumPy's refusal, for the axis named twice.
        assert kind(cast(Any, repeated.likely)) == "tensordot-axes"
    elif kind(repeated) == "tensordot-axes":
        order = RepeatedAxisOrder.REPEATED_FIRST
        assert kind(sr.tensordot((2, 3, 2), (2, 2, 2), axes=([0, 1, 0], [0, 1, 5]))) == "tensordot-axes"
    else:
        order = RepeatedAxisOrder.RANGE_FIRST
        assert kind(repeated) == "axis-out-of-range"
        # The pairs are walked in order, so sizes that differ before the axis out of range are met first.
        assert kind(sr.tensordot((2, 3, 2), (2, 2, 2), axes=([0, 1, 0], [0, 1, 5]))) == "tensordot-size"

    # A negative axis only, read on the operands padded to one rank, as the Array API's vecdot reads it.
    pads = kind(sr.vecdot((3,), (3,), axis=0)) == "vecdot-axis"
    if pads:
        assert sr.vecdot((), (1,)) == sr.Known(()) and sr.vecdot((1,), (1, 3), axis=-2) == sr.Known((3,))
        assert kind(sr.vecdot((), ())) == "vecdot-scalar" and kind(sr.vecdot((), (3,))) == "vecdot-core"
        assert kind(sr.vecdot((3,), (3,), axis=-2)) == kind(sr.vecdot((), (), axis=-2)) == "axis-out-of-range"
        assert sr.vecdot((2, 3), (3,)) == sr.Known((2,)) and kind(sr.vecdot((2, 1), (3,))) == "vecdot-core"
        assert sr.vecdot(("*B", 3), (3,)) == sr.Known((sr.Run("B"),))
        assert isinstance(sr.vecdot(("*B", 3), (3,), axis=-2), sr.Unknown)
    across = sr.vecdot((0,), (0, 1), axis=0)
    first = across == sr.Known((0,))
    if pads:
        pass
    elif first:
        assert sr.vecdot((2, 3), (3,), axis=0) == sr.vecdot((2, 3), (3,), axis=-2) == sr.Known((3,))
        assert sr.vecdot((2, 1), (3,)) == sr.Known((2,))
        assert kind(sr.vecdot((0,), (0, 2), axis=0)) == "vecdot-batch"
        assert sr.vecdot((3,), (3,), axis=5) == sr.Known(())
        assert sr.vecdot((), (), axis=0) == sr.reduce((), 0)
    else:
        assert across == sr.Known((1,))
        assert kind(sr.vecdot((2, 3), (3,), axis=0)) == kind(sr.vecdot((2, 1), (3,))) == "vecdot-core"
        assert kind(sr.vecdot((2, 3), (3,), axis=-2)) == kind(sr.vecdot((3,), (3,), axis=5)) == "axis-out-of-range"
        assert sr.vecdot((0,), (0, 2), axis=0) == sr.Known((2,))
        assert kind(sr.vecdot((), (), axis=0)) == "vecdot-scalar"
    # Two vectors of different sizes are refused whatever the library, a 1 among them too.
    assert kind(sr.vecdot((1,), (3,))) == kind(sr.vecdot((2,), (3,), axis=-1 if pads else 0)) == "vecdot-core"

    matrix = sr.dot((2, 3), (3,))
    dot_vectors = isinstance(matrix, sr.Refused)
    if dot_vectors:
        assert kind(matrix) == kind(sr.dot((), ())) == kind(sr.dot((3,), ())) == "dot-vectors"
    else:
        assert matrix == sr.Known((2,)) and sr.dot((), ()) == sr.Known(()) and sr.dot((3,), ()) == sr.Known((3,))
    assert sr.dot((3,), (3,)) == sr.Known(()) and kind(sr.dot((1,), (3,))) == "dot-core"

    flattened = sr.outer((2, 3), (3,))
    outer_vectors = isinstance(flattened, sr.Refused)
    if outer_vectors:
        assert kind(flattened) == kind(sr.outer((), ())) == kind(sr.outer((3,), ())) == "outer-vectors"
    else:
        assert flattened == sr.Known((6, 3)) and sr.outer((), ()) == sr.Known((1, 1))
    assert sr.outer((3,), (2,)) == sr.Known((3, 2))
    # With a run: more than one axis at every length of it is refused, one at some lengths is in doubt.
    stretched = sr.outer(("*B", 3), (4,))
    if outer_vectors:
        assert kind(sr.outer(("*B", 2, 3), (4,))) == "outer-vectors"
        assert isinstance(stretched, sr.Unknown) and stretched.likely is None
    else:
        assert isinstance(stretched, sr.Unknown) and stretched.likely == sr.Known((sr.ANY, 4))

    below = sr.tensordot((2, 3), (3, 4), -1)
    negative = isinstance(below, sr.Refused)
    if negative:
        assert kind(below) == kind(sr.tensordot((), (), -5)) == "tensordot-axes"
    else:
        assert below == sr.Known((2, 3, 3, 4)) and sr.tensordot((), (), -5) == sr.Known(())
    # A count of 0, and two empty lists of axes, sum over nothing whatever the library.
    assert sr.tensordot((2, 3), (3, 4), 0) == sr.tensordot((2, 3), (3, 4), ([], [])) == sr.Known((2, 3, 3, 4))

    # A NumPy integer as the count tells the spellings apart; an object with only `__index__`, a bool, and
    # axes that are no pair are no axes the rules support (#186).
    for axes in (Index(1), True, (True, False), ([Index(1)], [Index(0)]), (Index(1), Index(0)), [[1], [0], []], ([1],)):
        with pytest.raises(sr.UnsupportedArgument):
            sr.tensordot((2, 3), (3, 4), axes)  # type: ignore[arg-type]
    written = sr.tensordot((2, 3), (3, 4), np.int64(1))
    pair = sr.tensordot((2, 3), (3, 4), (1, 0))
    if isinstance(written, sr.Refused):
        assert kind(written) == "tensordot-axes" and written.refusal.raises == "TypeError"
        for axes in ((1, [0]), [1, (0,)]):
            assert kind(sr.tensordot((2, 3), (3, 4), axes)) == "tensordot-axes", axes  # type: ignore[arg-type]
        assert sr.tensordot((2, 3), (3, 4), ([np.int64(1)], [np.int64(0)])) == sr.Known((2, 4))
        if isinstance(pair, sr.Refused):
            assert kind(pair) == "tensordot-axes"
            spelling = AxesSpelling.INT_OR_TWO_SEQUENCES
        else:
            assert pair == sr.Known((2, 4))
            spelling = AxesSpelling.PYTHON_INT_OR_PAIR
    elif isinstance(pair, sr.Refused):
        # Any integer as a count, and a pair only of two sequences, as MLX reads them.
        assert written == sr.Known((2, 4)) and kind(pair) == "tensordot-axes" and pair.refusal.raises == "TypeError"
        assert kind(sr.tensordot((2, 3), (3, 4), (1, [0]))) == "tensordot-axes"  # type: ignore[arg-type]
        assert sr.tensordot((2, 3), (3, 4), ([np.int64(1)], [np.int64(0)])) == sr.Known((2, 4))
        spelling = AxesSpelling.ANY_INTEGERS_TWO_SEQUENCES
    else:
        assert written == pair == sr.tensordot((2, 3), (3, 4), (np.int64(1), np.int64(0))) == sr.Known((2, 4))
        spelling = AxesSpelling.ANY_INTEGERS
    for axes in (1, ([1], [0]), [(1,), (0,)]):
        assert sr.tensordot((2, 3), (3, 4), axes) == sr.Known((2, 4)), axes  # type: ignore[arg-type]
    return Products(
        contracted_one_broadcasts=broadcasts,
        repeated_axis_out_of_range=order,
        vecdot_broadcasts_first=first,
        dot_vectors_only=dot_vectors,
        outer_vectors_only=outer_vectors,
        negative_count_refused=negative,
        axes_spelling=spelling,
        vecdot_pads=pads,
    )


def test_the_product_decisions_are_as_the_rules_answer() -> None:
    assert measured_products() == NUMPY.products


def products_variants() -> Iterator[Products]:
    """NumPy's product record with one field changed to each other value it can take."""
    values: dict[str, list[object]] = {
        "contracted_one_broadcasts": [False, True],
        "repeated_axis_out_of_range": list(RepeatedAxisOrder),
        "vecdot_broadcasts_first": [False, True],
        "dot_vectors_only": [False, True],
        "outer_vectors_only": [False, True],
        "negative_count_refused": [False, True],
        "axes_spelling": list(AxesSpelling),
        "vecdot_pads": [False, True],
    }
    assert set(values) == {field.name for field in dataclasses.fields(Products)}
    for field, options in values.items():
        for value in options:
            if value != getattr(NUMPY.products, field):
                yield dataclasses.replace(NUMPY.products, **{field: value})


@pytest.mark.parametrize("products", list(products_variants()), ids=repr)
def test_the_products_answer_by_their_record(products: Products) -> None:
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, products=products))
    try:
        assert measured_products() == products
    finally:
        _context.LIBRARY.reset(token)


def products_under(**fields: object) -> Callable[[Callable[[], Any]], Any]:
    """Run a call under a profile whose product record is NumPy's with these fields."""
    profile = dataclasses.replace(NUMPY, products=dataclasses.replace(NUMPY.products, **fields))

    def run(call: Callable[[], Any]) -> Any:
        token = _context.LIBRARY.set(profile)
        try:
            return call()
        finally:
            _context.LIBRARY.reset(token)

    return run


def test_a_named_size_summed_where_a_one_broadcasts() -> None:
    run = products_under(contracted_one_broadcasts=True)
    maybe = run(lambda: sr.tensordot(("n",), ("m",), 1))
    assert isinstance(maybe, sr.Unknown) and "equal or 1" in maybe.reason
    # Against a 1, a named size fits whatever it is, where NumPy needs it to be 1.
    assert run(lambda: sr.tensordot(("n", 2), (1,), axes=([0], [0]))) == sr.Known((2,))
    assert isinstance(sr.tensordot(("n", 2), (1,), axes=([0], [0])), sr.Unknown)
    never = run(lambda: sr.tensordot(("n", 3), (2,), 1))
    assert kind(never) == "tensordot-size" and never.refusal.message.endswith("and neither is 1")


def test_an_axis_out_of_range_met_after_sizes_in_doubt() -> None:
    # Walked in order, the axis out of range is refused unless a size before it differs, whatever the repeat.
    run = products_under(repeated_axis_out_of_range=RepeatedAxisOrder.RANGE_FIRST)
    doubt = run(lambda: sr.tensordot(("n", 2), (3, 2), axes=([0, 0], [0, 5])))
    assert isinstance(doubt, sr.Unknown) and doubt.reason.endswith("unless sizes summed before it differ")
    assert kind(run(lambda: sr.tensordot((3, 2), (3, 2), axes=([0, 0], [5, 0])))) == "axis-out-of-range"
    assert kind(products_under(repeated_axis_out_of_range=RepeatedAxisOrder.REPEATED_FIRST)(
        lambda: sr.tensordot(("n", 2), (3, 2), axes=([0, 0], [0, 5])))) == "tensordot-axes"


def test_vecdot_broadcasting_first() -> None:
    run = products_under(vecdot_broadcasts_first=True)
    # The axis is counted in the broadcast result, whose sizes may be in doubt.
    assert run(lambda: sr.vecdot(("n", 3), (3,), axis=0)) == sr.Known((3,))
    maybe = run(lambda: sr.vecdot(("n", 3), ("m", 3), axis=1))
    assert isinstance(maybe, sr.Unknown) and "equal or 1" in maybe.reason
    # An axis out of range is refused once the shapes are known to broadcast, and most likely refused before.
    assert kind(run(lambda: sr.vecdot((2, 3), (3,), axis=5))) == "axis-out-of-range"
    late = run(lambda: sr.vecdot(("n", 3), ("m", 3), axis=5))
    assert isinstance(late, sr.Unknown) and kind(late.likely) == "axis-out-of-range"
    assert kind(run(lambda: sr.vecdot((2, 3), (4, 3), axis=5))) == "vecdot-batch"
    # Shapes that do not broadcast are refused nearest the last axis, counted from the end, as `broadcast` refuses them.
    apart = run(lambda: sr.vecdot((2, 3), (4, 5), axis=0))
    assert kind(apart) == "vecdot-batch" and (apart.refusal.axis, apart.refusal.sizes) == (-1, (3, 5))
    assert (apart.refusal.axis, apart.refusal.sizes) == (sr.broadcast((2, 3), (4, 5)).refusal.axis,
                                                         sr.broadcast((2, 3), (4, 5)).refusal.sizes)
    # An axis that is not an integer is a malformed question at every rank, as it is under NumPy.
    # NumPy refuses a sequence before it reads the shapes: the rule refuses it with its TypeError (#146).
    for shapes in (((3,), (3,)), ((), ()), ((2, 3), (3,))):
        assert kind(run(lambda shapes=shapes: sr.vecdot(*shapes, axis=(0,)))) == "axis-not-integer"
        for axis in (None, True, 1.0):
            with pytest.raises(TypeError):
                run(lambda shapes=shapes, axis=axis: sr.vecdot(*shapes, axis=axis))
    # Two vectors are summed whatever the axis, with sizes that must be equal.
    vectors = run(lambda: sr.vecdot(("n",), ("m",), axis=3))
    assert isinstance(vectors, sr.Unknown) and "must be equal:" in vectors.reason
    # With no axes, the sum follows the library's axis rules.
    rank_one = dataclasses.replace(NUMPY.axes, zero_d=ZeroDAxis.REFUSE)
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, axes=rank_one, products=dataclasses.replace(
        NUMPY.products, vecdot_broadcasts_first=True)))
    try:
        assert kind(sr.vecdot((), (), axis=0)) == "axis-out-of-range"
    finally:
        _context.LIBRARY.reset(token)


def test_the_products_take_runs_under_every_product_record() -> None:
    """Runs of axes (issue #80) under each value of the record that NumPy never takes."""
    B = sr.Run("B")
    numpy = products_under()
    # dot taking vectors only: an operand with a run is one for some lengths of it, so either refusal may come.
    vectors = products_under(dot_vectors_only=True)
    assert numpy(lambda: sr.dot(("*B", 3), (3, 5))) == sr.Known((B, 5))
    assert kind(vectors(lambda: sr.dot(("*B", 3), (3, 5)))) == "dot-vectors"
    assert kind(vectors(lambda: sr.dot(("*B", 2, 3), (3,)))) == "dot-vectors"
    for pair in [(("*B", 3), (3,)), (("*B", 3), (4,)), ((3,), ("*B",))]:
        maybe = vectors(lambda pair=pair: sr.dot(*pair))
        assert isinstance(maybe, sr.Unknown) and "some lengths of their runs" in maybe.reason
    # vecdot broadcasting first: the operands broadcast whole, runs and all, and the axis is counted in the result.
    first = products_under(vecdot_broadcasts_first=True)
    assert first(lambda: sr.vecdot(("*B", 2, 3), (3,))) == numpy(lambda: sr.vecdot(("*B", 2, 3), (3,))) == sr.Known(
        (B, 2))
    assert first(lambda: sr.vecdot(("*B", 2, 3), (2, 1), axis=-1)) == sr.Known((B, 2))
    assert kind(numpy(lambda: sr.vecdot(("*B", 2, 3), (2, 1), axis=-1))) == "vecdot-core"
    assert first(lambda: sr.vecdot((5, "*B", 2, 3), ("*B", 1, 3), axis=0)) == sr.Known((B, 2, 3))
    apart = first(lambda: sr.vecdot(("*B", 2, 3), (4,), axis=-1))
    assert kind(apart) == "vecdot-batch" and (apart.refusal.axis, apart.refusal.sizes) == (-1, (3, 4))
    # Counted in a result with a run, an axis past the sizes written falls in the run once it is long enough.
    for pair, axis in [((("*B", 3), (3,)), -1), ((("*B", 2, 3), (3,)), 0), ((("*B", 2, 3), (3,)), 2)]:
        unsure = first(lambda pair=pair, axis=axis: sr.vecdot(*pair, axis=axis))
        assert isinstance(unsure, sr.Unknown), unsure
    likely = first(lambda: sr.vecdot(("*B", 2, "n"), ("m",), axis=-2))
    assert isinstance(likely, sr.Unknown) and likely.likely is None
    named = first(lambda: sr.vecdot(("*B", 2, 3, "n"), (3, 4), axis=-2))
    assert isinstance(named, sr.Unknown) and named.likely == sr.Known((B, 2, 4))
    # A summed 1 broadcasting in tensordot.
    one = products_under(contracted_one_broadcasts=True)
    assert one(lambda: sr.tensordot(("*B", 1), (3, 4), 1)) == sr.Known((B, 4))
    assert kind(numpy(lambda: sr.tensordot(("*B", 1), (3, 4), 1))) == "tensordot-size"
    # A negative count refused.
    negative = products_under(negative_count_refused=True)
    assert numpy(lambda: sr.tensordot(("*B", 3), (3,), -1)) == sr.Known((B, 3, 3))
    assert kind(negative(lambda: sr.tensordot(("*B", 3), (3,), -1))) == "tensordot-axes"
    # An axis named twice with one out of range: the order the record states, and a run that may hold the axis.
    for order, settled, short in [
        (RepeatedAxisOrder.REPEATED_FIRST, "tensordot-axes", "tensordot-axes"),
        (RepeatedAxisOrder.RANGE_FIRST, "axis-out-of-range", None),
        (RepeatedAxisOrder.DEPENDS, None, None),
    ]:
        run = products_under(repeated_axis_out_of_range=order)
        answers = [
            run(lambda: sr.tensordot(("*B", 3), (3, 3), ([-1, -1], [0, 5]))),
            run(lambda: sr.tensordot(("*B", 3), (3, 3), ([-2, -2], [0, 1]))),
        ]
        for answer, expected in zip(answers, (settled, short), strict=True):
            if expected is None:
                assert isinstance(answer, sr.Unknown), (order, answer)
            else:
                assert kind(answer) == expected, (order, answer)


def _filled(shape: tuple[object, ...], fill: tuple[int, ...]) -> tuple[object, ...]:
    """The shape with its run `*B` replaced by `fill`."""
    out: list[object] = []
    for d in shape:
        out.extend(fill if d == "*B" else (d,))
    return tuple(out)


@pytest.mark.parametrize("order", list(RepeatedAxisOrder), ids=lambda order: order.name)
def test_tensordot_with_a_run_answers_as_at_each_length_of_it(order: RepeatedAxisOrder) -> None:
    # A Known or Refused answer for a shape with a run holds at every length of it, 0 to 3, under each order.
    run = products_under(repeated_axis_out_of_range=order)
    shapes: list[tuple[object, ...]] = [
        (2,), (1, 3), (3, 3), (3, "*B"), ("*B", 2), (2, "*B"), ("*B", 3), (3, "*B", 3), ("*B",), ("n", "*B")
    ]
    axes_list: list[Any] = [
        ([0, 0], [0, 1]), ([-1, -1], [0, 2]), ([-1, 1], [0, 0]), ([0, 1], [0, 0]), ([0], [0]), ([-1], [0]),
        ([0, 0], [1, 1]), ([0, -1], [0, 1]), ([1, 1], [0, 5]), 0, 1, 2,
    ]
    fills = [(5, 6, 7), (3, 3, 3), (2, 2, 2), (1, 1, 1)]
    settled = 0
    for a in shapes:
        for b in shapes:
            for axes in axes_list:
                answer = run(lambda a=a, b=b, axes=axes: sr.tensordot(a, b, axes))
                if isinstance(answer, sr.Unknown):
                    continue
                settled += 1
                for fill in fills:
                    for length in range(4):
                        part = fill[:length]
                        got = run(lambda a=a, b=b, axes=axes, part=part: sr.tensordot(
                            _filled(a, part), _filled(b, part), axes))
                        where = (order, a, b, axes, part, answer, got)
                        if isinstance(answer, sr.Known):
                            expected = sr.substitute_shape(answer.value, {}, runs={"B": part})
                            assert isinstance(got, sr.Known) and sr.substitute_shape(got.value, {}) == expected, where
                        else:
                            assert isinstance(got, sr.Refused), where
                            assert (got.refusal.kind, got.refusal.raises) == (answer.refusal.kind,
                                                                              answer.refusal.raises), where
    assert settled > 100
    # The calls of the review: a repeat beside an axis out of range only while the run is short.
    for a, b, axes in [((2,), (3, "*B"), ([0, 0], [0, 1])), ((1, 3), (2, "*B"), ([-1, -1], [0, 2])),
                       (("*B", 2), (3, 3), ([-1, 1], [0, 0]))]:
        answer = run(lambda a=a, b=b, axes=axes: sr.tensordot(a, b, axes))
        if order is RepeatedAxisOrder.REPEATED_FIRST:
            assert kind(answer) == "tensordot-axes"
        else:
            assert isinstance(answer, sr.Unknown), (order, answer)


def test_a_name_summed_against_two_sizes_where_a_one_broadcasts() -> None:
    # Issue #79 where a summed 1 broadcasts: n = 1 fits both pairs, so only the likely reading, which sets a 1
    # aside, is refused; facts that keep n from 1 make it a proof.
    one = products_under(contracted_one_broadcasts=True)
    maybe = one(lambda: sr.tensordot(("n", "n"), (2, 3), 2))
    assert isinstance(maybe, sr.Unknown) and kind(maybe.likely) == "tensordot-size"
    proof = one(lambda: sr.tensordot(("n", "n"), (2, 3), 2, facts=sr.Facts().at_least("n", 2)))
    assert kind(proof) == "tensordot-size" and proof.refusal.message.endswith("once the other summed sizes make n = 2")
    # Against a literal 1 a pair always fits, and adds nothing.
    fits = one(lambda: sr.tensordot(("n", "n"), (2, 1), 2))
    assert isinstance(fits, sr.Unknown) and fits.likely == sr.Known(())


def measured_functions() -> Functions:
    """The decisions of the single functions as the rules answer for them, each checked where it is read."""
    unbounded = sr.clip((2, 3), None, None)
    needs_a_bound = isinstance(unbounded, sr.Refused)
    if needs_a_bound:
        assert kind(unbounded) == kind(sr.clip((), None, None)) == "clip-bounds"
    else:
        assert unbounded == sr.Known((2, 3)) and sr.clip((), None, None) == sr.Known(())
    # One bound is enough whatever the library, and the bounds broadcast.
    assert sr.clip((2, 3), (3,), None) == sr.clip((2, 3), None, (2, 1)) == sr.Known((2, 3))

    several = sr.expand_dims((2,), (0, 1))
    one_axis = isinstance(several, sr.Refused)
    if one_axis:
        for axis in ((0, 1), (0,), [], ()):
            assert kind(sr.expand_dims((2,), axis)) == "axis-not-integer", axis
            assert kind(sr.expand_dims(("*B", 2), axis)) == "axis-not-integer", axis
        assert kind(layout.expand_dims(layout.c_order((2,)), (0,))) == "axis-not-integer"
    else:
        assert several == sr.Known((1, 1, 2)) and sr.expand_dims((2,), ()) == sr.Known((2,))
        assert layout.expand_dims(layout.c_order((2,)), (0,)).value.shape == (1, 2)
    assert sr.expand_dims((2,), 1) == sr.expand_dims((2,), -1) == sr.Known((2, 1))

    scalar = sr.repeat((), 2, axis=3)
    if isinstance(scalar, sr.Known):
        scalar_axis = ScalarRepeat.IGNORED
        assert scalar == sr.repeat((), 2, axis=0) == sr.repeat((), 2, axis=-7) == sr.Known((2,))
    elif kind(sr.repeat((), 2, axis=0)) == "axis-out-of-range":
        scalar_axis = ScalarRepeat.REFUSED
        assert kind(scalar) == kind(sr.repeat((), 2, axis=-1)) == "axis-out-of-range"
    else:
        scalar_axis = ScalarRepeat.ONE_AXIS
        assert kind(scalar) == "axis-out-of-range"
        assert sr.repeat((), 2, axis=0) == sr.repeat((), 2, axis=-1) == sr.Known((2,))
    # With no axis given, an array with no axes is one element whatever the library, and an axis is an integer.
    assert sr.repeat((), 2) == sr.Known((2,))
    with pytest.raises(sr.UnsupportedArgument):
        sr.repeat((), 2, axis=True)

    empty = sr.repeat((0, 3), -1, axis=0)
    repeat_negative = isinstance(empty, sr.Refused)
    if repeat_negative:
        assert kind(empty) == kind(sr.repeat((0,), -1)) == kind(sr.repeat(("n",), -1)) == "negative-size"
    else:
        assert empty == sr.Known((0, 3)) and sr.repeat((0,), -1) == sr.Known((0,))
        assert isinstance(sr.repeat(("n",), -1), sr.Unknown)
    assert kind(sr.repeat((2,), -1)) == "negative-size"
    # One count only, as MLX's `repeat` takes: a sequence of counts is refused before anything else is read.
    counts = sr.repeat((3,), [1, 1, 1])
    repeat_one_count = isinstance(counts, sr.Refused)
    if repeat_one_count:
        assert kind(counts) == kind(sr.repeat((2,), [1, -1])) == kind(sr.repeat((), [2], axis=5)) == "repeat-one-count"
    else:
        assert counts == sr.Known((3,)) and kind(sr.repeat((2,), [1, -1])) == "negative-size"

    # One integer as a shape, rule by rule.
    int_as_shape: set[str] = set()
    for name, one_int, shape in (
        ("tile", sr.tile((2, 3), 2), (2, 6)), ("reshape", sr.reshape((2, 3), 6), (6,)),
        ("broadcast_to", sr.broadcast_to((1,), 4), (4,)),
    ):
        if one_int == sr.Known(shape):
            int_as_shape.add(name)
        else:
            assert kind(one_int) == "shape-not-a-tuple", name
    if "tile" in int_as_shape:
        assert sr.tile((2,), "k") == sr.tile((2,), ("k",))
    else:
        assert kind(sr.tile((2,), "k")) == "shape-not-a-tuple"
    if "reshape" not in int_as_shape:
        assert kind(sr.reshape(("n",), "n")) == "shape-not-a-tuple"
    try:
        numpy_int = sr.broadcast(np.int64(3), (2, 1))
    except sr.UnsupportedArgument:
        pass
    else:
        int_as_shape.add("broadcast")
        assert numpy_int == sr.Known((2, 3)) or kind(numpy_int) == "broadcast-int-shape"
    # No shape, and a Python int as one: taken, or refused as MLX refuses them.
    nothing = sr.broadcast()
    broadcast_needs_shapes = isinstance(nothing, sr.Refused)
    if broadcast_needs_shapes:
        assert kind(nothing) == "broadcast-no-shape" and kind(sr.broadcast(3, (2, 1))) == "broadcast-int-shape"
    else:
        assert nothing == sr.Known(()) and sr.broadcast(3, (2, 1)) == sr.Known((2, 3))
    assert sr.broadcast_arrays() == sr.Known(())
    kept = sr.broadcast_to((2,), (3, -1))
    keeps_size = isinstance(kept, sr.Known)
    if keeps_size:
        assert kept == sr.Known((3, 2)) and sr.broadcast_to(("n", 1), (-1, 4)) == sr.broadcast_to(("n", 1), ("n", 4))
        assert kind(sr.broadcast_to((2,), (-1, 2))) == kind(sr.broadcast_to((1,), (-2,))) == "broadcast-to-negative"
        assert kind(sr.broadcast_to((2, 3), (-1,))) == "broadcast-to-rank"
        assert isinstance(sr.broadcast_to((), (0, -1)), sr.Unknown)
    else:
        assert kind(kept) == kind(sr.broadcast_to((), (0, -1))) == "broadcast-to-negative"
    # A sequence of one is a shape whatever the library.
    assert sr.tile((2, 3), (2,)) == sr.Known((2, 6)) and sr.reshape((2, 3), (6,)) == sr.Known((6,))
    assert sr.broadcast_to((1,), (4,)) == sr.Known((4,))

    emptied = sr.tile((0, 3), (-1, 2))
    tile_negative = isinstance(emptied, sr.Refused)
    if tile_negative:
        assert kind(emptied) == kind(sr.tile(("n",), (-1,))) == "negative-size"
    else:
        assert emptied == sr.Known((0, 6)) and isinstance(sr.tile(("n",), (-1,)), sr.Unknown)
    assert kind(sr.tile((2,), (-1,))) == "negative-size"

    beyond = sr.diff((2,), n=0, axis=3)
    diff_axis_first = isinstance(beyond, sr.Refused)
    if diff_axis_first:
        assert kind(beyond) == kind(sr.diff((2,), n=-1, axis=3)) == "axis-out-of-range"
        assert kind(sr.diff((2,), n=-1)) == "diff-order"
    else:
        assert beyond == sr.Known((2,))
    unchanged = sr.diff((), n=0)
    diff_needs_an_axis = isinstance(unchanged, sr.Refused)
    if diff_needs_an_axis:
        assert kind(unchanged) == kind(sr.diff((), n=0, axis=5)) == kind(sr.diff((), n=-1)) == "diff-scalar"
    else:
        assert unchanged == sr.diff((), n=0, axis=5) == sr.Known(())
        assert kind(sr.diff((), n=-1)) == "diff-order"
    # An array with axes comes back as it is at n 0 whatever the library, and none is refused at n 1.
    assert sr.diff((2,), n=0) == sr.Known((2,)) and kind(sr.diff((), n=1)) == "diff-scalar"
    assert kind(sr.diff((2,), n=-1)) == "diff-order"

    with_scalar_end = sr.diff((3,), prepend=())
    diff_ends_strict = isinstance(with_scalar_end, sr.Refused)
    if diff_ends_strict:
        assert kind(with_scalar_end) == kind(sr.diff((3,), n=0, append=())) == kind(sr.diff((3,), append=(1, 1)))
        assert kind(with_scalar_end) == "diff-ends"
        assert kind(sr.diff((3, 3), n=0, axis=0, prepend=(2, 4))) == "join-mismatch"
        assert kind(sr.diff((3,), n=0, axis=5, prepend=())) == "axis-out-of-range"
    else:
        assert with_scalar_end == sr.Known((3,)) and sr.diff((3,), n=0, append=()) == sr.Known((3,))
        assert sr.diff((3, 3), n=0, axis=0, prepend=(2, 4)) == sr.Known((3, 3))
    # The ends with the array's axes are joined whatever the library.
    assert sr.diff((3, 3), n=0, axis=0, prepend=(2, 3)) == sr.Known((3, 3))
    assert sr.diff((3, 3), axis=0, prepend=(2, 3), append=(1, 3)) == sr.Known((5, 3))

    batched = sr.searchsorted((2, 3), (2, 5))
    searchsorted_batched = isinstance(batched, sr.Known)
    if searchsorted_batched:
        assert batched == sr.Known((2, 5)) and sr.searchsorted((2, 0, 3), (2, 0, 4)) == sr.Known((2, 0, 4))
        for a, v in (((2, 3), (1, 5)), ((2, 2, 3), (2, 3, 4))):
            assert kind(sr.searchsorted(a, v)) == "searchsorted-batch", (a, v)
        for a, v in (((2, 3), (5,)), ((2, 3), ()), ((2, 2, 3), (2, 4))):
            refusal = sr.searchsorted(a, v)
            assert kind(refusal) == "searchsorted-rank" and "or as many as the values" in refusal.refusal.message
    else:
        assert kind(batched) == kind(sr.searchsorted((2, 3), (5,))) == "searchsorted-rank"
    assert kind(sr.searchsorted((), (2,))) == "searchsorted-rank"
    assert sr.searchsorted((3,), ()) == sr.searchsorted((0,), ()) == sr.Known(())
    assert sr.searchsorted((3,), (2, 5)) == sr.Known((2, 5))

    # The modes the library's pad has, where it has not all of NumPy's: the others are not covered.
    missing = [mode for mode in PAD_MODES if isinstance(sr.pad((2, 3), 1, mode=mode), sr.Unknown)]
    pad_modes = None if not missing else frozenset(PAD_MODES) - frozenset(missing)
    for mode in missing:
        assert "has no mode" in cast(sr.Unknown, sr.pad((2, 3), 1, mode=mode)).reason
    edge = sr.pad((2, 3), 1, mode="edge")
    constant_only = isinstance(edge, sr.Refused)
    if constant_only:
        for mode in PAD_MODES[1:]:
            if mode not in missing:
                assert kind(sr.pad((2, 3), 1, mode=mode)) == kind(sr.pad((), 0, mode=mode)) == "pad-mode", mode
    elif "reflect" not in missing:
        assert edge == sr.Known((4, 5)) and sr.pad((), 0, mode="reflect") == sr.Known(())
    assert sr.pad((2, 3), 1) == sr.Known((4, 5))
    # A mode the library does not have is read by the argument record: NumPy's `ValueError`, else not covered.
    unknown = sr.pad((2,), 1, mode="no-such-mode")
    if _context.current().arguments.pad_width_signed:
        assert kind(unknown) == "pad-mode"
    else:
        assert isinstance(unknown, sr.Unknown)

    on_scalar, cropped = sr.pad((), -1), sr.pad((3, 4), -1)
    if isinstance(cropped, sr.Known):
        pad_negative = PadNegative.CROPS
        assert cropped == sr.Known((1, 2)) and on_scalar == sr.Known(())
        assert sr.pad((3,), [(-3, 1)]) == sr.Known((1,)) and kind(sr.pad((3,), [(-4, 2)])) == "pad-width"
        assert kind(sr.pad((2,), (-1, -2))) == kind(sr.pad((0,), (-1, 1))) == "pad-width"
    elif isinstance(on_scalar, sr.Known):
        pad_negative = PadNegative.ON_AXES
        assert on_scalar == sr.pad((), [(-1, -1)]) == sr.Known(()) and kind(cropped) == "pad-width"
    else:
        pad_negative = PadNegative.REFUSED
        assert kind(on_scalar) == kind(cropped) == "pad-width"
    if not constant_only:
        assert kind(sr.pad((3,), -1, mode="edge")) == "pad-width"

    singles = sr.pad((2, 3), [(1,), (2,)])
    single_widths = isinstance(singles, sr.Known)
    if single_widths:
        assert singles == sr.Known((4, 7)) and sr.pad((2,), [(1,)]) == sr.Known((4,))
        assert sr.pad((), [[1]]) == sr.Known(())
    else:
        assert kind(singles) == kind(sr.pad((2,), [(1,)])) == kind(sr.pad((), [[1]])) == "pad-width"
    # A pair, one width and a flat list of one are taken whatever the library.
    assert sr.pad((2, 3), [(1, 2)]) == sr.pad((2, 3), (1, 2)) == sr.Known((5, 6))
    assert sr.pad((2,), [1]) == sr.pad((2,), 1) == sr.Known((4,))

    # Counts in an array of two axes, or in a nested list, are no counts the rules support (#186).
    for counts in (np.array([[1, 2, 3]]), np.array([[1], [2], [3]]), [[1, 2, 3]]):
        with pytest.raises(sr.UnsupportedArgument):
            sr.repeat((3,), counts)
    # `shape=`: taken, or no counterpart, as the Array API's `zeros_like` has none.
    shaped = sr.like((2,), 3)
    like_shape = shaped == sr.Known((3,))
    if not like_shape:
        assert isinstance(shaped, sr.Unknown) and "shape=" in shaped.reason and shaped.likely is None
        assert sr.like((2,), (2, -1)) == sr.like(("n",), ("n",)) == shaped
    assert sr.like((2, 3)) == sr.Known((2, 3))
    return Functions(
        clip_needs_a_bound=needs_a_bound,
        expand_dims_one_axis=one_axis,
        repeat_scalar_axis=scalar_axis,
        repeat_one_count=repeat_one_count,
        repeat_negative_refused=repeat_negative,
        tile_negative_refused=tile_negative,
        diff_needs_an_axis=diff_needs_an_axis,
        diff_axis_first=diff_axis_first,
        searchsorted_batched=searchsorted_batched,
        pad_constant_only=constant_only,
        pad_modes=pad_modes,
        pad_negative=pad_negative,
        pad_single_widths=single_widths,
        diff_ends_strict=diff_ends_strict,
        broadcast_to_keeps_size=keeps_size,
        broadcast_needs_shapes=broadcast_needs_shapes,
        like_shape=like_shape,
        int_as_shape=frozenset(int_as_shape),
    )


def test_the_function_decisions_are_as_the_rules_answer() -> None:
    assert measured_functions() == NUMPY.functions


def functions_variants() -> Iterator[Functions]:
    """NumPy's function record with one field changed to each other value it can take."""
    values: dict[str, list[object]] = {
        "clip_needs_a_bound": [False, True],
        "expand_dims_one_axis": [False, True],
        "repeat_scalar_axis": list(ScalarRepeat),
        "repeat_one_count": [False, True],
        "repeat_negative_refused": [False, True],
        "tile_negative_refused": [False, True],
        "diff_needs_an_axis": [False, True],
        "diff_axis_first": [False, True],
        "searchsorted_batched": [False, True],
        "pad_constant_only": [False, True],
        "pad_modes": [None, frozenset({"constant", "edge"})],
        "pad_negative": list(PadNegative),
        "pad_single_widths": [False, True],
        "diff_ends_strict": [False, True],
        "broadcast_to_keeps_size": [False, True],
        "broadcast_needs_shapes": [False, True],
        "like_shape": [False, True],
        "int_as_shape": [frozenset(), frozenset({"tile"}), frozenset({"tile", "reshape", "broadcast_to", "broadcast"})],
    }
    assert set(values) == {field.name for field in dataclasses.fields(Functions)}
    for field, options in values.items():
        for value in options:
            if value != getattr(NUMPY.functions, field):
                yield dataclasses.replace(NUMPY.functions, **{field: value})


def stable_id(record: object) -> str:
    """A record's fields for a test id, each set sorted: the order of a set's items changes from process to process."""
    fields = {field.name: getattr(record, field.name) for field in dataclasses.fields(record)}  # type: ignore[arg-type]
    return ", ".join(
        f"{name}={sorted(value) if isinstance(value, frozenset) else value!r}" for name, value in fields.items()
    )


@pytest.mark.parametrize("functions", list(functions_variants()), ids=stable_id)
def test_the_functions_answer_by_their_record(functions: Functions) -> None:
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, functions=functions))
    try:
        assert measured_functions() == functions
    finally:
        _context.LIBRARY.reset(token)


def functions_under(**fields: object) -> Callable[[Callable[[], Any]], Any]:
    """Run a call under a profile whose function record is NumPy's with these fields."""
    profile = dataclasses.replace(NUMPY, functions=dataclasses.replace(NUMPY.functions, **fields))

    def run(call: Callable[[], Any]) -> Any:
        token = _context.LIBRARY.set(profile)
        try:
            return call()
        finally:
            _context.LIBRARY.reset(token)

    return run


def test_named_sizes_cropped_by_pad() -> None:
    run = functions_under(pad_negative=PadNegative.CROPS)
    # A named size may be too short for the cut: the likely answer is the cropped size.
    maybe = run(lambda: sr.pad(("n",), -1))
    assert isinstance(maybe, sr.Unknown) and maybe.reason.endswith("unless it is at least 2")
    assert maybe.likely == sr.Known(as_shape(("n - 2",)))
    assert run(lambda: sr.pad(("n + 2",), -1)) == sr.Known(as_shape(("n",)))
    long = sr.Facts().at_least("n", 2)
    assert run(lambda: sr.pad(("n",), -1, facts=long)) == sr.Known(as_shape(("n - 2",)))
    assert kind(run(lambda: sr.pad(("n",), -1, facts=sr.Facts().at_most("n", 1)))) == "pad-width"
    # A cut is only taken in constant mode; the other modes refuse it where it falls on an axis.
    assert kind(run(lambda: sr.pad((3,), -1, mode="edge"))) == "pad-width"
    assert run(lambda: sr.pad((), -1, mode="edge")) == sr.Known(())


def test_named_sizes_in_batched_searchsorted() -> None:
    run = functions_under(searchsorted_batched=True)
    maybe = run(lambda: sr.searchsorted(("n", 3), ("m", 5)))
    # Two names that must be one size are in doubt with no likely answer, as `meet` leaves them.
    assert isinstance(maybe, sr.Unknown) and "must be equal: n and m" in maybe.reason and maybe.likely is None
    assert run(lambda: sr.searchsorted(("n", 3), (2, 5))).likely == sr.Known((2, 5))
    assert run(lambda: sr.searchsorted(("n", 3), ("n", 5))) == sr.Known(as_shape(("n", 5)))
    assert kind(run(lambda: sr.searchsorted(("n", 3), ("n + 1", 5)))) == "searchsorted-batch"


def test_negative_counts_on_named_sizes() -> None:
    assert kind(functions_under(repeat_negative_refused=True)(lambda: sr.repeat(("n",), -1))) == "negative-size"
    assert kind(functions_under(tile_negative_refused=True)(lambda: sr.tile(("n", 2), (-1, 1)))) == "negative-size"


# The calls that take an axis, keyed as `Arguments` keys them, each with the axis to try.
AXIS_CALLS: dict[str, Callable[[Any], sr.Outcome[Any]]] = {
    "reduce": lambda axis: sr.reduce((2, 3), axis),
    "arg_reduce": lambda axis: sr.arg_reduce((2, 3), axis),
    "cumulative": lambda axis: sr.cumulative((2, 3), axis),
    "squeeze": lambda axis: sr.squeeze((1, 1), axis),
    "expand_dims": lambda axis: sr.expand_dims((2,), axis),
    "moveaxis": lambda axis: sr.moveaxis((2, 3), axis, axis),
    "swapaxes": lambda axis: sr.swapaxes((2, 3), axis, 0),
    "concatenate": lambda axis: sr.concatenate([(2, 3), (2, 3)], axis),
    "stack": lambda axis: sr.stack([(2, 3), (2, 3)], axis),
    "repeat": lambda axis: sr.repeat((2, 3), 2, axis),
    "diff": lambda axis: sr.diff((2, 3), 1, axis),
    "partition": lambda axis: sr.partition((2, 3), 0, axis),
    "argpartition": lambda axis: sr.argpartition((2, 3), 0, axis),
    "vecdot": lambda axis: sr.vecdot((2, 3), (2, 3), axis),
    **{
        f"reduce_shape:{name}": partial(sr.reduce_shape, name, (2, 3))
        for name in NUMPY.reductions
    },
}
SEVERAL = ("reduce", "squeeze", "expand_dims", "moveaxis", *(
    f"reduce_shape:{name}" for name, rule in NUMPY.reductions.items() if rule.axes is AxesTaken.ANY
))


KEEPDIMS_CALLS: dict[str, Callable[[Any], sr.Outcome[Any]]] = {
    "reduce": lambda keepdims: sr.reduce((2, 3), 0, keepdims),
    "arg_reduce": lambda keepdims: sr.arg_reduce((2, 3), 0, keepdims),
    **{
        f"reduce_shape:{name}": lambda keepdims, name=name: sr.reduce_shape(name, (2, 3), 0, keepdims)
        for name in NUMPY.reductions
    },
}


class OnlyIndex:
    """An object that is an integer only through `__index__`, which NumPy's Python code cannot compute with."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value


def measured_keepdims() -> None:
    """`keepdims` takes exact Python `bool` only under every library."""
    for rule, call in KEEPDIMS_CALLS.items():
        for bad in (np.True_, np.False_):
            with pytest.raises(sr.UnsupportedArgument):
                call(bad)
        assert not isinstance(call(True), sr.Refused) and not isinstance(call(False), sr.Refused), rule
    for value in (None, 1, 0, 2**31, 1.0, "yes", np.array(True), np.array(1), OnlyIndex(1)):
        with pytest.raises(sr.UnsupportedArgument):
            KEEPDIMS_CALLS["reduce"](value)


def measured_ravel_axis() -> frozenset[str]:
    """The rules that read the axis -2**31 as no axis: each answers as it does for `axis=None`."""
    found: set[str] = set()
    for rule, call in AXIS_CALLS.items():
        ravelled = call(-(2**31))
        if kind(ravelled) == "axis-out-of-range":
            continue
        assert ravelled == call(None) and call(np.int32(-(2**31))) == ravelled, rule
        found.add(rule)
    return frozenset(found)


def measured_arguments() -> Arguments:
    """How the rules read integer arguments, each supported spelling tried where it is read."""
    stated = _context.LIBRARY.get().arguments
    several: dict[str, SeveralAxes] = {}
    for rule in SEVERAL:
        call = AXIS_CALLS[rule]
        expected = stated.several_axes.get(rule, SeveralAxes.ANY)
        for bad in (np.array([0]), np.array(0), (np.array(0),)):
            with pytest.raises(sr.UnsupportedArgument):
                call(bad)
        try:
            listed = call([0])
        except sr.UnsupportedArgument:
            assert rule == "reduce" or rule.startswith("reduce_shape:"), rule
            assert call((0,)) == call(0) == call(np.int64(0)), rule
            if expected in (SeveralAxes.TUPLE, SeveralAxes.STATIC):
                several[rule] = expected
            continue
        if kind(listed) == "axis-not-integer":
            several[rule] = SeveralAxes.TUPLE
        else:
            assert listed == call((0,)) and expected in (SeveralAxes.LIST, SeveralAxes.ANY), rule
            if expected is SeveralAxes.LIST:
                several[rule] = expected
    # Axes outside C int and sizes/counts outside intp are turned away at the gate.
    for call in AXIS_CALLS.values():
        with pytest.raises(sr.UnsupportedArgument):
            call(2**31)
    for bad_call in (
        lambda: sr.repeat((3,), 2**63), lambda: sr.index((3,), 2**63), lambda: sr.like((3,), 2**63),
        lambda: sr.reshape((0,), (2**63, 0)), lambda: sr.broadcast_to((1,), 2**63), lambda: sr.tile((3,), 2**63),
        lambda: sr.repeat((3,), np.uint64(2)), lambda: sr.index((3,), [1, np.uint64(1)]),
    ):
        with pytest.raises(sr.UnsupportedArgument):
            bad_call()
    # Text-parsed sizes past intp still distinguish `c_integers is not None` vs `None`.
    text_overflow = kind(sr.reshape((0,), ("9223372036854775808", 0))) == "argument-overflow"
    assert text_overflow == (stated.c_integers is not None)
    try:
        one = sr.transpose((3,), 0)
    except TypeError:
        int_as_axes = False
    else:
        int_as_axes = True
        assert one == sr.transpose((3,), np.int64(0)) == sr.transpose((3,), (0,)) == sr.Known((3,))
    filled = sr.reshape((6,), (-2, 3))
    negative_size = not isinstance(filled, sr.Refused)
    if negative_size:
        assert filled == sr.reshape((6,), (-1, 3)) == sr.Known((2, 3))
        assert kind(sr.reshape((6,), (-2, -1))) == "reshape-two-unknowns"
    else:
        assert kind(filled) == "reshape-size" and sr.reshape((6,), (-1, 3)) == sr.Known((2, 3))
        assert kind(sr.reshape((6,), (-2, -1))) == "reshape-size"
    for width in (
        True, np.True_, [True], np.array(True), [[True, False]], (True, 1), 1.0, (), [[]], 2**63, np.uint64(1),
    ):
        with pytest.raises(sr.UnsupportedArgument):
            sr.pad((3,), width)
    typed = sr.pad((3,), np.uint8(1))
    pad_width_signed = isinstance(typed, sr.Refused)
    if pad_width_signed:
        assert kind(typed) == "pad-width" and typed.refusal.raises == "TypeError"
        assert sr.pad((3, 4), [[1, 2], [3, 4], [5, 6]]).refusal.raises == "ValueError"  # type: ignore[union-attr]
        assert kind(sr.pad((3,), 1, "foo")) == "pad-mode"
    else:
        assert typed == sr.Known((5,))
        assert isinstance(sr.pad((3,), 1, "foo"), sr.Unknown)
    assert sr.pad((3,), (1, 1)) == sr.Known((5,))
    measured_keepdims()
    return dataclasses.replace(
        stated_arguments(stated),
        several_axes=several,
        int_as_axes=int_as_axes,
        negative_size=negative_size,
        pad_width_signed=pad_width_signed,
        ravel_axis=measured_ravel_axis(),
    )


def stated_arguments(arguments: Arguments) -> Arguments:
    """A record as `measured_arguments` reads one: the maps as plain dicts, `ANY` left out."""
    several = {rule: spelling for rule, spelling in arguments.several_axes.items() if spelling is not SeveralAxes.ANY}
    c_integers = None if arguments.c_integers is None else {
        rule: raises for rule, raises in arguments.c_integers.items() if raises != "OverflowError"
    }
    return dataclasses.replace(arguments, several_axes=several, c_integers=c_integers)


def test_the_argument_readings_are_as_the_rules_answer() -> None:
    assert measured_arguments() == stated_arguments(NUMPY.arguments)


def arguments_variants() -> Iterator[Any]:
    """NumPy's argument record with one field changed to each other value it can take."""
    values: dict[str, list[object]] = {
        "several_axes": [
            {}, {"reduce": SeveralAxes.LIST, "squeeze": SeveralAxes.LIST},
            {"reduce_shape:nansum": SeveralAxes.STATIC, "reduce_shape:median": SeveralAxes.STATIC},
        ],
        "c_integers": [None, {}],
        "int_as_axes": [False],
        "negative_size": [False],
        "pad_width_signed": [False],
        "keepdims_integer": [frozenset()],
        "keepdims_whole_unread": [frozenset()],
        "keepdims_after_range": [frozenset()],
        "keepdims_after_repeated": [frozenset()],
        "empty_in_c": [frozenset()],
        "ravel_axis": [frozenset()],
        "numpy_casts": [False],
        "declared_types": [True],
    }
    assert set(values) == {field.name for field in dataclasses.fields(Arguments)}
    for field, options in values.items():
        for value in options:
            # Named by the field changed: the repr of a frozenset is not the same in every worker.
            yield pytest.param(dataclasses.replace(NUMPY.arguments, **{field: value}), id=f"{field}={value!r}")


@pytest.mark.parametrize("arguments", list(arguments_variants()))
def test_the_arguments_are_read_by_their_record(arguments: Arguments) -> None:
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, arguments=arguments))
    try:
        assert measured_arguments() == stated_arguments(arguments)
    finally:
        _context.LIBRARY.reset(token)


def measured_promotion() -> Promotion:
    """How `result_type` promotes several types, as it answers.

    The promotion of two is NumPy's for every library until #52, so a left
    fold over it gives `float32` here, which no library's own table gives.
    """
    mixed = sr.result_type("int8", "uint8", "float16")
    if mixed == sr.Known("float16"):
        promotion = Promotion.KIND_ORDERED
        assert sr.result_type("float16", "uint8", "int8") == mixed
    else:
        promotion = Promotion.LEFT_FOLD
        assert mixed == sr.Known("float32") and sr.result_type("float16", "uint8", "int8") == sr.Known("float16")
    # Two types, a Python number beside them, and `promote_all` are the same whatever the library.
    assert sr.result_type("int8", "uint8") == sr.Known("int16")
    assert sr.result_type("int8", "uint8", float) == sr.Known("float64")
    assert sr.dtypes.promote_all(["int8", "uint8", "float16"]) == "float16"
    return promotion


def test_promotion_is_as_result_type_answers() -> None:
    assert measured_promotion() == NUMPY.promotion


@pytest.mark.parametrize("promotion", list(Promotion), ids=lambda p: p.name)
def test_result_type_answers_by_the_promotion(promotion: Promotion) -> None:
    token = _context.LIBRARY.set(dataclasses.replace(NUMPY, promotion=promotion))
    try:
        assert measured_promotion() == promotion
    finally:
        _context.LIBRARY.reset(token)


# --- the carrier ----------------------------------------------------------


def test_the_library_is_numpy_unless_set() -> None:
    assert _context.current() is NUMPY
    other = dataclasses.replace(NUMPY, name="other")
    token = _context.LIBRARY.set(other)
    try:
        assert _context.current() is other
    finally:
        _context.LIBRARY.reset(token)
    assert _context.current() is NUMPY


def unreadable(what: str) -> AssertionError:
    return AssertionError(f"the library's {what} was read while the cases of an Unknown were written")


class Unreadable:
    """A library that fails when anything reads it: set while the cases are written.

    An attribute, a comparison, a hash or a truth value all fail. Only `is`
    cannot be caught, so the rules compare a library by what it decides,
    never by which one it is.
    """

    def __getattribute__(self, name: str) -> Any:
        raise unreadable(repr(name))

    def __eq__(self, other: object) -> bool:
        raise unreadable("equality")

    def __hash__(self) -> int:
        raise unreadable("hash")

    def __bool__(self) -> bool:
        raise unreadable("truth")


def written_unreadable(answers: list[sr.Unknown[Any]]) -> None:
    """Write each answer's cases with the library unreadable."""
    token = _context.LIBRARY.set(cast(Library, Unreadable()))
    try:
        for answer in answers:
            answer.cases  # noqa: B018 - reading writes them
    finally:
        _context.LIBRARY.reset(token)


@pytest.mark.parametrize(
    "read",
    [
        lambda: _context.current().indexing,
        lambda: {NUMPY: 1}.get(_context.current()),
        lambda: _context.current() == NUMPY,
        lambda: bool(_context.current()),
    ],
    ids=["attribute", "key", "equality", "truth"],
)
def test_a_case_written_from_the_library_fails(read: Callable[[], object]) -> None:
    late = holding(sr.Unknown("late"), lambda: cast(Any, read()))
    with pytest.raises(AssertionError, match="while the cases"):
        written_unreadable([late])


def golden() -> Any:
    spec = importlib.util.spec_from_file_location("golden", ROOT / "tools" / "golden.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["golden"] = module
    spec.loader.exec_module(module)
    return module


def unwritten(groups: dict[str, Callable[[], Iterator[tuple[str, Callable[[], object]]]]]) -> Iterator[sr.Unknown[Any]]:
    """The answers of the golden capture's symbolic calls whose cases are still to be written."""
    for group, calls in groups.items():
        if not group.startswith("symbolic/"):
            continue
        for _, make in calls():
            try:
                answer = make()
            except (ValueError, TypeError, IndexError, KeyError):
                continue
            if isinstance(answer, sr.Unknown) and callable(answer._cases):
                yield answer


# What the rules hand `_cases.later` to write a piece of their cases with, in `partial`s.
PIECE_WRITERS = {
    "either", "meet_split", "nonempty_split", "stretch_split", "stretch_to_split", "length_split", "_integer_split",
    "_mask_axis_split", "_positions_split", "_two_cases", "_divided", "_divided_factored", "_zero_step_cases",
    "_signed_cases", "_shorten_split", "_tile_split", "_repeat_one_split", "_repeat_many_split", "_pad_split",
    "_layout_contiguous_cases", "_layout_ravel_cases", "_layout_reshape_cases", "_layout_index_cases",
    "_layout_squeeze_cases",
}


def writers(answer: sr.Unknown[Any]) -> set[str]:
    held = answer._cases
    assert isinstance(held, partial)
    return {piece.func.__name__ for piece in held.args[0] if isinstance(piece, partial)}


def test_no_case_is_written_from_the_library() -> None:
    answers = list(unwritten(golden().GROUPS))
    reached = set().union(*(writers(answer) for answer in answers))
    assert reached >= PIECE_WRITERS, f"the golden calls no longer reach {sorted(PIECE_WRITERS - reached)}"
    written_unreadable(answers)


def test_every_piece_writer_is_known() -> None:
    # A new site that writes a piece later must be added to PIECE_WRITERS, so the test above reaches it.
    found = set()
    for path in (ROOT / "src" / "shaperules").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "partial":
                first = node.args[0] if node.args else None
                # `_written` joins the pieces; `_cases_relabelled` renames cases already written
                # (`_raises.py`), and `tests/test_raises.py` writes them with the library unreadable.
                if isinstance(first, ast.Name) and first.id not in {"_written", "_cases_relabelled"}:
                    found.add(first.id)
    assert found == PIECE_WRITERS


# --- the line between a library and the engine ---------------------------

ENGINE = {"dims", "cases", "_cases", "_assemble"}


def defined(module: str) -> set[str]:
    """The names a module of the package defines at its top level: classes, functions and assignments."""
    tree = ast.parse((ROOT / "src" / "shaperules" / f"{module}.py").read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


ENGINE_NAMES = {name: module for module in sorted(ENGINE) for name in defined(module)}
"""Each name the engine defines, and the module that defines it."""


def engine_imports(source: str, package: str) -> list[str]:
    """The engine modules a library module's source imports, the imports for type checking included."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            modules = [base, *(f"{base}.{alias.name}" for alias in node.names)]
        else:
            continue
        for module in modules:
            parts = module.split(".")
            if len(parts) == 2 and parts[0] == "shaperules" and parts[1] in ENGINE:
                found.append(module)
            elif len(parts) == 2 and parts[0] == "shaperules" and parts[1] in ENGINE_NAMES:
                # A name the package re-exports from the engine, such as `Dim`.
                found.append(f"shaperules.{ENGINE_NAMES[parts[1]]}.{parts[1]}")
            elif parts == ["shaperules", "*"]:
                found.append(module)
    return found


LIBRARY_MODULES = sorted(
    info.name for info in pkgutil.walk_packages(_libraries.__path__, prefix=_libraries.__name__ + ".")
)


def test_the_library_modules_are_found() -> None:
    assert "shaperules._libraries.numpy" in LIBRARY_MODULES and "shaperules._libraries.records" in LIBRARY_MODULES


@pytest.mark.parametrize("module", ["shaperules._libraries", *LIBRARY_MODULES])
def test_a_library_does_not_import_the_engine(module: str) -> None:
    spec = importlib.util.find_spec(module)
    assert spec is not None and spec.origin is not None
    package = module if spec.submodule_search_locations else module.rpartition(".")[0]
    found = engine_imports(Path(spec.origin).read_text(), package)
    assert not found, f"{module} imports {found}: a library supplies decisions, never sizes"


def test_an_engine_import_is_found() -> None:
    package = "shaperules._libraries"
    assert engine_imports("from ..dims import Dim\n", package) == ["shaperules.dims"]
    assert engine_imports("from .. import cases\n", package) == ["shaperules.cases"]
    assert engine_imports("import shaperules._cases\n", package) == ["shaperules._cases"]
    assert engine_imports("from shaperules._assemble import meet\n", package) == ["shaperules._assemble"]
    assert engine_imports("from shaperules import dims\n", package) == ["shaperules.dims"]
    assert engine_imports("if TYPE_CHECKING:\n    from ..dims import Dim\n", package) == ["shaperules.dims"]
    assert engine_imports("from .. import Dim, Cases\n", package) == ["shaperules.dims.Dim", "shaperules.cases.Cases"]
    assert engine_imports("from shaperules import *\n", package) == ["shaperules.*"]
    assert engine_imports("from ..outcome import Refusal\nfrom .records import Library\n", package) == []
    assert engine_imports("from .. import Refusal\n", package) == []
