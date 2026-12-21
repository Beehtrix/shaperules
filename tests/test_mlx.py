"""MLX's profile: its decisions, against what MLX answered when it was measured.

The profile is checked against MLX itself, call by call on the
comparison's grid, by `tools/check_profile.py --library mlx`. This file
needs no MLX: it holds the profile to the named calls of
`tools/comparison.json`, the witnesses of each decision, to calls measured
of MLX 0.32.5 apart from the grid, and to NumPy's profile everywhere MLX
was not measured to differ.
"""
from __future__ import annotations

import ast
import builtins
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import _dialect
from shaperules._libraries import NUMPY, generated, raises
from shaperules._libraries.mlx import MLX
from shaperules._libraries.records import (
    AxesSpelling,
    Empty,
    IntRole,
    Promotion,
    RepeatedAxisOrder,
    ScalarRepeat,
    ZeroDAxis,
)

ROOT = Path(__file__).resolve().parent.parent


def load() -> Any:
    spec = importlib.util.spec_from_file_location("compare_libraries", ROOT / "tools" / "compare_libraries.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_libraries"] = module
    spec.loader.exec_module(module)
    return module


compare = load()
DATA = json.loads(compare.JSON.read_text())


def fields(record: object) -> dict[str, object]:
    return {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}  # type: ignore[arg-type]


def differing(a: object, b: object) -> set[str]:
    return {name for name, value in fields(a).items() if fields(b)[name] != value}


def _mlx() -> _dialect.Dialect:
    """The rules answering for MLX, every rule held."""
    return _dialect.Dialect(MLX, _dialect.RULES, _dialect.MLX_BUGS)


def _held() -> _dialect.Dialect:
    """The rules answering for MLX, its held set, and why the others are not."""
    return _dialect.Dialect(MLX, _dialect.MLX_HELD, _dialect.MLX_BUGS, why_not=_dialect.MLX_NOT_HELD)


def _derives(raised: str, named: str) -> bool:
    """Whether a class MLX raised, by its name, is the class named or derives from it."""
    found = getattr(builtins, raised, None)
    if isinstance(found, type):
        return named in {c.__name__ for c in found.__mro__}
    return named == "Exception" or named == raised


def _kind(answer: object) -> str:
    assert isinstance(answer, sr.Refused), answer
    return answer.refusal.kind


# --- the values ----------------------------------------------------------------------


def test_the_types_and_exceptions_are_mlxs_own() -> None:
    assert MLX.types is generated.load("mlx")
    assert MLX.raises == raises.MLX
    assert MLX.promotion is Promotion.LEFT_FOLD
    assert MLX.versions.newest == tuple(int(part) for part in MLX.types.version.split(".")[:2])
    # No complex128, and `mx.result_type` takes no Python number.
    assert "complex128" not in MLX.types.names and "bfloat16" in MLX.types.names
    assert MLX.dtypes.numbers_promoted is False and NUMPY.dtypes.numbers_promoted is True


def test_mlx_differs_from_numpy_where_it_was_measured_to() -> None:
    assert differing(NUMPY.indexing, MLX.indexing) == {
        "booleans", "int_beside_arrays", "lone_key_taken", "max_index_arrays", "max_key", "negative_doubled",
        "written_positions", "zero_step_unknown",
    }
    assert MLX.indexing.int_beside_arrays is IntRole.GATHERED
    assert MLX.indexing.booleans is not None and MLX.indexing.booleans.raises == "ValueError"
    assert differing(NUMPY.axes, MLX.axes) == {"moveaxis_one_axis", "squeeze_repeated_axis", "zero_d"}
    assert MLX.axes.zero_d is ZeroDAxis.REFUSE
    assert differing(NUMPY.joins, MLX.joins) == set()
    assert differing(NUMPY.products, MLX.products) == {
        "axes_spelling", "negative_count_refused", "repeated_axis_out_of_range",
    }
    assert MLX.products.axes_spelling is AxesSpelling.ANY_INTEGERS_TWO_SEQUENCES
    assert MLX.products.repeated_axis_out_of_range is RepeatedAxisOrder.RANGE_FIRST
    assert differing(NUMPY.functions, MLX.functions) == {
        "broadcast_needs_shapes", "clip_needs_a_bound", "diff_axis_first", "diff_needs_an_axis", "int_as_shape",
        "pad_modes", "pad_negative", "pad_single_widths", "repeat_negative_refused", "repeat_one_count",
        "repeat_scalar_axis", "tile_negative_refused",
    }
    assert MLX.functions.repeat_scalar_axis is ScalarRepeat.REFUSED
    assert MLX.functions.int_as_shape == frozenset({"tile"})
    assert MLX.functions.pad_modes == frozenset({"constant", "edge"})


NO_COUNTERPART = {
    "average", "ptp", "percentile", "quantile", "nanargmax", "nanargmin", "nanmax", "nanmean", "nanmedian", "nanmin",
    "nanpercentile", "nanprod", "nanquantile", "nanstd", "nansum", "nanvar",
}
"""NumPy's reductions MLX has none of: the adapter's table lists no call for them."""


def test_mlx_has_every_reduction_numpy_has_but_sixteen() -> None:
    assert set(NUMPY.reductions) - set(MLX.reductions) == NO_COUNTERPART
    assert set(MLX.reductions) <= set(NUMPY.reductions)
    for name in NO_COUNTERPART:
        assert DATA["libraries"]["mlx"]["calls"][name] == [], name
        assert isinstance(_mlx().reduce_shape(name, (2,)), sr.Unknown), name


@pytest.mark.parametrize("name", sorted(set(NUMPY.reductions) - NO_COUNTERPART))
def test_each_reduction_is_as_measured(name: str) -> None:
    mlx, numpy = MLX.reductions[name], NUMPY.reductions[name]
    expected = {"median": Empty.REFUSE, "argmax": Empty.REFUSE_ANY_EMPTY, "argmin": Empty.REFUSE_ANY_EMPTY}
    assert mlx.empty is expected.get(name, numpy.empty)
    assert differing(numpy, mlx) <= {"empty", "several_axes_empty_kept"}


# --- the named calls -------------------------------------------------------------------


def _rule(numpy: str) -> Any:
    """The rule of the comparison's grid that calls NumPy's `numpy`."""
    return next(rule for rule in compare.RULES if rule.numpy == numpy)


def _row_id(at: int) -> str:
    return str(compare.ROWS[at].case.text(compare.ROWS[at].numpy))


@pytest.mark.parametrize("at", range(len(compare.ROWS)), ids=_row_id)
def test_each_named_call_answers_as_mlx_did(at: int) -> None:
    """Each witness of a decision: the rules, answering for MLX, never claim what MLX did not do."""
    row = compare.ROWS[at]
    measured = DATA["libraries"]["mlx"]["rows"][at]
    with compare.answering(_mlx()):
        try:
            asked = _rule(row.numpy).ask(row.case)
        except sr.UnsupportedArgument:
            return
    call = row.case.text(row.numpy)
    if measured in ("no counterpart", "unmeasured") or measured.startswith("no counterpart"):
        return
    # MLX takes an index array alone unchecked, so the row NumPy refuses for its positions is answered too.
    if isinstance(asked, sr.Known):
        assert compare._shape_text(tuple(asked.value)) == measured, f"{call}: {asked}, mlx gave {measured}"
    elif isinstance(asked, sr.Refused):
        assert not measured.startswith("("), f"{call}: {asked}, mlx gave {measured}"
        named = asked.refusal.raises
        assert _derives(measured, named), f"{call}: named {named}, mlx raised {measured}"


# Calls measured of MLX 0.32.5 apart from the grid, with what it gives: a shape, or the class it raises.
MEASURED: list[tuple[str, tuple[Any, ...], dict[str, Any], str]] = [
    # One integer or index array alone is taken: unchecked, and refused on an empty axis. In a tuple, checked.
    ("index", ((1,), 2), {}, "()"),
    ("index", ((1,), (2,)), {}, "ValueError"),
    ("index", ((0,), 0), {}, "ValueError"),
    ("index", ((0, 0), [0, 1]), {}, "ValueError"),
    # Beside an index array, one of no axes too, the integers are gathered, unchecked.
    ("index", ((3, 4), (sr.IntArray(()), 9)), {}, "()"),
    ("index", ((3,), (sr.IntArray(()),)), {}, "()"),
    ("index", ((0, 3), (sr.IntArray(()),)), {}, "ValueError"),
    # A negative integer of a tuple with no index array is brought into range twice: -2n <= i <= -n - 2 is taken.
    ("index", ((2, 3), (-4,)), {}, "(3,)"),
    ("index", ((2, 0), (-4,)), {}, "(0,)"),
    ("index", ((0, 2, 0, 0), (slice(None), -4)), {}, "(0, 0, 0)"),
    ("index", ((3, 2), (-5,)), {}, "(2,)"),
    ("index", ((3, 2), (-6, 0)), {}, "()"),
    ("index", ((2, 3, 4), (..., -6)), {}, "(2, 3)"),
    ("index", ((1, 2), (None, -2)), {}, "ValueError"),
    ("index", ((2, 3), (-3,)), {}, "ValueError"),
    ("index", ((2, 3), (-5,)), {}, "ValueError"),
    ("index", ((4, 2), (-5,)), {}, "ValueError"),
    ("index", ((4, 2), (-6,)), {}, "(2,)"),
    ("index", ((2, 3), (-4, sr.IntArray((2,)))), {}, "(2,)"),
    # No boolean index, a mask or a bool, read before the rest of the key.
    ("index", ((2,), sr.Mask((2,))), {}, "ValueError"),
    ("index", ((2,), (True,)), {}, "ValueError"),
    ("index", ((2, 3), (0, 9, sr.Mask((3,)))), {}, "ValueError"),
    # argmax refuses an empty array whatever the axis; median an empty axis.
    ("arg_reduce", ((2, 0), 0), {}, "ValueError"),
    ("reduce_shape", ("argmax", (2, 0), 0), {}, "ValueError"),
    ("reduce_shape", ("median", (0, 2), 0), {}, "ValueError"),
    ("reduce_shape", ("median", (2, 0), 0), {}, "(0,)"),
    ("reduce_shape", ("max", (0, 3), 1), {}, "(0,)"),
    ("reduce_shape", ("sum", (2, 3), ()), {}, "(2, 3)"),
    ("reduce_shape", ("sum", (), 0), {}, "IndexError"),
    # moveaxis and repeat take one axis and one count.
    ("moveaxis", ((2, 3, 4), 0, 1), {}, "(3, 2, 4)"),
    ("moveaxis", ((2, 3, 4), (0,), (1,)), {}, "TypeError"),
    ("repeat", ((3,), [1, 1, 1]), {}, "TypeError"),
    ("repeat", ((3,), 2), {}, "(6,)"),
    ("repeat", ((), 2), {"axis": 0}, "IndexError"),
    # tile takes one count, and refuses a negative one of an empty array; reshape and broadcast_to no integer.
    ("tile", ((2,), 3), {}, "(6,)"),
    ("tile", ((0,), (-1,)), {}, "ValueError"),
    ("reshape", ((6,), 6), {}, "TypeError"),
    ("broadcast_to", ((1,), 4), {}, "TypeError"),
    # broadcast_shapes needs a shape, and takes no integer as one.
    ("broadcast", (), {}, "ValueError"),
    ("broadcast", (3, (2, 1)), {}, "RuntimeError"),
    # diff reads its axis at n 0 too, and refuses an array with no axes whatever n is.
    ("diff", ((3,),), {"n": 0, "axis": 5}, "IndexError"),
    ("diff", ((),), {"n": 0}, "IndexError"),
    ("clip", ((2,), None, None), {}, "ValueError"),
    # tensordot: any integer as a count, not a negative one, and a pair only of two sequences.
    ("tensordot", ((2, 3), (3, 2), (1, 0)), {}, "TypeError"),
    ("tensordot", ((2, 3), (3, 2), ((1,), (0,))), {}, "(2, 2)"),
    ("tensordot", ((2, 3), (3, 2), -1), {}, "ValueError"),
    ("tensordot", ((2, 3), (3, 2), np.uint8(1)), {}, "(2, 2)"),
    # pad in mode edge, and a negative width of an array with no axes.
    ("pad", ((2,), 1), {"mode": "edge"}, "(4,)"),
    ("pad", ((), -1), {}, "()"),
    ("concatenate", ([(2,), (3,)],), {"axis": None}, "(5,)"),
    # stack compares the shapes before the axis.
    ("stack", ([(2,), (3,)],), {"axis": 5}, "ValueError"),
    ("stack", ([(2,), (2,)],), {"axis": 5}, "IndexError"),
    ("squeeze", ((2, 1), (0, 1)), {}, "ValueError"),
    ("transpose", ((3, 1, 2), (0, 0, 5)), {}, "ValueError"),
    # result_type takes no Python number.
    ("result_type", ("int8", 1), {}, "ValueError"),
]


@pytest.mark.parametrize(("rule", "args", "kwargs", "measured"), MEASURED, ids=str)
def test_calls_answer_as_mlx_did(rule: str, args: tuple[Any, ...], kwargs: dict[str, Any], measured: str) -> None:
    asked = getattr(_mlx(), rule)(*args, **kwargs)
    if measured.startswith("("):
        assert asked == sr.Known(ast.literal_eval(measured)), asked
    else:
        assert isinstance(asked, sr.Refused), asked
        assert _derives(measured, asked.refusal.raises), asked


# --- what the rules leave Unknown for MLX ------------------------------------------------


def test_a_take_from_an_empty_axis_that_picks_nothing_is_unknown() -> None:
    """MLX's gather refuses unless the slice it gathers is empty, which it reads before some slices and not others.

    Measured: `a(0, 0)[array(0),]` is `(0,)`, `a(2, 0)[:0, array([0, 0])]`
    is `(0, 2)`, and `a(2, 0, 3)[:, array([0, 0]), :0]` raises `ValueError`.
    """
    mlx = _mlx()
    for shape, key in (
        ((0, 0), (sr.IntArray(()),)), ((2, 0), (slice(None, 0), sr.IntArray((2,)))),
        ((2, 0, 3), (slice(None), sr.IntArray((2,)), slice(None, 0))),
    ):
        answer = mlx.index(shape, key)
        assert isinstance(answer, sr.Unknown) and "index: mlx takes positions" in answer.reason, answer
    assert _kind(mlx.index((0, 3), (sr.IntArray((2,)),))) == "index-out-of-bounds"


def test_a_step_of_0_is_unknown() -> None:
    """MLX divides by the step: `(0,)` on Apple silicon, and on x86-64 the process ends with SIGFPE (#249)."""
    mlx = _mlx()
    for shape, key in (
        ((3,), slice(None, None, 0)), ((3, 4), (0, slice(None, None, 0))), (("n",), slice(None, None, sr.dim("k"))),
        ((3,), (slice(None, 5, 0),)),
    ):
        answer = mlx.index(shape, key)
        assert isinstance(answer, sr.Unknown) and "x86-64" in answer.reason and answer.likely is None, (shape, key)
    assert mlx.index((3,), slice(None, None, 2)) == sr.Known((2,))


def test_a_negative_integer_that_may_be_brought_into_range_twice_is_unknown() -> None:
    """`-4` of an axis of size `k` is taken at `k == 2`, refused at 0, 1 and 3, and in range from 4 (#249)."""
    mlx = _mlx()
    answer = mlx.index(("k", 3), (-4,))
    assert isinstance(answer, sr.Unknown) and "into range twice" in answer.reason and "k is 2" in answer.reason
    answer = mlx.index(("0", "k", "0", "0"), (slice(None), -4))
    assert isinstance(answer, sr.Unknown) and "into range twice" in answer.reason
    # From -1 to -3 the stretch is empty, and an axis known long enough, or too short for it, is read as NumPy's.
    assert mlx.index(("k", 3), (-3,)) == sr.index(("k", 3), (-3,))
    assert mlx.index(("k+4", 3), (-4,)) == sr.Known((3,))
    assert isinstance(mlx.index(("*b", 3), (-5,)), sr.Unknown)
    assert mlx.index(("*b", 3), (..., -5)) == sr.Known((sr.Run("b"),))
    # A lone integer is a take, not a tuple's: unchecked.
    assert mlx.index((2, 3), -3) == sr.Known((3,))


def test_a_pad_mode_mlx_has_not_is_unknown() -> None:
    mlx = _mlx()
    for mode in ("reflect", "wrap", "mean", "empty"):
        answer = mlx.pad((2, 3), 1, mode=mode)
        assert isinstance(answer, sr.Unknown) and answer.reason.startswith("pad: mlx's pad has no mode"), mode
    assert mlx.pad((2, 3), 1, mode="edge") == sr.Known((4, 5))


def test_the_bug_guards_answer_unknown() -> None:
    mlx = _mlx()
    # vecdot of operands of different ranks aligns them from the front.
    assert isinstance(mlx.vecdot((3,), (2, 3)), sr.Unknown)
    assert mlx.vecdot((2, 3), (2, 3)) == sr.Known((2,))
    # concatenate of one operand returns it, the axis unchecked.
    assert isinstance(mlx.concatenate([(2,)], axis=5), sr.Unknown)
    assert mlx.concatenate([(2,), (3,)], axis=0) == sr.Known((5,))
    # pad in mode edge of an axis that may hold no element, padded on one side only.
    assert isinstance(mlx.pad((0,), (1, 0), mode="edge"), sr.Unknown)
    # median over no axes flattens none.
    assert isinstance(mlx.reduce_shape("median", (2, 3), axis=()), sr.Unknown)
    assert mlx.reduce_shape("median", (), axis=()) == sr.Known(())


# --- the rules held -------------------------------------------------------------------


def test_the_rules_not_held_say_why() -> None:
    held = _held()
    for name, why in _dialect.MLX_NOT_HELD.items():
        assert name not in _dialect.MLX_HELD and why.startswith("MLX"), name
    partition = held.partition((3,), 1)
    assert isinstance(partition, sr.Unknown) and "kth" in partition.reason and "mlx" in partition.reason
    assert isinstance(held.dot((3,), (3,)), sr.Unknown)
    assert held.index((3, 4), 0) == sr.Known((4,))
    assert held.result_type("int8", "float16") == sr.Known("float16")


def test_mlx_is_public_as_measured() -> None:
    """`sr.library("mlx")` is the profile measured, with its bugs and its rules held, and takes only the limits."""
    assert _dialect.MEASURED["mlx"] == (MLX, _dialect.MLX_BUGS, _dialect.MLX_HELD)
    mlx = sr.library("mlx")
    assert mlx is sr.library("mlx") and mlx.name == "mlx" and repr(mlx) == "shaperules.library('mlx')"
    assert mlx.held == _dialect.MLX_HELD and dict(mlx.bugs) == _dialect.MLX_BUGS and len(mlx.held) == 47
    assert _kind(mlx.index((2,), sr.Mask((2,)))) == "index-boolean"
    assert mlx.partition((3,), 1) == _held().partition((3,), 1)
    with pytest.raises(TypeError, match=r"library\('mlx'\) does not take the settings given: device"):
        sr.library("mlx", device="cpu")
    small = sr.library("mlx", max_axes=8)
    assert small is sr.library("mlx", max_axes=8) and small is not mlx
    assert _kind(small.expand_dims((1,) * 8, 0)) == "too-many-axes"
