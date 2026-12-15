"""array-api-strict's profile: its decisions, against what array-api-strict answered when it was measured.

The profile is checked against array-api-strict itself, call by call on
the comparison's grid, by `tools/check_profile.py --library
array-api-strict`. This file needs no array-api-strict: it holds the
profile to the named calls of `tools/comparison.json`, the witnesses of
each decision, to calls measured of array-api-strict 2.6.1, standard
2025.12, apart from the grid, and to NumPy's profile everywhere it was not
measured to differ.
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

import pytest

import shaperules as sr
from shaperules import _dialect
from shaperules._libraries import NUMPY, generated, raises
from shaperules._libraries.array_api_strict import ARRAY_API_STRICT
from shaperules._libraries.records import Promotion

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
NAME = "array-api-strict"


def fields(record: object) -> dict[str, object]:
    return {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}  # type: ignore[arg-type]


def differing(a: object, b: object) -> set[str]:
    return {name for name, value in fields(a).items() if fields(b)[name] != value}


def _strict() -> _dialect.Dialect:
    """The rules answering for array-api-strict, every rule held."""
    return _dialect.Dialect(ARRAY_API_STRICT, _dialect.RULES, _dialect.ARRAY_API_STRICT_BUGS)


def _held() -> _dialect.Dialect:
    """The rules answering for array-api-strict, its held set, and why the others are not."""
    return _dialect.Dialect(
        ARRAY_API_STRICT, _dialect.ARRAY_API_STRICT_HELD, _dialect.ARRAY_API_STRICT_BUGS,
        why_not=_dialect.ARRAY_API_STRICT_NOT_HELD,
    )


def _derives(raised: str, named: str) -> bool:
    """Whether a class array-api-strict raised, by its name, is the class named or derives from it."""
    found = getattr(builtins, raised, None)
    if isinstance(found, type):
        return named in {c.__name__ for c in found.__mro__}
    # NumPy's `AxisError`, which array-api-strict raises through, derives from `ValueError` and `IndexError`.
    if raised == "AxisError":
        return named in ("AxisError", "ValueError", "IndexError", "Exception")
    return named == "Exception" or named == raised


def _kind(answer: object) -> str:
    assert isinstance(answer, sr.Refused), answer
    return answer.refusal.kind


# --- the values ----------------------------------------------------------------------


def test_the_types_and_exceptions_are_its_own() -> None:
    assert ARRAY_API_STRICT.types is generated.load(NAME)
    assert ARRAY_API_STRICT.raises == raises.ARRAY_API_STRICT
    assert ARRAY_API_STRICT.promotion is Promotion.KIND_ORDERED
    # The standard's version is part of what was measured.
    assert ARRAY_API_STRICT.types.version == "2.6.1 (standard 2025.12)"
    assert ARRAY_API_STRICT.versions.newest == (2, 6)
    # No float16, and no type NumPy does not have.
    assert set(NUMPY.types.names) - set(ARRAY_API_STRICT.types.names) == {"float16"}
    assert set(ARRAY_API_STRICT.types.names) <= set(NUMPY.types.names)
    assert ARRAY_API_STRICT.types.castings == ("safe",)
    assert ARRAY_API_STRICT.numbers_alone_promoted is False and NUMPY.numbers_alone_promoted is True


def test_it_differs_from_numpy_where_it_was_measured_to() -> None:
    assert differing(NUMPY.indexing, ARRAY_API_STRICT.indexing) == {
        "arrays_beside_integers", "bool_items", "every_axis", "mask_alone", "sequence_items", "slice_bounds",
    }
    assert all(
        getattr(ARRAY_API_STRICT.indexing, name).raises == "IndexError"
        for name in differing(NUMPY.indexing, ARRAY_API_STRICT.indexing)
    )
    assert differing(NUMPY.axes, ARRAY_API_STRICT.axes) == {"squeeze_needs_an_axis"}
    assert differing(NUMPY.joins, ARRAY_API_STRICT.joins) == set()
    assert differing(NUMPY.products, ARRAY_API_STRICT.products) == {"outer_vectors_only", "vecdot_pads"}
    assert differing(NUMPY.functions, ARRAY_API_STRICT.functions) == {"like_shape"}
    assert ARRAY_API_STRICT.arguments == NUMPY.arguments


NO_COUNTERPART = {
    "amax", "amin", "median", "average", "ptp", "percentile", "quantile", "nanargmax", "nanargmin", "nanmax",
    "nanmean", "nanmedian", "nanmin", "nanpercentile", "nanprod", "nanquantile", "nanstd", "nansum", "nanvar",
}
"""NumPy's reductions the standard has none of: the adapter's table lists no call for them."""


def test_it_has_every_reduction_numpy_has_but_nineteen() -> None:
    assert set(NUMPY.reductions) - set(ARRAY_API_STRICT.reductions) == NO_COUNTERPART
    for name in NO_COUNTERPART:
        assert DATA["libraries"][NAME]["calls"][name] == [], name
        assert isinstance(_strict().reduce_shape(name, (2,)), sr.Unknown), name
    for name, record in ARRAY_API_STRICT.reductions.items():
        assert record == NUMPY.reductions[name], name


# --- the named calls -------------------------------------------------------------------


def _rule(numpy: str) -> Any:
    """The rule of the comparison's grid that calls NumPy's `numpy`."""
    return next(rule for rule in compare.RULES if rule.numpy == numpy)


def _row_id(at: int) -> str:
    return str(compare.ROWS[at].case.text(compare.ROWS[at].numpy))


@pytest.mark.parametrize("at", range(len(compare.ROWS)), ids=_row_id)
def test_each_named_call_answers_as_it_did(at: int) -> None:
    """Each witness of a decision: the rules, answering for array-api-strict, never claim what it did not do."""
    row = compare.ROWS[at]
    measured = DATA["libraries"][NAME]["rows"][at]
    with compare.answering(_strict()):
        try:
            asked = _rule(row.numpy).ask(row.case)
        except sr.UnsupportedArgument:
            return
    call = row.case.text(row.numpy)
    if measured in ("no counterpart", "unmeasured") or measured.startswith("no counterpart"):
        return
    if isinstance(asked, sr.Known) and row.decision == "an out-of-range index array":
        # The rules take an index array by its shape, its positions within the axis: NumPy refuses this one too.
        assert not measured.startswith("(")
    elif isinstance(asked, sr.Known):
        assert compare._shape_text(tuple(asked.value)) == measured, f"{call}: {asked}, it gave {measured}"
    elif isinstance(asked, sr.Refused):
        assert not measured.startswith("("), f"{call}: {asked}, it gave {measured}"
        named = asked.refusal.raises
        assert _derives(measured, named), f"{call}: named {named}, it raised {measured}"


# Calls measured of array-api-strict 2.6.1, standard 2025.12, apart from the grid, with what it gives: a shape, or
# the class it raises.
MEASURED: list[tuple[str, tuple[Any, ...], dict[str, Any], str]] = [
    # Every axis named, or a `...`; `None` names none.
    ("index", ((2, 3), (0,)), {}, "IndexError"),
    ("index", ((2, 3), (0, ...)), {}, "(3,)"),
    ("index", ((2,), (None,)), {}, "IndexError"),
    ("index", ((), (None,)), {}, "(1,)"),
    ("index", ((2, 3), (...,)), {}, "(2, 3)"),
    # No bool as an index, while a bool array with no axes is a mask; a mask only as the whole key.
    ("index", ((), True), {}, "IndexError"),
    ("index", ((2,), (None, False)), {}, "IndexError"),
    ("index", ((), sr.Mask((), 0)), {}, "(0,)"),
    ("index", ((2, 3), sr.Mask((2, 3), 0)), {}, "(0,)"),
    ("index", ((2, 3), (sr.Mask((2,), 0), ...)), {}, "IndexError"),
    # A mask past the last axis is not checked, and NumPy answers.
    ("index", ((2, 3), (0, 0, sr.Mask((), 0))), {}, "(0,)"),
    # No list in a key.
    ("index", ((2, 3), [0, 1]), {}, "IndexError"),
    ("index", ((2, 3), (0, [0, 1])), {}, "IndexError"),
    # Index arrays beside integers and None only.
    ("index", ((2, 3), (sr.IntArray((2,)), 0)), {}, "(2,)"),
    ("index", ((2, 3), (sr.IntArray((2,)), sr.IntArray((2,)))), {}, "(2,)"),
    ("index", ((2, 3), (sr.IntArray((2,)), None, sr.IntArray((2,)))), {}, "(2, 1)"),
    ("index", ((2, 3), (sr.IntArray((2,)), slice(None))), {}, "IndexError"),
    ("index", ((2, 3), (sr.IntArray(()), slice(None))), {}, "IndexError"),
    ("index", ((2, 3), (sr.IntArray((2,)), ...)), {}, "IndexError"),
    # A slice's start and stop within its axis.
    ("index", ((3,), slice(None, 5)), {}, "IndexError"),
    ("index", ((3,), slice(-4, None)), {}, "IndexError"),
    ("index", ((3,), slice(-3, 3)), {}, "(3,)"),
    ("index", ((3,), slice(3, None)), {}, "(0,)"),
    ("index", ((2, 3), (..., slice(None, 5))), {}, "IndexError"),
    # Its checks come before NumPy's, a step of 0 among them.
    ("index", ((2, 3), (..., ...)), {}, "IndexError"),
    ("index", ((2, 3), (0, slice(None, None, 0))), {}, "ValueError"),
    ("index", ((2, 3), (slice(None, None, 0),)), {}, "IndexError"),
    # vecdot over a negative axis of the operands padded to one rank.
    ("vecdot", ((), (1,)), {}, "()"),
    ("vecdot", ((), (3,)), {}, "ValueError"),
    ("vecdot", ((1,), (1, 3)), {"axis": -2}, "(3,)"),
    ("vecdot", ((3,), (3,)), {"axis": 0}, "ValueError"),
    ("vecdot", ((), ()), {}, "IndexError"),
    ("vecdot", ((), ()), {"axis": -2}, "ValueError"),
    ("vecdot", ((3,), (3,)), {"axis": -2}, "ValueError"),
    ("vecdot", ((2, 3), (3,)), {}, "(2,)"),
    ("vecdot", ((2, 1), (3,)), {}, "ValueError"),
    ("vecdot", ((2, 3), (4, 3)), {}, "ValueError"),
    # outer of two vectors only.
    ("outer", ((2,), (3,)), {}, "(2, 3)"),
    ("outer", ((2, 2), (3,)), {}, "ValueError"),
    # squeeze with its axes named.
    ("squeeze", ((1, 2),), {}, "ValueError"),
    ("squeeze", ((1, 2), 0), {}, "(2,)"),
    # result_type needs an array or a type beside Python numbers, and promotes no integer with a float.
    ("result_type", (1, 2.0), {}, "ValueError"),
    ("result_type", ("int8", 1), {}, "int8"),
    ("result_type", ("int8", 1.0), {}, "TypeError"),
    ("result_type", ("int8", "float32"), {}, "TypeError"),
]


@pytest.mark.parametrize(("rule", "args", "kwargs", "measured"), MEASURED, ids=str)
def test_calls_answer_as_it_did(rule: str, args: tuple[Any, ...], kwargs: dict[str, Any], measured: str) -> None:
    asked = getattr(_strict(), rule)(*args, **kwargs)
    if measured.startswith("("):
        assert asked == sr.Known(ast.literal_eval(measured)), asked
    elif measured[0].islower():
        assert asked == sr.Known(measured), asked
    else:
        assert isinstance(asked, sr.Refused), asked
        assert _derives(measured, asked.refusal.raises), asked


# --- what the rules leave Unknown for array-api-strict ---------------------------------


def test_a_key_whose_sizes_decide_its_refusal_is_unknown() -> None:
    strict = _strict()
    # A slice bound beside an axis whose size is a name.
    answer = strict.index(("n",), slice(None, 5))
    assert isinstance(answer, sr.Unknown) and answer.likely == sr.Known((5,)) and "-n to n" in answer.reason
    assert strict.index(("n+5",), slice(None, 5)) == sr.Known((5,))
    assert _kind(strict.index(("n",), slice(None, 5), facts=sr.Facts().at_most("n", 4))) == "index-slice-bounds"
    # A run leaves the number of axes open, and so whether the key names them all.
    assert isinstance(strict.index(("*B", 3), (0,)), sr.Unknown)
    assert _kind(strict.index(("*B", 3, 4), (0,))) == "index-every-axis"
    assert strict.index(("*B", 3), (..., 0)) == sr.Known((sr.Run("B"),))


def test_a_shape_argument_of_zeros_like_has_no_counterpart() -> None:
    answer = _strict().like((2, 3), (4,))
    assert isinstance(answer, sr.Unknown) and "takes no shape=" in answer.reason
    assert _strict().like((2, 3)) == sr.Known((2, 3))


def test_vecdot_with_a_run_is_answered_where_the_axis_is_each_operands_own() -> None:
    strict = _strict()
    assert strict.vecdot(("*B", 3), (3,)) == sr.Known((sr.Run("B"),))
    assert isinstance(strict.vecdot(("*B", 3), (3,), axis=-2), sr.Unknown)
    assert _kind(strict.vecdot(("*B", 3), (3,), axis=0)) == "vecdot-axis"


# --- the rules held -------------------------------------------------------------------


def test_the_rules_not_held_say_why() -> None:
    held = _held()
    for name, why in _dialect.ARRAY_API_STRICT_NOT_HELD.items():
        assert name not in _dialect.ARRAY_API_STRICT_HELD and why.startswith("the Array API"), name
    pad = held.pad((3,), 1)
    assert isinstance(pad, sr.Unknown) and "the Array API has no pad" in pad.reason
    assert isinstance(held.dot((3,), (3,)), sr.Unknown)
    assert held.index((3, 4), (0, ...)) == sr.Known((4,))
    assert held.result_type("int8", "int16") == sr.Known("int16")


def test_it_is_public_as_measured() -> None:
    """`sr.library("array-api-strict")` is the profile measured, with its rules held, and takes only the limits."""
    assert _dialect.MEASURED[NAME] == (ARRAY_API_STRICT, _dialect.ARRAY_API_STRICT_BUGS, _dialect.ARRAY_API_STRICT_HELD)
    strict = sr.library(NAME)
    assert strict is sr.library(NAME) and strict.name == NAME
    assert repr(strict) == "shaperules.library('array-api-strict')"
    assert strict.held == _dialect.ARRAY_API_STRICT_HELD and dict(strict.bugs) == {} and len(strict.held) == 42
    assert _kind(strict.index((2,), True)) == "index-bool"
    assert strict.pad((3,), 1) == _held().pad((3,), 1)
    with pytest.raises(TypeError, match=r"library\('array-api-strict'\) does not take the settings given: device"):
        sr.library(NAME, device="cpu")
    small = sr.library(NAME, max_axes=8)
    assert small is sr.library(NAME, max_axes=8) and small is not strict
    assert _kind(small.expand_dims((1,) * 8, 0)) == "too-many-axes"
