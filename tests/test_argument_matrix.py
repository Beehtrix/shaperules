"""Every spelling of every argument slot of the NumPy rules, held against NumPy's own call.

Each slot that takes an integer, a sequence of integers, an axis or axes, a shape, a count, a width, `kth` or
`keepdims` is given every spelling of `tests/matrices.py`: a Python int, each NumPy integer type, 0-d and 1-d arrays
of integers, uint64, bools and floats, empty arrays, bools, floats, `None`, text, bytes, a `range`, a set, dict keys,
an int subclass, an `IntEnum`, objects with only `__index__` or `__int__`, and the limits of a C int, an intp and a
uint64 on both sides. The rule's answer must be NumPy's: the shape it gives, the class it raises, never an exception
from inside the rule but the `TypeError` NumPy raises too (`matrices.compare`).

The families that fail today are in `KNOWN`, each with its issue, and the documented differences in `DESIGN`.
NumPy only; the calls are on tiny arrays, about 56,000 of them in under a second. A spelling of a size NumPy would
allocate for, or loop over, is given only where the result is empty or a view (`Slot.big`).
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from numpy.lib.array_utils import normalize_axis_index, normalize_axis_tuple

import shaperules as sr

from . import supported
from .matrices import Known_, as_shape, compare, held, numpy_answer, rule_answer, shaped, spellings, unsupported


def z(*shape: int) -> np.ndarray[Any, Any]:
    return np.zeros(shape)


@dataclass(frozen=True)
class Slot:
    """One argument slot of one rule in one setting: `ask(v)` asks the rule, `numpy(v)` makes NumPy's call."""

    rule: str
    name: str
    values: tuple[int, ...]
    """The small values each spelling writes; the limits and the spellings of no integer come on top."""
    ask: Callable[[Any], Any]
    numpy: Callable[[Any], Any]
    big: bool = True
    """Whether a size NumPy may allocate for or loop over is given: not where the result would have elements."""
    text: bool = True
    """Whether text is given: not where the rule reads text as a formula of sizes, which NumPy never does."""
    answers: bool = True
    """Whether NumPy answers some spelling: not where the call has a second fault, an empty axis reduced."""
    form: Callable[[Any], bool] = supported.axes
    """Whether the rules support the spelling in this slot (tests/supported.py); others raise UnsupportedArgument."""


QUANTILES = {"quantile": 0.5, "percentile": 50, "nanquantile": 0.5, "nanpercentile": 50}


def reduction(name: str) -> Callable[..., Any]:
    function = getattr(np, name)
    if name in QUANTILES:
        q = QUANTILES[name]
        return lambda a, **keywords: function(a, q, **keywords)
    return function  # type: ignore[no-any-return]


def reduction_slots(rule: str, ask: Callable[..., Any], numpy: Callable[..., Any]) -> list[Slot]:
    """The axis and `keepdims` of a reduction, on an array with elements and on one without."""
    out = []
    axis_form = supported.axes if rule == "arg_reduce" else supported.reduced_axes
    for s in ((2, 3), (0, 3)):
        out.append(Slot(
            rule, f"axis on {s}", (0, 1, -1), lambda v, s=s: ask(s, v), lambda v, s=s: numpy(z(*s), axis=v),
            answers=0 not in s, form=axis_form,
        ))
    for s, axis in (((2, 3), 0), ((2, 3), None), ((0, 3), 0)):
        out.append(Slot(
            rule, f"keepdims, axis {axis} on {s}", (0, 1),
            lambda v, s=s, a=axis: ask(s, a, v), lambda v, s=s, a=axis: numpy(z(*s), axis=a, keepdims=v),
            answers=0 not in s, form=supported.boolean,
        ))
    return out


def partition_slots(rule: str, ask: Callable[..., Any], numpy: Callable[..., Any]) -> list[Slot]:
    return [
        Slot(rule, "kth on (3,)", (0, 2, -1), lambda v: ask((3,), v), lambda v: numpy(z(3), v), form=supported.kth),
        Slot(rule, "kth on (0,)", (0, 1), lambda v: ask((0,), v), lambda v: numpy(z(0), v), form=supported.kth),
        Slot(rule, "first kth of [v, 1] on (3,)", (0, 2), lambda v: ask((3,), [v, 1]), lambda v: numpy(z(3), [v, 1]),
             form=lambda v: supported.kth([v, 1])),
        Slot(rule, "axis on (2, 3)", (0, 1, -1), lambda v: ask((2, 3), 0, v), lambda v: numpy(z(2, 3), 0, v)),
    ]


def slots() -> list[Slot]:
    out: list[Slot] = []
    for name in sr.reduce_shape_names():
        out += reduction_slots(
            f"reduce_shape:{name}", lambda *a, name=name: sr.reduce_shape(name, *a), reduction(name)
        )
    out += reduction_slots("reduce", sr.reduce, np.sum)
    out += reduction_slots("arg_reduce", sr.arg_reduce, np.argmin)
    out += partition_slots("partition", sr.partition, np.partition)
    out += partition_slots("argpartition", sr.argpartition, np.argpartition)
    a23, a234 = z(2, 3), z(2, 3, 4)
    return out + [
        Slot("squeeze", "axis on (1, 3)", (0, -2, 1),
             lambda v: sr.squeeze((1, 3), v), lambda v: np.squeeze(z(1, 3), v)),
        Slot("squeeze", "axis on (1, 1)", (0, 1), lambda v: sr.squeeze((1, 1), v), lambda v: np.squeeze(z(1, 1), v)),
        Slot("expand_dims", "axis on (2, 3)", (0, 2, -1, 3),
             lambda v: sr.expand_dims((2, 3), v), lambda v: np.expand_dims(a23, v)),
        Slot("moveaxis", "source on (2, 3, 4)", (0, 2, -1),
             lambda v: sr.moveaxis((2, 3, 4), v, 0), lambda v: np.moveaxis(a234, v, 0)),
        Slot("moveaxis", "destination on (2, 3, 4)", (0, 2, -1),
             lambda v: sr.moveaxis((2, 3, 4), 0, v), lambda v: np.moveaxis(a234, 0, v)),
        Slot("swapaxes", "axis1 on (2, 3)", (0, 1, -1),
             lambda v: sr.swapaxes((2, 3), v, 0), lambda v: np.swapaxes(a23, v, 0)),
        Slot("swapaxes", "axis2 on (2, 3)", (0, 1, -1),
             lambda v: sr.swapaxes((2, 3), 0, v), lambda v: np.swapaxes(a23, 0, v)),
        Slot("transpose", "axes on (3,)", (0, -1), lambda v: sr.transpose((3,), v), lambda v: np.transpose(z(3), v)),
        Slot("transpose", "first of (v, 0) on (2, 3)", (1, -1),
             lambda v: sr.transpose((2, 3), (v, 0)), lambda v: np.transpose(a23, (v, 0)),
             form=lambda v: supported.axes((v, 0))),
        Slot("concatenate", "axis of two (2, 3)", (0, 1, -1),
             lambda v: sr.concatenate([(2, 3), (2, 3)], v), lambda v: np.concatenate([a23, a23], v)),
        Slot("stack", "axis of two (2,)", (0, 1, -1),
             lambda v: sr.stack([(2,), (2,)], v), lambda v: np.stack([z(2), z(2)], v)),
        Slot("cumulative", "axis on (2, 3)", (0, 1, -1),
             lambda v: sr.cumulative((2, 3), v), lambda v: np.cumsum(a23, v)),
        # np.diff loops n times.
        Slot("diff", "n on (3,)", (0, 1, 2), lambda v: sr.diff((3,), v), lambda v: np.diff(z(3), v), big=False,
             form=supported.axis_int),
        Slot("diff", "axis on (2, 3)", (0, 1, -1), lambda v: sr.diff((2, 3), 1, v), lambda v: np.diff(a23, 1, v)),
        Slot("repeat", "count on (3,)", (0, 2), lambda v: sr.repeat((3,), v), lambda v: np.repeat(z(3), v),
             big=False, text=False, form=supported.counts),
        Slot("repeat", "count on (0,)", (0, 2), lambda v: sr.repeat((0,), v), lambda v: np.repeat(z(0), v), text=False,
             form=supported.counts),
        Slot("repeat", "first count of [v, 1, 1] on (3,)", (0, 2),
             lambda v: sr.repeat((3,), [v, 1, 1]), lambda v: np.repeat(z(3), [v, 1, 1]), big=False, text=False,
             form=lambda v: supported.counts([v, 1, 1])),
        Slot("repeat", "axis on (2, 3)", (0, 1, -1), lambda v: sr.repeat((2, 3), 2, v), lambda v: np.repeat(a23, 2, v)),
        Slot("tile", "reps on (3,)", (0, 1, 2), lambda v: sr.tile((3,), v), lambda v: np.tile(z(3), v),
             big=False, text=False, form=supported.counts),
        Slot("tile", "reps on (0,)", (0, 1, 2), lambda v: sr.tile((0,), v), lambda v: np.tile(z(0), v), text=False,
             form=supported.counts),
        Slot("tile", "first of (v, 1) on (3,)", (1, 2),
             lambda v: sr.tile((3,), (v, 1)), lambda v: np.tile(z(3), (v, 1)),
             big=False, text=False, form=lambda v: supported.counts((v, 1))),
        Slot("tile", "first of (v, 1) on (0,)", (1, 2),
             lambda v: sr.tile((0,), (v, 1)), lambda v: np.tile(z(0), (v, 1)),
             text=False, form=lambda v: supported.counts((v, 1))),
        Slot("pad", "width on (3,)", (0, 1, 2), lambda v: sr.pad((3,), v), lambda v: np.pad(z(3), v),
             big=False, text=False, form=supported.pad_width),
        Slot("pad", "first of (v, 1) on (3,)", (0, 1), lambda v: sr.pad((3,), (v, 1)), lambda v: np.pad(z(3), (v, 1)),
             big=False, text=False, form=lambda v: supported.pad_width((v, 1))),
        Slot("pad", "(v, v) on the last axis of (0, 3)", (0, 1),
             lambda v: sr.pad((0, 3), ((0, 0), (v, v))), lambda v: np.pad(z(0, 3), ((0, 0), (v, v))), text=False,
             form=lambda v: supported.pad_width(((0, 0), (v, v)))),
        Slot("reshape", "newshape on (6,)", (6, -1), lambda v: sr.reshape((6,), v), lambda v: np.reshape(z(6), v),
             text=False, form=supported.new_shape),
        Slot("reshape", "first of (v, 3) on (6,)", (2, -1),
             lambda v: sr.reshape((6,), (v, 3)), lambda v: np.reshape(z(6), (v, 3)), text=False,
             form=lambda v: supported.new_shape((v, 3))),
        Slot("reshape", "last of (0, v) on (0,)", (0, 2, -1),
             lambda v: sr.reshape((0,), (0, v)), lambda v: np.reshape(z(0), (0, v)), text=False,
             form=lambda v: supported.new_shape((0, v))),
        Slot("broadcast_to", "target of (1,)", (3, 0),
             lambda v: sr.broadcast_to((1,), v), lambda v: np.broadcast_to(z(1), v), text=False,
             form=supported.new_shape),
        Slot("broadcast_to", "first of (v, 2) of (1,)", (2, 0),
             lambda v: sr.broadcast_to((1,), (v, 2)), lambda v: np.broadcast_to(z(1), (v, 2)), text=False,
             form=lambda v: supported.new_shape((v, 2))),
        # `empty_like` converts the shape as `zeros_like` does, and allocates no more than it must.
        Slot("like", "new_shape of (3,)", (2, 0), lambda v: sr.like((3,), v), lambda v: np.empty_like(z(3), shape=v),
             big=False, text=False, form=lambda v: v is None or supported.new_shape(v)),
        Slot("like", "last of (0, v) of (3,)", (0, 2),
             lambda v: sr.like((3,), (0, v)), lambda v: np.empty_like(z(3), shape=(0, v)), text=False,
             form=lambda v: supported.new_shape((0, v))),
        # np.tensordot makes a list of `count` axes, and the rule does for some spellings.
        Slot("tensordot", "count of (2, 2) and (2, 2)", (0, 1, 2),
             lambda v: sr.tensordot((2, 2), (2, 2), v), lambda v: np.tensordot(z(2, 2), z(2, 2), v), big=False,
             form=supported.tensordot_axes),
        Slot("tensordot", "first of (v, 0) of (2, 3) and (3, 4)", (1, -1),
             lambda v: sr.tensordot((2, 3), (3, 4), (v, 0)), lambda v: np.tensordot(a23, z(3, 4), (v, 0)),
             form=lambda v: supported.tensordot_axes((v, 0))),
        Slot("tensordot", "([v], [0]) of (2, 3) and (3, 4)", (1, -1),
             lambda v: sr.tensordot((2, 3), (3, 4), ([v], [0])), lambda v: np.tensordot(a23, z(3, 4), ([v], [0])),
             form=lambda v: supported.tensordot_axes(([v], [0]))),
        Slot("vecdot", "axis of (2, 3) and (2, 3)", (-1, 1, 0),
             lambda v: sr.vecdot((2, 3), (2, 3), v), lambda v: np.vecdot(a23, a23, axis=v)),
        Slot("normalize_axis", "axis of rank 2", (0, 1, -1),
             lambda v: as_shape(sr.normalize_axis(v, 2)), lambda v: shaped((normalize_axis_index(v, 2) + 1,))),
        Slot("normalize_axes", "axes of rank 2", (0, 1, -1),
             lambda v: as_shape(sr.normalize_axes(v, 2)),
             lambda v: shaped(tuple(axis + 1 for axis in normalize_axis_tuple(v, 2)))),
        Slot("index", "key on (3,)", (0, -1, 2), lambda v: sr.index((3,), v), lambda v: z(3)[v], form=supported.key),
        Slot("index", "first of (v, 0) on (3, 4)", (0, -1),
             lambda v: sr.index((3, 4), (v, 0)), lambda v: z(3, 4)[v, 0], form=lambda v: supported.key((v, 0))),
        Slot("index", "[v] on (3,)", (0, -1), lambda v: sr.index((3,), [v]), lambda v: z(3)[[v]],
             form=lambda v: supported.key([v])),
        Slot("index", "slice start on (3,)", (0, 1, -1),
             lambda v: sr.index((3,), slice(v, None)), lambda v: z(3)[slice(v, None)],
             form=lambda v: supported.key(slice(v, None))),
        Slot("index", "slice step on (3,)", (1, -1, 2),
             lambda v: sr.index((3,), slice(None, None, v)), lambda v: z(3)[slice(None, None, v)],
             form=lambda v: supported.key(slice(None, None, v))),
        Slot("broadcast", "an operand beside (3,)", (3, 1),
             lambda v: sr.broadcast(v, (3,)), lambda v: shaped(np.broadcast_shapes(v, (3,))), text=False,
             form=supported.operand),
        Slot("broadcast", "the size of (v,) beside (3,)", (3, 1),
             lambda v: sr.broadcast((v,), (3,)), lambda v: shaped(np.broadcast_shapes((v,), (3,))), text=False,
             form=lambda v: supported.operand((v,))),
    ]


SLOTS = slots()
RULES = sorted({slot.rule for slot in SLOTS})


def has_text(value: object) -> bool:
    return isinstance(value, str) or isinstance(value, tuple | list) and any(isinstance(v, str) for v in value)


def failures(rule: str) -> dict[str, str]:
    """Each case of `rule` whose answer is not NumPy's, named `slot | spelling`, and why."""
    out: dict[str, str] = {}
    for slot in SLOTS:
        if slot.rule != rule:
            continue
        # A slot whose every spelling NumPy refuses holds nothing: the harness calls NumPy wrongly.
        answered = False
        for spelling in spellings(slot.values):
            if spelling.big and not slot.big:
                continue
            if not slot.text and has_text(spelling.make()):
                continue
            # Each call is given a value of its own.
            answer = rule_answer(lambda s=slot, v=spelling: s.ask(v.make()))
            if not slot.form(spelling.make()):
                # A form the rules do not support: refused at the gate, whatever NumPy does with it (#186).
                why = unsupported(answer)
                if why is not None:
                    out[f"{slot.name} | {spelling.name}"] = why
                continue
            real = numpy_answer(lambda s=slot, v=spelling: s.numpy(v.make()))
            answered = answered or not isinstance(real, BaseException)
            why = compare(answer, real)
            if why is not None:
                out[f"{slot.name} | {spelling.name}"] = why
        if slot.answers and not answered:
            out[f"{slot.name} | every spelling"] = "NumPy refuses every spelling"
    return out


REDUCTIONS = ("reduce", "arg_reduce", *(f"reduce_shape:{name}" for name in sr.reduce_shape_names()))


def every(
    rules: Iterable[str], pattern: str, issue: str, numpy: str = "all", strict: bool = True, why: str = "*"
) -> list[Known_]:
    return [Known_(rule, pattern, issue, numpy, strict, why) for rule in rules]


DESIGN: list[Known_] = [
    # normalize_axes takes None for every axis, as the reductions do; NumPy's normalize_axis_tuple does not.
    Known_("normalize_axes", "* | None", "normalize_axes: None is every axis", strict=False),
    # tests/test_shape_rules.py: several axes of nanargmax and nanargmin are TypeError for an integer array and
    # AxisError or ValueError for a float one; the likely reading is the integer one.
    *every(("reduce_shape:nanargmax", "reduce_shape:nanargmin"), "axis on (2, 3) | (*", "element type", strict=False,
           why="Unknown(likely=Refused(axis-not-integer, TypeError))*"),
    Known_("index", "*", "shape-rules: not an index", strict=False, why="the rule raises TypeError('not an index*"),
]
"""Differences the documentation gives: not failures, but held as the known families are."""

KNOWN: list[Known_] = [
    # The families of #161 and #163 that #172 and #173 left were each of a form the rules no longer support (#186).
    # The ravel axis -2**31 on an empty array is refused out of range; NumPy reads it as axis=None (new).
    *every(("reduce_shape:nanargmax", "reduce_shape:nanargmin"), "axis on (0, 3) | *-2147483648*", "new"),
    # pad: widths whose sum is past intp are Known; NumPy raises ValueError.
    Known_("pad", "(v, v) on the last axis of (0, 3) | *9223372036854775807*", "new", why="Known(*ValueError(*"),
]
"""The families that fail today: rule, pattern over `slot | spelling`, issue."""


@pytest.mark.parametrize("rule", RULES)
def test_every_spelling_is_answered_as_numpy(rule: str) -> None:
    held(rule, failures(rule), [*DESIGN, *KNOWN])


def test_every_rule_with_an_integer_argument_has_slots() -> None:
    # A rule added later that takes an integer, an axis or a shape gets its slots here.
    without = {
        "argwhere", "as_shape", "broadcast_arrays", "broadcast_pair", "can_cast", "clip", "column_stack", "dim",
        "dot", "dstack", "flatnonzero", "fmt", "fmt_shape", "fresh", "function_shape", "hstack", "inner",
        "is_known", "library", "match_pair", "match_shapes", "matmul", "nonzero", "outer", "parse", "product_dtype",
        "reduce_dtype", "reduce_shape", "reduce_shape_names", "repairs", "repair_graph", "requires", "result_type",
        "searchsorted", "shape", "slice_length", "substitute", "substitute_shape", "sym", "synthesize_adapter",
        "ufunc_dtype", "ufunc_dtypes", "vstack",
        "where",
    }
    rules = {name for name in sr.__all__ if inspect.isfunction(getattr(sr, name))}
    assert rules - without - {rule.split(":")[0] for rule in RULES} == set()
