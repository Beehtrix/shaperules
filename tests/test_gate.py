"""The gate in front of every public rule and layout function: supported forms, bounds and `UnsupportedArgument`.

docs/reference/arguments.md lists the forms. Every rule's parameters have a kind in `_gate.TABLE`, and every public
function of `shaperules.layout` has one in `_gate.LAYOUT_TABLE`; a value of another form or outside the integer bounds
is refused before the rule reads it, whatever NumPy, torch or JAX would do with it.
"""
from __future__ import annotations

import collections
import enum
import inspect
from collections.abc import Callable, Iterator
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import _dialect, _gate, layout
from shaperules.chains import Chain, Ref, Step
from shaperules.dtypes import ZeroD
from shaperules.indexing import IntArray, Mask

# --- every rule and parameter has a kind --------------------------------------------------------------------


PASS_THROUGH = {
    _gate.FACTS: "facts",
    _gate.LAYOUT_OR_NONE: "layout or None",
    _gate.SETTINGS: "the settings of `function_shape`",
}
"""The kinds the gate passes through unchecked."""


def test_every_rule_and_parameter_has_a_kind() -> None:
    assert set(_gate.TABLE) == _dialect.RULES
    for rule, function in _dialect._RULE_FUNCTIONS.items():
        assert set(_gate.TABLE[rule]) == set(inspect.signature(function).parameters), rule


def test_every_public_rule_with_a_parameter_is_gated() -> None:
    for rule, function in _dialect._RULE_FUNCTIONS.items():
        assert (_gate.gate_of(function) is not None) == bool(_gate.TABLE[rule]), rule
        if hasattr(sr, rule):
            assert getattr(sr, rule) is function, rule


def test_every_public_layout_function_is_gated() -> None:
    functions = {
        name: value for name, value in vars(layout).items()
        if not name.startswith("_") and inspect.isfunction(value) and value.__module__ == layout.__name__
    }
    assert set(_gate.LAYOUT_TABLE) == set(functions)
    for name, function in functions.items():
        assert _gate.gate_of(function) is not None, name
        assert set(_gate.LAYOUT_TABLE[name]) == set(inspect.signature(function).parameters), name


def test_only_the_listed_kinds_pass_through_and_each_says_why() -> None:
    for table in (_gate.TABLE, _gate.LAYOUT_TABLE):
        for rule, kinds in table.items():
            for parameter, kind in kinds.items():
                if kind.check is None:
                    assert kind in PASS_THROUGH and kind.reason, (rule, parameter)


def test_the_exception_is_a_type_error_and_names_the_rule_and_argument() -> None:
    with pytest.raises(sr.UnsupportedArgument) as caught:
        sr.reduce((2, 3), 1.5)
    assert isinstance(caught.value, TypeError) and not isinstance(caught.value, sr.Refused.__class__)
    assert (caught.value.rule, caught.value.argument) == ("reduce", "axis")
    assert str(caught.value).startswith("reduce: axis must be ") and str(caught.value).endswith("not float 1.5")
    assert "UnsupportedArgument" in sr.__all__


def test_huge_int_is_formatted_without_hitting_str_digits_limit() -> None:
    with pytest.raises(sr.UnsupportedArgument, match="int of 16610 bits"):
        sr.reduce((2, 3), 10**5000)


# --- every gated parameter refuses every form outside the list -----------------------------------------------


BASE: dict[str, dict[str, Any]] = {
    "arg_reduce": {"shape": (2, 3), "axis": 0, "keepdims": False},
    "argpartition": {"shape": (3,), "kth": 0, "axis": -1},
    "argwhere": {"mask": Mask((2, 3))},
    "broadcast": {"shapes": ((2, 3), (3,))},
    "broadcast_arrays": {"shapes": ((2, 3), (3,))},
    "broadcast_pair": {"a": 2, "b": 1},
    "broadcast_to": {"shape": (1,), "target": (2,)},
    "can_cast": {"source": "int8", "target": "int16", "casting": "safe"},
    "clip": {"a": (2, 3), "a_min": None, "a_max": None},
    "column_stack": {"shapes": [(2,), (2,)]},
    "concatenate": {"shapes": [(2,), (2,)], "axis": 0},
    "cumulative": {"shape": (2, 3), "axis": 0},
    "diff": {"shape": (3,), "n": 1, "axis": -1, "prepend": None, "append": None},
    "dot": {"a": (2, 3), "b": (3, 4)},
    "dstack": {"shapes": [(2,), (2,)]},
    "expand_dims": {"shape": (2,), "axis": 0},
    "flatnonzero": {"mask": Mask((2, 3))},
    "function_shape": {"name": "zeros_like", "operands": ((2, 3),)},
    "hstack": {"shapes": [(2,), (2,)]},
    "index": {"shape": (3,), "key": 0},
    "inner": {"a": (3,), "b": (3,)},
    "like": {"shape": (3,), "new_shape": None},
    "match_pair": {"a": 2, "b": 2},
    "matmul": {"a": (2, 3), "b": (3, 4)},
    "moveaxis": {"shape": (2, 3), "source": 0, "destination": 1},
    "nonzero": {"mask": Mask((2, 3))},
    "normalize_axes": {"axis": 0, "rank": 2},
    "normalize_axis": {"axis": 0, "rank": 2},
    "outer": {"a": (2,), "b": (3,)},
    "pad": {"shape": (3,), "pad_width": 1, "mode": "constant"},
    "partition": {"shape": (3,), "kth": 0, "axis": -1},
    "product_dtype": {"name": "matmul", "a": "float32", "b": "float32"},
    "reduce": {"shape": (2, 3), "axis": 0, "keepdims": False, "needs_elements": False, "scalar_axis": False},
    "reduce_dtype": {"name": "sum", "dtype": "int32"},
    "reduce_shape": {"name": "sum", "shape": (2, 3), "axis": 0, "keepdims": False},
    "repairs": {"rule": "concatenate", "operands": [(2, 3), (3, 3)], "expect": None, "axis": 1},
    "repair_graph": {
        "chain": Chain({"x": (2, 3)}, [Step("transpose", Ref("x"), (0,))]),
        "expect": (2, 3),
        "facts": None,
        "max_edits": 1,
        "allow_insert": True,
        "allow_guarded": False,
        "max_candidates": 64,
    },
    "repeat": {"shape": (3,), "repeats": 2, "axis": None},
    "requires": {
        "chain": Chain({"x": (2, 3)}, [Step("transpose", Ref("x"))]),
        "facts": None,
        "expect": None,
        "max_paths": 256,
        "no_copy": False,
    },
    "synthesize_adapter": {
        "source": ("B", "T", "H*D"),
        "expect": ("B", "H", "T", "D"),
        "facts": None,
        "layout": None,
        "zero_copy": False,
        "max_candidates": 64,
    },
    "reshape": {"shape": (6,), "newshape": (2, 3)},
    "result_type": {"operands": ("int8", "int16")},
    "searchsorted": {"a": (3,), "v": (2,)},
    "slice_length": {"size": 5, "item": slice(1, 3)},
    "squeeze": {"shape": (1, 3), "axis": 0},
    "stack": {"shapes": [(2,), (2,)], "axis": 0},
    "swapaxes": {"shape": (2, 3), "axis1": 0, "axis2": 1},
    "tensordot": {"a": (2, 3), "b": (3, 4), "axes": 1},
    "tile": {"shape": (3,), "reps": 2},
    "transpose": {"shape": (2, 3), "axes": None},
    "ufunc_arity": {"name": "add"},
    "ufunc_dtype": {"name": "add", "operands": (np.dtype("int8"), np.dtype("int8")), "operator": False},
    "ufunc_dtypes": {"name": "add", "operands": (np.dtype("int8"), np.dtype("int8")), "operator": False},
    "ufunc_method_dtype": {"name": "add", "dtype": "int8"},
    "vecdot": {"a": (2, 3), "b": (2, 3), "axis": -1},
    "vstack": {"shapes": [(2,), (2,)]},
    "where": {"condition": (2, 3), "x": (2, 3), "y": (2, 3)},
}
"""A call each rule supports, by parameter; a tuple for the parameter that takes the rest of the positions."""


def call(rule: str, values: dict[str, Any]) -> object:
    """Call the rule with `values`: positions in the signature's order, the rest by keyword."""
    function = _dialect._RULE_FUNCTIONS[rule]
    args: list[Any] = []
    kwargs: dict[str, Any] = {}
    for name, parameter in inspect.signature(function).parameters.items():
        if name not in values:
            continue
        if parameter.kind is parameter.VAR_POSITIONAL:
            args.extend(values[name])
        elif parameter.kind is parameter.KEYWORD_ONLY:
            kwargs[name] = values[name]
        else:
            args.append(values[name])
    return function(*args, **kwargs)


def gated() -> list[tuple[str, str]]:
    """Every rule and parameter the gate checks."""
    return [
        (rule, parameter) for rule, kinds in sorted(_gate.TABLE.items())
        for parameter, kind in kinds.items() if kind.check is not None
    ]


class Point(collections.namedtuple("Point", "x y")):
    """A namedtuple: a subclass of `tuple`, which no shape or sequence of the rules is."""


class Colour(enum.IntEnum):
    ONE = 1


class Equal(int):
    """An `int` subclass that overrides `__eq__`."""

    def __eq__(self, other: object) -> bool:
        return True

    __hash__ = int.__hash__


class OnlyIndex:
    def __index__(self) -> int:
        return 1


class FloatIndex:
    def __index__(self) -> float:
        return 1.5


class RaisingIndex:
    def __index__(self) -> int:
        raise RuntimeError("no index")


def generator() -> Iterator[int]:
    yield 0


CATALOGUE: dict[str, Callable[[], object]] = {
    "a generator": generator,
    "an iterator": lambda: iter([0]),
    "a set": lambda: {0},
    "a frozenset": lambda: frozenset({0}),
    "a dict": lambda: {0: 1},
    "a dict view": lambda: {0: 1}.keys(),
    "a memoryview": lambda: memoryview(bytes([1])),
    "bytes": lambda: b"1",
    "a bytearray": lambda: bytearray(b"1"),
    "a namedtuple": lambda: Point(1, 2),
    "an IntEnum member": lambda: Colour.ONE,
    "an int subclass overriding __eq__": lambda: Equal(1),
    "an object whose __index__ returns a float": FloatIndex,
    "an object whose __index__ raises": RaisingIndex,
    "an object with only __index__": OnlyIndex,
    "a Fraction": lambda: Fraction(1),
    "a Decimal": lambda: Decimal(1),
    "a float": lambda: 1.0,
    "a complex": lambda: 1j,
    "an np.matrix": lambda: np.matrix([[1]]),
    "a masked array": lambda: np.ma.masked_array([1]),
    "a string array": lambda: np.array(["1"]),
    "a structured array": lambda: np.zeros(1, dtype=[("x", np.int64)]),
    "a 0-d integer array": lambda: np.array(1),
    "a 1-d integer array": lambda: np.array([1]),
    "an np.uint64": lambda: np.uint64(1),
    "an np.bool_": lambda: np.True_,
    "an np.str_": lambda: np.str_("n"),
    "an np.bytes_": lambda: np.bytes_(b"1"),
    "a duck-typed dtype object": lambda: SimpleNamespace(name="float32"),
    "a bool": lambda: True,
}
"""Forms no rule supports for any argument but those named in `TAKES`."""

TAKES = {
    "a bool": {_gate.BOOL, _gate.KEEPDIMS, _gate.INDEX_KEY, _gate.DTYPE},
    "a float": {_gate.DTYPE},
    "a complex": {_gate.DTYPE},
}
"""The kinds that take a form of the catalogue: Python scalars in `DTYPE`, and `bool` for flags and index keys."""


@pytest.mark.parametrize("rule", sorted(BASE))
def test_the_calls_the_cases_start_from_are_supported(rule: str) -> None:
    call(rule, BASE[rule])


def test_every_gated_rule_has_a_call() -> None:
    assert {rule for rule, _ in gated()} == set(BASE)


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")  # np.matrix
@pytest.mark.parametrize("rule, parameter", gated())
@pytest.mark.parametrize("form", list(CATALOGUE))
def test_a_form_outside_the_list_is_unsupported(rule: str, parameter: str, form: str) -> None:
    kind = _gate.TABLE[rule][parameter]
    if kind in TAKES.get(form, ()):
        return
    values = dict(BASE[rule])
    function = _dialect._RULE_FUNCTIONS[rule]
    rest = inspect.signature(function).parameters[parameter].kind is inspect.Parameter.VAR_POSITIONAL
    values[parameter] = (CATALOGUE[form](),) if rest else CATALOGUE[form]()
    with pytest.raises(sr.UnsupportedArgument) as caught:
        call(rule, values)
    assert (caught.value.rule, caught.value.argument) == (rule, parameter)


# --- the forms each kind takes ------------------------------------------------------------------------------


ACCEPTED: dict[_gate.Kind, list[object]] = {
    _gate.INTEGER: [1, -1, 2**31 - 1, -(2**31), np.int8(1), np.int32(-1), np.uint16(2)],
    _gate.AXES: [None, 0, -1, 2**31 - 1, -(2**31), np.int64(0), (0, 1), [0, 1], (np.int32(0),), ()],
    _gate.REDUCED_AXES: [None, 0, np.int64(0), (0, 1), [0, 1], ()],
    _gate.TRANSPOSE_AXES: [None, 0, np.int64(0), (1, 0), [1, 0]],
    _gate.BOOL: [True, False],
    _gate.KEEPDIMS: [True, False],
    _gate.SIZE: [3, 2**63 - 1, -(2**63), np.int64(3), np.uint32(5), "n", "n + 1", sr.sym("k"), sr.ANY],
    _gate.SHAPE: [(), (2, 3), [2, 3], ("n", 3), (sr.ANY, "*B"), "n, 3", (np.int64(2),), (sr.dim("m + 1"),)],
    _gate.NEW_SHAPE: [6, -1, 3_000_000_000, (2, 3), [2, -1], np.int64(6), ("n", 2)],
    _gate.NEW_SHAPE_OR_NONE: [None, 6, (2, 3), np.int64(6)],
    _gate.OPERAND: [(2, 3), [2, 3], 3, np.int64(3), "n, 3"],
    _gate.SHAPES: [[(2,), (3,)], ((2,), "n"), []],
    _gate.COUNTS: [2, np.int64(2), [1, 2], (1, 2), "k", ["k", 1]],
    _gate.KTH: [0, -1, 3_000_000_000, [0, 1], (0,), np.int64(1)],
    _gate.PAD_WIDTH: [1, "k", (1, 2), [[1, 2], [3, 4]], ((1,),), np.int64(1)],
    _gate.TENSORDOT_AXES: [1, np.int64(1), (1, 0), ([1], [0]), [[1, 2], [0, 1]], ([], [])],
    _gate.INDEX_KEY: [
        0, -1, 3_000_000_000, np.int64(0), True, None, Ellipsis, slice(1, None), slice(sr.dim("n"), None, 2),
        [0, 1], [True, False], (0, slice(None), None, Ellipsis), IntArray((2,)), Mask((3,)), ([0], [1]),
    ],
    _gate.SLICE: [slice(None), slice(1, 3), slice(-1, None, -1), slice(sr.dim("k"), sr.ANY), slice(np.int64(1), None)],
    _gate.NAME: ["sum"],
    _gate.CHAIN: [Chain({"x": (2, 3)}, [Step("transpose", Ref("x"))])],
    _gate.LIMIT: [1, 256],
    _gate.DTYPE: [
        "float32", "numpy.int64", "f4", np.dtype("int8"), np.float32, np.longlong,
        bool, int, float, complex, object, True, 1, 1.5, 1j, ZeroD("int8"),
    ],
    _gate.DTYPE_NAME: ["add", "matmul"],
    _gate.CASTING: ["safe", "same_kind", "bogus"],
    _gate.LAYOUT: [layout.c_order((2, 3))],
}
"""Forms each kind takes, as docs/reference/arguments.md gives them."""


@pytest.mark.parametrize("kind", list(ACCEPTED), ids=lambda kind: kind.name)
def test_a_kind_takes_its_forms(kind: _gate.Kind) -> None:
    assert kind.check is not None
    for value in ACCEPTED[kind]:
        assert kind.check(value), value


REFUSED: dict[_gate.Kind, list[object]] = {
    _gate.INTEGER: [True, np.True_, 2**31, -(2**31) - 1, np.uint32(2**31), np.uint64(1), np.array(1), (1,)],
    _gate.AXES: [True, (True,), 2**31, -(2**31) - 1, (2**31,), np.array([0]), np.uint64(0), range(1), (0, (1,)), "0"],
    _gate.BOOL: [1, 0, None, np.True_, np.False_, np.array(True), "yes"],
    _gate.SHAPE: [None, 3, (2**63,), (-(2**63) - 1,), (np.uint64(2),), np.array([2, 3]), ((2,),), (2.0,), (True,)],
    _gate.NEW_SHAPE: [None, 2**63, np.array([2, 3]), np.uint64(6), (True,)],
    _gate.COUNTS: [True, 2**63, -(2**63) - 1, np.uint64(2), [[2]], np.array([2]), [True, 1]],
    _gate.KTH: [True, 2**63, np.uint64(1), [[0]], np.array([0]), [True]],
    _gate.PAD_WIDTH: [
        True, 2**63, np.uint64(1), (), ((),), ([1], 1), ((1,), (2, 3)), [[[1, 2]]], np.array([[1, 2]]), (True, 1),
    ],
    _gate.TENSORDOT_AXES: [
        True, 2**31, (2**31, 0), np.array([1, 0]), np.array([[1], [0]]), (True, False), (), ([1],), ([1], [0], []),
    ],
    _gate.INDEX_KEY: [
        1.5, "x", 2**63, -(2**63) - 1, np.True_, np.uint64(0), np.array(0), np.array(True), np.array([0, 1]),
        range(2), [], [[]], [[0, 1]], ((0, 1),), [True, 1], [np.int64(0)], [2**63], [0, slice(None)], [0, None],
        slice(True, None), slice(2**63, None),
    ],
    _gate.SLICE: [
        0, slice(1.5, None), slice(True, None), slice("k", None), slice(2**63, None), slice(np.uint64(1), None),
    ],
    _gate.NAME: [np.str_("sum"), b"sum", None],
    _gate.CHAIN: [None, {}, [], "x"],
    _gate.LIMIT: [True, False, np.int64(1), 1.0, "256"],
    _gate.DTYPE: [None, object(), SimpleNamespace(name="float32"), np.array([1]), np.int64(1), Fraction(1), [1]],
    _gate.DTYPE_NAME: [b"add", 123, None],
    _gate.CASTING: [b"safe", 123, None],
    _gate.LAYOUT: [(2, 3), None, "layout"],
}
"""Forms near those a kind takes that it does not."""


@pytest.mark.parametrize("kind", list(REFUSED), ids=lambda kind: kind.name)
def test_a_kind_refuses_the_forms_near_its_own(kind: _gate.Kind) -> None:
    assert kind.check is not None
    for value in REFUSED[kind]:
        assert not kind.check(value), value


def test_a_supported_value_the_library_refuses_is_still_refused() -> None:
    assert isinstance(sr.reduce((2, 3), 5), sr.Refused)
    assert isinstance(sr.repeat((3,), -1), sr.Refused)
    assert isinstance(sr.reduce_shape("argmax", (2, 3), (0,)), sr.Refused)
    assert isinstance(sr.can_cast("int8", "int16", "bogus"), sr.Refused)


def test_zero_d_validates_its_dtype() -> None:
    for good in ("int8", bool, object, np.dtype("float32"), np.float32):
        assert ZeroD(good).dtype == good
    for bad in (300, 1.5, True, int, float, complex, ZeroD("int8"), None, object(), SimpleNamespace(name="int8")):
        with pytest.raises(sr.UnsupportedArgument) as caught:
            ZeroD(bad)
        assert (caught.value.rule, caught.value.argument) == ("ZeroD", "dtype")


def test_layout_and_helpers_reject_unsupported_forms() -> None:
    a = layout.c_order((2, 3))
    with pytest.raises(sr.UnsupportedArgument):
        layout.text((2, 3))  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        layout.index(a, np.array(0))
    with pytest.raises(sr.UnsupportedArgument):
        layout.transpose(a, 2**31)  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        layout.Layout(range(2), (1, 1))  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        layout.Layout((2, 3), range(2))  # type: ignore[arg-type]
    with pytest.raises(sr.UnsupportedArgument):
        layout.Layout((2, 3), (OnlyIndex(), 1))  # type: ignore[list-item]
    with pytest.raises(TypeError):
        sr.dim(OnlyIndex())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.dim(np.uint64(1))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.as_shape(range(2))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.IntArray({1, 2})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.Facts().at_least("n", OnlyIndex())  # type: ignore[arg-type]


# --- the forms a library narrows ------------------------------------------------------------------------------


LIBRARIES = {"numpy": _dialect.NUMPY, "torch": _dialect.TORCH, "jax32": _dialect.JAX32, "jax64": _dialect.JAX64}


@pytest.mark.parametrize("name", list(LIBRARIES))
def test_a_narrowed_kind_takes_fewer_of_the_same_forms(name: str) -> None:
    narrower = _gate.narrowing(LIBRARIES[name])
    assert narrower, name
    kinds = {kind for kinds in _gate.TABLE.values() for kind in kinds.values()}
    for kind, narrowed in narrower.items():
        assert kind in kinds and narrowed.check is not None and narrowed.name == kind.name, kind
        taken = [value for value in ACCEPTED[kind] if narrowed.check(value)]
        assert taken and len(taken) < len(ACCEPTED[kind]), (name, kind.name)
        assert all(kind.check(value) for value in [*taken, *REFUSED.get(kind, [])] if narrowed.check(value))  # type: ignore[misc]


NARROWED: dict[str, list[tuple[str, Callable[[Any], object]]]] = {
    "numpy": [
        ("a list of axes to reduce", lambda rules: rules.reduce((2, 3), [0])),
        ("a list of axes to reduce_shape", lambda rules: rules.reduce_shape("sum", (2, 3), [0, 1])),
    ],
    "torch": [
        ("one integer as the axes of transpose", lambda rules: rules.transpose((3,), 0)),
        ("a NumPy integer as an operand", lambda rules: rules.broadcast((2,), np.int64(2))),
    ],
    "jax32": [
        ("a list of axes to reduce", lambda rules: rules.reduce_shape("sum", (2, 3), [0, 1])),
        ("a list of axes", lambda rules: rules.reduce((2, 3), [0])),
        ("one integer as the axes of transpose", lambda rules: rules.transpose((3,), np.int64(0))),
    ],
}
NARROWED["jax64"] = NARROWED["jax32"]


@pytest.mark.parametrize(("name", "call"), [(name, call) for name, calls in NARROWED.items() for _, call in calls],
                         ids=[f"{name}: {what}" for name, calls in NARROWED.items() for what, _ in calls])
def test_a_form_the_library_does_not_take_is_unsupported_under_it(name: str, call: Callable[[Any], object]) -> None:
    profile = LIBRARIES[name]
    rules = _dialect.Dialect(profile, _dialect.RULES)
    pattern = ", not " if profile is _dialect.NUMPY else f"under {profile.name}, not "
    with pytest.raises(sr.UnsupportedArgument, match=pattern):
        call(rules)
    token = sr._context.LIBRARY.set(profile)
    try:
        with pytest.raises(sr.UnsupportedArgument):
            call(sr)
    finally:
        sr._context.LIBRARY.reset(token)


@pytest.mark.parametrize("name", list(NARROWED))
def test_every_narrowed_kind_has_an_example(name: str) -> None:
    profile = LIBRARIES[name]
    found = set()
    for _, call in NARROWED[name]:
        try:
            call(_dialect.Dialect(profile, _dialect.RULES))
        except sr.UnsupportedArgument as error:
            found.add(_gate.TABLE[error.rule][error.argument])
    assert found == set(_gate.narrowing(profile))


def test_a_rule_not_held_checks_the_library_s_forms_too() -> None:
    torch = sr.library("torch")
    with pytest.raises(sr.UnsupportedArgument):
        torch.partition((3,), np.array([0, 1]))
    assert isinstance(torch.partition((3,), [0, 1]), sr.Unknown)


def test_a_bug_guard_checks_the_library_s_forms_first() -> None:
    jax = sr.library("jax")
    with pytest.raises(sr.UnsupportedArgument):
        jax.index((3,), (None, np.True_))
    assert isinstance(jax.index((3,), (None, True)), sr.Unknown)


# --- round 4 of the differential testing, as the issue gives it ---------------------------------------------


P = collections.namedtuple("P", "x y")


class OverridesInt(int):
    def __int__(self) -> int:
        return 5


ROUND_4: dict[str, Callable[[], object]] = {
    "a generator as an axis of median": lambda: sr.reduce_shape("median", (2, 3), (x for x in [0])),
    "a string array as a shape": lambda: sr.reshape((6,), np.array(["2", "3"])),
    "a dict as pad widths": lambda: sr.pad((2, 3), {0: 1}),
    "a memoryview of bytes as pad widths": lambda: sr.pad((3,), memoryview(bytes([1]))),
    "a 0-d memoryview as a count": lambda: sr.repeat((3,), memoryview(np.array(2))),
    "an np.matrix as counts": lambda: sr.repeat((3,), np.matrix([[1]])),
    "a namedtuple as a shape": lambda: sr.reshape((6,), P(2, 3)),
    "a namedtuple as counts": lambda: sr.tile((3,), P(1, 2)),
    "a generator of operands": lambda: sr.broadcast(x for x in [(2, 3)]),
    "an iterator as an axis": lambda: sr.reduce((2, 3), iter([0])),
    "a set of operands to concatenate": lambda: sr.concatenate({(2, 3), (2, 4)}, 1),
    "a set of operands to stack": lambda: sr.stack({(2, 3)}),
    "an int subclass overriding __int__": lambda: sr.repeat((3,), OverridesInt(2)),
    "an int subclass overriding __eq__": lambda: sr.tile((3,), Equal(2)),
    "__index__ returning a float in a key": lambda: sr.index((3,), FloatIndex()),
    "__index__ raising in a key": lambda: sr.index((3,), RaisingIndex()),
    "a masked array as counts": lambda: sr.repeat((3,), np.ma.masked_array([2])),
    "a masked array as widths": lambda: sr.pad((3,), np.ma.masked_array([1, 1])),
    "an np.bytes_ as a count": lambda: sr.repeat((3,), np.bytes_(b"2")),
    "a structured scalar as a count": lambda: sr.repeat((3,), np.zeros((), dtype=[("x", np.int64)])[()]),
    "keepdims an array of two": lambda: sr.reduce((2, 3), 0, np.array([0, 1])),
    "keepdims an empty array": lambda: sr.reduce((2, 3), 0, np.array([])),
    "a 2-d empty array as a shape": lambda: sr.reshape((0,), np.zeros((0, 0), np.int64)),
    "a 1-d int array as a shape": lambda: sr.reshape((6,), np.array([2, 3])),
    "a list of axes to median": lambda: sr.reduce_shape("median", (2, 3), [0]),
    "an axis past C int": lambda: sr.reduce((2, 3), 2**31),
    "a size past intp": lambda: sr.reshape((6,), (2**63,)),
    "a uint64 repeat count": lambda: sr.repeat((3,), np.uint64(2)),
    "a NumPy bool keepdims": lambda: sr.reduce((2, 3), 0, np.True_),
    "ragged pad widths": lambda: sr.pad((2, 3), ([1], 1)),
    "mixed bool and int index list": lambda: sr.index((3,), [True, 1]),
    "empty index list": lambda: sr.index((3,), []),
    "nested index list": lambda: sr.index((3,), [[0, 1]]),
    "bytes casting rule": lambda: sr.can_cast("int8", "int16", b"safe"),
}
"""Forms turned away at the gate."""


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")  # np.matrix
@pytest.mark.parametrize("name", list(ROUND_4))
def test_round_4_is_unsupported(name: str) -> None:
    with pytest.raises(sr.UnsupportedArgument):
        ROUND_4[name]()


def test_round_4_in_the_forms_the_rules_support_answers_as_numpy() -> None:
    z = np.zeros
    assert sr.reduce_shape("median", (2, 3), (0,)) == sr.Known(np.median(z((2, 3)), axis=(0,)).shape)
    assert sr.reshape((6,), (2, 3)) == sr.Known(np.reshape(z(6), (2, 3)).shape)
    assert sr.pad((2, 3), ((1, 1), (0, 0))) == sr.Known(np.pad(z((2, 3)), ((1, 1), (0, 0))).shape)
    assert sr.pad((3,), 1) == sr.Known(np.pad(z(3), 1).shape)
    assert sr.repeat((3,), [1]) == sr.Known(np.repeat(z(3), [1]).shape)
    assert sr.library("torch").reduce_shape("sum", (2, 3), [0]) == sr.Known((3,))
