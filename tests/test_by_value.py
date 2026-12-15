"""Python numbers by value, held against the library the rules answer for.

A library's tables hold what it does with a Python int, float or complex at
the probes (`tools/generate_tables.py --check` asks them again). These
tests hold the answers between the probes: at every probe, one either side
of it and values between, each call is made on the library itself. A
`Known` answer must be the library's, a `Refused` one must name a class
the library raises, and an answer for the type `int`, `float` or `complex`
that is not `Unknown` must hold at every value.

By default the library is NumPy. `SHAPERULES_ORACLE=torch`, `jax32`,
`jax64` or `mlx` asks the rules answering for that library, as
`sr.library` gives them, and calls it, JAX eagerly, where it is installed
(`docs/contributing.md`, "Compare with torch and JAX"); CI runs them with
the swapped property tests.
"""
from __future__ import annotations

import importlib.util
import itertools
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

import shaperules as sr
from shaperules import Known, Refused, Unknown, _dialect
from shaperules._libraries import NUMPY

from . import oracle

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = oracle.LIBRARY
MEASURED = _dialect.MEASURED.get(LIBRARY)
if LIBRARY != "numpy" and MEASURED is None:
    pytest.skip(f"the rules have no profile of {LIBRARY}", allow_module_level=True)

PROFILE = NUMPY if MEASURED is None else MEASURED[0]
TYPES = PROFILE.types
rules: Any = sr if MEASURED is None else oracle._dialect_of(LIBRARY)
"""The rules answering for the library: the module for NumPy, and for another its `Dialect`."""


def load_generator() -> Any:
    module = sys.modules.get("generate_tables")
    if module is None:
        spec = importlib.util.spec_from_file_location("generate_tables", ROOT / "tools" / "generate_tables.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["generate_tables"] = module
        spec.loader.exec_module(module)
    return module


generator = load_generator()
_made: dict[str, Any] = {}


def library() -> Any:
    """The library's adapter, seen through its own types; made on first use, in the worker that asks."""
    if "own" not in _made:
        _made["own"] = generator.Own(oracle._library())
    return _made["own"]


INTS, FLOATS, COMPLEXES = TYPES.int_values, TYPES.float_values, TYPES.complex_values
assert INTS is not None and FLOATS is not None and COMPLEXES is not None

# Python ints at and around every probe, and between them.
INT_VALUES = sorted(
    set(INTS.probes)
    | {p + d for p in INTS.probes for d in (-1, 1)}
    | {
        sign * 2**k + d
        for k in (3, 7, 10, 20, 40, 62, 65, 100, 500, 1023, 1024, 1025, 2000)
        for sign in (1, -1)
        for d in (-1, 0, 1)
    }
    | {3, -3, 100, -100, 200, 1000, -1000, 40_000, 3_000_000_000, 2**70, -(2**70)}
)
PAIR_VALUES = [-(2**1030), -(2**64), -(2**63) - 1, -(2**63), -129, -1, 0, 1, 2, 255, 2**31, 2**63, 2**64, 2**1030]
# Python floats at every probe, between each two and beyond the outermost.
_FINITE = [p for p in FLOATS.probes if p == p and abs(p) != float("inf")]
FLOAT_VALUES = [
    *FLOATS.probes,
    *((a + b) / 2 for a, b in itertools.pairwise(_FINITE)),
    2.0, -2.0, 0.5, -0.5, 3.0, 100.0, 65519.0, 65521.0, 3.3e38, 1e39, 1e305, -1e305, 1e-320,
]
COMPLEX_VALUES = [
    *COMPLEXES.probes, 3j, 0.5j, 2 + 0j, -1 + 0j, 1 - 1j, 1e300j, complex(1e300, -1e300),
    complex(float("inf"), float("nan")), complex(0.0, float("inf")),
]
VALUES: dict[type, list[Any]] = {int: INT_VALUES, float: FLOAT_VALUES, complex: COMPLEX_VALUES}
SMALL = {int: 1, float: 1.0, complex: 1j}
OTHER = "not covered"


def real(function: Any, *args: Any) -> Any:
    """What the library gives: the exception it raises, or the names of the outputs' types."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = function(*args)
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return error
    outputs = result if isinstance(result, tuple) else (result,)
    return tuple(library().dtype_name(out) or OTHER for out in outputs)


def agrees(answer: Any, got: Any) -> bool:
    """Whether the library did what the answer says; an `Unknown` claims nothing."""
    if isinstance(answer, Refused):
        return isinstance(got, Exception) and answer.refusal.raises in {c.__name__ for c in type(got).__mro__}
    if isinstance(answer, Known):
        value = answer.value if isinstance(answer.value, tuple) else (answer.value,)
        return bool(got == value)
    return True


def stand_in(operand: Any, shape: tuple[int, ...] = (1,)) -> Any:
    """An operand as the tables stand for it: an array of ones, or the small Python number of a type."""
    if isinstance(operand, str):
        return library().ones(shape, operand)
    return SMALL.get(operand, operand)


def functions() -> dict[str, Any]:
    """The library's ufuncs that have tables by value, each call once under one of NumPy's names."""
    seen: dict[int, str] = {}
    for name in sorted(INTS.cells):
        if not library().calls(name):
            continue
        seen.setdefault(id(library().calls(name)[0].function), name)
    return {name: library().call(name) for name in sorted(seen.values())}


UFUNCS = sorted({**TYPES.unary, **TYPES.binary})
OPERATORS = sorted(TYPES.operators)
POWER_NAMES = ("pow", "power")
"""NumPy's names for `np.power`: its Python int exponent compiles one XLA program per value."""
POWER_TYPES = tuple(t for t in TYPES.names if t.startswith("float8")) + tuple(
    t for t in TYPES.names if not t.startswith("float8")
)
"""`TYPES.names` with the costly `float8` types first, so xdist workers start them at once."""


def arity(name: str) -> int:
    return 1 if name in TYPES.unary else 2


def _canonical(name: str) -> str:
    ufunc = getattr(generator.np, name, None)
    return str(ufunc.__name__) if ufunc is not None else name


def _ufunc_order(names: list[str]) -> list[str]:
    """Order ufuncs heaviest first: `power`, binary operators, other binary ufuncs, then unary."""
    operator_set = set(OPERATORS)
    return sorted(
        names,
        key=lambda n: (
            0 if n in POWER_NAMES else 1 if arity(n) == 2 and n in operator_set else 2 if arity(n) == 2 else 3,
            n,
        ),
    )


UFUNCS_ORDERED = _ufunc_order(UFUNCS)
OPERATORS_ORDERED = _ufunc_order(OPERATORS)


def _other_id(other: Any) -> str:
    return other.__name__ if isinstance(other, type) else str(other)


def _ufunc_params(names: list[str]) -> list[Any]:
    return [pytest.param(n, marks=pytest.mark.xdist_group(f"ufunc:{_canonical(n)}")) for n in names]


def _product_params() -> list[Any]:
    return [pytest.param(n, marks=pytest.mark.xdist_group(f"product:{n}")) for n in sorted(TYPES.products)]


def _every_python_value_params() -> list[Any]:
    """Split `power` with Python `int` by operand type, keeping function and operator in one xdist group."""
    params: list[Any] = []
    for name in UFUNCS_ORDERED:
        if name in POWER_NAMES:
            for other in (*POWER_TYPES, int, float, complex):
                key = _other_id(other)
                params.append(
                    pytest.param(
                        name, int, other, id=f"int-{name}-{key}", marks=pytest.mark.xdist_group(f"power:{key}")
                    )
                )
    for scalar in (int, float, complex):
        for name in UFUNCS_ORDERED:
            if name in POWER_NAMES and scalar is int:
                continue
            params.append(
                pytest.param(
                    name, scalar, None, id=f"{scalar.__name__}-{name}",
                    marks=pytest.mark.xdist_group(f"ufunc:{_canonical(name)}"),
                )
            )
    return params


def _zero_d_beside_number_params() -> list[Any]:
    params: list[Any] = []
    for name in UFUNCS_ORDERED:
        if name in POWER_NAMES:
            for a in POWER_TYPES:
                params.append(pytest.param(name, a, id=f"{name}-{a}", marks=pytest.mark.xdist_group(f"power:{a}")))
    for name in UFUNCS_ORDERED:
        if arity(name) == 2 and name not in POWER_NAMES:
            params.append(pytest.param(name, None, id=name, marks=pytest.mark.xdist_group(f"ufunc:{_canonical(name)}")))
    return params


def _operator_with_number_params() -> list[Any]:
    params: list[Any] = []
    for name in OPERATORS_ORDERED:
        if name in POWER_NAMES:
            for other in POWER_TYPES:
                params.append(
                    pytest.param(
                        name, int, other, id=f"int-{name}-{other}", marks=pytest.mark.xdist_group(f"power:{other}")
                    )
                )
    for scalar in (int, float, complex):
        for name in OPERATORS_ORDERED:
            if arity(name) != 2 or (name in POWER_NAMES and scalar is int):
                continue
            params.append(
                pytest.param(
                    name, scalar, None, id=f"{scalar.__name__}-{name}",
                    marks=pytest.mark.xdist_group(f"ufunc:{_canonical(name)}"),
                )
            )
    return params


def asked_here(name: str) -> Any:
    """The library's call for a ufunc, or a skip for a name that is another name's function."""
    found = functions()
    if name not in found:
        pytest.skip(f"{name} is the function of another name")
    return found[name]


def costly(name: str, position: int, value: Any) -> bool:
    """A call JAX takes seconds to make: an int exponent of hundreds of bits, compiled to a multiplication a bit.

    Up to 66 bits, past each window's edge, an exponent is asked beside
    every operand. A longer one is asked beside a `float32` array, and
    `PAST_THE_PROBES` beside three integer bases too (`skipped`).
    """
    return (LIBRARY.startswith("jax") and name in ("pow", "power") and position == 1
            and type(value) is int and value.bit_length() > 66)


PAST_THE_PROBES = frozenset(
    {2**70, -(2**70), 2**100, INTS.probes[-1], INTS.probes[-1] + 1, 2**1025, INTS.probes[0] - 1}
)
"""The long exponents asked of JAX beside an integer base: the last probe and values past it, and between."""
INTEGER_BASES = ("bool", "int8", "uint32")


def skipped(name: str, position: int, value: Any, other: Any) -> bool:
    """Whether a costly call is left out: all but those beside `float32`, and a few beside an integer base."""
    if not costly(name, position, value) or other == "float32":
        return False
    return not (other in INTEGER_BASES and value in PAST_THE_PROBES)


@pytest.mark.parametrize(("name", "scalar", "only_other"), _every_python_value_params())
def test_every_python_value_is_the_librarys(name: str, scalar: type, only_other: Any) -> None:
    """Each value of a Python number beside each other operand, and its type against every value."""
    function = asked_here(name)
    count = arity(name)
    if only_other is not None:
        others: list[Any] = [only_other]
    else:
        others = [*TYPES.names, int, float, complex] if count == 2 else [None]
    for other, position in itertools.product(others, range(count)):
        args: list[Any] = [other] * count
        args[position] = scalar
        typed = rules.ufunc_dtypes(name, *args)
        outcomes = []
        for value in VALUES[scalar]:
            if skipped(name, position, value, other):
                continue
            args[position] = value
            answer = rules.ufunc_dtypes(name, *args)
            got = real(function, *(value if i == position else stand_in(a) for i, a in enumerate(args)))
            assert agrees(answer, got), (name, args, answer, got)
            if isinstance(answer, Unknown) and answer.likely is not None and other in (int, float, complex):
                # Beside the type of another number, likely is for a small one, which `stand_in` is.
                assert agrees(answer.likely, got), (name, args, answer, got)
            outcomes.append(got)
        args[position] = scalar
        if not isinstance(typed, Unknown):
            # The type alone is a proof: every value gives it.
            assert all(agrees(typed, got) for got in outcomes), (name, args, typed)


@pytest.mark.parametrize("name", _ufunc_params([n for n in UFUNCS_ORDERED if arity(n) == 2]))
def test_two_python_int_values_are_the_librarys(name: str) -> None:
    function = asked_here(name)
    for a, b in itertools.product(PAIR_VALUES, repeat=2):
        answer = rules.ufunc_dtypes(name, a, b)
        got = real(function, a, b)
        assert agrees(answer, got), (name, a, b, answer, got)
        for typed in ((int, b), (a, int)):
            claim = rules.ufunc_dtypes(name, *typed)
            if not isinstance(claim, Unknown):
                assert agrees(claim, got), (name, typed, claim, got)


@pytest.mark.parametrize("name", _ufunc_params([n for n in UFUNCS_ORDERED if arity(n) == 2]))
def test_a_python_int_beside_a_python_float_or_complex_is_the_librarys(name: str) -> None:
    function = asked_here(name)
    mixed = [1.0, -0.0, 65520.0, 1e300, float("inf"), float("nan"), 1j, 1 + 0j, 2j]
    for value, other in itertools.product(PAIR_VALUES, mixed):
        for args in ((value, other), (other, value)):
            answer = rules.ufunc_dtypes(name, *args)
            got = real(function, *args)
            assert agrees(answer, got), (name, args, answer, got)


BOOLS_BESIDE: list[Any] = [2, -1, 2**31, 2**63, 2**64, 1.5, 1j, True, False, int, float, complex]


@pytest.mark.parametrize("name", _ufunc_params(UFUNCS_ORDERED))
def test_a_python_bool_value_is_the_librarys(name: str) -> None:
    """`True` and `False` given as themselves: alone, beside an array of each type, and beside Python numbers.

    Under NumPy a Python bool is an array of `bool`. Under another library
    the rules answer `Unknown`, which claims nothing, and this holds any
    answer they come to give.
    """
    function = asked_here(name)
    count = arity(name)
    others: list[Any] = [*TYPES.names, *BOOLS_BESIDE] if count == 2 else [None]
    for other, position, value in itertools.product(others, range(count), (True, False)):
        args: list[Any] = [other] * count
        args[position] = value
        answer = rules.ufunc_dtypes(name, *args)
        got = real(function, *(a if i == position else stand_in(a) for i, a in enumerate(args)))
        assert agrees(answer, got), (name, args, answer, got)


def promoted(*operands: Any) -> Any:
    """The library's own `result_type`, a type's name standing for an array of it; None where it has no such call."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (library().result_type(*operands),)
    except oracle._state["module"].NoCounterpart:
        return None
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return error


def alone(value: Any) -> Any:
    """The type of the array the library makes of a Python number alone."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            name = library().scalar_type(value)
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return error
    return (name if name in TYPES.names else OTHER,)


def test_result_type_of_python_int_values_is_the_librarys() -> None:
    # Beside each type, a small Python number, and ints that change the answer under some library.
    others: list[Any] = [*TYPES.names, 2, 1.5, 1j, True, 2**63, 2**64, -(2**63) - 1, 2**1030]
    library()
    for other in others:
        typed = rules.result_type(other, int)
        for value in INT_VALUES:
            for operands in ((other, value), (value, other)):
                got = promoted(*operands)
                if got is None:
                    continue
                answer = rules.result_type(*operands)
                assert agrees(answer, got), (operands, answer, got)
                if not isinstance(typed, Unknown):
                    assert agrees(typed, got), (other, value, typed, got)
    # Three operands, where the library has a call that promotes them together.
    for value in PAIR_VALUES:
        for operands in (("int8", value, 1.5), (value, 1.5, 1j), ("float32", "int8", value), (value, 2, "uint8")):
            got = promoted(*operands)
            if got is not None:
                answer = rules.result_type(*operands)
                assert agrees(answer, got), (operands, answer, got)
    typed = rules.result_type(int)
    default = Known(PROFILE.dtypes.WEAK_DEFAULT[int])
    if not PROFILE.dtypes.numbers_promoted:
        # MLX's `result_type` takes arrays and element types only.
        assert isinstance(typed, Refused) and typed.refusal.kind == "no-promotion"
    elif not PROFILE.numbers_alone_promoted:
        # The Array API's `result_type` needs an array or an element type beside the numbers.
        assert isinstance(typed, Refused) and typed.refusal.kind == "numbers-alone"
    elif PROFILE.lone_int_by_value:
        assert isinstance(typed, Unknown) and typed.likely == default
    else:
        # JAX's `result_type` makes no array of the int: the default integer, whatever the value.
        assert typed == default
    for value in INT_VALUES:
        answer = rules.result_type(value)
        got = alone(value) if PROFILE.lone_int_by_value else promoted(value)
        assert agrees(answer, got), (value, answer, got)
        if isinstance(answer, Unknown):
            # Only where the library makes what is not an array of a type covered.
            assert got == (OTHER,), (value, answer, got)
    for value in [*FLOAT_VALUES, *COMPLEX_VALUES, True, False]:
        # MLX's `result_type` refuses any Python number, alone too, and the Array API's one alone.
        got = alone(value) if PROFILE.dtypes.numbers_promoted and PROFILE.numbers_alone_promoted else promoted(value)
        assert agrees(rules.result_type(value), got), value


@pytest.mark.parametrize("name", _product_params())
def test_product_of_python_int_values_is_the_librarys(name: str) -> None:
    function = library().call(name)
    call = (lambda a, b: function(a, b, 0)) if name == "tensordot" else function
    values = INT_VALUES if name in ("matmul", "vecdot") else INT_VALUES[::4]
    for other, value in itertools.product([*TYPES.names, 1.0, 2], values):
        typed_other = type(other) if not isinstance(other, str) else other
        for args in ((other, value), (value, other)):
            answer = rules.product_dtype(name, *args)
            got = real(call, *(stand_in(x, (2,)) for x in args))
            assert agrees(answer, got), (name, args, answer, got)
            typed = rules.product_dtype(name, *(int if x is value else typed_other for x in args))
            if not isinstance(typed, Unknown) and other != 2:
                assert agrees(typed, got), (name, args, typed, got)
    for a, b in itertools.product(PAIR_VALUES, repeat=2):
        answer = rules.product_dtype(name, a, b)
        got = real(call, a, b)
        assert agrees(answer, got), (name, a, b, answer, got)
        # A value beside the type `int`: an answer is a proof for every value of the other.
        for claim in (rules.product_dtype(name, a, int), rules.product_dtype(name, int, b)):
            if not isinstance(claim, Unknown):
                assert agrees(claim, got), (name, a, b, claim, got)
    for other, value in itertools.product([*TYPES.names, *BOOLS_BESIDE], (True, False)):
        for args in ((other, value), (value, other)):
            answer = rules.product_dtype(name, *args)
            got = real(call, *(stand_in(x, (2,)) for x in args))
            assert agrees(answer, got), (name, args, answer, got)


def test_a_refusal_by_value_names_its_kind_and_class() -> None:
    """The kinds by value, by one example each of what the library was measured to do."""
    if LIBRARY == "numpy":
        overflow = rules.ufunc_dtype("add", "uint8", 300)
        assert overflow.refusal.kind == "int-overflow" and overflow.refusal.raises == "OverflowError"
        assert "NumPy" in overflow.refusal.message
        power = rules.ufunc_dtype("power", "int8", -1)
        assert (power.refusal.kind, power.refusal.raises) == ("negative-power", "ValueError")
        assert rules.ufunc_dtype("power", "float16", 1e300) == Known("float16")
        assert rules.result_type("int8", 2**100) == Known("int8")
    elif LIBRARY == "torch":
        assert rules.ufunc_dtype("add", "int8", 1000) == Known("int8")  # wrapped
        assert rules.ufunc_dtype("add", "float32", 2**63) == Known("float32")
        overflow = rules.ufunc_dtype("add", "int8", 2**64)
        assert (overflow.refusal.kind, overflow.refusal.raises) == ("int-overflow", "OverflowError")
        assert "torch" in overflow.refusal.message
        power = rules.ufunc_dtype("power", "int8", -1)
        assert (power.refusal.kind, power.refusal.raises) == ("negative-power", "RuntimeError")
        for refused in (
            rules.ufunc_dtype("power", "int8", 128),  # a checked conversion
            rules.ufunc_dtype("add", "bool", 2**63),  # read as a uint64
            rules.ufunc_dtype("power", "float16", 1e300),  # a Python float, checked too
            rules.result_type("bool", 2**63),
        ):
            assert (refused.refusal.kind, refused.refusal.raises) == ("int-value", "RuntimeError"), refused
        assert rules.ufunc_dtype("power", "float16", 65504.0) == Known("float16")
        # A complex by its value: torch has no complex32 power but for a complex that is a real number.
        assert rules.ufunc_dtype("power", "float16", 2j).refusal.kind == "no-loop"
        assert rules.ufunc_dtype("power", "float16", 1 + 0j) == Known("complex32")
        assert isinstance(rules.ufunc_dtype("power", "float16", complex), Unknown)
        assert isinstance(rules.ufunc_dtype("power", "float16", float), Unknown)
        assert isinstance(rules.ufunc_dtype("floor_divide", "int8", 384), Unknown)  # between two probes
        assert rules.result_type("int8", 2**64).refusal.kind == "int-overflow"
        lone = rules.result_type(2**63)
        assert (lone.refusal.kind, lone.refusal.raises) == ("int-value", "ValueError")
        assert isinstance(rules.product_dtype("dot", "int8", 5), Refused)
    elif LIBRARY == "mlx":
        # A Python int is converted to the array's type, checked: 1000 does not fit an int8.
        assert rules.ufunc_dtype("add", "int8", 127) == Known("int8")
        overflow = rules.ufunc_dtype("add", "int8", 1000)
        assert (overflow.refusal.kind, overflow.refusal.raises) == ("int-value", "ValueError")
        assert "mlx" in overflow.refusal.message
        assert rules.ufunc_dtype("add", "float32", 2**31) == Known("float32")
        # An int past int64 is a `RuntimeError`, `std::bad_cast`.
        wide = rules.ufunc_dtype("add", "float32", 2**63)
        assert (wide.refusal.kind, wide.refusal.raises) == ("int-value", "RuntimeError")
        assert rules.ufunc_dtype("power", "int8", -1) == Known("int8")
        assert rules.ufunc_dtype("power", "float16", 1e300) == Known("float16")
        typed = rules.ufunc_dtype("add", "float32", int)
        assert isinstance(typed, Unknown) and typed.likely == Known("float32")
        assert rules.result_type("int8", 1).refusal.kind == "no-promotion"  # type: ignore[union-attr]
    elif LIBRARY == "array-api-strict":
        # A Python int must fit the array's type, and a float meets floats only.
        assert rules.ufunc_dtype("add", "int8", 127) == Known("int8")
        overflow = rules.ufunc_dtype("add", "int8", 1000)
        assert (overflow.refusal.kind, overflow.refusal.raises) == ("int-overflow", "OverflowError")
        assert "array-api-strict" in overflow.refusal.message
        assert rules.ufunc_dtype("add", "float32", 2**63) == Known("float32")
        assert rules.ufunc_dtype("add", "int8", 1.5).refusal.kind == "no-loop"  # type: ignore[union-attr]
        power = rules.ufunc_dtype("power", "int8", -1)
        assert (power.refusal.kind, power.refusal.raises) == ("negative-power", "ValueError")
        # A shift by a negative count is refused before anything else is read.
        shift = rules.ufunc_dtype("bitwise_left_shift", "int8", -1)
        assert (shift.refusal.kind, shift.refusal.raises) == ("int-value", "ValueError")
        typed = rules.ufunc_dtype("add", "float32", int)
        assert isinstance(typed, Unknown) and typed.likely == Known("float32")
        assert rules.result_type("int8", 1) == Known("int8")
        assert rules.result_type("int8", 1000).refusal.kind == "int-overflow"  # type: ignore[union-attr]
        alone_ = rules.result_type(1)
        assert (alone_.refusal.kind, alone_.refusal.raises) == ("numbers-alone", "ValueError")
    else:
        default = PROFILE.dtypes.WEAK_DEFAULT[int]
        edge = 2**31 if default == "int32" else 2**63
        assert rules.ufunc_dtype("add", "int8", 1000) == Known("int8")  # wrapped
        assert rules.ufunc_dtype("add", "float32", edge - 1) == Known("float32")
        overflow = rules.ufunc_dtype("add", "float32", edge)
        assert (overflow.refusal.kind, overflow.refusal.raises) == ("int-overflow", "OverflowError")
        assert "JAX" in overflow.refusal.message
        power = rules.ufunc_dtype("power", "int8", -1)
        assert (power.refusal.kind, power.refusal.raises) == ("negative-power", "TypeError")
        assert rules.ufunc_dtype("power", "int8", 2**70) == Known("int8")
        assert rules.ufunc_dtype("power", "float16", 1e300) == Known("float16")
        typed = rules.ufunc_dtype("add", "float32", int)
        assert isinstance(typed, Unknown) and typed.likely == Known("float32")
        assert rules.result_type("int8", 2**100) == Known("int8")
        assert rules.result_type(edge - 1) == rules.result_type(edge) == Known(default)  # no array is made
        assert rules.product_dtype("inner", "int8", 5) == Known("int8")
        assert rules.product_dtype("inner", "int8", edge).refusal.kind == "int-overflow"


@pytest.mark.skipif(not LIBRARY.startswith("jax"), reason="JAX's bug")
@pytest.mark.parametrize("name", ["isfinite", "isinf"])
def test_jax_answers_an_int_past_its_default_integer_by_what_ran_before(name: str) -> None:
    """The bug `_dialect.JAX_BUGS` keeps from `ufunc_dtype`: when this fails, JAX has fixed it, and the guard goes."""
    default = PROFILE.dtypes.WEAK_DEFAULT[int]
    edge = 2**31 if default == "int32" else 2**63
    for value in (edge, -edge - 1, 2**70):
        for rule in (rules.ufunc_dtype, rules.ufunc_dtypes):
            answer = rule(name, value)
            assert isinstance(answer, Unknown) and "what ran before" in answer.reason, answer
    assert rules.ufunc_dtype(name, edge - 1) == Known("bool")
    # The tables hold the traced answer, a refusal; called after a call with an int that fits, JAX answers.
    token = sr._context.LIBRARY.set(PROFILE)
    try:
        traced = sr.ufunc_dtype(name, edge)
    finally:
        sr._context.LIBRARY.reset(token)
    assert isinstance(traced, Refused) and traced.refusal.kind == "int-overflow"
    # In a process of its own, since the answer is by what ran before: the int past the window raises
    # where it is the function's first call, and answers after a call with an int that fits.
    other = "isinf" if name == "isfinite" else "isfinite"
    script = (
        "import jax, jax.numpy as jnp\n"
        f"jax.config.update('jax_enable_x64', {default == 'int64'})\n"
        "def ask(function, value):\n"
        "    try:\n"
        "        return str(function(value).dtype)\n"
        "    except OverflowError:\n"
        "        return 'OverflowError'\n"
        f"print(ask(jnp.{other}, {edge}), ask(jnp.{name}, 5), ask(jnp.{name}, {edge}))\n"
    )
    environment = {**os.environ, "JAX_PLATFORMS": "cpu"}
    done = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True, env=environment)
    assert done.stdout.split() == ["OverflowError", "bool", "bool"], done.stdout


# --- Operands with no axes, and operators ------------------------------------

ZeroD = sr.dtypes.ZeroD

ASKED: tuple[str, ...] = TYPES.names
"""The types an operand with no axes is asked in beside each other: every one, but under JAX a few of each kind.

Called eagerly, JAX compiles each call for its shapes and types, some ten
milliseconds a cell, and a cell with a 0-d operand is a cell of its own.
Under JAX the other types are asked too, each beside itself and beside
the types of `PARTNERS` in either place (`PAIRS`), and beside a Python
number at the values of `FEWEST`.
"""
PARTNERS = ("int32", "float32")
if LIBRARY.startswith("jax"):
    ASKED = tuple(n for n in TYPES.names if n in (
        "bool", "int8", "int32", "int64", "uint8", "float16", "float32", "float64", "complex64"))
SAMPLED = tuple(n for n in TYPES.names if n not in ASKED)
PAIRS: list[tuple[str, str]] = [
    *itertools.product(ASKED, repeat=2),
    *((a, a) for a in SAMPLED),
    *(pair for a in SAMPLED for b in PARTNERS for pair in ((a, b), (b, a))),
]
"""The pairs of types asked with a 0-d operand: every type is in one, in each place."""

# Beside a 0-d operand, a Python number is asked at its probes and a few values between.
FEWER: dict[type, list[Any]] = {
    int: sorted({*INTS.probes, *PAIR_VALUES, 3, 100, 1000, 40_000, -129, 2**62}),
    float: [*FLOATS.probes, 2.0, 65519.0, 1e39],
    complex: [*COMPLEXES.probes, 3j, 2 + 0j],
}
# And beside a 0-d operand of a type of `SAMPLED`, at a few values either side of each edge a library has.
FEWEST: dict[type, list[Any]] = {
    int: [1, 2, -1, 0, 255, 256, 70_000, -40_000, 2**31, 2**40, 2**63 - 1, 2**63, 2**64, -(2**63) - 1, 2**70],
    float: [1.5, 2.0, 65519.0, 1e39, float("inf"), float("nan")],
    complex: [1j, 2 + 0j, 1e300j],
}


def fewer(dtype: str, scalar: type) -> list[Any]:
    """The values of a Python number asked beside a 0-d operand of a type."""
    return FEWER[scalar] if dtype in ASKED else FEWEST[scalar]


POWERS = ("pow", "power", "float_power")
HELD = (1, 2, 0, -1, 0.5)
"""The values a 0-d operand holds when the library is asked: no answer may depend on which."""
_HOLDS = {"b": (1, 0), "u": (1, 2, 0), "i": (1, 2, 0, -1), "f": HELD, "c": HELD}
_filled: dict[tuple[str, tuple[int, ...], Any], Any] = {}


def held(operands: Any) -> list[Any]:
    """The values of `HELD` that every 0-d operand among `operands` can hold; 1 alone where there is none."""
    values = list(HELD)
    for operand in operands:
        if isinstance(operand, ZeroD):
            kind = PROFILE.dtypes.DTYPE_INFO[PROFILE.dtypes.canonical(operand.dtype)][0]
            values = [value for value in values if value in _HOLDS[kind]]
    return values if any(isinstance(operand, ZeroD) for operand in operands) else [1]


def filled(dtype: str, shape: tuple[int, ...], value: Any) -> Any:
    """An array of a type and shape holding `value` in every element, or None where the library cannot make it."""
    key = (dtype, shape, value)
    if key not in _filled:
        ones = library().ones(shape, dtype)
        if value == 1:
            _filled[key] = ones
        else:
            modules = {"numpy": "numpy", "torch": "torch", "mlx": "mlx.core", "array-api-strict": "array_api_strict"}
            module = modules.get(LIBRARY, "jax.numpy")
            xp = importlib.import_module(module)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    made = xp.full_like(ones, value)
                assert library().dtype_name(made) == library().dtype_name(ones) and tuple(made.shape) == shape
                _filled[key] = made
            except Exception:  # noqa: BLE001 - a type the library makes but cannot fill, as torch's float8
                _filled[key] = None
    return _filled[key]


def given(operand: Any, shape: tuple[int, ...] = (1,), value: Any = 1) -> Any:
    """An operand as the library is given it: an array with no axes holding `value` for a `ZeroD`, or `stand_in`'s."""
    if isinstance(operand, ZeroD):
        return filled(operand.dtype, (), value)
    return stand_in(operand, shape)


OF_THE_DATA = ("negative integer powers", "ZeroDivisionError", "is only defined for x2 >= 0")
"""What a library says when it refuses the values its arrays hold, which no rule here reads.

array-api-strict refuses a shift by an array that holds a negative count.
"""


def of_the_data(got: Any, value: Any) -> bool:
    """Whether a refusal is for the values the arrays hold, whatever their axes.

    NumPy and torch refuse an integer array to a negative integer power,
    and torch an integer array divided by zero. An array with axes
    holding the same values is refused the same way: the refusal is the
    data's, not for the operand having no axes.
    """
    return isinstance(got, Exception) and value != 1 and any(said in str(got) for said in OF_THE_DATA)


def answers(function: Any, form: Any, shape: tuple[int, ...] = (1,)) -> list[tuple[Any, Any]]:
    """What the library gives for the operands of `form`, once for each value their 0-d operands can hold.

    A refusal for the values themselves is left out (`of_the_data`).
    """
    found = []
    for value in held(form):
        operands = [given(x, shape, value) for x in form]
        if any(operand is None for operand in operands):
            continue
        got = real(function, *operands)
        if not of_the_data(got, value):
            found.append((value, got))
    return found


def spelled(operand: Any) -> Any:
    """An operand as the adapter's `result_type` takes it: `0d:int64` for an array with no axes."""
    return f"0d:{operand.dtype}" if isinstance(operand, ZeroD) else operand


def with_no_axes(a: str, b: str) -> list[tuple[Any, Any]]:
    """Two types with a 0-d operand in either place and both."""
    return [(a, ZeroD(b)), (ZeroD(a), b), (ZeroD(a), ZeroD(b))]


def holds(ask: Any, function: Any, args: list[Any], position: int, scalar: type, values: list[Any],
          skip: Any = None, every: bool = False) -> None:
    """Each value of a Python number at `position` among `args` against the library, and its type against them all."""
    typed = ask(*args)
    outcomes = []
    # A 0-d operand beside the number holds each of its values in turn, and each of them beside a power.
    cycle = held(args)
    for at, value in enumerate(values):
        if skip is not None and skip(value):
            continue
        operands = [value if i == position else a for i, a in enumerate(args)]
        answer = ask(*operands)
        for inside in cycle if every else [cycle[at % len(cycle)]]:
            made = [a if i == position else given(a, value=inside) for i, a in enumerate(operands)]
            if any(operand is None for operand in made):
                continue
            got = real(function, *made)
            if of_the_data(got, inside):
                continue
            assert agrees(answer, got), (operands, inside, answer, got)
            outcomes.append(got)
    if not isinstance(typed, Unknown):
        assert all(agrees(typed, got) for got in outcomes), (args, typed)


@pytest.mark.parametrize("name", _ufunc_params(UFUNCS_ORDERED))
def test_an_operand_with_no_axes_is_the_librarys(name: str) -> None:
    """A 0-d operand of a ufunc, in either place and both, beside each type: the answer is the library's."""
    function = asked_here(name)
    if arity(name) == 1:
        forms: list[tuple[Any, ...]] = [(ZeroD(a),) for a in TYPES.names]
    else:
        forms = [form for a, b in PAIRS for form in with_no_axes(a, b)]
    for form in forms:
        answer = rules.ufunc_dtypes(name, *form)
        for value, got in answers(function, form):
            assert agrees(answer, got), (name, form, value, answer, got)


@pytest.mark.parametrize(("name", "only_dtype"), _zero_d_beside_number_params())
def test_an_operand_with_no_axes_beside_a_python_number_is_the_librarys(name: str, only_dtype: str | None) -> None:
    """A Python number by its value, and as its type, beside a 0-d operand of each type, and a Python bool."""
    function = asked_here(name)
    dtypes = (only_dtype,) if only_dtype is not None else TYPES.names
    for a, position, scalar in itertools.product(dtypes, range(2), (int, float, complex)):
        args: list[Any] = [ZeroD(a), ZeroD(a)]
        args[position] = scalar
        holds(lambda *operands: rules.ufunc_dtypes(name, *operands), function, args, position, scalar,
              fewer(a, scalar), skip=lambda value, position=position: costly(name, position, value),
              every=name in POWERS)
    for a, position, value in itertools.product(dtypes, range(2), (True, False)):
        args = [ZeroD(a), ZeroD(a)]
        args[position] = value
        answer = rules.ufunc_dtypes(name, *args)
        got = real(function, *(x if i == position else given(x) for i, x in enumerate(args)))
        assert agrees(answer, got), (name, args, answer, got)


def operators() -> dict[str, Any]:
    """The ufuncs whose operator has a row, each operator once under one of NumPy's names, with its function."""
    seen: dict[str, str] = {}
    for name in sorted(TYPES.operators):
        seen.setdefault(getattr(generator.np, name).__name__, name)
    return {name: generator.operator_of(name) for name in sorted(seen.values())}


def operator_here(name: str) -> Any:
    found = operators()
    if name not in found:
        pytest.skip(f"{name} is the operator of another name")
    return found[name]


@pytest.mark.parametrize("name", _ufunc_params(OPERATORS_ORDERED))
def test_an_operator_of_arrays_is_the_librarys(name: str) -> None:
    """`a + b` of two arrays of each type, and with a 0-d operand in either place and both; `-a` of one."""
    function = operator_here(name)
    if arity(name) == 1:
        forms: list[tuple[Any, ...]] = [form for a in TYPES.names for form in ((a,), (ZeroD(a),))]
    else:
        forms = [(a, b) for a, b in itertools.product(TYPES.names, repeat=2)]
        forms += [form for a, b in PAIRS for form in with_no_axes(a, b)]
    for form in forms:
        answer = rules.ufunc_dtypes(name, *form, operator=True)
        one = rules.ufunc_dtype(name, *form, operator=True)
        for value, got in answers(function, form):
            assert agrees(answer, got), (name, form, value, answer, got)
            assert agrees(one, got), (name, form, value, one, got)


@pytest.mark.parametrize(("name", "scalar", "only_other"), _operator_with_number_params())
def test_an_operator_with_a_python_number_is_the_librarys(name: str, scalar: type, only_other: str | None) -> None:
    """`a + 2` and `2 + a`: each value of a Python number on either side of an array of each type, and its type.

    Beside a 0-d operand too, at fewer values.
    """
    function = operator_here(name)
    others = (only_other,) if only_other is not None else TYPES.names

    def ask(*operands: Any) -> Any:
        return rules.ufunc_dtypes(name, *operands, operator=True)

    for other, position in itertools.product(others, range(2)):
        args: list[Any] = [other, other]
        args[position] = scalar
        holds(ask, function, args, position, scalar, VALUES[scalar],
              skip=lambda value, position=position, other=other: skipped(name, position, value, other))
    for other, position in itertools.product(others, range(2)):
        args = [ZeroD(other), ZeroD(other)]
        args[position] = scalar
        holds(ask, function, args, position, scalar, fewer(other, scalar),
              skip=lambda value, position=position: costly(name, position, value), every=name in POWERS)


@pytest.mark.parametrize("name", _ufunc_params(OPERATORS_ORDERED))
def test_an_operator_of_python_numbers_alone_is_pythons_own(name: str) -> None:
    """No array is among the operands, so no library answers: `Unknown`. And a Python bool beside an array."""
    function = operator_here(name)
    numbers: list[Any] = [1, 2.5, 1j, True, int, float, complex]
    if arity(name) == 1:
        for number in numbers:
            assert isinstance(rules.ufunc_dtypes(name, number, operator=True), Unknown), (name, number)
        return
    for a, b in itertools.product(numbers, repeat=2):
        assert isinstance(rules.ufunc_dtypes(name, a, b, operator=True), Unknown), (name, a, b)
    for other, position, value in itertools.product([*TYPES.names, *map(ZeroD, TYPES.names)], range(2), (True, False)):
        args: list[Any] = [other, other]
        args[position] = value
        answer = rules.ufunc_dtypes(name, *args, operator=True)
        got = real(function, *(x if i == position else given(x) for i, x in enumerate(args)))
        assert agrees(answer, got), (name, args, answer, got)


def test_a_ufunc_with_no_operator_is_named() -> None:
    for name, count in (("sqrt", 1), ("maximum", 2), ("divmod", 2), ("matmul", 2)):
        answer = rules.ufunc_dtypes(name, *["float32"] * count, operator=True)
        assert isinstance(answer, Unknown) and name in answer.reason, answer
    assert isinstance(rules.ufunc_dtype("arctan2", "float32", "float32", operator=True), Unknown)
    # A wrong number of operands is an error of the call, with the operator as without.
    for operator in (False, True):
        with pytest.raises(ValueError, match="takes 1 operand"):
            rules.ufunc_dtypes("sqrt", "float32", "float32", operator=operator)
        with pytest.raises(ValueError, match="takes 2 operands"):
            rules.ufunc_dtypes("add", "float32", operator=operator)


def test_result_type_of_an_operand_with_no_axes_is_the_librarys() -> None:
    """A 0-d operand of `result_type` beside each type, each 0-d operand and Python numbers; alone; among three."""
    library()
    numbers: list[Any] = [2, 1.5, 1j, True, *PAIR_VALUES]
    for a in TYPES.names:
        zero = ZeroD(a)
        lone = rules.result_type(zero)
        assert agrees(lone, (library().dtype_name(given(zero)),)), (a, lone)
        others: list[Any] = [*TYPES.names, *map(ZeroD, TYPES.names), *numbers]
        for other in others:
            for operands in ((zero, other), (other, zero)):
                got = promoted(*map(spelled, operands))
                if got is None:
                    continue
                answer = rules.result_type(*operands)
                assert agrees(answer, got), (operands, answer, got)
        typed = rules.result_type(zero, int)
        for value in FEWER[int]:
            got = promoted(spelled(zero), value)
            if got is not None:
                assert agrees(rules.result_type(zero, value), got), (a, value, got)
                assert isinstance(typed, Unknown) or agrees(typed, got), (a, value, typed, got)
    # Among three operands, where the library has a call that promotes them together.
    for a, b in PAIRS:
        for operands in ((ZeroD(a), b, "int8"), (a, ZeroD(b), ZeroD(a)), (ZeroD(a), b, 2), (1.5, ZeroD(a), b)):
            got = promoted(*map(spelled, operands))
            answer = rules.result_type(*operands)
            if got is not None and LIBRARY != "torch":
                assert agrees(answer, got), (operands, answer, got)
            if LIBRARY == "torch":
                # torch's result_type takes two operands, and torch.cat no tensor without axes.
                assert isinstance(answer, Unknown), (operands, answer)


@pytest.mark.parametrize("name", _product_params())
def test_product_of_an_operand_with_no_axes_is_the_librarys(name: str) -> None:
    """A 0-d operand of a product, in either place and both, beside each type and beside Python numbers."""
    function = library().call(name)
    call = (lambda a, b: function(a, b, 0)) if name == "tensordot" else function
    # The Array API's vecdot pads a 0-d operand to one axis of size 1, which an axis of 2 does not meet.
    shape = (1,) if name == "vecdot" and PROFILE.products.vecdot_pads else (2,)
    for a, b in PAIRS:
        with_axes = real(call, stand_in(a, shape), stand_in(b, shape))
        for form in with_no_axes(a, b):
            answer = rules.product_dtype(name, *form)
            for value, got in answers(call, form, shape):
                assert agrees(answer, got), (name, form, value, answer, got)
            if isinstance(answer, Refused) and name in ("matmul", "vecdot"):
                # Refused for having no axes only where arrays with axes are taken; else for the types, as they are.
                # JAX, traced, refuses the missing axes before the types: `vecdot` of a `float8_e8m0fnu` array and a
                # 0-d `float8_e4m3` one raises `IndexError`, not the promotion's error (#165).
                scalar = answer.refusal.kind == f"{name}-scalar"
                if LIBRARY.startswith("jax"):
                    assert scalar, (name, form, answer)
                    continue
                # Arrays with axes may be taken at another rank alone, as torch's float8 `matmul` takes two matrices
                # and refuses two vectors: its cell is `~`, and the 0-d operand is refused for its axes.
                plain = rules.product_dtype(name, a, b)
                taken = not isinstance(with_axes, Exception) or isinstance(plain, Unknown)
                assert scalar == taken, (name, form, answer, with_axes)
                if not scalar:
                    kind = plain.refusal.kind if isinstance(plain, Refused) else "no-loop"
                    assert answer.refusal.kind == kind, (name, form, answer, plain)
            elif isinstance(answer, Refused):
                # The other products have no kind for it: torch's `dot` of a 0-d tensor has no loop.
                assert answer.refusal.kind == "no-loop", (name, form, answer)
    for a in TYPES.names:
        numbers: list[Any] = [2, 1.5, 1j, True, False, *(FEWER[int][::3] if a in ASKED else FEWEST[int])]
        for number, at in itertools.product(numbers, range(2)):
            form = (number, ZeroD(a)) if at else (ZeroD(a), number)
            answer = rules.product_dtype(name, *form)
            inside = held(form)
            operands = [given(x, (2,), inside[numbers.index(number) % len(inside)]) for x in form]
            if any(operand is None for operand in operands):
                continue
            got = real(call, *operands)
            assert agrees(answer, got), (name, form, answer, got)
            if type(number) is int:
                typed = rules.product_dtype(name, *(int if x is number else x for x in form))
                assert isinstance(typed, Unknown) or agrees(typed, got), (name, form, typed, got)


def test_operators_and_operands_with_no_axes_by_example() -> None:
    """What each library was measured to do, by one example each."""
    zero = ZeroD("int64")
    if LIBRARY == "numpy":
        # A 0-d array promotes as any array of its type.
        assert rules.ufunc_dtype("add", "int8", zero) == Known("int64")
        assert rules.result_type("int8", zero) == Known("int64")
        assert rules.ufunc_dtype("add", ZeroD("uint8"), 300).refusal.kind == "int-overflow"
        # `**` sends the exponent 2 to `square`.
        assert rules.ufunc_dtype("power", "bool", 2) == Known("int64")
        assert rules.ufunc_dtype("power", "bool", 2, operator=True) == Known("int8")
        assert rules.ufunc_dtype("power", "bool", 3, operator=True) == Known("int64")
        assert rules.ufunc_dtype("power", "bool", 50, operator=True) == Known("int64")
        typed = rules.ufunc_dtype("power", "bool", int, operator=True)
        assert isinstance(typed, Unknown) and typed.likely == Known("int64")
        assert rules.ufunc_dtype("less", 1, "int8", operator=True) == Known("bool")
        scalar = rules.product_dtype("matmul", "int8", zero)
        assert (scalar.refusal.kind, scalar.refusal.raises) == ("matmul-scalar", "ValueError")
        assert rules.product_dtype("vecdot", zero, "int8").refusal.kind == "vecdot-scalar"
        assert rules.product_dtype("dot", "int8", zero) == Known("int64")
    elif LIBRARY == "torch":
        # A 0-d tensor is read below every tensor with axes, and two of them as tensors.
        assert rules.ufunc_dtype("add", "int8", zero) == Known("int8")
        assert rules.ufunc_dtype("add", "int8", ZeroD("float64")) == Known("float64")
        assert rules.ufunc_dtype("add", ZeroD("int8"), zero) == Known("int64")
        assert rules.result_type("int8", zero) == Known("int8")
        assert isinstance(rules.result_type("int8", zero, "int16"), Unknown)
        # It is not judged by its value, but a Python int beside it is.
        assert rules.ufunc_dtype("add", ZeroD("int8"), 1000) == Known("int8")
        assert rules.ufunc_dtype("add", ZeroD("int8"), 2**64).refusal.kind == "int-overflow"
        # The function takes no Python number on the left; the operator reflects.
        assert rules.ufunc_dtype("less", 1, "int8").refusal.raises == "TypeError"
        assert rules.ufunc_dtype("less", 1, "int8", operator=True) == Known("bool")
        assert rules.ufunc_dtype("true_divide", 1j, "float16", operator=True) == Known("complex32")
        assert isinstance(rules.ufunc_dtype("true_divide", 1j, "float16"), Refused)
        assert rules.ufunc_dtype("invert", "float32", operator=True).refusal.raises == "TypeError"
        scalar = rules.product_dtype("matmul", "float32", ZeroD("float32"))
        assert (scalar.refusal.kind, scalar.refusal.raises) == ("matmul-scalar", "RuntimeError")
        assert rules.product_dtype("vecdot", "float32", ZeroD("float32")) == Known("float32")
        assert TYPES.operators_reflect and "0d:int64" in TYPES.inputs
    elif LIBRARY == "mlx":
        # A 0-d array promotes as any array of its type, and a Python int beside it is converted to its type.
        assert rules.ufunc_dtype("add", "int8", zero) == Known("int64")
        assert rules.ufunc_dtype("add", ZeroD("int8"), 1000).refusal.kind == "int-value"  # type: ignore[union-attr]
        assert rules.ufunc_dtype("less", 1, "int8", operator=True) == Known("bool")
        scalar = rules.product_dtype("matmul", "float32", ZeroD("float32"))
        assert (scalar.refusal.kind, scalar.refusal.raises) == ("matmul-scalar", "ValueError")
        scalar = rules.product_dtype("vecdot", "float32", ZeroD("float32"))
        assert (scalar.refusal.kind, scalar.refusal.raises) == ("vecdot-scalar", "ValueError")
        # MLX's matmul takes no integers.
        assert rules.product_dtype("matmul", "int8", "int8").refusal.kind == "no-loop"  # type: ignore[union-attr]
    elif LIBRARY == "array-api-strict":
        # A 0-d array promotes as any array of its type; a Python int beside it must fit its type.
        assert rules.ufunc_dtype("add", "int8", zero) == Known("int64")
        assert rules.ufunc_dtype("add", ZeroD("int8"), 1000).refusal.kind == "int-overflow"  # type: ignore[union-attr]
        assert rules.ufunc_dtype("less", 1, "int8", operator=True) == Known("bool")
        assert rules.ufunc_dtype("add", "int8", "float32").refusal.kind == "no-loop"  # type: ignore[union-attr]
        scalar = rules.product_dtype("matmul", "int8", ZeroD("int8"))
        assert (scalar.refusal.kind, scalar.refusal.raises) == ("matmul-scalar", "ValueError")
        # vecdot pads a 0-d operand to the other's rank, and two of them have no axis to sum.
        assert rules.product_dtype("vecdot", "int8", ZeroD("int8")) == Known("int8")
        scalar = rules.product_dtype("vecdot", ZeroD("int8"), ZeroD("int8"))
        assert (scalar.refusal.kind, scalar.refusal.raises) == ("vecdot-scalar", "IndexError")
        # Its products take no Python number, a bool neither.
        assert isinstance(rules.product_dtype("matmul", "int8", True), Refused)
        assert not TYPES.operators_reflect
    else:
        assert rules.ufunc_dtype("add", "int8", zero) == Known(PROFILE.dtypes.canonical("int64"))
        assert rules.ufunc_dtype("less", 1, "int8", operator=True) == Known("bool")
        assert rules.ufunc_dtype("add", ZeroD("int8"), 1000) == Known("int8")  # wrapped, as beside an array
        scalar = rules.product_dtype("matmul", "int8", ZeroD("int8"))
        assert (scalar.refusal.kind, scalar.refusal.raises) == ("matmul-scalar", "ValueError")
        scalar = rules.product_dtype("vecdot", "int8", ZeroD("int8"))
        assert (scalar.refusal.kind, scalar.refusal.raises) == ("vecdot-scalar", "IndexError")
        assert rules.product_dtype("dot", "int8", ZeroD("int8")) == Known("int8")
        assert not TYPES.operators_reflect and not any(name.startswith("0d:") for name in TYPES.inputs)


@pytest.mark.skipif(LIBRARY != "numpy", reason="NumPy's own versions")
@pytest.mark.parametrize("name", ["power", "pow"])
def test_numpys_power_operator_is_unknown_where_its_versions_differ(name: str) -> None:
    """Before 2.3 `**` read the value of a float or of a 0-d exponent; the answer there is `Unknown`, on every version.

    The tests above hold what is answered against the NumPy under test,
    2.1 in CI as well as the latest; this one holds that the doubt is
    kept to the cells where the two differ, and that its likely reading
    is the newer NumPy's.
    """
    numpy = generator.np
    new = numpy.lib.NumpyVersion(numpy.__version__) >= "2.3.0"

    def ask(*operands: Any) -> Any:
        return rules.ufunc_dtype(name, *operands, operator=True)

    def made(base: Any, exponent: Any) -> Any:
        return real(lambda a, b: a ** b, given(base), given(exponent))

    doubted: list[tuple[Any, Any]] = [
        ("bool", 2.0), ("bool", float), (ZeroD("bool"), 2.0), ("float16", ZeroD("int16")), ("int8", ZeroD("int16")),
        ("int8", ZeroD("float32")), ("bool", ZeroD("int64")), ("uint64", ZeroD("int8")),
        (ZeroD("float16"), ZeroD("float32")),
    ]
    for base, exponent in doubted:
        answer = ask(base, exponent)
        assert isinstance(answer, Unknown) and "2.3" in answer.reason and answer.likely is not None, (base, exponent)
        if new and not isinstance(exponent, type):
            assert made(base, exponent) == (answer.likely.value,), (base, exponent, answer)
        # The function has no such doubt.
        assert isinstance(rules.ufunc_dtype(name, base, exponent), Known), (base, exponent)
    decided: list[tuple[Any, Any, str]] = [
        ("bool", 2, "int8"), ("bool", 2.5, "float64"), ("int8", 2.0, "float64"), ("float16", 2.0, "float16"),
        ("float64", ZeroD("int16"), "float64"), ("int64", ZeroD("int8"), "int64"), ("int8", ZeroD("bool"), "int8"),
        ("int8", ZeroD("float64"), "float64"), ("float32", ZeroD("complex64"), "complex64"), (2, ZeroD("int8"), "int8"),
        ("int8", "int16", "int16"), (True, ZeroD("float16"), "float16"), (2.0, ZeroD("int8"), "float64"),
        (True, "float32", "float32"),
    ]
    for base, exponent, expected in decided:
        assert ask(base, exponent) == Known(expected), (base, exponent)
        assert made(base, exponent) == (expected,), (base, exponent)


@pytest.mark.skipif(not LIBRARY.startswith("jax"), reason="JAX's bug")
@pytest.mark.parametrize("name", ["power", "pow"])
def test_jax_answers_an_integer_exponent_with_no_axes_by_whether_it_is_traced(name: str) -> None:
    """The bug `_dialect.JAX_BUGS` keeps from `ufunc_dtype`: when this fails, JAX has changed it, and the guard goes."""
    exponent = ZeroD("int8")
    for rule in (rules.ufunc_dtype, rules.ufunc_dtypes):
        for base in ("uint8", "bool", ZeroD("uint8"), 2, int):
            for operator in (False, True):
                if operator and not isinstance(base, str | ZeroD):
                    continue
                answer = rule(name, base, exponent, operator=operator)
                assert isinstance(answer, Unknown) and "traced" in answer.reason, (base, answer)
    # An exponent of bool or of a float is promoted as an array either way, and the rule answers.
    assert rules.ufunc_dtype(name, "uint8", ZeroD("float32")) == Known("float32")
    assert isinstance(rules.ufunc_dtype(name, "uint8", ZeroD("bool")), Known)
    # The tables hold the traced answer, the arrays' own; called eagerly, JAX keeps the base's type.
    token = sr._context.LIBRARY.set(PROFILE)
    try:
        traced = sr.ufunc_dtype(name, "uint8", exponent)
    finally:
        sr._context.LIBRARY.reset(token)
    assert traced == Known("int16")
    function = library().call(name)
    assert real(function, given("uint8"), given(exponent)) == ("uint8",)
    assert real(function, given("uint8"), given("int8")) == ("int16",)
