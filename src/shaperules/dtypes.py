"""Element types: what NumPy promotes two of them to, and what each function returns.

An element type is written by its NumPy name, `"float32"`, `"int64"`,
`"bool"`. Fourteen are covered: `bool`, the four signed and four unsigned
integers, `float16` to `float64`, `complex64` and `complex128`. A Python
number among the operands is written as itself, `300`, or as its type,
`int`, `float` or `complex`: under NumPy's promotion rules (NEP 50) it
takes the element type of the array it meets, within its kind.

Every answer is read from tables that were asked of NumPy itself: what a
ufunc or a reduction returns (`shaperules._tables`), and the promotion of
two types, `can_cast` and a Python number beside an array
(`shaperules._libraries.numpy_types`). The promotion of several types is
the promotion of two folded, by kind from the highest. The tests ask
again on the NumPy they run with.

The rules (`result_type`, `can_cast`, `ufunc_dtype` and the others) read
the tables of the library they answer for, NumPy unless a caller sets
another; `DTYPE_INFO`, `WEAK_DEFAULT`, `canonical` and the `promote`
functions stay NumPy's, and `Library.dtypes` has the same names for a
library.
The tables describe NumPy 2.1 and later. NumPy 2.0 differs in one place:
`floor`, `ceil` and `trunc` of an integer array return floats there.
Anything outside those fourteen types is answered `Unknown`, never guessed.

The answers are those of a 64-bit platform, where NumPy's default integer
and its index type are `int64`: the type of a Python `int` with no array
beside it, and of `sum` over small integers or `argmax`.

A Python integer can make NumPy raise by its value: `np.uint8(1) + 300` is
an `OverflowError`, and an integer array to the power `-1` a `ValueError`.
Given the value, the answer says so. Given the type `int` alone, an answer
that some value would change is `Unknown`, with the answer for a small value
as `likely`. The values are read from a table of what NumPy does at each
edge of each type (`INT_PROBES`); a Python float or complex never raises by
its value in NumPy.

Each library judges a Python number by its value in its own way, and each
has its own tables of it, generated from the library: torch wraps any int
from `-2**63` to `2**64 - 1` and checks the exponent of `pow` against the
base's type, a Python float included; JAX takes an int of its default
integer's range, whatever the array beside it. A refusal by value that is
neither an overflow nor a negative power has the kind `int-value`.

An operand that is an array with no axes is written `ZeroD("int64")`.
NumPy and JAX read it as any array of its type; torch reads a 0-d tensor
below every tensor with axes, and its tables have cells of their own for
it. An operator, `a + 1` rather than `add(a, 1)`, is asked of `ufunc_dtype`
and `ufunc_dtypes` with `operator=True`, and answered from the operator's
own row of the library's tables: torch's `1 < t` answers where
`torch.lt(1, t)` raises, and NumPy's `**` sends the exponent 2 to `square`.
"""
from __future__ import annotations

import itertools
import math
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Literal, TypeAlias, cast

from . import _tables
from ._context import LIBRARY
from ._gate import gated, is_array_dtype, ungated
from ._libraries import NUMPY, Library, codes
from ._libraries.elements import Dtypes
from ._libraries.records import ComplexValues, ElementTypes, FloatValues, IntValues
from .outcome import Known, Outcome, Refusal, Refused, Unknown, UnsupportedArgument, refused

DTypeLike: TypeAlias = object
"""What the functions of this module accept for an element type.

A NumPy name (`"float32"`, with or without a leading `numpy.`), a NumPy
dtype or scalar type (`np.dtype("f4")`, `np.float32`), one of the Python
types `bool`, `int`, `float`, `complex` for a Python number, or the
number itself (`300`, `1.5`, `True`) where the function looks at values:
`result_type`, `ufunc_dtype`, `ufunc_dtypes` and `product_dtype`.
"""



@dataclass(frozen=True)
class ZeroD:
    """An operand that is an array with no axes, known by its element type: `np.array(3)`, `torch.tensor(2)`.

    `result_type`, `ufunc_dtype`, `ufunc_dtypes` and `product_dtype` take
    one wherever they take an element type. NumPy promotes an array with no
    axes as any array of its type, and so does JAX, so there the answer is
    the type's own. torch reads a 0-d tensor below every tensor with axes:
    an `int8` tensor plus a 0-d `int64` tensor is `int8`, and under torch
    the answer is read from the cells torch gave for it. `matmul` and
    `vecdot` need an axis, and `product_dtype` refuses a 0-d operand there
    where the library does.

    It is not judged by its value, as a Python number is: the value was
    judged when the array was made.

    A NumPy scalar, `np.float32(1)` or `np.True_`, is not one, and has no
    spelling here. It mostly promotes as an array of its type, but not
    everywhere: `np.float64` is a subclass of Python's `float`, so `1j +
    np.float64(1)` is a Python `complex` and not an array of `complex128`,
    and `**` with the Python int 2 is `square` for a 0-d array and `power`
    for a scalar, so `np.array(True) ** 2` is `int8` and `np.True_ ** 2`
    is `int64`.

    Attributes:
        dtype: The element type of the array, as any function here takes one.

    Example:
        >>> import shaperules as sr
        >>> sr.ufunc_dtype("add", "int8", sr.dtypes.ZeroD("int64")).value
        'int64'
        >>> sr.library("torch").ufunc_dtype("add", "int8", sr.dtypes.ZeroD("int64")).value
        'int8'
    """

    dtype: DTypeLike

    def __post_init__(self) -> None:
        if not is_array_dtype(self.dtype):
            raise UnsupportedArgument(
                "ZeroD",
                "dtype",
                f"ZeroD: dtype must be a dtype name (str), a NumPy or torch dtype, a NumPy scalar type, "
                f"bool or object, not {_shown(self.dtype)}",
            )

    def __repr__(self) -> str:
        return f"ZeroD(dtype={_shown(self.dtype)})"


DTYPE_INFO: dict[str, tuple[str, int]] = {
    "bool": ("b", 1),
    "int8": ("i", 1),
    "int16": ("i", 2),
    "int32": ("i", 4),
    "int64": ("i", 8),
    "uint8": ("u", 1),
    "uint16": ("u", 2),
    "uint32": ("u", 4),
    "uint64": ("u", 8),
    "float16": ("f", 2),
    "float32": ("f", 4),
    "float64": ("f", 8),
    "complex64": ("c", 8),
    "complex128": ("c", 16),
}
"""Each element type covered, with its kind (`b`, `i`, `u`, `f`, `c`) and its size in bytes."""

DTYPES: tuple[str, ...] = tuple(DTYPE_INFO)
"""The element types covered, from `bool` to `complex128`."""

NAME_OF_KIND_SIZE: dict[tuple[str, int], str] = {v: k for k, v in DTYPE_INFO.items()}
"""The element type of a kind and a size in bytes."""

WEAK_DEFAULT: dict[type, str] = {
    bool: "bool",
    int: "int64",
    float: "float64",
    complex: "complex128",
}
"""The element type a Python number has when no array is there to decide."""

_WEAK_NAMES = {int: "py:int", float: "py:float", complex: "py:complex"}
_NUMPY: Dtypes = NUMPY.dtypes

# A Python number given as itself: its input in the tables. Only these exact
# types: a subclass, as `np.float64` is of `float`, is not a Python number.
_VALUE_KEYS: dict[type, str] = {bool: "bool", int: "py:int", float: "py:float", complex: "py:complex"}
_PY_INT = "py:int"
_CLASS_OF = {code: name for name, code in codes.ERRORS.items()}
_OVERFLOW = "O"
# The Python numbers judged by value: the table of each in a library's `ElementTypes`, its word in a
# message, and the value the tables stand for it by.
_NUMBERS = {"py:int": "int_values", "py:float": "float_values", "py:complex": "complex_values"}
_WORDS = {"py:int": "int", "py:float": "float", "py:complex": "complex"}
_SMALL: dict[str, Any] = {"py:int": 1, "py:float": 1.0, "py:complex": 1j}
_POWERS = frozenset({"power", "pow", "float_power"})
_ZERO_D = "0d:"
# The products that take no operand without axes in NumPy.
_AXES_NEEDED = ("matmul", "vecdot")
_TITLES = {"numpy": "NumPy", "jax": "JAX"}


def canonical(dtype: DTypeLike) -> str | type | None:
    """Read an element type from what a caller wrote.

    Args:
        dtype: A name, a NumPy dtype or scalar type, or a Python number type.

    Returns:
        The NumPy name for one of the fourteen types covered; the Python
        type itself for `int`, `float` and `complex`; None for anything
        else. Python's `bool` reads as `"bool"`: NumPy treats `True` as
        its own boolean. A NumPy scalar type reads as the dtype NumPy
        makes of it, so `np.longlong` is `"int64"`. A dtype not in the
        machine's byte order, `np.dtype(">i4")` on a little-endian
        machine, is None: byte order is not covered.
    """
    return _NUMPY.canonical(dtype)


def kind_bits_name(kind: str, bits: int) -> str | None:
    """The element type of a kind and a width in bits.

    Args:
        kind: `b`, `i`, `u`, `f` or `c`.
        bits: The width of the whole item: `("c", 64)` is `complex64`.

    Returns:
        The name, or None when there is no such type.
    """
    if bits % 8:
        return None
    return NAME_OF_KIND_SIZE.get((kind, bits // 8))


def promote(a: str, b: str) -> str | None:
    """The element type two arrays promote to: `numpy.result_type` of two dtypes.

    Args:
        a: The name of one element type.
        b: The name of the other.

    Returns:
        The promoted name, or None when either is not covered. A signed
        and an unsigned integer of 64 bits promote to `float64`, as in NumPy.
        It is read from a table generated from NumPy's own `result_type`.
    """
    return _PAIRS.get((a, b))


def promote_all(names: Iterable[str]) -> str | None:
    """The element type several arrays promote to: `numpy.result_type` of their dtypes.

    `promote` folded pair by pair over the types sorted by kind, complex
    first, then float, the integers and bool. This is the smallest type
    every operand casts to safely, and it equals NumPy's answer on every
    set of the fourteen types. Folding in the order given gives a wider
    answer for some mixes: `int8`, `uint8` and `float16` promote to
    `float16`, while `int8` with `uint8` is already `int16`, which with
    `float16` would be `float32`.

    It is NumPy's whatever the library; `result_type` folds as the
    library's `promotion` says.

    Args:
        names: The names of the element types, at least one.

    Returns:
        The promoted name, or None when one is not covered or none is given.
    """
    return _NUMPY.promote_all(names)


_PAIRS: dict[tuple[str, str], str] = dict(_NUMPY.pairs)
"""NumPy's promotion of every two types, from its generated table: read by `promote`."""
_WEAK_OF: dict[tuple[type, str], str] = dict(_NUMPY.weak_of)


def promote_weak(scalar: type, strong: str) -> str | None:
    """The element type of an array combined with a Python number.

    Args:
        scalar: The Python type of the number: `bool`, `int`, `float` or `complex`.
        strong: The name of the array's element type.

    Returns:
        The promoted name, or None when either is not covered. The number
        keeps the array's type within its kind (`float32` with a Python
        float stays `float32`) and lifts it across kinds (`int8` with a
        Python float is `float64`). It is read from a table generated from
        NumPy's own `result_type`.
    """
    return _WEAK_OF.get((scalar, strong))


@gated
def result_type(*operands: DTypeLike) -> Outcome[str]:
    """The element type the operands promote to: `numpy.result_type`.

    NumPy does not look at the value of a Python number beside an array:
    `np.result_type(np.uint8, 300)` is `uint8`, though `np.uint8(1) + 300`
    raises (`ufunc_dtype` says so). Nor beside another Python number: two
    of them give their default type. One Python int alone is the type
    `np.asarray` gives it.

    Another library's answer for a Python int is read from its own table by
    value. JAX's `result_type` never looks at the value either. torch's
    refuses an int outside `-2**63` to `2**64 - 1` (`int-overflow`), and one
    from `2**63` beside `bool` or another Python number, which it reads as
    a `uint64` (`int-value`), but two of them, which are `uint64`. One Python int alone is the type of the array
    the library makes of it, where its `result_type` reads the value
    (`Library.lone_int_by_value`): under torch `int-value` outside
    `int64`, from `torch.tensor`. JAX's `result_type` makes no array, and
    gives its default integer whatever the value.

    A Python bool, as itself or as the type `bool`, is an array of `bool`
    among Python numbers alone. Beside an array it is a Python number,
    whose answer is the library's, measured beside an array of each type:
    NumPy's and JAX's are those of an array of `bool`, and torch's
    `result_type` of a `uint16` tensor and `True` is `uint16`, where it
    promotes no type from `uint16` and `bool` tensors.

    Args:
        *operands: Element types of arrays, and Python numbers, as
            themselves or as their types.

    Returns:
        The promoted name. `Unknown` when an operand is not one of the
        types covered. With Python numbers alone the answer is their
        default type (`int64`, `float64`, `complex128`), except for a
        Python int alone: `int64`, `uint64` from `2**63`, and an object
        array, which is not covered, from `2**64`. Given as the type
        `int`, that one is `Unknown`, likely `int64`. Under another
        library, `Refused` for a Python int it refuses by its value, and
        `Unknown` for the type `int` where some value is refused, likely
        the answer for a small one. Under a library whose `result_type`
        takes no Python number, as MLX's, `Refused` for any, as itself or
        as its type; under one that needs an array or an element type
        beside them, as the Array API's, `Refused` for Python numbers
        alone (`Library.numbers_alone_promoted`).

    Raises:
        ValueError: When no operand is given, as NumPy does.

    Example:
        >>> from shaperules import result_type
        >>> result_type("int8", "uint8").value
        'int16'
        >>> result_type("float32", float).value
        'float32'
    """
    if not operands:
        raise ValueError("at least one element type is needed")
    library = LIBRARY.get()
    dtypes = library.dtypes
    ints = library.types.int_values
    if not dtypes.numbers_promoted and any(
        type(operand) in _VALUE_KEYS or (isinstance(operand, type) and operand in _VALUE_KEYS) for operand in operands
    ):
        # MLX's `result_type` takes arrays and element types only: a Python number, as itself or as its type, is
        # refused wherever it stands, alone or beside them.
        message = (f"{library.name} promotes no Python number: its result_type takes arrays and element types only, "
                   f"not {_listing(operands, dtypes)}")
        return refused("no-promotion", message, "ValueError")
    if not library.numbers_alone_promoted and all(
        type(operand) in _VALUE_KEYS or (isinstance(operand, type) and operand in _VALUE_KEYS) for operand in operands
    ):
        # The Array API's `result_type` needs an array or an element type among its operands.
        message = (f"{library.name} promotes no Python numbers alone: its result_type needs an array or an element "
                   f"type beside {_listing(operands, dtypes)}")
        return refused("numbers-alone", message, "ValueError")
    if any(isinstance(operand, ZeroD) for operand in operands):
        keys = [_input_key(operand, dtypes) if isinstance(operand, ZeroD) else "" for operand in operands]
        for operand, key in zip(operands, keys, strict=True):
            if key is None:
                return Unknown(f"element type {_shown(operand)} is not covered")
        if any(key.startswith(_ZERO_D) for key in keys if key is not None):
            return _result_type_zero_d(operands, library)
        # No 0-d operand has cells of its own: each promotes as an array of its type.
        operands = tuple(
            key if isinstance(operand, ZeroD) else operand for operand, key in zip(operands, keys, strict=True)
        )
    if len(operands) == 1 and (type(operands[0]) is int or operands[0] is int):
        # A Python int alone, as itself or as its type.
        if not library.lone_int_by_value:
            return Known(dtypes.WEAK_DEFAULT[int])
        return _lone_int(operands[0], library, ints) if ints is not None else _lone_int_in_doubt(library)
    strong: list[str] = []
    weak: list[type] = []
    bools = 0
    for operand in operands:
        if type(operand) is bool or operand is bool:
            bools += 1
            continue
        name = dtypes.canonical(type(operand) if type(operand) in _VALUE_KEYS else operand)
        if name is None:
            return Unknown(f"element type {_shown(operand)} is not covered")
        if isinstance(name, type):
            weak.append(name)
        else:
            strong.append(name)
    if strong:
        # Beside an array a Python bool is a number, of the lowest kind: its row of the weak table.
        weak += [bool] * bools
    else:
        # Among Python numbers alone it is an array of bool, as torch's `result_type(True, 2**63)` refuses it.
        strong += ["bool"] * bools
    answer: Known[str] | Refused
    folded: str | None = None
    if not strong:
        top = max(weak, key=(int, float, complex).index)
        answer = Known(dtypes.WEAK_DEFAULT[top])
    else:
        result = folded = dtypes.fold(strong)
        for scalar in weak:
            if result is None:
                break
            result = dtypes.promote_weak(scalar, result)
        if result is None:
            answer = refused(
                "no-promotion", f"{library.name} promotes no type from {_listing(operands, dtypes)}", "TypeError"
            )
        else:
            answer = Known(result)
    if int not in weak:
        return answer
    if ints is None:
        return Unknown(f"what {library.name} does with a Python int by its value is not tabulated", answer)
    if strong and folded is None:
        return answer
    return _result_type_by_value(operands, folded, weak, answer, library, ints)


def _result_type_zero_d(operands: tuple[DTypeLike, ...], library: Library) -> Outcome[str]:
    """`result_type` with a 0-d operand that has cells of its own in the library's tables, as torch's has.

    The library was asked `result_type` of two operands, for every pair of
    its inputs (`ElementTypes.result_type_pairs`). One 0-d operand alone
    is its type. Among three or more it was never asked, torch's
    `result_type` taking two, and the answer is `Unknown`.
    """
    types, dtypes = library.types, library.dtypes
    if len(operands) == 1:
        assert isinstance(operands[0], ZeroD)
        return Known(str(dtypes.canonical(operands[0].dtype)))
    if len(operands) != 2 or not types.result_type_pairs:
        return Unknown(f"what {_title(library)} promotes an operand with no axes to among {len(operands)} operands "
                       "is not tabulated")
    if any(type(operand) is bool or operand is bool for operand in operands):
        other = operands[1] if type(operands[0]) is bool or operands[0] is bool else operands[0]
        if not isinstance(other, ZeroD):
            taken = _python_bool("result_type", "result_type", 1, types.result_type_pairs, operands, library)
            return _bool_value(library) if taken is None else taken
        # Beside a 0-d tensor, as beside one with axes, a Python bool, as itself or as the type `bool`, is a
        # number of the lowest kind: torch gives the tensor's own type, for each of its 21.
        name = dtypes.canonical(other.dtype)
        assert isinstance(name, str)
        found = dtypes.promote_weak(bool, name)
        if found is None:
            return refused(
                "no-promotion", f"{library.name} promotes no type from {_listing(operands, dtypes)}", "TypeError"
            )
        return Known(found)
    keys = [_input_key(operand, dtypes) for operand in operands]
    for operand, key in zip(operands, keys, strict=True):
        if key is None:
            return Unknown(f"element type {_shown(operand)} is not covered")
    index, width = types.input_index, len(types.inputs)
    cell = types.result_type_pairs[index[keys[0]] * width + index[keys[1]]]  # type: ignore[index]
    answer: Known[str] | Refused
    if cell in codes.NAMES:
        answer = Known(codes.NAMES[cell])
    elif cell in codes.REFUSALS:
        answer = refused(
            "no-promotion", f"{library.name} promotes no type from {_listing(operands, dtypes)}", "TypeError"
        )
    else:
        return Unknown(f"what {_title(library)} promotes {_listing(operands, dtypes)} to is not tabulated")
    if _PY_INT not in keys:
        return answer
    ints = types.int_values
    if ints is None:
        return Unknown(f"what {library.name} does with a Python int by its value is not tabulated", answer)
    other = keys[1] if keys[0] == _PY_INT else keys[0]
    assert other is not None
    return _result_type_by_value(operands, other, [int], answer, library, ints)


def _result_type_by_value(
    operands: tuple[DTypeLike, ...],
    folded: str | None,
    weak: list[type],
    answer: Known[str] | Refused,
    library: Library,
    ints: IntValues,
) -> Outcome[str]:
    """`result_type` with a Python int among several operands, by the int's value.

    Each Python int has a profile: what the library's `result_type` gives
    at each probe for the int beside one other operand, another Python int
    being 2. The other operand is the type the arrays promote to, or with
    no array the highest of the other Python numbers. NumPy's and JAX's
    never change by the value; torch's refuses some.
    """
    types = library.types
    if folded is not None:
        other = folded
    else:
        rest = list(weak)
        rest.remove(int)
        other = _WEAK_NAMES[max(rest, key=(int, float, complex).index)]
    profile = ints.profile(ints.result_type[types.input_index[other]])
    small = _cell_at(ints.probes, profile, 1, 1)
    assert small is not None
    if profile == small * len(ints.probes):
        # No value changes the answer, as under NumPy and JAX.
        return answer
    if len(operands) > 2:
        # The profile is of the int beside one operand: what a value does among several was never asked.
        reason = f"what result_type does with a Python int by its value among {len(operands)} operands is not tabulated"
        return Unknown(reason, answer)
    changed: list[tuple[int, str]] = []
    doubt = False
    for operand in operands:
        if operand is int:
            doubt = True
        elif type(operand) is int:
            cell = _cell_at(ints.probes, profile, 1, operand)
            if cell is None or (cell != small and cell not in codes.REFUSALS):
                # Another type by the value: none of the libraries measured gives one here.
                return Unknown(f"what result_type gives for {_the(operand)} is not tabulated", answer)
            if cell != small:
                changed.append((operand, cell))
    found: Known[str] | Refused = answer
    if changed:
        # Each change is an error, found with the other int small.
        error = _combine_values(
            [cell for _, cell in changed], [set(profile)] if doubt else [], small,
            converted_first=library.ints_converted_first,
        )
        if error is None and not doubt and all(type(operand) is int for operand in operands):
            both = _python_ints(operands, changed, library, ints)
            if both is not None:
                return both
        if error is None:
            reason = f"what result_type does with the Python ints {_listing(operands, library.dtypes)} is not tabulated"
            return Unknown(reason)
        culprits = [value for value, cell in changed if cell == error]
        return Refused(_value_refusal("result_type", error, operands, culprits, library))
    if doubt:
        some = ", ".join(sorted({_describe(cell) for cell in profile} - {_describe(small)}))
        return Unknown(f"result_type with a Python int depends on its value: some give {some}; pass the value", found)
    return found


def _python_ints(
    operands: tuple[DTypeLike, ...], changed: list[tuple[int, str]], library: Library, ints: IntValues,
) -> Outcome[str] | None:
    """`result_type` of two Python ints, each given by its value, that each change the answer, or None.

    The library makes a tensor of each before it promotes them, as torch
    does: an int it cannot hold refuses the call whatever the other,
    `OverflowError` (`_combine_values`, `Library.ints_converted_first`),
    and two ints it holds only in its unsigned 64-bit type promote to it.
    That each is read so is in the tables: beside a small int its cell is
    a refusal, and beside an array of that type it is that type. torch's
    `result_type(2**63, 2**64 - 1)` is `uint64`, and
    `result_type(2**63, 2**64)` raises `OverflowError`.
    """
    if len(changed) != len(operands):
        return None
    wide = library.dtypes.kind_bits_name("u", 64)
    if wide is None or wide not in library.types.input_index:
        return None
    beside = ints.profile(ints.result_type[library.types.input_index[wide]])
    if all(_cell_at(ints.probes, beside, 1, value) == codes.CODES.get(wide) for value, _ in changed):
        return Known(wide)
    return None


def _lone_int_in_doubt(library: Library) -> Outcome[str]:
    """One Python int, for a library whose ints are not tabulated by value: likely its default integer."""
    default = library.dtypes.WEAK_DEFAULT[int]
    reason = f"a small Python int alone is {default} in {library.name}; by its value it is not tabulated"
    return Unknown(reason, Known(default))


def _lone_int(operand: object, library: Library, ints: IntValues) -> Outcome[str]:
    """The element type of one Python int: that of the array the library makes of it, `np.asarray(value).dtype`.

    Read from the last profile of the library's `result_type` row. The
    words for NumPy's own are those it has always had.
    """
    profile = ints.profile(ints.result_type[-1])
    title = _title(library)
    if type(operand) is not int:
        small = _cell_at(ints.probes, profile, 1, 1)
        assert small is not None
        likely = _one(_decode(small, "", library))
        if profile == profile[0] * len(ints.probes) or isinstance(likely, Unknown):
            return likely
        if library.python_int_words is not None:
            reason = f"a Python int alone is {library.python_int_words}; pass the value"
        else:
            some = ", ".join(sorted({_describe(cell) for cell in profile} - {_describe(small)}))
            reason = f"a Python int alone depends on its value in {title}: some give {some}; pass the value"
        return Unknown(reason, likely)
    cell = _cell_at(ints.probes, profile, 1, operand)
    if cell is None:
        return Unknown(f"what {title} makes of {_the(operand)} alone is not tabulated")
    if cell in codes.REFUSALS:
        return Refused(_value_refusal("result_type", cell, (operand,), [operand], library))
    if cell == codes.OTHER:
        return _not_covered(operand, library)
    return _one(_decode(cell, "", library))


Casting: TypeAlias = Literal["no", "equiv", "safe", "same_kind", "unsafe"]
"""The `casting=` argument of `can_cast`: one of NumPy's casting rules."""

CASTINGS: tuple[Casting, ...] = ("no", "equiv", "safe", "same_kind", "unsafe")
"""NumPy's casting rules, from the strictest. Each allows every cast the stricter ones do."""


@gated
def can_cast(source: DTypeLike, target: DTypeLike, casting: Casting = "safe") -> Outcome[bool]:
    """Whether one element type casts to another under a casting rule: `numpy.can_cast(source, target, casting)`.

    Args:
        source: The element type cast from.
        target: The element type cast to.
        casting: The rule, as NumPy names it, as a `str` or as ASCII
            `bytes`, which NumPy reads too. `"no"` casts a type only to
            itself, and so does `"equiv"`, which differs from it only in
            byte order, which is not covered. `"safe"` casts to the same
            kind or a higher one, and no narrower. `"same_kind"` also
            casts within a kind, or to a higher one, at any width: the rule
            of a ufunc's `out=` and of the in-place operators, so `a += b`
            with `a` of ints and `b` of floats raises. `"unsafe"` casts
            anything.

    Returns:
        True when NumPy casts `source` to `target` under the rule. "safe"
        is not exact representability: `int64` casts safely to `float64`.
        `Refused` where NumPy raises: `ValueError` for a rule that is not
        one of NumPy's five (`TypeError` for one that is not a string), of
        the kind `casting-rule`, and `TypeError` for a Python number given
        as itself, `1` or `True`, of the kind `cast-python-number`. NumPy
        reads the target first, then the rule, then the source: a rule
        that is not one of the five beside a target that is not covered is
        `Unknown`, since NumPy may not understand the target.
        JAX's `can_cast` reads its arguments as NumPy's does, and its
        refusals are these, naming `Exception`, since JAX's classes for
        them were not measured.
        `Unknown` when either is not one of the types covered, or is a
        Python number type, and under torch for a rule that is not one
        of NumPy's or a Python number given as itself. It
        is read from a table generated from NumPy's own `can_cast`;
        another library's is its own, not a consequence of its promotion.
        torch's `can_cast` takes no rule, so under torch the default is
        torch's own rule and the others answer `Unknown`. A type the
        library makes as another, such as `int64` in JAX's 32-bit mode, is
        `Unknown` too: its `can_cast` reads the name as given.

    Example:
        >>> from shaperules import can_cast
        >>> can_cast("int64", "int8", "same_kind").value, can_cast("float64", "int64", "same_kind").value
        (True, False)
    """
    library = LIBRARY.get()
    dtypes = library.dtypes
    # A library whose `can_cast` reads its arguments as NumPy's does: JAX's.
    numpys = library.can_cast_as_numpy
    if casting not in CASTINGS:
        if numpys is not None:
            # NumPy reads the target first, then the rule, then the source.
            if type(target) in _VALUE_KEYS:
                return refused("cast-python-number", f"can_cast: the target is {_the_number(target)}, "
                               "which is not an element type", "TypeError")
            if not isinstance(dtypes.canonical(target), str):
                return Unknown(f"can_cast: casting {casting!r} is not one of {', '.join(map(repr, CASTINGS))}, "
                               f"but {_title(library)} reads the target first, and the target is not covered")
            return refused("casting-rule", f"can_cast: casting {casting!r} is not one of "
                           f"{', '.join(map(repr, CASTINGS))}")
        return Unknown(f"can_cast: casting {casting!r} is not one of {', '.join(map(repr, CASTINGS))}")
    if numpys is not None:
        for given, role in ((target, "target"), (source, "source")):
            if type(given) in _VALUE_KEYS:
                return refused("cast-python-number", f"can_cast: the {role} is {_the_number(given)}, "
                               + ("which is not an element type" if role == "target"
                                  else f"and {numpys} casts no Python number"), "TypeError")
    if casting not in dtypes.castings:
        return Unknown(f"can_cast: {library.name}'s can_cast takes no casting rule {casting!r}")
    a, b = dtypes.canonical(source), dtypes.canonical(target)
    if not isinstance(a, str) or not isinstance(b, str):
        return Unknown("element type is not covered")
    for given in (source, target):
        if dtypes.made_as_another(given):
            # JAX's 32-bit mode makes int64 as int32, but its can_cast reads the name as given.
            return Unknown(f"can_cast: {library.name} makes {given} as {dtypes.canonical(given)}, "
                           "and its can_cast of that name is not tabulated")
    rule = dtypes.cast_rule.get((a, b))
    return Known(rule is not None and rule <= CASTINGS.index(casting))


@dataclass(frozen=True)
class UfuncTable:
    """What a ufunc returns for every mix of the element types covered.

    Built by `ufunc_table` from a ufunc, and given to `register_ufunc`. It
    holds only strings and integers, so a client can store its `repr`
    and build it again without NumPy.

    Attributes:
        nin: The number of inputs.
        nout: The number of outputs.
        cells: One character per output for every mix of the inputs, in
            the order of `inputs`, the first input varying slowest. `!` is
            a call NumPy refuses with `TypeError`, `#` a result not covered.
        methods: For a ufunc of two inputs and one output, the result of
            `reduce`, `accumulate` and `reduceat` by the array's element
            type, in the order of `DTYPES`; empty for the others.
        inputs: The inputs the cells are laid out by: the fourteen types,
            then `py:int`, `py:float` and `py:complex`.
    """

    nin: int
    nout: int
    cells: str
    methods: str = ""
    inputs: tuple[str, ...] = _tables.INPUTS


def ufunc_table(ufunc: Any) -> UfuncTable:
    """Ask a ufunc what it returns, for every mix of the element types covered.

    This needs NumPy, as `functions.find_rule` does: it calls the ufunc on
    a one-element array of each type, and on each Python number.
    That is `17 ** nin` calls, so a few milliseconds for a ufunc of two
    inputs and about a second for one of four.

    Args:
        ufunc: A `numpy.ufunc`, NumPy's or another library's, such as
            `scipy.special.erf`.

    Returns:
        The table, for `register_ufunc`.

    Raises:
        TypeError: When `ufunc` is not a ufunc.
        ValueError: When it is a generalized ufunc, with core axes in its
            signature, whose result is not element by element.
    """
    from . import _ask_numpy

    if not all(hasattr(ufunc, attribute) for attribute in ("nin", "nout", "signature", "reduce")):
        raise TypeError(f"not a ufunc: {ufunc!r}")
    if ufunc.signature is not None:
        raise ValueError(f"{ufunc.__name__} is a generalized ufunc ({ufunc.signature}); its table is not by element")
    loops = getattr(ufunc, "types", None)
    if loops and all("O" in signature for signature in loops):
        raise ValueError(f"{ufunc.__name__} has only object loops, whose result type depends on the values")
    methods = _ask_numpy.method_cells(ufunc) if (ufunc.nin, ufunc.nout) == (2, 1) else ""
    return UfuncTable(ufunc.nin, ufunc.nout, _ask_numpy.call_cells(ufunc), methods)


def register_ufunc(name: str, table: UfuncTable, replace: bool = False) -> None:
    """Make `ufunc_dtype`, `ufunc_dtypes`, `ufunc_arity` and `ufunc_method_dtype` answer for a ufunc.

    The registry is one for the process. A registered name is dotted, as
    `"scipy.special.erf"`, so that it never meets one of NumPy's names,
    which are bare.

    Args:
        name: The name to answer under, with at least one dot.
        table: What the ufunc returns, from `ufunc_table`.
        replace: Whether to replace a table already registered under the name.

    Raises:
        ValueError: When the name has no dot, is registered already and
            `replace` is false, or the table does not fit its number of
            inputs or the inputs of this version.
        TypeError: When the name is not text, or the table is not a
            `UfuncTable`.

    Example:
        >>> import numpy as np
        >>> from shaperules import dtypes
        >>> dtypes.register_ufunc("mylib.hypot", dtypes.ufunc_table(np.hypot))
        >>> dtypes.ufunc_dtype("mylib.hypot", "float32", "int8").value
        'float32'
        >>> dtypes.unregister_ufunc("mylib.hypot")
    """
    if not isinstance(name, str):
        raise TypeError(f"a ufunc's name is text, such as 'scipy.special.erf', not {type(name).__name__}: {name!r}")
    if not isinstance(table, UfuncTable):
        raise TypeError(f"a table is a UfuncTable, as ufunc_table returns, not {type(table).__name__}: {table!r}")
    if "." not in name.strip("."):
        raise ValueError(f"a registered ufunc has a dotted name, such as 'scipy.special.erf': {name!r}")
    if name in _REGISTERED and not replace:
        raise ValueError(f"a ufunc is registered as {name!r} already; pass replace=True to replace it")
    if table.inputs != _tables.INPUTS:
        raise ValueError("the table was built for other inputs; build it again with ufunc_table")
    if table.nin < 1 or table.nout < 1 or len(table.cells) != table.nout * len(table.inputs) ** table.nin:
        raise ValueError(f"the table does not fit a ufunc of {table.nin} inputs and {table.nout} outputs")
    if table.methods and ((table.nin, table.nout) != (2, 1) or len(table.methods) != len(DTYPES)):
        raise ValueError("the table's methods are for a ufunc of two inputs and one output, one per element type")
    _REGISTERED[name] = table
    _UFUNC_ANSWERS.clear()


def unregister_ufunc(name: str) -> None:
    """Forget a ufunc registered with `register_ufunc`.

    Args:
        name: The name it was registered under.

    Raises:
        KeyError: When no ufunc is registered under the name.
    """
    del _REGISTERED[name]
    _UFUNC_ANSWERS.clear()


_REGISTERED: dict[str, UfuncTable] = {}


def ufunc_names() -> tuple[str, ...]:
    """The ufuncs `ufunc_dtypes` knows: NumPy's, under every public name, and those registered.

    Returns:
        The names, sorted. For another library, its own: those registered
        answer only over NumPy's types.
    """
    types = LIBRARY.get().types
    return tuple(sorted({**types.unary, **types.binary, **_registered(types)}))


def _registered(types: ElementTypes) -> dict[str, UfuncTable]:
    """The ufuncs registered, for a library laid out over NumPy's inputs, which each was asked over."""
    return _REGISTERED if types.inputs == _tables.INPUTS else {}


@gated
def ufunc_arity(name: str) -> tuple[int, int] | None:
    """How many inputs and outputs a ufunc has.

    Args:
        name: The ufunc's NumPy name.

    Returns:
        `(inputs, outputs)`: `(2, 1)` for `"add"`, `(1, 2)` for
        `"modf"`. None when the ufunc is not covered.

    Example:
        >>> from shaperules.dtypes import ufunc_arity
        >>> ufunc_arity("add"), ufunc_arity("sqrt"), ufunc_arity("divmod")
        ((2, 1), (1, 1), (2, 2))
        >>> ufunc_arity("matmul") is None
        True
    """
    types = LIBRARY.get().types
    if name in types.unary:
        return 1, types.unary[name][0]
    if name in types.binary:
        return 2, types.binary[name][0]
    registered = _registered(types).get(name)
    if registered is not None:
        return registered.nin, registered.nout
    return None


@gated
def ufunc_dtypes(name: str, *operands: DTypeLike, operator: bool = False) -> Outcome[tuple[str, ...]]:
    """The element types a ufunc returns for its operands, one per output.

    Args:
        name: The ufunc's NumPy name: `"add"`, `"sqrt"`, `"arctan2"`, `"divmod"`.
        *operands: The element type of each input: one or two, as the
            ufunc takes. A Python number is written as itself (`300`) or
            as its type (`int`), and an array with no axes as `ZeroD` of
            its type.
        operator: Whether the call is the ufunc's Python operator, `a < 1`
            rather than `less(a, 1)`. The answer is then read from the
            operator's own row of the library's tables, by value too: under
            NumPy a `bool` array `** 2` is `int8`, where `power` gives
            `int64`, and `Unknown` where NumPy 2.1 and 2.2 read more
            exponents by value than the later versions do; under torch
            `1 < t` answers where `torch.lt(1, t)` raises. The ufuncs with an operator are those of `+ - * / //
            % ** & | ^ << >> < <= > >= == !=`, of the unary `-`, `+` and
            `~`, and of `abs()`. `Unknown` for any other ufunc, naming
            it, and where every operand is a Python number: the operator
            is then Python's own.

    Returns:
        The result types, a tuple even for one output. `Refused`, raising
        `TypeError`, when NumPy has no loop for these types (`np.floor` of
        a complex array, `np.subtract` of two boolean arrays). `Refused`
        for a Python int NumPy raises for: `OverflowError` when it does
        not fit (`np.uint8(1) + 300`), `ValueError` for an integer to a
        negative integer power. `Unknown` when the ufunc or a type is not
        covered, and for the type `int` where some value would change the
        answer, likely the answer for a small one. Under another library,
        `Refused` for a Python number it refuses by its value, with the
        class it raised: `int-overflow` for an int outside what it takes,
        `negative-power` for an integer to a negative integer power, and
        `int-value` for any other, such as torch's `pow` of an `int8`
        array to 128, or of a `float16` array to the Python float 1e300.
        The type `float` or `complex` is `Unknown` there too where some
        value would change the answer.

    Raises:
        ValueError: When the number of operands is not what the ufunc takes.
    """
    library = LIBRARY.get()
    types = library.types
    if name in types.unary:
        arity, (nout, cells) = 1, types.unary[name]
    elif name in types.binary:
        arity, (nout, cells) = 2, types.binary[name]
    elif name in _registered(types):
        registered = _REGISTERED[name]
        arity, nout, cells = registered.nin, registered.nout, registered.cells
    else:
        return Unknown(f"ufunc {name!r} is not covered")
    if len(operands) != arity:
        raise ValueError(f"{name} takes {arity} operand{'s' if arity > 1 else ''}, {len(operands)} given")
    if operator:
        row = types.operators.get(name)
        if row is None:
            return Unknown(f"ufunc {name!r} has no operator that is tabulated")
        nout, cells = 1, row
    if operator and all(_is_number(operand) for operand in operands):
        return Unknown(f"{name} of Python numbers alone is Python's own operator: no array is among the operands")
    if any(type(operand) is bool for operand in operands):
        taken = _python_bool("ufunc_dtypes", name, nout, cells, operands, library)
        if taken is not None:
            return taken
    position = 0
    numbers = False
    width = len(types.inputs)
    index = types.input_index
    for operand in operands:
        key = _input_key(operand, library.dtypes)
        if key is None:
            return Unknown(f"element type {_shown(operand)} is not covered")
        numbers = numbers or key in _NUMBERS
        position = position * width + index[key]
    cell = cells[position * nout:(position + 1) * nout]
    answer = _decode(cell, f"{name} has no loop for {_listing(operands, library.dtypes)}", library)
    if numbers and not isinstance(answer, Unknown):
        answer = _by_value(name, nout, position, cell, operands, answer, library, operator)
    if operator and library.power_operator_before_2_3 and name in _POWER_OPERATOR:
        return _power_before_2_3(name, operands, answer, library)
    return answer


# The names of the ufunc that `**` is.
_POWER_OPERATOR = frozenset({"power", "pow"})


def _power_before_2_3(
    name: str, operands: Sequence[Any], answer: Outcome[tuple[str, ...]], library: Library,
) -> Outcome[tuple[str, ...]]:
    """NumPy's `**` where NumPy 2.1 and 2.2 answer by the exponent's value and later versions do not.

    The tables are those of the newest NumPy, and describe every version
    from 2.1 on. Before 2.3, `**` read the value of an exponent that is a
    Python number or an array with no axes of an integer or float type,
    and sent 2 to `square`, and for a float or complex base 1, 0, -1 and
    0.5 to `positive`, `ones_like`, `reciprocal` and `sqrt`, which keep
    the base's type where `power` promotes the two: a `float16` array to
    a 0-d `int16` was `float16` there and is `float32` since. An integer
    base to a float exponent of 2 was cast to `float64` first, and a
    `bool` base to 2 or 2.0 is `int8`, `square`'s answer. From 2.3 on only
    the Python int 2 on a `bool` base is left, which the tables hold.
    Where the two differ the answer is `Unknown`, likely the newer one.
    """
    if not isinstance(answer, Known):
        return answer
    base, exponent = operands
    key = _input_key(base, library.dtypes)
    if key is None or _is_number(base):
        # A Python number to an array is the array's reflected `**`, which never read a value.
        return answer
    name_of = key.removeprefix(_ZERO_D)
    kind = library.dtypes.DTYPE_INFO[name_of][0]
    if isinstance(exponent, ZeroD):
        found = library.dtypes.canonical(exponent.dtype)
        of = library.dtypes.DTYPE_INFO[found][0] if isinstance(found, str) else ""
        if of not in "iuf" or not of:
            return answer
        before = name_of if kind in "fc" or (kind in "iu" and of in "iu") else "int8" if kind == "b" else "float64"
    elif kind == "b" and (exponent is float or (type(exponent) is float and exponent == 2.0)):
        before = "int8"
    else:
        return answer
    if answer.value == (before,):
        return answer
    return Unknown(
        f"NumPy before 2.3 reads this exponent's value in the operator of {name}, and gives {before} for some: "
        f"{answer.value[0]} is NumPy's from 2.3 on",
        likely=answer,
    )


def _by_value(
    name: str,
    nout: int,
    position: int,
    table: str,
    operands: tuple[DTypeLike, ...],
    answer: Known[tuple[str, ...]] | Refused,
    library: Library,
    operator: bool = False,
) -> Outcome[tuple[str, ...]]:
    """The answer of a ufunc with a Python number among its operands, by the number's value.

    Each Python int operand has a profile: the cells the library gives at
    each of `INT_PROBES`, with the other operands as in the tables and
    another Python int as 2. A value gives its cell. The type `int` gives
    the one cell of a profile that has one, and leaves the answer in doubt
    otherwise. With several, an error one of them meets is the answer.

    A Python float and a Python complex have a profile each too, at their
    own probes. One whose cell is the table's own, `table`, changes
    nothing, as every one of NumPy's and JAX's is.

    Where the library converts each Python int before it runs the loop,
    as NumPy and torch do (`Library.ints_converted_first`), an int that
    does not fit is the answer whatever the others.

    `operator` reads the profiles of the ufunc's operator, which the
    library was asked apart, `table` being the operator's own cell.
    """
    types = library.types
    found: list[str] = []
    doubts: list[tuple[str, str, str]] = []
    given: list[tuple[Any, str]] = []
    # Each Python number, its input and its cell, None for a type: what `_measured_exactly` reads.
    numbers: list[tuple[Any, str, str | None]] = []
    taken: dict[str, int] = {}
    for operand in operands:
        key = _input_key(operand, library.dtypes)
        if key not in _NUMBERS:
            continue
        values: IntValues | FloatValues | ComplexValues | None = getattr(types, _NUMBERS[key])
        chars = None if values is None else (values.operators if operator else values.cells).get(name)
        if values is None or chars is None:
            if operator:
                return Unknown(f"what the operator of {name} does with a Python number by its value is not tabulated",
                               answer)
            if key != _PY_INT:
                # Not tabulated by value: a float or a complex answers as its type.
                continue
            if values is None:
                return Unknown(f"what {library.name} does with a Python int by its value is not tabulated", answer)
            return Unknown(f"{name} is registered; what a Python int gives by its value is not tabulated", answer)
        slot = _slots(types.inputs, len(operands), key)[position] + taken.get(key, 0)
        taken[key] = taken.get(key, 0) + 1
        profile = values.profile(chars[slot])
        constant = profile == profile[:nout] * len(values.probes)
        if isinstance(operand, int | float | complex):
            # A value: its type is exactly one of the three, since its key is a Python number's.
            cell = profile[:nout] if constant else _CELL_AT[key](values.probes, profile, nout, operand)
            if cell is None:
                reason = f"what {name} does with the Python {_WORDS[key]} {_spell(operand)} is not tabulated"
                near = (
                    _float_cell_near(cast("tuple[float, ...]", values.probes), profile, nout, cast(float, operand))
                    if key == "py:float" else None
                )
                if near is None:
                    return Unknown(reason, answer)
                beside = _value_answer(name, near, table, answer, operands, [*given, (operand, near)], library)
                return Unknown(reason, beside if isinstance(beside, (Known, Refused)) else beside.likely)
            given.append((operand, cell))
            numbers.append((operand, key, cell))
        elif constant:
            cell = profile[:nout]
            numbers.append((operand, key, None))
        else:
            small = _CELL_AT[key](values.probes, profile, nout, _SMALL[key])
            assert small is not None
            doubts.append((profile, small, _WORDS[key]))
            continue
        if key == _PY_INT or cell != table:
            found.append(cell)
    if not found and not doubts:
        return answer
    converted_first = library.ints_converted_first
    cell = _combine_values(
        found, [_chunks(profile, nout) for profile, _, _ in doubts], table, converted_first=converted_first
    )
    if cell is None and not doubts:
        cell = _measured_exactly(numbers)
    if cell is not None:
        return _value_answer(name, cell, table, answer, operands, given, library)
    if not doubts:
        # Two numbers that each refuse for a reason of their own: the tables do not say which the library meets first,
        # as array-api-strict reads the sign of a shift's count before it looks for an array.
        errors = {found_cell for found_cell in found if _is_error(found_cell)}
        return Unknown(f"what {name} does with the Python {_plural(operands, library)} "
                       f"{_listing(operands, library.dtypes)} is not tabulated", None if len(errors) > 1 else answer)
    likely: Known[tuple[str, ...]] | Refused | None = answer
    if found:
        cell = _combine_values([*found, *(small for _, small, _ in doubts)], [], table, converted_first=converted_first)
        guess = None if cell is None else _value_answer(name, cell, table, answer, operands, given, library)
        likely = None if isinstance(guess, Unknown) else guess
    others = sorted(
        {_describe(cell) for profile, _, _ in doubts for cell in _chunks(profile, nout)}
        - {_describe(small) for _, small, _ in doubts}
    )
    words = {word for _, _, word in doubts}
    word = words.pop() if len(words) == 1 else "number"
    reason = f"{name} with a Python {word} depends on its value: some give {', '.join(others)}; pass the value"
    return Unknown(reason, likely)


def _value_answer(
    name: str,
    cell: str,
    table: str,
    answer: Known[tuple[str, ...]] | Refused,
    operands: tuple[DTypeLike, ...],
    given: list[tuple[Any, str]],
    library: Library,
) -> Outcome[tuple[str, ...]]:
    """What a cell found by value says, by one rule for every library.

    The table's own cell is the table's answer. A cell of types is those
    types, and `#` is not covered. A refusal is `int-overflow` for an
    `OverflowError`, `negative-power` for an integer to a negative integer
    power, `no-loop` for a `TypeError`, and `int-value` for any other.
    """
    if cell == table:
        return answer
    if not _is_error(cell):
        return _decode(cell, "", library)
    return Refused(_value_refusal(name, cell, operands, [value for value, theirs in given if theirs == cell], library))


def _value_refusal(
    name: str, cell: str, operands: tuple[DTypeLike, ...], culprits: list[Any], library: Library
) -> Refusal:
    """The refusal of a call for a Python number's value, from the cell that holds what the library raised.

    `culprits` are the values whose cell it is, which the message names.

    Under NumPy the class is NumPy's, as the rules have always named it.
    Under a library with its own exceptions it is the class the library
    raised, as the cell records it, and the refusal says so
    (`Refusal.measured`).
    """
    measured = library.raises is not None
    raised = _measured_class(cell)
    dtypes = library.dtypes
    if cell[0] == _OVERFLOW:
        if culprits:
            which = " and ".join(_the(value) for value in culprits)
            verb = "do" if len(culprits) > 1 else "does"
        else:
            which, verb = "a Python int", "does"
        message = f"{name}: {which} {verb} not fit the type {_title(library)} casts it to"
        return Refusal("int-overflow", message, "OverflowError", measured=measured)
    if name in _POWERS and len(operands) == 2 and type(operands[1]) is int and operands[1] < 0:
        base = (_input_key(operands[0], dtypes) or "").removeprefix(_ZERO_D)
        if base == _PY_INT or (base in dtypes.DTYPE_INFO and dtypes.DTYPE_INFO[base][0] in "biu"):
            message = f"{name}: integers to negative integer powers are not allowed"
            return Refusal("negative-power", message, raised if measured else "ValueError", measured=measured)
    if raised == "TypeError":
        message = f"{name} has no loop for {_listing(operands, dtypes)}"
        return Refusal("no-loop", message, "TypeError", measured=measured)
    which = " and ".join(_the(value) for value in culprits) if culprits else "a Python number of some value"
    message = f"{name}: {_title(library)} refuses {which} among {_listing(operands, dtypes)}"
    return Refusal("int-value", message, raised, measured=measured)


def _title(library: Library) -> str:
    """The library as a sentence names it."""
    return _TITLES.get(library.name, library.name)


def _plural(operands: tuple[DTypeLike, ...], library: Library) -> str:
    """The Python numbers among the operands, in a word: `ints` where each is one."""
    keys = {_input_key(operand, library.dtypes) for operand in operands} & set(_NUMBERS)
    return "ints" if keys == {_PY_INT} else "numbers"


def _is_error(cell: str) -> bool:
    return cell[0] in codes.REFUSALS


def _combine_values(
    found: list[str], doubts: list[set[str]], table: str, *, converted_first: bool
) -> str | None:
    """The cell of a call with several Python numbers, from each one's, or None where the tables do not hold it.

    The one rule of the ufuncs, `result_type` and the products. `found`
    holds the cell of each number given by its value, each found with the
    others small; `doubts` the cells each number given only by its type,
    the type `int`, may give at its probes. `table` is the cell of the
    call with every number small.

    Where the library makes an array of each Python int before the call
    (`converted_first`, `Library.ints_converted_first`), one that does not
    fit raises `OverflowError` whatever the rest: `np.power(2**63, -1)`
    never reaches the negative power. Otherwise an error is the answer
    where nothing beside it can change it: it is the one cell that is not
    the table's, or an `OverflowError`, a number that does not fit beside
    any type; and every error a number in doubt may give is it, and is an
    `OverflowError`, or such a number gives none. Two that change the cell
    otherwise are the answer only where they agree on types: an error of
    one is for the other small, as torch's for 2**63 beside an int64,
    which two of 2**63 do not meet. With a number in doubt and no error,
    the tables hold no one cell.
    """
    if converted_first:
        overflow = next((cell for cell in found if cell[0] == _OVERFLOW), None)
        if overflow is not None:
            return overflow
    errors = {cell for cell in found if _is_error(cell)}
    if len(errors) > 1:
        return None
    if errors:
        (error,) = errors
        fits = error[0] != _OVERFLOW
        changed = [cell for cell in found if cell != table]
        theirs = {cell for cells in doubts for cell in cells if _is_error(cell) and cell != table}
        if (len(changed) <= 1 or not fits) and theirs <= errors and (not theirs or not fits):
            return error
        return None
    if doubts or not found:
        return None
    return found[0] if len(set(found)) == 1 else None


_BESIDE: dict[str, dict[str, Any]] = {
    "py:int": {"py:int": 2, "py:float": 1.0, "py:complex": 1j},
    "py:float": {"py:int": 1, "py:float": 1.0, "py:complex": 1j},
    "py:complex": {"py:int": 1, "py:float": 1.0, "py:complex": 1j},
}
"""The Python number each other one stood for when a number was asked by value, by the inputs of the two.

As `tools/generate_tables.py` asked them: beside a Python int probed,
another Python int is 2.
"""


def _measured_exactly(numbers: list[tuple[Any, str, str | None]]) -> str | None:
    """The cell of a call of several Python numbers that the tables hold as it is, or None.

    Each number's profile was asked with the others at the numbers of
    `_BESIDE`. Where every other number is that one, the number's own cell
    is the call's: `bitwise_left_shift(2, -1)` is the cell of -1 beside 2,
    which array-api-strict refuses for the sign of the count before it
    refuses two Python numbers. None where a number is given by its type.
    """
    if len(numbers) < 2 or any(cell is None for _, _, cell in numbers):
        return None
    for at, (_, key, cell) in enumerate(numbers):
        beside = _BESIDE[key]
        if all(
            type(other) is type(beside[other_key]) and other == beside[other_key]
            for place, (other, other_key, _) in enumerate(numbers) if place != at
        ):
            return cell
    return None


def _chunks(profile: str, nout: int) -> set[str]:
    return {profile[i:i + nout] for i in range(0, len(profile), nout)}


def _cell_at(probes: tuple[int, ...], profile: str, nout: int, value: int) -> str | None:
    """The cell of a profile for a value: at a probe, or between two that agree."""
    i = bisect_left(probes, value)
    if i < len(probes) and probes[i] == value:
        return profile[i * nout:(i + 1) * nout]
    # Below the first probe or above the last, a value is as far out of
    # every type's range as that probe.
    if i == 0:
        return profile[:nout]
    if i == len(probes):
        return profile[-nout:]
    below, above = profile[(i - 1) * nout:i * nout], profile[i * nout:(i + 1) * nout]
    return below if below == above else None


def _same_float(a: float, b: float) -> bool:
    """Whether two floats are the same value: nan is nan, and -0.0 is not 0.0."""
    return (a == b and math.copysign(1.0, a) == math.copysign(1.0, b)) or (a != a and b != b)


def _float_cell_at(probes: tuple[float, ...], profile: str, nout: int, value: float) -> str | None:
    """The cell of a profile for a Python float: at a probe, or between two finite probes that agree.

    The probes are in order. An infinity and nan are looked up only at
    themselves. A finite value beyond the outermost finite probe, `1e300`
    or `-1e300`, has its cell where that probe and the one inside it agree:
    no type covered has a limit between `1e300` and the largest float, so
    torch's `power` of a `float16` tensor refuses `1e301` as it refuses
    `1e300` and `3.5e38`.
    """
    below = above = None
    for i, probe in enumerate(probes):
        if _same_float(probe, value):
            return profile[i * nout:(i + 1) * nout]
        if not math.isfinite(probe) or not math.isfinite(value):
            continue
        if probe < value:
            below = i
        elif probe > value and above is None:
            above = i

    def at(i: int) -> str:
        return profile[i * nout:(i + 1) * nout]

    if below is None and above is None:
        return None
    if below is None or above is None:
        edge, inner = (above, above + 1) if below is None else (below, below - 1)  # type: ignore[operator]
        if not 0 <= inner < len(probes) or not math.isfinite(probes[inner]):
            return None
        return at(edge) if at(edge) == at(inner) else None  # type: ignore[arg-type]
    return at(below) if at(below) == at(above) else None


def _float_cell_near(probes: tuple[float, ...], profile: str, nout: int, value: float) -> str | None:
    """The likely cell of a Python float between two probes that disagree, where one of them stands alone.

    A probe whose cell differs from the one both its neighbours share is a
    value the library answers apart: torch's `power` of a `float8` tensor
    short-cuts the exponent 1.0, and raises for every other but 0. A value
    beside it is likely as the probe on its other side. None where neither
    probe, or both, stand alone.
    """
    finite = [i for i, probe in enumerate(probes) if math.isfinite(probe)]
    below = max((i for i in finite if probes[i] < value), default=None)
    above = min((i for i in finite if probes[i] > value), default=None)
    if below is None or above is None:
        return None

    def at(i: int) -> str:
        return profile[i * nout:(i + 1) * nout]

    def alone(i: int) -> bool:
        return 0 < i < len(probes) - 1 and at(i - 1) == at(i + 1) != at(i)

    if alone(below) != alone(above):
        return at(above) if alone(below) else at(below)
    return None


def _complex_cell_at(probes: tuple[complex, ...], profile: str, nout: int, value: complex) -> str | None:
    """The cell of a profile for a Python complex: only at a probe, since complex numbers have no order."""
    for i, probe in enumerate(probes):
        if _same_float(probe.real, value.real) and _same_float(probe.imag, value.imag):
            return profile[i * nout:(i + 1) * nout]
    return None


_CELL_AT: dict[str, Any] = {"py:int": _cell_at, "py:float": _float_cell_at, "py:complex": _complex_cell_at}
"""What looks a value up in a profile, by the Python number's input."""


@cache
def _slots(inputs: tuple[str, ...], nin: int, key: str = _PY_INT) -> tuple[int, ...]:
    """For each combination of inputs, how many operands of the input `key` the combinations before it hold."""
    out = []
    total = 0
    place = inputs.index(key)
    for combination in itertools.product(range(len(inputs)), repeat=nin):
        out.append(total)
        total += combination.count(place)
    return tuple(out)


def _describe(cell: str) -> str:
    if cell[0] in codes.REFUSALS:
        return _CLASS_OF.get(cell[0], "Exception")
    names = [codes.NAMES.get(code) for code in cell]
    if any(name is None for name in names):
        return "a type not covered"
    return ", ".join(names)  # type: ignore[arg-type]


@gated
def ufunc_dtype(name: str, *operands: DTypeLike, operator: bool = False) -> Outcome[str]:
    """The element type of a ufunc's first output.

    The convenient form of `ufunc_dtypes` for the ufuncs with one output,
    which is nearly all of them.

    Args:
        name: The ufunc's NumPy name.
        *operands: The element type of each input.
        operator: Whether the call is the ufunc's Python operator, `a + 1`
            rather than `add(a, 1)`, as for `ufunc_dtypes`.

    Returns:
        The result type, with the same three answers as `ufunc_dtypes`.

    Example:
        >>> from shaperules import ufunc_dtype
        >>> ufunc_dtype("true_divide", "int32", "int32").value
        'float64'
        >>> ufunc_dtype("sqrt", "int8").value
        'float16'
        >>> ufunc_dtype("power", "bool", 2).value, ufunc_dtype("power", "bool", 2, operator=True).value
        ('int64', 'int8')
    """
    if operator:
        return _one(_ufunc_dtypes(name, *operands, operator=True))
    for operand in operands:
        if type(operand) is not str:
            return _one(_ufunc_dtypes(name, *operands))
    key = (name, operands, LIBRARY.get())
    cached = _UFUNC_ANSWERS.get(key)
    if cached is not None:
        return cached
    answer = _one(_ufunc_dtypes(name, *operands))
    if len(_UFUNC_ANSWERS) < _UFUNC_ANSWERS_MAX:
        _UFUNC_ANSWERS[key] = answer
    return answer


# `ufunc_dtype`'s answers for operands written as names, the fast path: one
# lookup after the first call, for the library answered for. Only names are
# kept, so no two keys that compare equal stand for different operands (as
# `1` and `True` would).
_UFUNC_ANSWERS: dict[tuple[str, tuple[object, ...], Library], Outcome[str]] = {}
_UFUNC_ANSWERS_MAX = 1 << 16


def reduction_names() -> tuple[str, ...]:
    """The reductions `reduce_dtype` knows.

    Returns:
        The names, sorted.
    """
    return tuple(sorted(LIBRARY.get().types.reductions))


@gated
def reduce_dtype(name: str, dtype: DTypeLike) -> Outcome[str]:
    """The element type a reduction or a running total returns.

    Args:
        name: The NumPy function: `"sum"`, `"mean"`, `"std"`, `"max"`,
            `"argmax"`, `"cumsum"`, `"any"`, and the others of
            `reduction_names()`.
        dtype: The element type of the operand.

    Returns:
        The result type, for the function's default arguments (no
        `dtype=`). `Refused`, raising `TypeError`, where NumPy refuses
        the type (`np.ptp` of booleans). Where the library refuses it
        with no axis and answers over one, as torch's `count_nonzero` of
        `uint16`, the answer is `Unknown`.

    Example:
        >>> from shaperules import reduce_dtype
        >>> reduce_dtype("sum", "int8").value
        'int64'
        >>> reduce_dtype("mean", "float32").value
        'float32'
    """
    library = LIBRARY.get()
    types = library.types
    cells = types.reductions.get(name)
    if cells is None:
        return Unknown(f"reduction {name!r} is not covered")
    key = library.dtypes.canonical(dtype)
    if not isinstance(key, str):
        return Unknown(f"element type {_shown(dtype)} is not covered")
    return _one(_decode(cells[types.index[key]], f"{name} is not defined for {key}", library))


@gated
def ufunc_method_dtype(name: str, dtype: DTypeLike) -> Outcome[str]:
    """The element type of `ufunc.reduce`, `ufunc.accumulate` and `ufunc.reduceat`.

    They are not the result of one call of the ufunc: `np.add.reduce` of
    an int8 array is int64, as `np.sum` is, where `np.add` of two int8
    arrays is int8. And a ufunc whose result is another type than its
    operands cannot be reduced: `np.less.reduce` of an int array raises.

    Args:
        name: The NumPy name of a ufunc of two inputs and one output.
        dtype: The element type of the array.

    Returns:
        The result type, for the method's default arguments (no
        `dtype=`). `Refused`, raising `TypeError`, where NumPy has no
        such reduction, and `ValueError`, of the kind `ufunc-method`, for
        a ufunc that is not of two inputs and one output, such as `divmod`
        or `negative`, whatever the type: NumPy's, a registered one, and
        JAX's `negative` (`Library.methods_refused`). `Unknown` where the three do not agree: NumPy's
        `ldexp.reduce` of an integer array is `float16` and its
        `accumulate` refuses, and JAX's `add.reduce` of `int8` is its
        default integer where `accumulate` keeps `int8`.

    Example:
        >>> from shaperules.dtypes import ufunc_method_dtype
        >>> ufunc_method_dtype("add", "int8").value
        'int64'
        >>> ufunc_method_dtype("maximum", "int8").value
        'int8'
        >>> ufunc_method_dtype("less", "int8").refusal.raises
        'TypeError'
    """
    library = LIBRARY.get()
    types = library.types
    cells = types.methods.get(name)
    if cells is None and name in _registered(types):
        cells = _REGISTERED[name].methods or None
    if cells is None:
        registered = _registered(types).get(name)
        if registered is not None and (registered.nin, registered.nout) != (2, 1):
            # A NumPy ufunc, whose methods NumPy refuses as it refuses its own.
            binary = registered.nin == 2
        elif registered is None and name in library.methods_refused:
            binary = name in types.binary
        else:
            return Unknown(f"ufunc {name!r} has no reduction that is covered")
        # The methods of a ufunc that is not of two inputs and one output are refused whatever the array.
        return refused("ufunc-method", f"{name}.reduce: reduce only supported for "
                       + ("functions returning a single value" if binary else "binary functions"))
    key = library.dtypes.canonical(dtype)
    if not isinstance(key, str):
        return Unknown(f"element type {_shown(dtype)} is not covered")
    cell = cells[types.index[key]]
    if cell == codes.OTHER:
        # The tables write `#` where the three methods do not agree.
        return Unknown(f"{name}.reduce, .accumulate and .reduceat of {key} do not agree: "
                       "one gives another type than the others, or refuses where they answer")
    return _one(_decode(cell, f"{name}.reduce has no loop for {key}", library))


def product_names() -> tuple[str, ...]:
    """The products `product_dtype` knows.

    Returns:
        The names, sorted: `dot`, `inner`, `matmul`, `outer`, `tensordot`, `vecdot`.
    """
    return tuple(sorted(LIBRARY.get().types.products))


@gated
def product_dtype(name: str, a: DTypeLike, b: DTypeLike) -> Outcome[str]:
    """The element type of a product: `matmul`, `dot`, `vecdot`, `inner`, `outer`, `tensordot`.

    These are not element-wise, so `ufunc_dtype` does not answer for
    them, `matmul` and `vecdot` included. The answer does not depend on
    the shapes, and it is read from a table generated from NumPy.

    A Python number is not weak here as it is for a ufunc: it is the array
    `np.asarray` makes of it. `np.dot` of an int8 array and a Python int is
    int64, where `np.multiply` is int8; for an int from `2**63` it is
    float64, with the int as uint64.

    Another library's answer for a Python int is read from its own table by
    value: JAX keeps the int weak, and refuses one outside its default
    integer (`int-overflow`); torch's products take no Python number.

    An array with no axes, `ZeroD`, is refused by `matmul` and `vecdot`,
    which need an axis, where the library refuses it: every library's
    `matmul`, and NumPy's and JAX's `vecdot`. torch's `vecdot` takes it.
    JAX's refuse it beside any operand, a Python number or bool included,
    but for a Python int JAX cannot make, which is `int-overflow` first.

    Args:
        name: The NumPy function: one of `product_names()`.
        a: The element type of the first operand.
        b: The element type of the second.

    Returns:
        The result type. `Refused`, raising `ValueError`, for a Python
        number given to `matmul` or `vecdot`, `True` and `False` among
        them, which take no operand without axes, and `OverflowError` before that for a Python int
        that does not fit the other's type, as for `ufunc_dtype("add")`.
        `Unknown` when the function or a type is not covered, and for the
        type `int`, likely the answer for an int that fits int64.

    Example:
        >>> from shaperules import product_dtype
        >>> product_dtype("matmul", "int8", "uint8").value
        'int16'
        >>> product_dtype("dot", "int8", 5).value
        'int64'
    """
    library = LIBRARY.get()
    types = library.types
    cells = types.products.get(name)
    if cells is None:
        return Unknown(f"product {name!r} is not covered")
    keys = [_input_key(a, library.dtypes), _input_key(b, library.dtypes)]
    for operand, key in zip((a, b), keys, strict=True):
        if key is None:
            return Unknown(f"element type {_shown(operand)} is not covered")
    index, width = types.input_index, len(types.inputs)
    # A Python bool given as itself is a value with no axes, as a Python int
    # is: its key is the bool array's, which the tables answer for.
    values = [type(operand) is bool for operand in (a, b)]
    zero = [isinstance(operand, ZeroD) for operand in (a, b)]
    if (
        name in _AXES_NEEDED and any(zero) and library.products_refuse_no_axes_first
        and not any(key.startswith(_ZERO_D) for key in keys)  # type: ignore[union-attr]
    ):
        return _product_no_axes_anyway(name, (a, b), keys, values, zero, library)  # type: ignore[arg-type]
    taken = _python_bool("product_dtype", name, 1, cells, (a, b), library) if any(values) else None
    if isinstance(taken, Refused) or (taken is not None and any(zero)):
        return taken
    if name in _AXES_NEEDED and any(zero):
        found = _product_no_axes(name, (a, b), keys, zero, cells, library)  # type: ignore[arg-type]
        if found is not None:
            return found
    if name in ("matmul", "vecdot") and any(values) and not any(key in _WEAK_NAMES.values() for key in keys):
        which = values.index(True)
        number = [_PY_INT if value else key for value, key in zip(values, keys, strict=True)]
        if taken is not None and cells[index[number[0]] * width + index[number[1]]] == codes.REFUSED:  # type: ignore[index]
            # The library takes no Python number here at all, whose `TypeError` is not for the axes.
            return taken
        return refused(f"{name}-scalar", f"{name}: operand {which} is a Python bool, which has no axes")
    if taken is not None:
        # But for that refusal, which each library was asked for, a Python bool is read as an array of `bool`
        # only where the library does so.
        return taken
    cell = cells[index[keys[0]] * width + index[keys[1]]]  # type: ignore[index]
    if name in ("matmul", "vecdot") and cell == codes.OTHER and any(key in _WEAK_NAMES.values() for key in keys):
        # NumPy's table does not hold the `ValueError` its matmul and vecdot raise for a Python number.
        which = 0 if keys[0] in _WEAK_NAMES.values() else 1
        scalar = refused(f"{name}-scalar", f"{name}: operand {which} is a Python number, which has no axes")
        if _PY_INT not in keys:
            return scalar
        # Both are ufuncs: before the axes, NumPy casts a Python int as `add`
        # does, and raises if it does not fit.
        cast = _ufunc_dtypes("add", a, b)
        if isinstance(cast, Refused) and cast.refusal.raises == "OverflowError":
            return refused("int-overflow", name + cast.refusal.message.removeprefix("add"), "OverflowError")
        if isinstance(cast, Unknown):
            return Unknown(cast.reason.replace("add", name, 1), scalar)
        return scalar
    # The table holds what the library does with a Python number, its refusals included.
    found = _one(_decode(cell, f"{name} has no loop for {_listing((a, b), library.dtypes)}", library))
    if _PY_INT not in keys or isinstance(found, Unknown):
        return found
    ints = types.int_values
    chars = None if ints is None else ints.products.get(name)
    if ints is None or chars is None:
        return Unknown(f"what {library.name} does with a Python int by its value is not tabulated", found)
    return _product_by_value(name, (a, b), keys, cell, found, chars, library, ints)  # type: ignore[arg-type]


def _product_no_axes(
    name: str,
    operands: tuple[DTypeLike, DTypeLike],
    keys: list[str],
    zero: list[bool],
    cells: str,
    library: Library,
) -> Outcome[str] | None:
    """`matmul` or `vecdot` of an operand with no axes, or None where the tables' own cell is the answer.

    Under a library whose tables hold the 0-d operand as an input of its
    own, as torch's do, the cell is what the library did. A refusal there
    is the product's refusal of a value with no axes, with the class
    measured, where the same call of arrays with axes answers: torch's
    `matmul` of two `float32` tensors. Where that call is refused too, the
    refusal is for the element types, and the cell is read as any other:
    torch's `vecdot` takes a 0-d operand, and refuses two `bool` tensors
    with axes or without. A type is the answer, as for torch's `vecdot`
    of two floats. Elsewhere
    a 0-d operand is read as an array of its type, and the product refuses
    it for having no axes: the library was asked that each such call
    raises, when its tables were made. Beside a Python number NumPy's own
    order of refusals stands, and another library's was not asked.
    """
    types = library.types
    index, width = types.input_index, len(types.inputs)
    numbers = [key in _WEAK_NAMES.values() for key in keys]
    cell = cells[index[keys[0]] * width + index[keys[1]]]
    which = zero.index(True)
    message = f"{name}: operand {which} has no axes"
    if any(key.startswith(_ZERO_D) for key in keys):
        if any(numbers) or cell not in codes.REFUSALS:
            return None
        with_axes = cells[index[keys[0].removeprefix(_ZERO_D)] * width + index[keys[1].removeprefix(_ZERO_D)]]
        if with_axes in codes.REFUSALS:
            return None
        return Refused(Refusal(f"{name}-scalar", message, _measured_class(cell), measured=library.raises is not None))
    if any(numbers):
        if library.no_axes_beside_number_tabulated:
            return None
        return Unknown(f"what {_title(library)}'s {name} does with an operand with no axes beside a Python number "
                       "is not tabulated")
    if cell in codes.REFUSALS:
        # Refused for the element types too: which of the two the library raises was not asked.
        return Unknown(f"{name} has no loop for {_listing(operands, library.dtypes)}, and operand {which} has no axes: "
                       "which the library raises for is not tabulated")
    return refused(f"{name}-scalar", message)


def _product_no_axes_anyway(
    name: str,
    operands: tuple[DTypeLike, DTypeLike],
    keys: list[str],
    values: list[bool],
    zero: list[bool],
    library: Library,
) -> Outcome[str]:
    """`matmul` or `vecdot` of an operand with no axes, under a library that reads it as an array of its type.

    JAX's tables have no 0-d input, and JAX was asked that its `matmul`
    and `vecdot` refuse every 0-d operand, with `ValueError` and
    `IndexError`: beside an array of any type, another 0-d array, a Python
    number or a Python bool, and for element types it has no loop for.
    The one refusal before it is of a Python int JAX cannot make, as
    `OverflowError`: the same product of arrays with axes says which.
    """
    numbers = [key in _WEAK_NAMES.values() or value for key, value in zip(keys, values, strict=True)]
    which = next(i for i in (0, 1) if zero[i] or numbers[i])
    scalar = refused(f"{name}-scalar", f"{name}: operand {which} has no axes")
    if _PY_INT not in keys or any(values):
        return scalar
    with_axes = _product_dtype(name, *(o.dtype if isinstance(o, ZeroD) else o for o in operands))
    if isinstance(with_axes, Refused) and with_axes.refusal.kind == "int-overflow":
        return with_axes
    if isinstance(with_axes, Unknown):
        return Unknown(f"{_title(library)}'s {name} refuses an operand with no axes, but first a Python int it "
                       "cannot make, and the value is not given", scalar)
    return scalar


def _product_by_value(
    name: str,
    operands: tuple[DTypeLike, DTypeLike],
    keys: list[str],
    table: str,
    answer: Known[str] | Refused,
    chars: str,
    library: Library,
    ints: IntValues,
) -> Outcome[str]:
    """The answer of a product with a Python int among its operands, by the int's value.

    Each Python int operand has a profile, as for a ufunc: the product's
    cell at each probe, another Python int being 2. A cell that is the
    table's own, `table`, changes nothing.

    Two Python ints that each change the cell have no cell of their own.
    Where the library makes an array of each first, as NumPy does, the
    answer is the table's for the two arrays' types: that is read from the
    library's profile of an int alone, and taken only where it gives each
    int's own cell too.
    """
    types = library.types
    index, width = types.input_index, len(types.inputs)
    slot = _slots(types.inputs, 2)[index[keys[0]] * width + index[keys[1]]]
    cells: list[tuple[int, str]] = []
    doubts: list[tuple[str, str]] = []
    for i, operand in enumerate(operands):
        if keys[i] != _PY_INT:
            continue
        profile = ints.profile(chars[slot])
        slot += 1
        if type(operand) is int:
            cell = _cell_at(ints.probes, profile, 1, operand)
            if cell is None:
                return Unknown(f"what {name} does with {_the(operand)} is not tabulated", answer)
            if cell == codes.OTHER != table:
                return _not_covered(operand, library)
            cells.append((i, cell))
        elif profile != profile[0] * len(ints.probes):
            small = _cell_at(ints.probes, profile, 1, 1)
            assert small is not None
            doubts.append((profile, small))
    changed = [(i, cell) for i, cell in cells if cell != table]
    errors = {cell for _, cell in changed if cell in codes.REFUSALS}
    found: Outcome[str]
    if errors:
        # The product makes no array of each int first: `_as_arrays` reads where it does.
        error = _combine_values(
            [cell for _, cell in changed], [set(profile) for profile, _ in doubts], table, converted_first=False
        )
        if error is None:
            reason = f"what {name} does with the Python ints {_listing(operands, library.dtypes)} is not tabulated"
            return Unknown(reason, answer if len(errors) > 1 else None)
        values = [operands[i] for i, cell in changed if cell == error]
        found = Refused(_value_refusal(name, error, operands, values, library))
    elif not changed:
        found = answer
    elif len(changed) == 1:
        found = _one(_decode(changed[0][1], "", library))
    else:
        found = _as_arrays(name, operands, keys, changed, library, ints)
    if isinstance(found, Unknown):
        return found
    if not doubts:
        return found
    if library.python_int_words is not None:
        return Unknown(f"a Python int is {library.python_int_words}; pass the value", found)
    others = sorted({_describe(cell) for profile, _ in doubts for cell in profile} - {_describe(s) for _, s in doubts})
    return Unknown(f"{name} with a Python int depends on its value: some give {', '.join(others)}; pass the value",
                   found)


def _as_arrays(
    name: str,
    operands: tuple[DTypeLike, DTypeLike],
    keys: list[str],
    changed: list[tuple[int, str]],
    library: Library,
    ints: IntValues,
) -> Outcome[str]:
    """A product of two Python ints that each change its cell: the table's cell for the arrays made of them.

    Only where the library's own cells say it makes an array of each: the
    cell of each int, beside the small one, is the table's for the type
    the library makes of that int alone.
    """
    types = library.types
    index, width = types.input_index, len(types.inputs)
    cells = types.products[name]
    alone = ints.profile(ints.result_type[-1])
    small = codes.NAMES.get(_cell_at(ints.probes, alone, 1, 2) or "")
    made: list[str] = []
    for i, cell in changed:
        value = operands[i]
        assert isinstance(value, int)
        name_of = codes.NAMES.get(_cell_at(ints.probes, alone, 1, value) or "")
        if name_of is None or small is None or name_of not in index:
            break
        pair = (name_of, small) if i == 0 else (small, name_of)
        if cells[index[pair[0]] * width + index[pair[1]]] != cell:
            break
        made.append(name_of)
    if len(made) < 2:
        return Unknown(f"what {name} does with the Python ints {_listing(operands, library.dtypes)} is not tabulated")
    return _one(_decode(cells[index[made[0]] * width + index[made[1]]],
                        f"{name} has no loop for {_listing(operands, library.dtypes)}", library))


def _no_number_taken(
    name: str, nout: int, cells: str, operands: tuple[DTypeLike, ...], library: Library,
) -> Refused | None:
    """The refusal of a Python bool where the library refuses every Python number, or None.

    A Python bool given as itself is not tabulated under a library other
    than NumPy. But where the library refuses a Python int, a float and a
    complex in its place beside the same operands, it refuses the bool
    too: torch, asked for every ufunc and every product and every input
    beside a bool, did so in each such place, as `atan2(t, True)` and
    `matmul(t, True)` raise `TypeError` where `atan2(t, 1)` and
    `matmul(t, 1)` do (`Library.bool_refused_with_numbers`). The class is the one measured for a Python int in
    that place, of which the bool's is the same or a subclass: `add` of a
    `float8_e4m3fn` tensor raises `RuntimeError` for 1 and
    `NotImplementedError` for `True`. Another bool among the operands is
    read as a Python int.
    """
    types = library.types
    index, width = types.input_index, len(types.inputs)
    keys = [_PY_INT if type(operand) is bool else _input_key(operand, library.dtypes) for operand in operands]
    if None in keys:
        return None

    def cell(at: Sequence[str]) -> str:
        position = 0
        for key in at:
            position = position * width + index[key]
        return cells[position * nout:(position + 1) * nout]

    for place, operand in enumerate(operands):
        if type(operand) is not bool:
            continue
        found = [cell([*keys[:place], number, *keys[place + 1:]]) for number in _NUMBERS]  # type: ignore[list-item]
        if all(any(code in codes.REFUSALS for code in each) for each in found):
            message = f"{name} takes no Python number as operand {place}: {_listing(operands, library.dtypes)}"
            return Refused(Refusal("no-loop", message, _measured_class(found[0]), measured=library.raises is not None))
    return None


def _python_bool(
    rule: str, name: str, nout: int, cells: str, operands: tuple[DTypeLike, ...], library: Library,
) -> Refused | Unknown[Any] | None:
    """The answer for a Python bool given as itself among `operands`, or None where the tables answer for it.

    The tables answer where the library reads the bool as an array of
    `bool` (`Library.bool_as_array`), as NumPy does. Elsewhere it is
    refused where the library refuses every Python number in its place in
    `rule`, where that was measured (`Library.bool_refused_with_numbers`,
    `_no_number_taken`), and `Unknown` otherwise. `cells` and `nout` are
    `name`'s row in the tables of `rule`.
    """
    if library.bool_as_array:
        return None
    if rule in library.bool_refused_with_numbers:
        refusal = _no_number_taken(name, nout, cells, operands, library)
        if refusal is not None:
            return refusal
    return _bool_value(library)


def _bool_value(library: Library) -> Unknown[Any]:
    """The answer for a Python bool given as itself under a library other than NumPy.

    NumPy takes `True` as it takes an array of `bool`, and the tables
    answer for that. No other library was asked what it does with the
    value: torch's functions refuse a Python bool where they take a
    tensor of `bool`, and where they take one beside a tensor it is not
    by the tensor's cell.
    """
    return Unknown(f"what {_title(library)} does with a Python bool given as itself is not tabulated; "
                   "the type bool is an array of it")


def _not_covered(value: int, library: Library) -> Unknown[str]:
    """The answer for a Python int the library makes what is not an array of a type covered."""
    if library.ints_in_object_arrays:
        return Unknown(f"{_title(library)} holds {_the(value)} in an object array, which is not covered")
    return Unknown(f"what {_title(library)} makes of {_the(value)} is not one of the element types covered")


def _one(answer: Outcome[tuple[str, ...]]) -> Outcome[str]:
    if isinstance(answer, Known):
        return Known(answer.value[0])
    if isinstance(answer, Unknown) and isinstance(answer.likely, Known):
        return Unknown(answer.reason, Known(answer.likely.value[0]))
    return answer  # type: ignore[return-value]


def _is_number(operand: DTypeLike) -> bool:
    """Whether an operand is a Python number: one given as itself, or the type `int`, `float` or `complex`."""
    return type(operand) in _VALUE_KEYS or operand is int or operand is float or operand is complex


def _input_key(operand: DTypeLike, dtypes: Dtypes) -> str | None:
    """An operand's input in the library's tables, or None for what is not covered.

    A 0-d operand is the 0-d input of its type where the library's tables
    have one, and otherwise the type itself: an array of it.
    """
    value = _VALUE_KEYS.get(type(operand))
    if value is not None:
        return value
    if isinstance(operand, ZeroD):
        name = dtypes.canonical(operand.dtype)
        if not isinstance(name, str):
            return None
        key = _ZERO_D + name
        return key if key in dtypes.types.input_index else name
    name = dtypes.canonical(operand)
    if isinstance(name, type):
        return _WEAK_NAMES[name]
    return name


def _decode(cell: str, message: str, library: Library) -> Outcome[tuple[str, ...]]:
    """A cell's answer.

    A call that raises is refused with `TypeError`, NumPy's class. Under a
    library with its own exceptions (`Library.raises`) the refusal names
    the class the library raised for these element types, as the cell
    records it, and says so (`Refusal.measured`). A cell is `~`
    (`codes.VARIES`) where the library refused the table's call and
    answered another of the same element types: torch's `matmul` refuses
    two `float8_e4m3fn` vectors and multiplies two matrices.
    """
    if len(cell) == 1:
        name = codes.NAMES.get(cell)
        if name is not None:
            return Known((name,))
    names = tuple(codes.NAMES.get(code) for code in cell)
    if None not in names:
        return Known(names)  # type: ignore[arg-type]
    if any(code in codes.REFUSALS for code in cell):
        if library.raises is None:
            return refused("no-loop", message, "TypeError")
        return Refused(Refusal("no-loop", message, _measured_class(cell), measured=True))
    if codes.NONE in cell:
        return Unknown(f"{library.name} has no counterpart for this call")
    if codes.VARIES in cell:
        return Unknown(f"{_title(library)} answers these element types at some shapes or axes and refuses them at "
                       "others, and the element types do not say which")
    return Unknown("the result is not one of the element types covered")


def _measured_class(cell: str) -> str:
    """The class a library raised, as a cell records it: `Exception` for one `codes.ERRORS` does not name."""
    raised = {code for code in cell if code in codes.REFUSALS}
    code = raised.pop() if len(raised) == 1 else codes.OTHER_ERROR
    return _CLASS_OF.get(code, "Exception")


def _spell(value: int | float | complex) -> str:
    """A Python number in a list of operands: itself, or for a long int its size."""
    if not isinstance(value, int):
        return repr(value)
    if value.bit_length() <= 64:
        return str(value)
    return f"{'negative ' if value < 0 else ''}int of {value.bit_length()} bits"


def _shown(operand: object) -> str:
    """An operand in a message: its `repr`, with an int too long to print named by its size."""
    if type(operand) is int and operand.bit_length() > 64:
        return _spell(operand)
    return repr(operand)


def _the(value: int | float | complex) -> str:
    """A Python number in a sentence."""
    if not isinstance(value, int):
        return f"the Python {type(value).__name__} {value!r}"
    if value.bit_length() <= 64:
        return f"the Python int {value}"
    return f"a {'negative ' if value < 0 else ''}Python int of {value.bit_length()} bits"


def _the_number(value: object) -> str:
    """A Python number of any of the four types in a sentence."""
    if type(value) is bool:
        return f"the Python bool {value!r}"
    assert isinstance(value, int | float | complex)
    return _the(value)


def _listing(operands: Iterable[DTypeLike], dtypes: Dtypes = _NUMPY) -> str:
    out = []
    for operand in operands:
        if type(operand) is int:
            out.append(_spell(operand))
            continue
        if type(operand) in (bool, float, complex):
            out.append(repr(operand))
            continue
        if isinstance(operand, ZeroD):
            out.append(f"0-d {dtypes.canonical(operand.dtype)}")
            continue
        name = dtypes.canonical(operand)
        out.append(name.__name__ if isinstance(name, type) else str(name))
    return ", ".join(out)


_ufunc_dtypes = ungated(ufunc_dtypes)
_product_dtype = ungated(product_dtype)
"""The two rules, called from the others, whose arguments the gate has read."""
