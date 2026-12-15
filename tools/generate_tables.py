"""Write NumPy's result types, asked of NumPy itself, and each library's element types, asked of it.

Which loop a ufunc picks for its operands, and so the element type of its
result, is a table inside NumPy. This script asks the installed NumPy for
every ufunc and every combination of the element types this library
covers, and writes the answers down. `tests/test_tables.py` asks again on
whatever NumPy the tests run with and fails on any difference, so a table
that has drifted from NumPy cannot be released.

Run it with `uv run python tools/generate_tables.py`. It writes
`src/shaperules/_tables.py` and NumPy's element types,
`src/shaperules/_libraries/numpy_types.py`: its type list, the promotion of
two types, `can_cast`, an array beside a Python number and the types of
Python numbers alone. Each is asked of NumPy, and the promotion of several
types, the fold the package makes of the promotion of two, is checked
against NumPy on every set of the types before anything is written.

`--library torch`, `jax32` or `jax64` writes that library's element types
and its own tables over them, `src/shaperules/_libraries/<library>_types.py`,
in an environment where it is installed (`docs/contributing.md`). `--check`
asks again and compares with the file, without writing it. JAX's cells are
traced and lowered rather than run (`_Jax.result` in `tools/libraries.py`);
`--eager` runs them, and the file must not change, but for `power` with a 0-d
integer exponent, which JAX answers by whether the call is traced.

What a Python number does by its value is asked of every library, NumPy
included: each ufunc at each of `INT_PROBES` for each Python int operand,
at `FLOAT_PROBES` for each Python float and at `COMPLEX_PROBES` for each
Python complex, and `result_type` and the products at `INT_PROBES`
(`value_tables`, `result_type_profiles`, `product_profiles`).

An operator is asked beside its function. Each ufunc that has a Python
operator (`OPERATORS`) has a row of the operator's own cells, `a + b`
rather than `add(a, b)`, over the same inputs, and its own rows by value
(`operator_tables`). `operator_rule` says how the row stands to the
function's: the same, the function of the operands swapped for a Python
number on the left where the library reflects, or neither, and it lists
those.

An operand with no axes, `0d:<type>`, is asked of every ufunc of two
inputs, every product and `result_type`, in either place and both
(`zero_d_inputs`). A library's tables are laid out over the 0-d input of a
type only where it changes a cell: torch reads a 0-d tensor below every
tensor with axes, NumPy and JAX as any array of its type.

The askers below (`operand`, `cell`, `method_cell`, `product_cells`,
`int_profile`, `tables`) take a library, an adapter of `tools/libraries.py`,
that defaults to NumPy asked as this file always has. `tools/compare_libraries.py`
asks torch, JAX and array-api-strict the same questions through them, over
each library's own element types. `render()` stays NumPy's.
"""
from __future__ import annotations

import argparse
import builtins
import functools
import importlib.util
import itertools
import operator as operators
import sys
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from shaperules._libraries import codes  # noqa: E402
from shaperules._libraries.elements import PYTHON_TYPES, Dtypes  # noqa: E402
from shaperules._libraries.records import ElementTypes  # noqa: E402

# One character per element type, from the package's registry: NumPy's own
# type characters, with the 64-bit integers written `q` and `Q` on every
# platform, and after them the types NumPy does not have.
ALL_CODES = dict(codes.CODES)
DTYPES = tuple(ALL_CODES)[:14]
CODES = {name: ALL_CODES[name] for name in DTYPES}
# Python numbers as operands. Under NEP 50 they are "weak": they take the
# element type of the array they meet, within their kind.
WEAK = {"py:int": 1, "py:float": 1.0, "py:complex": 1j}
INPUTS = DTYPES + tuple(WEAK)
ZERO_D = "0d:"
"""An input that is an array with no axes is written `0d:` and its type: `0d:int64`."""
REFUSED = "!"  # NumPy raises TypeError: no loop for these element types.
OTHER = "#"  # Anything else: an element type this library does not cover, or another error.

# Asked of another library, a cell names every exception by its class, and
# an element type NumPy does not have by its code in the registry.
MORE_CODES = {name: code for name, code in ALL_CODES.items() if name not in CODES}
ERRORS = codes.ERRORS
OTHER_ERROR = codes.OTHER_ERROR  # Any other exception, asked of a library.
NONE = codes.NONE  # The library has no counterpart for the call, or for one of its arguments.
VARIES = codes.VARIES  # The library refuses the table's call and answers another with the same element types.

# Python integers by value. NumPy raises for a Python int that does not fit
# the type it is converted to, and a lone one sets its own type. Each ufunc
# is asked at these values, which hold every edge of every integer type and
# the largest integer a float64 takes, from both sides. 3 is there for one
# cell: NumPy's `**` sends the exponent 2 to `square`, so a `bool` array `** 2`
# is `int8` where `** 3` is `int64`, as `** 1` is.
_FLOAT_EDGE = 2**1024 - 2**970
INT_PROBES = tuple(
    sorted(
        {0, 1, -1, 2, -2, 3, _FLOAT_EDGE - 1, _FLOAT_EDGE, -_FLOAT_EDGE, -(_FLOAT_EDGE - 1)}
        | {
            edge
            for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
            for low, high in [(int(np.iinfo(name).min), int(np.iinfo(name).max))]
            for edge in (low - 1, low, high, high + 1)
        }
    )
)
OVERFLOW = "O"  # NumPy raises OverflowError: the Python int does not fit.
NEGATIVE_POWER = "V"  # NumPy raises ValueError: an integer to a negative integer power.
# The characters that name a profile in INT_CELLS.
PROFILE_CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Python floats and complex numbers by value. torch checks the exponent of
# `pow` against the base's type, so each ufunc is asked at these too: the
# edges of float16 (65504, and 65520, which rounds to inf), of bfloat16 and
# float32 (3.4e38 fits, 3.5e38 does not), a large and the smallest float64,
# each finite one with its negative, both infinities and nan. They are in
# order, -0.0 before 0.0 and nan last.
_FLOATS = (0.0, 5e-324, 1e-50, 1.0, 65504.0, 65520.0, 7e4, 3.4e38, 3.5e38, 1e300)
FLOAT_PROBES: tuple[float, ...] = (
    float("-inf"), *(-value for value in reversed(_FLOATS)), *_FLOATS, float("inf"), float("nan"),
)
# A complex number has no order: a value is looked up only at a probe.
COMPLEX_PROBES: tuple[complex, ...] = (
    1j, 0j, complex(-0.0, -0.0), 1 + 0j, -1j, 2j, 1 + 1j, 7e4 + 0j, 1e300 + 0j,
    complex(float("inf"), 0.0), complex(float("nan"), 0.0),
)
# The probes of each Python number, by its input.
PROBES: dict[str, tuple[Any, ...]] = {"py:int": INT_PROBES, "py:float": FLOAT_PROBES, "py:complex": COMPLEX_PROBES}

REDUCTIONS = (
    "sum", "prod", "cumsum", "cumprod", "mean", "std", "var", "max", "min", "ptp",
    "any", "all", "argmax", "argmin", "median", "count_nonzero",
)


def operand(name: str, library: Any = None, shape: tuple[int, ...] = (1,)) -> object:
    """The value that stands for an input: a one-element array, a Python number, or an array with no axes."""
    if name in WEAK:
        return WEAK[name]
    if name.startswith(ZERO_D):
        name, shape = name[len(ZERO_D):], ()
    if library is not None:
        return library.ones(shape, name)
    return np.ones(shape if shape == () else 1, dtype=name)


def inputs(library: Any = None) -> tuple[str, ...]:
    """The inputs of the tables: NumPy's, or a library's own element types, the Python numbers and its 0-d inputs."""
    if library is None:
        return INPUTS
    return tuple(library.types) + tuple(WEAK) + tuple(getattr(library, "zero_d", ()))


def no_axes(name: str) -> bool:
    """Whether an input has no shape to vary: a Python number, or an array with no axes."""
    return name in WEAK or name.startswith(ZERO_D)


def error_code(error: BaseException, library: Any) -> str:
    """The character for an exception a library raises: by its class."""
    if type(error).__name__ == "NoCounterpart":
        return NONE
    for name, code in ERRORS.items():
        if any(base.__name__ == name for base in type(error).__mro__):
            return code
    return OTHER_ERROR


def result_code(out: object, library: Any) -> str:
    """The character for one output of a library's call: its element type, or `#`."""
    name = library.dtype_name(out)
    return ALL_CODES.get(name, OTHER) if name is not None else OTHER


CLASS_OF = {code: name for name, code in ERRORS.items()} | {OTHER_ERROR: "Exception"}
"""The class an error character names."""

ASKED_AGAIN: Counter[str] = Counter()
"""For one library's tables: the refused cells asked again, and how they answered."""


def _ancestry(name: str) -> list[str]:
    found = getattr(builtins, name)
    mro = found.__mro__
    return [c.__name__ for c in mro[: mro.index(Exception) + 1]]


def common_error(found: set[str]) -> str:
    """The error character of the narrowest class every class named by `found` derives from."""
    lines = [_ancestry(CLASS_OF[code]) for code in sorted(found)]
    base = next(name for name in lines[0] if all(name in line for line in lines[1:]))
    return ERRORS.get(base, OTHER_ERROR)


def library_cell(
    function: object,
    calls: list[tuple[object, ...]],
    nout: int,
    library: Any,
    beside: Sequence[tuple[Any, tuple[object, ...]]] = (),
) -> str:
    """A library's cell over several calls with the same element types, the first the table's own.

    A cell the first call answers is that answer. One it refuses is asked
    again with the others: where every call raises the same class it is
    that class; where the classes differ, the narrowest class they all
    derive from; and where some call answers, `~` (`codes.VARIES`), since
    the element types do not decide it. `beside` holds other calls with the
    same element types, each a function and its arguments, such as a
    reduction over an axis: they are asked only where every call is
    refused, and only whether one answers, which makes the cell `~` too.
    `ASKED_AGAIN` counts them.
    """
    first = cell(function, calls[0], nout, library=library)
    if not any(code in codes.REFUSALS for code in first) or len(calls) + len(beside) == 1:
        return first
    ASKED_AGAIN["asked"] += 1
    found = [first, *(cell(function, args, nout, library=library) for args in calls[1:])]
    if not all(code in codes.REFUSALS for answer in found for code in answer) or any(
        not any(code in codes.REFUSALS for code in cell(other, args, nout, library=library))
        for other, args in beside
    ):
        ASKED_AGAIN["varies"] += 1
        return VARIES * nout
    if len(set(found)) == 1:
        return first
    ASKED_AGAIN["differ"] += 1
    return "".join(common_error({answer[i] for answer in found}) for i in range(nout))


def cell(function: object, args: tuple[object, ...], nout: int, by_value: bool = False, library: Any = None) -> str:
    """The result types of one call, one character per output.

    `by_value` is for a Python number probed by its value: it names the errors
    it raises (an OverflowError, a ValueError), and an object result is not
    covered. Elsewhere those errors are not covered either. Asked of a
    library, every exception is named (`ERRORS`).
    """
    if library is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = library.result(function, args)
        except Exception as error:  # noqa: BLE001 - the exception is the answer
            return error_code(error, library) * nout
        outputs = result if isinstance(result, tuple) else (result,)
        if len(outputs) != nout:
            return OTHER * nout
        return "".join(result_code(out, library) for out in outputs)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = function(*args)  # type: ignore[operator]
    except TypeError:
        return REFUSED * nout
    except OverflowError:
        return (OVERFLOW if by_value else OTHER) * nout
    except ValueError:
        return (NEGATIVE_POWER if by_value else OTHER) * nout
    except Exception:
        return OTHER * nout
    outputs = result if isinstance(result, tuple) else (result,)
    if by_value and not all(isinstance(out, (np.generic, np.ndarray)) for out in outputs):
        # An object loop, for an int no NumPy integer holds, gives back
        # plain Python objects, which `np.asarray` would read as a type.
        return OTHER * nout
    return "".join(CODES.get(np.asarray(out).dtype.name, OTHER) for out in outputs)


def ufunc_names() -> list[str]:
    """The ufuncs tabulated: element-by-element ones, of one or two inputs, under every public name."""
    names = []
    for name in sorted(dir(np)):
        function = getattr(np, name)
        if isinstance(function, np.ufunc) and function.signature is None and function.nin in (1, 2):
            names.append(name)
    return names


def method_cell(ufunc: np.ufunc, dtype: str, library: Any = None) -> str:
    """The result type of `ufunc.reduce` over an array of one element type.

    `accumulate` and `reduceat` are asked too: where the three do not
    agree the cell is `#`, so that nothing is claimed for all of them.
    """
    if library is not None:
        array = library.ones((2,), dtype)
        name = ufunc.__name__
        indices = library.native(np.array([0]))
        asked = [(f"{name}.reduce", (array,)), (f"{name}.accumulate", (array,)), (f"{name}.reduceat", (array, indices))]
        cells = {cell(library.call(method), args, 1, library=library) for method, args in asked}
        if any(code in codes.REFUSALS for answer in cells for code in answer):
            ASKED_AGAIN["asked"] += 1
            if not all(answer in codes.REFUSALS for answer in cells):
                ASKED_AGAIN["answered"] += 1
                return OTHER
            if len(cells) > 1:
                ASKED_AGAIN["differ"] += 1
                return common_error(cells)
    else:
        array = np.ones(2, dtype=dtype)
        cells = {
            cell(ufunc.reduce, (array,), 1),
            cell(ufunc.accumulate, (array,), 1),
            cell(ufunc.reduceat, (array, [0]), 1),
        }
    return cells.pop() if len(cells) == 1 else OTHER


# The products, by name: the operand that stands for an array of each type.
# A generalized ufunc needs its core axes; the others take any array.
# `tensordot` is asked with `axes=0`, which takes a Python number too.
PRODUCTS = {
    "dot": (1, 1), "inner": (1, 1), "matmul": (1, 1), "outer": (1, 1), "tensordot": (1, 1), "vecdot": (1,),
}


def product_operand(name: str, shape: tuple[int, ...]) -> object:
    """The value that stands for an input of a product: an array of the shape, or a Python number."""
    if name.startswith(ZERO_D):
        return np.ones((), dtype=name[len(ZERO_D):])
    return WEAK[name] if name in WEAK else np.ones(shape, dtype=name)


MATRIX = (2, 2)
"""The shape a library's refused product is asked at beside its vectors: torch's `matmul` and `inner` refuse two
vectors of some types and take two matrices."""


def product_cells(name: str, library: Any = None, function: Any = None) -> str:
    """The result types of one product, for every pair of inputs.

    Asked of a library, `function` is the library's call for the product,
    and every operand has one axis: torch's `dot`, `inner` and `outer` take
    no other, and the element type does not depend on it. A refused cell
    is asked with two matrices too, and is `~` where they answer.
    """
    shape = PRODUCTS[name]
    if library is not None:
        shape = (1,)
        call = function
        if name == "tensordot":
            def call(a: object, b: object) -> object:
                return function(a, b, 0)
        return "".join(
            library_cell(
                call, [(operand(a, library, size), operand(b, library, size)) for size in SHAPES], 1, library,
                beside=[(call, (operand(a, library, MATRIX), operand(b, library, MATRIX)))],
            )
            for a, b in itertools.product(inputs(library), repeat=2)
        )
    function = getattr(np, name)
    if name == "tensordot":
        def function(a: object, b: object) -> object:
            return np.tensordot(a, b, 0)
    return "".join(
        cell(function, (product_operand(a, shape), product_operand(b, shape)), 1)
        for a, b in itertools.product(INPUTS, INPUTS)
    )


Tables = tuple[
    dict[str, tuple[int, str]],
    dict[str, tuple[int, str]],
    dict[str, str],
    dict[str, str],
    dict[str, str],
    tuple[str, ...],
    dict[str, str],
]


def value_profile(
    ufunc: np.ufunc, names: tuple[str, ...], position: int, library: Any = None, function: Any = None
) -> str:
    """The cells of a ufunc at each probe of the Python number at `position`: its `PROBES`.

    For a Python int, another Python int among the operands is 2; every
    other operand is as in the tables. Asked of a library, `function` is
    the library's call.
    """
    call = ufunc if function is None else function
    kind = names[position]
    out = []
    for value in PROBES[kind]:
        args = tuple(
            value if i == position else (2 if name == kind == "py:int" else operand(name, library))
            for i, name in enumerate(names)
        )
        out.append(cell(call, args, ufunc.nout, by_value=True, library=library))
    return "".join(out)


def int_profile(
    ufunc: np.ufunc, names: tuple[str, ...], position: int, library: Any = None, function: Any = None
) -> str:
    """The cells of a ufunc at each of `INT_PROBES` for the Python int at `position`.

    Another Python int among the operands is 2; every other operand is as
    in the tables. Asked of a library, `function` is the library's call.
    """
    assert names[position] == "py:int"
    return value_profile(ufunc, names, position, library, function)


def profile_char(index: int) -> str:
    """The character naming a profile: past `PROFILE_CHARS`, which a library may need, from U+0100 on."""
    return PROFILE_CHARS[index] if index < len(PROFILE_CHARS) else chr(0x100 + index)


def value_tables(
    names: list[str],
    library: Any = None,
    kind: str = "py:int",
    profiles: dict[str, int] | None = None,
    operator: bool = False,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """The distinct profiles, and for each ufunc one character per operand that is a Python number of `kind`.

    The characters follow the combinations of `INPUTS` in the order of the
    tables, and within one the operands from the first. A name the library
    has no call for is left out. `profiles` is the profiles named so far,
    each with its place, and is added to.

    `operator` asks each ufunc's operator instead (`OPERATORS`), and
    leaves out a ufunc that has none. Where every operand is a Python
    number the operator is Python's own, which is not asked: the profile
    is `-` at every probe.
    """
    profiles = {} if profiles is None else profiles
    cells: dict[str, str] = {}
    asked: dict[str, str] = {}
    for name in names:
        ufunc = getattr(np, name)
        function = None
        if operator:
            function = OPERATORS.get(ufunc.__name__)
            if function is None:
                continue
            if ufunc.__name__ in asked:
                # Another name of a ufunc already asked: `mod` is `remainder`.
                cells[name] = asked[ufunc.__name__]
                continue
        elif library is not None:
            if not library.calls(name):
                continue
            function = library.call(name)
        chars = []
        for combination in itertools.product(inputs(library), repeat=ufunc.nin):
            for position, input_name in enumerate(combination):
                if input_name == kind:
                    if operator and all(n in WEAK for n in combination):
                        profile = NONE * (len(PROBES[kind]) * ufunc.nout)
                    else:
                        profile = value_profile(ufunc, combination, position, library, function)
                    index = profiles.setdefault(profile, len(profiles))
                    chars.append(profile_char(index))
        cells[name] = "".join(chars)
        if operator:
            asked[ufunc.__name__] = cells[name]
    return tuple(profiles), cells


OPERATORS: dict[str, Callable[..., Any]] = {
    "add": operators.add, "subtract": operators.sub, "multiply": operators.mul, "divide": operators.truediv,
    "floor_divide": operators.floordiv, "remainder": operators.mod, "power": operators.pow,
    "bitwise_and": operators.and_, "bitwise_or": operators.or_, "bitwise_xor": operators.xor,
    "left_shift": operators.lshift, "right_shift": operators.rshift,
    "less": operators.lt, "less_equal": operators.le, "greater": operators.gt, "greater_equal": operators.ge,
    "equal": operators.eq, "not_equal": operators.ne,
    "negative": operators.neg, "positive": operators.pos, "invert": operators.invert, "absolute": abs,
}
"""The Python operator of each ufunc that has one, by the ufunc's own name, `np.mod.__name__`: `remainder`.

`abs(a)` is one of them. `a @ b` is not: `matmul` is a product, and
`divmod(a, b)` has no row.
"""

REFLECTED = {"less": "greater", "greater": "less", "less_equal": "greater_equal", "greater_equal": "less_equal"}
"""The comparison Python makes of the operands swapped: `1 < a` is `a > 1`. Every other operator swaps to itself."""


def operator_of(name: str) -> Callable[..., Any] | None:
    """The Python operator of the ufunc of a NumPy name, or None: `mod` and `remainder` are both `%`."""
    ufunc = getattr(np, name, None)
    return None if ufunc is None else OPERATORS.get(ufunc.__name__)


def operator_cells(name: str, library: Any = None) -> str:
    """The result types of one ufunc's operator, for every combination of inputs, laid out as the ufunc's row.

    Where every operand is a Python number the operator is Python's own,
    with no array in it: the cell is `-`, and nothing is asked.
    """
    ufunc = getattr(np, name)
    function = OPERATORS[ufunc.__name__]
    out = []
    for combination in itertools.product(inputs(library), repeat=ufunc.nin):
        if all(n in WEAK for n in combination):
            out.append(NONE)
        elif library is None:
            out.append(cell(function, tuple(operand(n) for n in combination), 1))
        else:
            out.append(library_cell(function, _calls(combination, library), 1, library))
    return "".join(out)


def operator_tables(names: Any, library: Any = None) -> dict[str, str]:
    """The operator's row of each ufunc of `names` that has an operator; another name of one has the same row."""
    asked: dict[str, str] = {}
    out: dict[str, str] = {}
    for name in names:
        if operator_of(name) is None:
            continue
        own = getattr(np, name).__name__
        if own not in asked:
            asked[own] = operator_cells(name, library)
        out[name] = asked[own]
    return out


def operator_rule(
    unary: dict[str, tuple[int, str]], binary: dict[str, tuple[int, str]], rows: dict[str, str], names: tuple[str, ...]
) -> tuple[bool, dict[str, dict[str, str]]]:
    """How a library's operators stand to their functions: whether it reflects, and the cells neither way gives.

    An operator answers as its function. Where the library reflects, an
    operator with a Python number on the left, whose function refuses the
    number there, answers as the function of the operands swapped, a
    comparison as its reflection (`REFLECTED`): torch's `1 < t` is
    `torch.gt(t, 1)`, where `torch.lt(1, t)` is a `TypeError`. The library
    reflects where that leaves fewer cells apart. The cells apart are
    returned by the ufunc's name and the operands' inputs, `"py:complex,
    float16"`, each with the operator's own cell.
    """
    index = {name: i for i, name in enumerate(names)}
    width = len(names)

    def apart(reflect: bool) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for row, cells in rows.items():
            if row in unary:
                own = unary[row][1]
                differs = {a: got for a, got, was in zip(names, cells, own, strict=True) if got not in (was, NONE)}
            else:
                differs = {}
                table = binary[row][1]
                mirror = binary.get(REFLECTED.get(row, row), (1, ""))[1]
                for (a, b), got in zip(itertools.product(names, repeat=2), cells, strict=True):
                    if got == NONE:
                        continue
                    expected = table[index[a] * width + index[b]]
                    if reflect and mirror and a in WEAK and expected in codes.REFUSALS:
                        expected = mirror[index[b] * width + index[a]]
                    if got != expected:
                        differs[f"{a}, {b}"] = got
            if differs:
                out[row] = differs
        return out

    def count(found: dict[str, dict[str, str]]) -> int:
        return sum(len(cells) for cells in found.values())

    plain, reflected = apart(False), apart(True)
    return (True, reflected) if count(reflected) < count(plain) else (False, plain)


def int_tables(names: list[str], library: Any = None) -> tuple[tuple[str, ...], dict[str, str]]:
    """`value_tables` for the Python ints: what `tables` returns, and the comparison keeps."""
    return value_tables(names, library)


def result_type_profiles(library: Any, profiles: dict[str, int]) -> str:
    """One character per input for `result_type(input, INT)` at each of `INT_PROBES`, then one for an int alone.

    Another Python int is 2, as for a ufunc. The int alone is asked as the
    type of the array the library makes of it (`scalar_type`: `np.asarray`,
    `torch.tensor`, `jnp.asarray`), since torch's `result_type` takes no
    lone number. `library` is an adapter, NumPy's for NumPy. The profiles
    are named among `profiles`, which is added to.
    """
    chars = []
    for name in inputs(library):
        other = name if name not in WEAK else 2 if name == "py:int" else WEAK[name]
        profile = "".join(ask(library.result_type, other, value) for value in INT_PROBES)
        chars.append(profile_char(profiles.setdefault(profile, len(profiles))))
    alone = "".join(ask(library.scalar_type, value) for value in INT_PROBES)
    chars.append(profile_char(profiles.setdefault(alone, len(profiles))))
    return "".join(chars)


def product_profiles(
    names: Any, profiles: dict[str, int], library: Any = None, functions: dict[str, Any] | None = None
) -> dict[str, str]:
    """For each product, one character per Python int operand, laid out as `value_tables` lays out a ufunc's.

    Each names the profile of the product's cells at each of `INT_PROBES`,
    another Python int being 2 and an array as in `product_cells`. Asked of
    a library, `functions` holds its call for each product.
    """
    out: dict[str, str] = {}
    for name in names:
        if library is None:
            shape = PRODUCTS[name]
            call = getattr(np, name)
        else:
            assert functions is not None
            shape = (1,)
            call = functions[name]
        if name == "tensordot":
            def call(a: object, b: object, function: Any = call) -> object:
                return function(a, b, 0)
        chars = []
        for combination in itertools.product(inputs(library), repeat=2):
            for position, input_name in enumerate(combination):
                if input_name != "py:int":
                    continue
                profile = ""
                for value in INT_PROBES:
                    args = tuple(
                        value if i == position else 2 if n == "py:int"
                        else product_operand(n, shape) if library is None else operand(n, library, shape)
                        for i, n in enumerate(combination)
                    )
                    profile += cell(call, args, 1, by_value=True, library=library)
                chars.append(profile_char(profiles.setdefault(profile, len(profiles))))
        out[name] = "".join(chars)
    return out


ByValue = dict[str, Any]
"""What Python numbers do by their value, as `by_value` gathers it.

`int_profiles`, `int_cells`, `int_result_type` and `int_products`,
`float_profiles`, `float_cells`, `complex_profiles` and `complex_cells`, and
the operators' rows, `int_operators`, `float_operators` and
`complex_operators`.
"""


def by_value(
    ufuncs: list[str], products: Any, adapter: Any, library: Any = None, functions: dict[str, Any] | None = None
) -> ByValue:
    """Every table of Python numbers by value, for NumPy or a library.

    `adapter` answers `result_type` and the type of a lone number; for
    NumPy the ufuncs and the products are asked of NumPy itself, as its
    tables always were, and for a library through `library`, the adapter
    seen through its own types.
    """
    profiles: dict[str, int] = {}
    floats: dict[str, int] = {}
    complexes: dict[str, int] = {}
    _, int_cells = value_tables(ufuncs, library, "py:int", profiles)
    int_result_type = result_type_profiles(adapter, profiles)
    int_products = product_profiles(products, profiles, library, functions)
    _, float_cells = value_tables(ufuncs, library, "py:float", floats)
    _, complex_cells = value_tables(ufuncs, library, "py:complex", complexes)
    # The operators' rows by value, named among the same profiles.
    _, int_operators = value_tables(ufuncs, library, "py:int", profiles, operator=True)
    _, float_operators = value_tables(ufuncs, library, "py:float", floats, operator=True)
    _, complex_operators = value_tables(ufuncs, library, "py:complex", complexes, operator=True)
    return {
        "int_profiles": tuple(profiles), "int_cells": int_cells, "int_result_type": int_result_type,
        "int_products": int_products, "float_profiles": tuple(floats), "float_cells": float_cells,
        "complex_profiles": tuple(complexes), "complex_cells": complex_cells,
        "int_operators": int_operators, "float_operators": float_operators, "complex_operators": complex_operators,
    }


SHAPES = ((1,), (3,))
"""The shapes a library's refused cell is asked at: the table's own, then another."""


def _calls(names: tuple[str, ...], library: Any) -> list[tuple[object, ...]]:
    """The calls of one cell of a ufunc: its operands at each of `SHAPES`, once if none has a shape to vary."""
    if all(no_axes(name) for name in names):
        return [tuple(operand(name, library) for name in names)]
    return [tuple(operand(name, library, size) for name in names) for size in SHAPES]


def _rows(name: str, library: Any) -> list[tuple[str, Any]]:
    """The rows of one NumPy name: the library's calls, the first under the name, the others beside it."""
    calls = library.calls(name)
    if not calls:
        return [(name, library.call(name))]
    return [(name if i == 0 else f"{name} ({call.label})", call.function) for i, call in enumerate(calls)]


def tables(library: Any = None, ints: bool = True) -> Tables:
    """Ask NumPy, or a library, for every table.

    Asked of a library, the cells are over its own element types
    (`inputs(library)`); a NumPy name with two calls in the library has a
    row for each, and one with none a row of `-`. `ints=False` leaves out
    what a Python int does by its value.
    """
    unary: dict[str, tuple[int, str]] = {}
    binary: dict[str, tuple[int, str]] = {}
    if library is not None:
        names = inputs(library)
        ufuncs = ufunc_names()
        for name in ufuncs:
            ufunc = getattr(np, name)
            for row, function in _rows(name, library):
                if ufunc.nin == 1:
                    cells = "".join(
                        library_cell(function, _calls((a,), library), ufunc.nout, library) for a in names
                    )
                    unary[row] = (ufunc.nout, cells)
                else:
                    cells = "".join(
                        library_cell(function, _calls((a, b), library), ufunc.nout, library)
                        for a, b in itertools.product(names, repeat=2)
                    )
                    binary[row] = (ufunc.nout, cells)
        reductions = {
            row: "".join(
                library_cell(
                    function, [(library.ones((2,), a),), (library.ones((3,), a),)], 1, library,
                    beside=[(functools.partial(function, axis=0), (library.ones((2,), a),))],
                )
                for a in library.types
            )
            for name in REDUCTIONS
            for row, function in _rows(name, library)
        }
        methods = {
            name: "".join(method_cell(getattr(np, name), a, library) for a in library.types)
            for name, (nout, _) in binary.items()
            if nout == 1 and name in ufuncs
        }
        products = {
            row: product_cells(name, library, function) for name in PRODUCTS for row, function in _rows(name, library)
        }
        int_profiles, int_cells = int_tables(ufuncs, library) if ints else ((), {})
        return unary, binary, reductions, methods, products, int_profiles, int_cells
    for name in ufunc_names():
        function = getattr(np, name)
        if function.nin == 1:
            cells = "".join(cell(function, (operand(a),), function.nout) for a in INPUTS)
            unary[name] = (function.nout, cells)
        else:
            cells = "".join(
                cell(function, (operand(a), operand(b)), function.nout)
                for a, b in itertools.product(INPUTS, INPUTS)
            )
            binary[name] = (function.nout, cells)
    reductions = {
        name: "".join(cell(getattr(np, name), (np.ones(2, dtype=a),), 1) for a in DTYPES)
        for name in REDUCTIONS
    }
    methods = {
        name: "".join(method_cell(getattr(np, name), a) for a in DTYPES)
        for name, (nout, _) in binary.items()
        if nout == 1
    }
    products = {name: product_cells(name) for name in PRODUCTS}
    int_profiles, int_cells = int_tables([*unary, *binary]) if ints else ((), {})
    return unary, binary, reductions, methods, products, int_profiles, int_cells


# Element types. Each library's own list, the promotion of two, `can_cast`,
# an array beside a Python number, and the type of a Python number alone,
# asked through the adapters of `tools/libraries.py`.

PYTHON_VALUES = {"bool": True, "int": 1, "float": 1.0, "complex": 1j}
"""The Python number of each type that stands for it."""

TYPES_DIRECTORY = ROOT / "src" / "shaperules" / "_libraries"
LIBRARIES = ("numpy", "torch", "jax32", "jax64", "mlx", "array-api-strict")
"""The libraries whose element types are written: JAX once per mode."""
TITLES = {
    "numpy": "NumPy", "torch": "torch", "jax32": "JAX in its 32-bit mode", "jax64": "JAX in its 64-bit mode",
    "mlx": "MLX", "array-api-strict": "array-api-strict",
}
LEFT_FOLD = ("torch", "mlx")
"""The libraries that promote several types in the order given, rather than by kind."""
NEEDS_AN_ARRAY = ("array-api-strict",)
"""The libraries whose `result_type` refuses Python numbers alone, as the Array API's (`numbers_alone_promoted`)."""


def types_file(name: str) -> Path:
    """The generated module of a library's element types: `array-api-strict` is written `array_api_strict_types.py`."""
    return TYPES_DIRECTORY / f"{name.replace('-', '_')}_types.py"


def load_libraries() -> Any:
    """`tools/libraries.py`, loaded by path as `tools/compare_libraries.py` loads it."""
    module = sys.modules.get("libraries")
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location("libraries", ROOT / "tools" / "libraries.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["libraries"] = module
    spec.loader.exec_module(module)
    return module


class Own:
    """A library seen through its own types: one it makes as another (JAX 32-bit makes `int64` so) is left out."""

    def __init__(self, library: Any) -> None:
        self._library = library
        self.types = tuple(name for name in library.types if name not in library.narrowed)
        self.zero_d: tuple[str, ...] = ()
        """The 0-d inputs its tables are laid out over, after the Python numbers: `zero_d_inputs` finds them."""

    def __getattr__(self, name: str) -> Any:
        return getattr(self._library, name)


def ask(question: Any, *args: Any) -> str:
    """The code of the type a library answers, or the character of the exception it raises."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            name = question(*args)
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return error_code(error, None)
    return ALL_CODES.get(name, OTHER)


def type_tables(library: Any) -> dict[str, Any]:
    """A library's own types, and its tables of promotion, casts and Python numbers."""
    names = Own(library).types
    return {
        "version": library.version,
        "names": names,
        "kinds": {name: library.kind(name) for name in names},
        "aliases": dict(library.narrowed),
        "weak_default": {key: library.scalar_type(value) for key, value in PYTHON_VALUES.items()},
        "promotion": "".join(ask(library.promote, a, b) for a, b in itertools.product(names, repeat=2)),
        "castings": tuple(library.castings),
        "can_cast": "".join(cast_cell(library, a, b) for a, b in itertools.product(names, repeat=2)),
        "weak": {
            key: "".join(ask(library.result_type, name, value) for name in names)
            for key, value in PYTHON_VALUES.items()
        },
    }


def cast_cell(library: Any, a: str, b: str) -> str:
    """The strictest of the library's casting rules under which it casts `a` to `b`, by its character, or `-`.

    Each rule must allow every cast a stricter one does, or the cell could not say it: the generator stops.
    """
    allowed = [library.can_cast(a, b, casting) for casting in library.castings]
    if any(stricter and not looser for stricter, looser in itertools.pairwise(allowed)):
        raise SystemExit(f"{library.name} casts {a} to {b} under a stricter rule and not a looser one: {allowed}")
    return next((codes.CASTINGS[c] for c, ok in zip(library.castings, allowed, strict=True) if ok), codes.NONE)


def namespace(types: dict[str, Any], kind_ordered: bool) -> Dtypes:
    """The package's `Library.dtypes` over a library's type tables: what the proofs check."""
    by_name = {scalar.__name__: scalar for scalar in PYTHON_TYPES}
    record = ElementTypes(
        version=types["version"], names=types["names"], kinds=types["kinds"], aliases=types["aliases"],
        weak_default={by_name[key]: name for key, name in types["weak_default"].items()},
        inputs=types["names"] + tuple(WEAK), promotion=types["promotion"], can_cast=types["can_cast"],
        castings=types["castings"],
        weak={by_name[key]: cells for key, cells in types["weak"].items()},
        unary={}, binary={}, reductions={}, methods={}, products={}, int_values=None, float_values=None,
        complex_values=None, operators={}, operators_reflect=False, operators_apart={}, result_type_pairs="",
    )
    return Dtypes(record, kind_ordered)


def _agrees(expected: str, got: str | None) -> bool:
    """Whether the package's answer is the library's: the same type, or None where the library raises."""
    if expected in codes.NAMES:
        return got == codes.NAMES[expected]
    return got is None and expected in codes.REFUSALS


def cliques(names: tuple[str, ...], dtypes: Dtypes) -> list[tuple[str, ...]]:
    """Every set of two or more of the types, in the registry's order, each pair of which the library promotes."""
    out: list[tuple[str, ...]] = []

    def extend(chosen: tuple[str, ...], start: int) -> None:
        for i in range(start, len(names)):
            name = names[i]
            if all(dtypes.promote(other, name) and dtypes.promote(name, other) for other in chosen):
                grown = (*chosen, name)
                if len(grown) >= 2:
                    out.append(grown)
                extend(grown, i + 1)

    extend((), 0)
    return out


REFUSED_ASKED = 6
"""The largest set with a pair the library refuses that the library is always asked about.

Past it, the library is asked where the fold gives a type; where the fold
refuses, it is not, since a library raises slowly: torch takes 10 minutes
for the 4 million sets of its 21 types, which agree.
"""


def prove(library: Any, types: dict[str, Any], kind_ordered: bool) -> dict[str, int]:
    """Check the package's promotion of several operands against the library's own, and count the cases.

    A set is in the registry's order and, for a library that folds in the
    order given, reversed too. The library's answer must be the fold's on
    `sets`, every set of two or more types each pair of which the library
    promotes, and on `refused`, every set with a pair it refuses of up to
    `REFUSED_ASKED` types, or larger where the fold gives a type: torch
    folds `bfloat16`, `uint32`, `int16`, `int8` and `bool` to `bfloat16`
    in that order, though it refuses `uint32` with `int16`. `folded`
    counts the larger sets with such a pair that the fold refuses, which
    the library is not asked. `weak`: each type, and
    each pair, beside one or two Python numbers, and two Python numbers
    alone; a library with no call that promotes them together is not
    asked. Raises `AssertionError` with the first counterexamples.
    """
    dtypes = namespace(types, kind_ordered)
    names = types["names"]
    wrong: list[str] = []
    orders = (False,) if kind_ordered else (False, True)

    def asked(chosen: tuple[str, ...]) -> None:
        for backwards in orders:
            listed = chosen[::-1] if backwards else chosen
            expected = ask(library.result_type, *listed)
            if not _agrees(expected, dtypes.promote_all(listed)) and len(wrong) < 10:
                wrong.append(f"{listed}: the library gives {expected!r}")

    promoted = cliques(names, dtypes)
    for chosen in promoted:
        asked(chosen)
    whole = set(promoted)
    refused = folded = 0
    for size in range(2, len(names) + 1):
        for chosen in itertools.combinations(names, size):
            if chosen in whole:
                continue
            if size <= REFUSED_ASKED:
                asked(chosen)
                refused += len(orders)
                continue
            for backwards in orders:
                listed = chosen[::-1] if backwards else chosen
                if dtypes.fold(list(listed)) is None:
                    folded += 1
                    continue
                expected = ask(library.result_type, *listed)
                refused += 1
                if not _agrees(expected, dtypes.promote_all(listed)) and len(wrong) < 10:
                    wrong.append(f"{listed}: the library gives {expected!r}")
    weak = 0
    values = tuple(PYTHON_VALUES.values())
    mixes = [((name,), scalars) for name in names for n in (1, 2) for scalars in itertools.product(values, repeat=n)]
    mixes += [(pair, (value,)) for pair in itertools.product(names, repeat=2) for value in values]
    mixes += [((), scalars) for scalars in itertools.product(values, repeat=2)]
    for strong, scalars in mixes:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                library.result_type(*strong, *scalars)
        except load_libraries().NoCounterpart:
            continue
        except Exception:  # noqa: BLE001 - asked again below, where the exception is the answer
            pass
        expected = ask(library.result_type, *strong, *scalars)
        weak += 1
        if not _agrees(expected, combined(dtypes, strong, scalars, library.name in NEEDS_AN_ARRAY)) and len(wrong) < 10:
            wrong.append(f"{strong} with {scalars}: the library gives {expected!r}")
    assert not wrong, f"{library.name}: the promotion of several differs from the library's\n" + "\n".join(wrong)
    return {"sets": len(promoted) * len(orders), "refused": refused, "folded": folded, "weak": weak}


def combined(
    dtypes: Dtypes, strong: tuple[str, ...], scalars: tuple[object, ...], needs_an_array: bool = False
) -> str | None:
    """What `shaperules.dtypes.result_type` does: the arrays folded, then each Python number in turn."""
    if scalars and not dtypes.numbers_promoted:
        # A library whose `result_type` takes no Python number, as MLX's, refuses it alone or beside arrays.
        return None
    if not strong and needs_an_array:
        # The Array API's `result_type` needs an array or an element type beside the Python numbers.
        return None
    if not strong:
        top = max((type(value) for value in scalars), key=PYTHON_TYPES.index)
        return dtypes.WEAK_DEFAULT[top]
    result = dtypes.promote_all(strong)
    for value in scalars:
        if result is None:
            return None
        result = dtypes.promote_weak(type(value), result)
    return result


def _kept_rows(found: Tables) -> Tables:
    """The rows of a library's tables that are written: the first call of a name, where the library has one."""

    def kept(table: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for row, value in table.items():
            cells = value[1] if isinstance(value, tuple) else value
            if " (" not in row and set(cells) != {NONE}:
                out[row] = value
        return out

    unary, binary, reductions, methods, products, _, _ = found
    return kept(unary), kept(binary), kept(reductions), kept(methods), kept(products), (), {}


def library_tables(own: Any) -> Tables:
    """A library's ufunc, reduction and product tables over its own types, as `_tables.py` lays out NumPy's.

    A NumPy name with two calls in the library keeps the first; a row the
    library has no counterpart for in any cell is left out. What a Python
    number does by its value is asked apart (`library_by_value`).

    `own` is the library seen through its own types (`Own`). The tables
    are asked over its types and the Python numbers, then each 0-d input
    is asked beside them (`zero_d_inputs`). Where some change a cell,
    `own.zero_d` is set to those and the tables are asked again, laid out
    over them too.
    """
    ASKED_AGAIN.clear()
    found = _kept_rows(tables(own, ints=False))
    counted = dict(ASKED_AGAIN)
    own.zero_d = zero_d_inputs(own, found)
    ASKED_AGAIN.clear()
    if not own.zero_d:
        ASKED_AGAIN.update(counted)
        return found
    return _kept_rows(tables(own, ints=False))


def result_type_pairs(library: Any, names: tuple[str, ...]) -> str:
    """The library's `result_type` of two operands, one cell for each pair of `names`, the first varying slowest."""
    values = {name: WEAK.get(name, name) for name in names}
    return "".join(ask(library.result_type, values[a], values[b]) for a, b in itertools.product(names, repeat=2))


AXES_NEEDED = ("matmul", "vecdot")
"""The products that take no operand without axes, in NumPy: the rules refuse a 0-d operand of these themselves."""


def zero_d_inputs(library: Any, found: Tables) -> tuple[str, ...]:
    """The 0-d inputs that change a cell of a library's tables: `0d:<type>` for each such type.

    Every ufunc, every product and `result_type` of two operands is asked
    with an array with no axes of each type, in either place and both,
    beside each type and each Python number. A type's 0-d input is left
    out, and the rules then read a 0-d operand of the type as any array of
    it, only where every such cell is the cell of the same call with an
    array of one element in its place, the other operand as it is, 0-d or
    not. For `matmul` and `vecdot` the rules refuse a 0-d operand that has
    no input of its own (`matmul-scalar`), so there the 0-d input is left
    out only where the library refuses every such cell too. `found` is the
    library's tables over its types and the Python numbers, and `library`
    is asked with no 0-d input of its own yet.
    """
    assert not library.zero_d
    base = inputs(library)
    candidates = tuple(ZERO_D + name for name in library.types)
    every = base + candidates
    place = {name: i for i, name in enumerate(base)}
    width = len(base)
    unary, binary, _, _, products, _, _ = found
    changed: set[str] = set()

    def judge(asked: Callable[[tuple[str, ...]], str], table: str, nin: int, nout: int, refuses: bool = False) -> None:
        new = {
            names: asked(names)
            for names in itertools.product(every, repeat=nin)
            if any(name.startswith(ZERO_D) for name in names)
        }

        def at(names: tuple[str, ...]) -> str:
            if names in new:
                return new[names]
            position = 0
            for name in names:
                position = position * width + place[name]
            return table[position * nout:(position + 1) * nout]

        for names, got in new.items():
            for i, name in enumerate(names):
                if not name.startswith(ZERO_D):
                    continue
                if refuses:
                    same = all(code in codes.REFUSALS for code in got)
                else:
                    same = got == at((*names[:i], name[len(ZERO_D):], *names[i + 1:]))
                if not same:
                    changed.add(name)

    for table, nin in ((unary, 1), (binary, 2)):
        for row, (nout, cells) in table.items():
            function = _rows(row, library)[0][1]
            judge(lambda names, f=function, n=nout: library_cell(f, _calls(names, library), n, library),
                  cells, nin, nout)
    for row, cells in products.items():
        function = _rows(row, library)[0][1]
        call = (lambda a, b, f=function: f(a, b, 0)) if row == "tensordot" else function
        judge(
            lambda names, f=call: library_cell(
                f, [tuple(operand(name, library, size) for name in names) for size in SHAPES], 1, library),
            cells, 2, 1, refuses=row in AXES_NEEDED,
        )
    values = {name: WEAK.get(name, name) for name in every}
    judge(lambda names: ask(library.result_type, *(values[name] for name in names)),
          result_type_pairs(library, base), 2, 1)
    return tuple(name for name in candidates if name in changed)


def library_by_value(own: Any, tables: Tables) -> ByValue:
    """What Python numbers do by their value in a library, for the rows of its tables that were kept."""
    unary, binary, _, _, products, _, _ = tables
    functions = {name: _rows(name, own)[0][1] for name in products}
    return by_value([*unary, *binary], list(products), own, own, functions)


def render_types(name: str, library: Any) -> str:
    """The text of `<name>_types.py`, after proving the promotion of several against the library."""
    types = type_tables(library)
    kind_ordered = name not in LEFT_FOLD
    proofs = prove(library, types, kind_ordered)
    count = len(types["names"])
    fold = "the kind-ordered fold" if kind_ordered else "the left fold"
    title = TITLES[name]
    if name != "numpy":
        own = Own(library)
        found = library_tables(own)
        unary, binary, reductions, methods, products, _, _ = found
        rows = operator_tables([*unary, *binary], own)
        values = library_by_value(own, found)
        pairs = result_type_pairs(own, inputs(own)) if own.zero_d else ""
    lines = [
        f'"""The element types of {title} and its tables over them.',
        "",
        "Generated by `tools/generate_tables.py`: do not edit.",
        "",
        "A type is written by its code in `codes.CODES`. `PROMOTION` and `CAN_CAST`",
        "hold a cell for each pair of `NAMES`, the first varying slowest; a",
        "character of `codes.ERRORS` is a promotion the library raises for. A cell",
        "of `CAN_CAST` is the strictest of `CASTINGS`, the casting rules the",
        "library's `can_cast` takes, under which it casts the first type to the",
        "second, by its character in `codes.CASTINGS`; `-` where none allows it.",
        "",
        *_proven(library.version, fold, proofs),
        *(_asked_again() if name != "numpy" else []),
        *(_zero_d_lines(own.zero_d) if name != "numpy" else []),
        '"""',
        "from __future__ import annotations",
        "",
    ]
    if name == "numpy":
        lines += [
            "from .._tables import (",
            "    BINARY,",
            "    COMPLEX_CELLS,",
            "    COMPLEX_OPERATORS,",
            "    COMPLEX_PROBES,",
            "    COMPLEX_PROFILES,",
            "    FLOAT_CELLS,",
            "    FLOAT_OPERATORS,",
            "    FLOAT_PROBES,",
            "    FLOAT_PROFILES,",
            "    INPUTS,",
            "    INT_CELLS,",
            "    INT_OPERATORS,",
            "    INT_PROBES,",
            "    INT_PRODUCTS,",
            "    INT_PROFILES,",
            "    INT_RESULT_TYPE,",
            "    OPERATORS,",
            "    OPERATORS_APART,",
            "    OPERATORS_REFLECT,",
            "    PRODUCTS,",
            "    PROFILE_CHARS,",
            "    REDUCTIONS,",
            "    UFUNC_METHODS,",
            "    UNARY,",
            ")",
            "",
            "__all__ = [",
            '    "ALIASES", "BINARY", "CAN_CAST", "CASTINGS", "COMPLEX_CELLS", "COMPLEX_OPERATORS", "COMPLEX_PROBES",',
            '    "COMPLEX_PROFILES", "FLOAT_CELLS", "FLOAT_OPERATORS", "FLOAT_PROBES", "FLOAT_PROFILES", "INPUTS",',
            '    "INT_CELLS", "INT_OPERATORS", "INT_PROBES", "INT_PRODUCTS", "INT_PROFILES", "INT_RESULT_TYPE",',
            '    "KINDS", "NAMES", "OPERATORS", "OPERATORS_APART", "OPERATORS_REFLECT", "PRODUCTS", "PROFILE_CHARS",',
            '    "PROMOTION", "REDUCTIONS", "UFUNC_METHODS", "UNARY", "VERSION", "WEAK", "WEAK_DEFAULT",',
            "]",
            "",
        ]
    lines += [
        f"VERSION = {types['version']!r}",
        "",
        f"NAMES: tuple[str, ...] = {types['names']!r}",
        "",
        "KINDS: dict[str, tuple[str, int]] = {",
    ]
    for type_name, kind in types["kinds"].items():
        lines.append(f"    {type_name!r}: {kind!r},")
    lines += ["}", "", f"ALIASES: dict[str, str] = {types['aliases']!r}", ""]
    lines += [f"WEAK_DEFAULT: dict[str, str] = {types['weak_default']!r}", ""]
    if name != "numpy":
        lines += [f"INPUTS: tuple[str, ...] = NAMES + {tuple(WEAK)!r}"]
        if own.zero_d:
            lines[-1] += " + ("
            lines += [f"    {zero!r}," for zero in own.zero_d]
            lines.append(")")
        lines.append("")
    lines += [f"CASTINGS: tuple[str, ...] = {types['castings']!r}", ""]
    for table in ("promotion", "can_cast"):
        lines.append(f"{table.upper()} = (")
        cells = types[table]
        for start in range(0, len(cells), count):
            lines.append(f"    {cells[start:start + count]!r}")
        lines += [")", ""]
    lines.append("WEAK: dict[str, str] = {")
    for key, cells in types["weak"].items():
        lines.append(f"    {key!r}: {cells!r},")
    lines += ["}", ""]
    if name != "numpy":
        width = len(inputs(own))
        lines += _render_ufunc_tables(unary, binary, reductions, methods, products, width)
        lines += _render_operators(unary, binary, rows, inputs(own))
        lines += [
            "# `result_type` of two operands, one cell for each pair of `INPUTS`, the first varying slowest: read",
            "# for a 0-d operand, which `PROMOTION` and `WEAK` do not hold. Empty where no 0-d input is laid out.",
        ]
        if pairs:
            lines.append("RESULT_TYPE_PAIRS = (")
            lines += [f"    {pairs[start:start + width]!r}" for start in range(0, len(pairs), width)]
            lines += [")", ""]
        else:
            lines += ['RESULT_TYPE_PAIRS = ""', ""]
        lines += _render_by_value(values)
    return "\n".join(lines)


def _zero_d_lines(zero_d: tuple[str, ...]) -> list[str]:
    """The lines of a library's docstring on its operands with no axes."""
    lines = [
        "",
        "Every ufunc, every product and `result_type` was asked with an array with",
        "no axes of each type, in either place and both.",
    ]
    if zero_d:
        return [
            *lines,
            f"It changes a cell for {len(zero_d)} of the types: each is an input of its own,",
            "`0d:<type>`, after the Python numbers. Of any other type it is read as an",
            "array of the type.",
        ]
    return [
        *lines,
        "It changes no cell but the refusals of `matmul` and `vecdot`, which take no",
        "operand without axes: the tables have no 0-d input, and a 0-d operand is",
        "read as an array of its type.",
    ]


def _render_operators(
    unary: dict[str, tuple[int, str]], binary: dict[str, tuple[int, str]], rows: dict[str, str], names: tuple[str, ...]
) -> list[str]:
    """The operators' rows, and how they stand to their functions, as every generated module holds them."""
    width = len(names)
    reflect, apart = operator_rule(unary, binary, rows, names)
    lines = [
        "# The operator of each ufunc that has one, `a + b` rather than `add(a, b)`, laid",
        "# out as the ufunc's row, one output. `-` where every operand is a Python",
        "# number: the operator is then Python's own, with no array in it.",
        "OPERATORS: dict[str, str] = {",
    ]
    for name, cells in rows.items():
        if name in unary:
            lines.append(f"    {name!r}: {cells!r},")
            continue
        lines.append(f"    {name!r}: (")
        lines += [f"        {cells[start:start + width]!r}" for start in range(0, len(cells), width)]
        lines.append("    ),")
    lines += [
        "}",
        "",
        "# Whether an operator with a Python number on the left, whose function refuses",
        "# the number there, answers as the function of the operands swapped, a",
        "# comparison as its reflection: `1 < a` as `greater(a, 1)`.",
        f"OPERATORS_REFLECT = {reflect!r}",
        "",
        "# The cells of `OPERATORS` that are neither the function's nor, where the",
        "# library reflects, the swapped function's: by the ufunc and the operands.",
        "OPERATORS_APART: dict[str, dict[str, str]] = {",
    ]
    for name, cells in apart.items():
        lines.append(f"    {name!r}: {{")
        lines += [f"        {key!r}: {code!r}," for key, code in cells.items()]
        lines.append("    },")
    lines += ["}", ""]
    return lines


def _asked_again() -> list[str]:
    """The lines of a library's docstring on its refused cells, each asked by more than one call."""
    lines = [
        "",
        "Each refused cell of the ufunc, reduction and product tables was asked at a",
        "second shape, and a method's by `reduce`, `accumulate` and `reduceat`:",
        f"{ASKED_AGAIN['asked']:,} cells. {ASKED_AGAIN['differ']:,} raised different classes and hold the",
    ]
    if not ASKED_AGAIN["varies"]:
        return [*lines, f"narrowest class they derive from; {ASKED_AGAIN['answered']:,} answered at one, and are `#`."]
    methods = f"{ASKED_AGAIN['answered']:,} methods answered at one, and are `#`; " if ASKED_AGAIN["answered"] else ""
    return [
        *lines,
        f"narrowest class they derive from; {methods}{ASKED_AGAIN['varies']:,} answered at one, over",
        "an axis or as matrices, and are `~`.",
    ]


def _proven(version: str, fold: str, proofs: dict[str, int]) -> list[str]:
    """The lines of a generated module's docstring that say what was checked."""
    lines = [
        f"Checked against {version} before it was written: {fold} of `PROMOTION`",
        f"equals the library's own on each of {proofs['sets']:,} sets of two or more types",
        "whose every pair it promotes,",
    ]
    if proofs["refused"]:
        lines += [
            f"on each of {proofs['refused']:,} sets with a pair it refuses (all of up to",
            f"{REFUSED_ASKED} types, and the larger ones the fold gives a type for),",
        ]
    lines.append(f"and with Python numbers on {proofs['weak']:,} mixes.")
    if proofs["folded"]:
        lines += [
            f"The fold refuses the other {proofs['folded']:,} larger sets with a pair it",
            "refuses, which the library was not asked.",
        ]
    return lines


def _render_ufunc_tables(
    unary: dict[str, tuple[int, str]],
    binary: dict[str, tuple[int, str]],
    reductions: dict[str, str],
    methods: dict[str, str],
    products: dict[str, str],
    width: int,
) -> list[str]:
    """The ufunc, reduction and product tables, laid out as `_tables.py` lays out NumPy's."""
    lines = ["UNARY: dict[str, tuple[int, str]] = {"]
    for name, (nout, cells) in unary.items():
        lines.append(f"    {name!r}: ({nout}, {cells!r}),")
    lines += ["}", "", "BINARY: dict[str, tuple[int, str]] = {"]
    for name, (nout, cells) in binary.items():
        lines.append(f"    {name!r}: ({nout},")
        row = width * nout
        for start in range(0, len(cells), row):
            lines.append(f"        {cells[start:start + row]!r}")
        lines.append("    ),")
    lines += ["}", "", "REDUCTIONS: dict[str, str] = {"]
    for name, cells in reductions.items():
        lines.append(f"    {name!r}: {cells!r},")
    lines += ["}", "", "UFUNC_METHODS: dict[str, str] = {"]
    for name, cells in methods.items():
        lines.append(f"    {name!r}: {cells!r},")
    lines += ["}", "", "PRODUCTS: dict[str, str] = {"]
    for name, cells in products.items():
        lines.append(f"    {name!r}: (")
        for start in range(0, len(cells), width):
            lines.append(f"        {cells[start:start + width]!r}")
        lines.append("    ),")
    lines += ["}", ""]
    return lines



def render() -> str:
    """The text of `_tables.py`."""
    unary, binary, reductions, methods, products, _, _ = tables(ints=False)
    adapter = Own(load_libraries().numpy())
    changed = zero_d_inputs(adapter, _kept_rows(tables(adapter, ints=False)))
    if changed:
        # NumPy's tables have no 0-d input, and the rules read a 0-d operand as an array of its type.
        raise SystemExit(f"NumPy {np.__version__}: an operand with no axes changes a cell: {', '.join(changed)}")
    rows = operator_tables([*unary, *binary])
    values = by_value([*unary, *binary], PRODUCTS, load_libraries().numpy())
    lines = [
        '"""NumPy\'s result types, as tables. Generated by `tools/generate_tables.py`: do not edit.',
        "",
        "One character stands for an element type (`CODES`). A ufunc's cells are",
        "in the order of `INPUTS`, for two inputs with the first one varying",
        "slowest, and each cell holds one character per output. `!` is a call",
        "NumPy refuses with `TypeError`; `#` is a result this library does not cover.",
        '"""',
        "from __future__ import annotations",
        "",
        f"NUMPY_VERSION = {np.__version__!r}",
        "",
        f"CODES: dict[str, str] = {CODES!r}",
        "",
        f"INPUTS: tuple[str, ...] = {INPUTS!r}",
        "",
        "UNARY: dict[str, tuple[int, str]] = {",
    ]
    for name, (nout, cells) in unary.items():
        lines.append(f"    {name!r}: ({nout}, {cells!r}),")
    lines += ["}", "", "BINARY: dict[str, tuple[int, str]] = {"]
    for name, (nout, cells) in binary.items():
        lines.append(f"    {name!r}: ({nout},")
        row = len(INPUTS) * nout
        for start in range(0, len(cells), row):
            lines.append(f"        {cells[start:start + row]!r}")
        lines.append("    ),")
    lines += ["}", "", "REDUCTIONS: dict[str, str] = {"]
    for name, cells in reductions.items():
        lines.append(f"    {name!r}: {cells!r},")
    lines += [
        "}",
        "",
        "# `ufunc.reduce`, `.accumulate` and `.reduceat` of a two-input ufunc, by the",
        "# element type of the array, in the order of the fourteen types.",
        "UFUNC_METHODS: dict[str, str] = {",
    ]
    for name, cells in methods.items():
        lines.append(f"    {name!r}: {cells!r},")
    lines += [
        "}",
        "",
        "# The products that are not element-wise: `matmul`, `dot` and the others, for",
        "# two inputs, laid out as `BINARY` is, one output.",
        "PRODUCTS: dict[str, str] = {",
    ]
    for name, cells in products.items():
        lines.append(f"    {name!r}: (")
        row = len(INPUTS)
        for start in range(0, len(cells), row):
            lines.append(f"        {cells[start:start + row]!r}")
        lines.append("    ),")
    lines += ["}", "", *_render_operators(unary, binary, rows, INPUTS), *_render_by_value(values)]
    return "\n".join(lines)


def _render_by_value(values: ByValue) -> list[str]:
    """The tables of Python numbers by value, as every generated module holds them."""
    lines = [
        "# Python integers by value. A ufunc is asked at each of `INT_PROBES` for each",
        "# operand that is a Python int (another Python int is 2). A profile holds the",
        "# cells found, one after another: `O` is an OverflowError, the int does not",
        "# fit; `V` a ValueError, for NumPy an integer to a negative integer power; a",
        "# library's refusal is the character of its class (`codes.ERRORS`). Between",
        "# two probes the answer is that of both, where they agree.",
        "INT_PROBES: tuple[int, ...] = (",
    ]
    for value in INT_PROBES:
        lines.append(f"    {_spell(value)},")
    lines += [")", "", "INT_PROFILES: tuple[str, ...] = ("]
    for profile in values["int_profiles"]:
        lines.append(f"    {profile!r},")
    lines += [
        ")",
        "",
        "# For each ufunc, one character per Python int operand, naming its profile by",
        "# its place in `PROFILE_CHARS`: the combinations of `INPUTS` in the order of",
        "# the tables, and within one the operands from the first.",
        f"PROFILE_CHARS = {PROFILE_CHARS!r}",
        "",
        "INT_CELLS: dict[str, str] = {",
    ]
    for name, chars in values["int_cells"].items():
        lines.append(f"    {name!r}: {ascii(chars)},")
    lines += [
        "}",
        "",
        "# `result_type(input, INT)` for each of `INPUTS`, another Python int being 2,",
        "# and last a Python int alone, as the type of the array the library makes of",
        "# it: one character each, naming a profile of `INT_PROFILES`.",
        f"INT_RESULT_TYPE = {ascii(values['int_result_type'])}",
        "",
        "# For each product, one character per Python int operand, laid out as",
        "# `INT_CELLS` lays out a ufunc of two inputs.",
        "INT_PRODUCTS: dict[str, str] = {",
    ]
    for name, chars in values["int_products"].items():
        lines.append(f"    {name!r}: {ascii(chars)},")
    lines += [
        "}",
        "",
        "# Python floats by value: a ufunc is asked at each of `FLOAT_PROBES` for each",
        "# operand that is a Python float, every other operand as in the tables.",
        "FLOAT_PROBES: tuple[float, ...] = (",
    ]
    lines += [f"    {_spell_float(value)}," for value in FLOAT_PROBES]
    lines += [")", "", "FLOAT_PROFILES: tuple[str, ...] = ("]
    lines += [f"    {profile!r}," for profile in values["float_profiles"]]
    lines += [")", "", "FLOAT_CELLS: dict[str, str] = {"]
    lines += [f"    {name!r}: {ascii(chars)}," for name, chars in values["float_cells"].items()]
    lines += [
        "}",
        "",
        "# Python complex numbers by value, at each of `COMPLEX_PROBES`. They have no",
        "# order: a value is looked up only at a probe.",
        "COMPLEX_PROBES: tuple[complex, ...] = (",
    ]
    lines += [f"    complex({_spell_float(v.real)}, {_spell_float(v.imag)})," for v in COMPLEX_PROBES]
    lines += [")", "", "COMPLEX_PROFILES: tuple[str, ...] = ("]
    lines += [f"    {profile!r}," for profile in values["complex_profiles"]]
    lines += [")", "", "COMPLEX_CELLS: dict[str, str] = {"]
    lines += [f"    {name!r}: {ascii(chars)}," for name, chars in values["complex_cells"].items()]
    lines += [
        "}",
        "",
        "# The operators by value: each operator's row for a Python int, float and",
        "# complex, laid out as its ufunc's in `INT_CELLS`, `FLOAT_CELLS` and",
        "# `COMPLEX_CELLS` and naming the same profiles. A profile of `-` is an operator",
        "# of Python numbers alone.",
    ]
    for kind in ("int", "float", "complex"):
        lines.append(f"{kind.upper()}_OPERATORS: dict[str, str] = {{")
        lines += [f"    {name!r}: {ascii(chars)}," for name, chars in values[f"{kind}_operators"].items()]
        lines += ["}", ""]
    return lines


def _spell_float(value: float) -> str:
    """A float as Python source."""
    if value != value:
        return 'float("nan")'
    if value in (float("inf"), float("-inf")):
        return 'float("inf")' if value > 0 else 'float("-inf")'
    return repr(value)


def _spell(value: int) -> str:
    """An integer as Python source, the float edge as the sum that makes it."""
    for text, edge in (("2**1024 - 2**970", _FLOAT_EDGE), ("2**1024 - 2**970 - 1", _FLOAT_EDGE - 1)):
        if value == edge:
            return text
        if value == -edge:
            return f"-({text})"
    return repr(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--library", choices=LIBRARIES, default="numpy", help="whose element types to write")
    parser.add_argument("--check", action="store_true", help="compare with the files instead of writing them")
    parser.add_argument(
        "--eager", action="store_true",
        help="make JAX's calls of the tables eagerly instead of tracing them; the file must not change",
    )
    options = parser.parse_args(argv)
    if options.library == "numpy":
        written = {ROOT / "src" / "shaperules" / "_tables.py": render(), TYPES_DIRECTORY / "numpy_types.py": None}
        written[TYPES_DIRECTORY / "numpy_types.py"] = render_types("numpy", load_libraries().numpy())
    else:
        library = load_libraries().load(options.library, eager=options.eager)
        written = {types_file(options.library): render_types(options.library, library)}
        asked = getattr(library, "asked", None)
        if asked and not options.eager:
            # JAX's cells are traced and lowered (`_Jax.result`): say how many were, and how many it had to run.
            cells = f"{asked['cells']:,} cells traced, {asked['eagerly']:,} of them made eagerly"
            print(f"{options.library} {library.version}: {cells}", file=sys.stderr)
    different = []
    for target, text in written.items():
        if options.check:
            if not target.exists() or target.read_text() != text:
                different.append(target)
        else:
            target.write_text(text)
            print(f"wrote {target}")
    for target in different:
        print(f"{target} differs from what {options.library} answers now", file=sys.stderr)
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
