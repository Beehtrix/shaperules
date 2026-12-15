"""Write `src/shaperules/_libraries/raises.py`: the exception each library raises, by rule and refusal kind.

Inside the rules a refusal names the exception NumPy raises. torch and JAX
raise others: neither has `AxisError`, torch raises `RuntimeError` for most
of what NumPy calls `ValueError`, and one refusal kind raises different
classes in different rules. `tools/compare_libraries.py` made each call of
its grid on NumPy and on each library, and kept in `tools/comparison.json`
the classes a library raised where both refused, by the rule and by the
kind shaperules gives NumPy's refusal, or for a library with a profile the
kind its profile gives, the kind its rules look up; for such a library
also where it refused alone and its profile refuses too, as torch's
refusal of a negative step. This script reads them and writes,
per library, one class for each (rule, kind): the class itself where one
was raised, and the narrowest class every one raised derives from where
several were, down to `Exception`.

`arg_reduce` and `reduce` were measured through `reduce_shape`'s grid, so
their entries are made from the reductions each stands for: `arg_reduce`
from `argmax` and `argmin`, and `reduce`, the reduction with no name,
from every other one the library has, for the kinds `reduce` refuses
with. Each names the narrowest class all the classes raised by those
reductions derive from.

The element-type rules were measured apart, as the cells of each
library's tables in `src/shaperules/_libraries/<library>_types.py`. A
promotion the library refuses (`result_type`, kind `no-promotion`) is
named by the narrowest class its refused cells derive from. A table rule's
refusal (`ufunc_dtype`, `ufunc_dtypes`, `reduce_dtype`, `product_dtype`,
`ufunc_method_dtype`, kind `no-loop`) is named `AS_MEASURED`: the rule reads the class from the
cell itself, since the classes differ from one cell to the next. So is a
refusal for the value of a Python number (`int-overflow`, `negative-power`,
`int-value`, and `no-loop` by value), under each rule that reads the
library's tables by value, `ufunc_dtype`, `ufunc_dtypes`, `result_type` and
`product_dtype`, where the rule gives that kind at one of the probes
(`value_cases`). An operator's row is read by `ufunc_dtype` and
`ufunc_dtypes` asked with `operator=True`, and a 0-d input, `0d:int64`, is
asked as `ZeroD("int64")`.

Run it with `uv run python tools/generate_raises.py`, after
`tools/comparison.json` or a library's tables were made again; `--check` compares without
writing. It needs neither torch nor JAX: the classes they raise that are
not Python's are named in `OWN_CLASSES` with their bases, and the script
fails on a class it does not know. `tools/check_raises.py` checks the maps
against the libraries themselves.
"""
from __future__ import annotations

import builtins
import dataclasses
import itertools
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import shaperules as sr  # noqa: E402
from shaperules import _context, dtypes  # noqa: E402
from shaperules._libraries import NUMPY, codes, generated  # noqa: E402
from shaperules._libraries.records import Promotion  # noqa: E402

COMPARISON = ROOT / "tools" / "comparison.json"
TARGET = ROOT / "src" / "shaperules" / "_libraries" / "raises.py"

# The libraries mapped, as (constant in the module, key in comparison.json).
LIBRARIES = (
    ("TORCH", "torch"), ("JAX64", "jax64"), ("JAX32", "jax32"), ("MLX", "mlx"),
    ("ARRAY_API_STRICT", "array-api-strict"),
)

# The classes a library raises that are neither Python's nor NumPy's, with
# their bases as the library defines them, checked by `tools/check_raises.py`.
OWN_CLASSES: dict[str, tuple[str, ...]] = {
    "MLIRError": ("MLIRError", "Exception"),  # jaxlib.mlir._mlir_libs._mlir.ir.MLIRError
}

# Where NumPy refuses and shaperules does not, the comparison keeps the kind
# `unclassified`. No refusal has that kind, so no entry is written for it.
UNCLASSIFIED = "unclassified"

# The rules measured through `reduce_shape`'s grid, each with the reductions it
# stands for (None: every one but the searches) and the kinds it refuses with.
SEARCHES = ("argmax", "argmin", "nanargmax", "nanargmin")
STANDS_FOR: dict[str, tuple[tuple[str, ...] | None, tuple[str, ...]]] = {
    "arg_reduce": (("argmax", "argmin"), ("axis-not-integer", "axis-out-of-range", "reduce-empty")),
    "reduce": (None, ("axis-out-of-range", "axis-repeated", "reduce-empty")),
}
REDUCTION = "reduce_shape:"

AS_MEASURED = "as measured"
"""The entry of a (rule, kind) whose class the rule reads from the library's measured cell."""

# The element-type rules that read a library's tables, with the tables each reads.
TABLE_RULES: dict[str, tuple[str, ...]] = {
    "ufunc_dtype": ("unary", "binary", "operators"),
    "ufunc_dtypes": ("unary", "binary", "operators"),
    "reduce_dtype": ("reductions",),
    "product_dtype": ("products",),
    "ufunc_method_dtype": ("methods",),
}
# The class each error character of a cell names (`codes.ERRORS`); any other class is `Exception`.
CLASS_OF = {code: name for name, code in codes.ERRORS.items()} | {codes.OTHER_ERROR: "Exception"}


def ancestry(name: str) -> tuple[str, ...]:
    """The class and the classes it derives from, narrowest first, down to `Exception`."""
    if name in OWN_CLASSES:
        return OWN_CLASSES[name]
    found = getattr(builtins, name, None) or getattr(np.exceptions, name, None)
    if not (isinstance(found, type) and issubclass(found, Exception)):
        raise SystemExit(f"unknown exception class {name!r}: add it to OWN_CLASSES")
    mro = found.__mro__
    return tuple(c.__name__ for c in mro[: mro.index(Exception) + 1])


def common_base(names: list[str]) -> str:
    """The narrowest class every one of `names` derives from: the first, in the first's order, they all share."""
    lines = [ancestry(name) for name in names]
    return next(name for name in lines[0] if all(name in line for line in lines[1:]))


def stood_for(raised: dict[str, list[str]]) -> dict[str, list[str]]:
    """The classes raised by the reductions `arg_reduce` and `reduce` stand for, by `rule|kind`."""
    out: dict[str, set[str]] = {}
    for key, names in raised.items():
        rule, kind = key.split("|")
        if not rule.startswith(REDUCTION):
            continue
        name = rule.removeprefix(REDUCTION)
        for derived, (members, kinds) in STANDS_FOR.items():
            if kind in kinds and (name in members if members is not None else name not in SEARCHES):
                out.setdefault(f"{derived}|{kind}", set()).update(names)
    return {key: sorted(names) for key, names in out.items()}


def mapping(raised: dict[str, list[str]]) -> dict[tuple[str, str], str]:
    """One library's map, from the classes it raised by `rule|kind`."""
    out = {}
    for key, names in sorted({**raised, **stood_for(raised)}.items()):
        rule, kind = key.split("|")
        if kind != UNCLASSIFIED:
            out[(rule, kind)] = common_base(names)
    return out


def _refusing(cells: str) -> set[str]:
    return {code for code in cells if code in codes.REFUSALS}


def type_entries(key: str) -> dict[tuple[str, str], str]:
    """The element-type rules' entries of one library's map, from its generated tables."""
    types = generated.load(key)
    out: dict[tuple[str, str], str] = {}
    promotion = _refusing(types.promotion).union(*(_refusing(cells) for cells in types.weak.values()))
    # `result_type` of two operands is read from the pairs only for a 0-d operand.
    width = len(types.inputs)
    promotion |= _refusing("".join(
        cell for position, cell in enumerate(types.result_type_pairs)
        if ZERO_D in types.inputs[position // width] + types.inputs[position % width]
    ))
    if promotion:
        out[("result_type", "no-promotion")] = common_base(sorted(CLASS_OF[code] for code in promotion))
    if key in NEEDS_AN_ARRAY:
        # Two Python numbers alone, which the pairs hold where the tables lay out a 0-d input.
        alone = _refusing("".join(
            cell for position, cell in enumerate(types.result_type_pairs)
            if types.inputs[position // width] in PYTHON and types.inputs[position % width] in PYTHON
        ))
        if alone:
            out[("result_type", "numbers-alone")] = common_base(sorted(CLASS_OF[code] for code in alone))
    for rule, names in TABLE_RULES.items():
        rows = [row for name in names for row in getattr(types, name).values()]
        if any(_refusing(row[1] if isinstance(row, tuple) else row) for row in rows):
            out[(rule, "no-loop")] = AS_MEASURED
    return out


ZERO_D = "0d:"
"""How an input that is an array with no axes is written in a library's tables: `0d:int64`."""


def as_operand(key: str) -> Any:
    """An input of the tables as the rules are asked it: a type's name, or `ZeroD` of a type for its 0-d input."""
    return dtypes.ZeroD(key.removeprefix(ZERO_D)) if key.startswith(ZERO_D) else key


LEFT_FOLD = ("torch", "mlx")
"""The libraries that promote several types in the order given, as `tools/generate_tables.py` lists them."""
NEEDS_AN_ARRAY = ("array-api-strict",)
"""The libraries whose `result_type` refuses Python numbers alone, as `tools/generate_tables.py` lists them."""
PYTHON = {"py:int": int, "py:float": float, "py:complex": complex}
# The Python numbers by value: each one's table in a library's types, and the value that stands for
# another number beside the one probed, as the generator asked it.
NUMBERS = {"py:int": "int_values", "py:float": "float_values", "py:complex": "complex_values"}
BESIDE: dict[str, dict[str, Any]] = {
    "py:int": {"py:int": 2, "py:float": 1.0, "py:complex": 1j},
    "py:float": {"py:int": 1, "py:float": 1.0, "py:complex": 1j},
    "py:complex": {"py:int": 1, "py:float": 1.0, "py:complex": 1j},
}


def types_profile(key: str, names: Any) -> Any:
    """A library as the rules answer for its element types: its tables, and `names` as its exceptions."""
    promotion = Promotion.LEFT_FOLD if key in LEFT_FOLD else Promotion.KIND_ORDERED
    return dataclasses.replace(NUMPY, name=key, promotion=promotion, types=generated.load(key), raises=names)


@dataclasses.dataclass(frozen=True)
class ValueCase:
    """One cell of a library's tables by value where the library refuses and the table's own cell differs.

    `rule` is `ufunc_dtypes`, `result_type` or `product_dtype`, `row` the
    function's name, `keys` the inputs, `place` the operand probed and
    `value` the probe. `operands` are what the rule is asked: the value,
    and beside it each element type, `ZeroD` of a type for its 0-d input,
    or the small Python number that stood for another number when the
    library was asked. `operator` is a cell of the ufunc's operator,
    asked with `operator=True`.
    """

    rule: str
    row: str
    keys: tuple[str, ...]
    place: int
    value: Any
    nout: int = 1
    operator: bool = False

    @property
    def operands(self) -> tuple[Any, ...]:
        kind = "py:int" if self.rule != "ufunc_dtypes" else self.keys[self.place]
        return tuple(
            self.value if i == self.place else BESIDE[kind].get(key, as_operand(key))
            for i, key in enumerate(self.keys)
        )

    @property
    def text(self) -> str:
        shown = ", ".join(
            key if i != self.place else repr(self.value) for i, key in enumerate(self.keys)
        )
        return f"{self.row}({shown})" + (" as an operator" if self.operator else "")


def value_cases(key: str) -> Iterator[ValueCase]:
    """Every refusal by value of one library's generated tables: the cells that are not the table's own.

    But for a call the table does not cover, `#`, or where the library's
    answer differs from one shape to the next, `~`: the rule answers
    `Unknown` for it before any value is read.
    """
    types = generated.load(key)
    refusals = codes.REFUSALS
    operators = {row: (1, cells) for row, cells in types.operators.items()}
    tables = (
        (types.unary, 1, False), (types.binary, 2, False),
        ({row: cells for row, cells in operators.items() if row in types.unary}, 1, True),
        ({row: cells for row, cells in operators.items() if row not in types.unary}, 2, True),
    )
    for table, arity, operator in tables:
        for row, (nout, cells) in table.items():
            for kind, field in NUMBERS.items():
                values = getattr(types, field)
                chars = None if values is None else (values.operators if operator else values.cells).get(row)
                if chars is None:
                    continue
                slot = 0
                for position, keys in enumerate(itertools.product(types.inputs, repeat=arity)):
                    own = cells[position * nout:(position + 1) * nout]
                    for place, input_name in enumerate(keys):
                        if input_name != kind:
                            continue
                        profile = values.profile(chars[slot])
                        slot += 1
                        if codes.OTHER in own or codes.VARIES in own or codes.NONE in own:
                            continue
                        for at, probe in enumerate(values.probes):
                            cell = profile[at * nout:(at + 1) * nout]
                            if cell != own and cell[0] in refusals:
                                yield ValueCase("ufunc_dtypes", row, keys, place, probe, nout, operator)
    ints = types.int_values
    if ints is None:
        return
    for position, name in enumerate(types.inputs):
        profile = ints.profile(ints.result_type[position])
        for probe, cell in zip(ints.probes, profile, strict=True):
            if cell in refusals and cell != profile[ints.probes.index(1)]:
                yield ValueCase("result_type", "result_type", (name, "py:int"), 1, probe)
    alone = ints.profile(ints.result_type[-1])
    for probe, cell in zip(ints.probes, alone, strict=True):
        if cell in refusals:
            yield ValueCase("result_type", "result_type", ("py:int",), 0, probe)
    for row, chars in ints.products.items():
        cells = types.products[row]
        slot = 0
        for position, keys in enumerate(itertools.product(types.inputs, repeat=2)):
            for place, input_name in enumerate(keys):
                if input_name != "py:int":
                    continue
                profile = ints.profile(chars[slot])
                slot += 1
                if cells[position] in (codes.OTHER, codes.VARIES):
                    continue
                for probe, cell in zip(ints.probes, profile, strict=True):
                    if cell in refusals and cell != cells[position]:
                        yield ValueCase("product_dtype", row, keys, place, probe)


QUESTIONS = {"ufunc_dtypes": dtypes.ufunc_dtypes, "result_type": sr.result_type, "product_dtype": sr.product_dtype}


def ask_value(case: ValueCase, profile: Any) -> Any:
    """What the rule answers for a case, for the library `profile` answers for."""
    token = _context.LIBRARY.set(profile)
    try:
        if case.rule == "result_type":
            return sr.result_type(*case.operands)
        if case.operator:
            return dtypes.ufunc_dtypes(case.row, *case.operands, operator=True)
        return QUESTIONS[case.rule](case.row, *case.operands)
    finally:
        _context.LIBRARY.reset(token)


def value_entries(key: str) -> dict[tuple[str, str], str]:
    """The entries of one library's map for the refusals by value: the kinds its rules give at the probes.

    Each is `AS_MEASURED`. A ufunc of one output is `ufunc_dtype`'s too.
    """
    profile = types_profile(key, {})
    out: dict[tuple[str, str], str] = {}
    for case in value_cases(key):
        answer = ask_value(case, profile)
        if not isinstance(answer, sr.Refused):
            continue
        out[(case.rule, answer.refusal.kind)] = AS_MEASURED
        if case.rule == "ufunc_dtypes" and case.nout == 1:
            out[("ufunc_dtype", answer.refusal.kind)] = AS_MEASURED
    return out


def render(data: dict[str, Any]) -> str:
    entries = data["libraries"]
    lines = [
        '"""The exception each library raises, by the rule and the kind of the refusal: generated, do not edit.',
        "",
        "Written by `tools/generate_raises.py` from `tools/comparison.json`, where",
        "each library and NumPy refused the same call. A rule's name is its public",
        "name, and a reduction's is `reduce_shape:` and its name. Where one rule",
        "and kind raised several classes, the class named is the narrowest they all",
        "derive from, down to `Exception`. `arg_reduce` stands for `argmax` and",
        "`argmin`, and `reduce` for every other reduction the library has.",
        "`Library.raises` holds one of these maps; NumPy's holds none, since the",
        "rules' names are its own. The element-type rules' entries are made from",
        "the library's tables, `<library>_types.py`: `AS_MEASURED` where the",
        "class differs from one cell to the next and the rule reads it there,",
        "as it does for a refusal by the value of a Python number.",
        '"""',
        "from __future__ import annotations",
        "",
        "from types import MappingProxyType",
        "",
        f"AS_MEASURED = {AS_MEASURED!r}".replace("'", '"'),
        '"""For a (rule, kind): the class the library raised for the element types, read from the cell."""',
    ]
    for constant, key in LIBRARIES:
        entry = entries[key]
        found = dict(sorted({**mapping(entry["raises"]), **type_entries(key), **value_entries(key)}.items()))
        lines += [
            "",
            f"# {entry['title']}, version {entry['version']}: {len(found)} (rule, kind) pairs.",
            f"{constant} = MappingProxyType({{",
        ]
        lines += [f"    ({rule!r}, {kind!r}): {name!r},".replace("'", '"') for (rule, kind), name in found.items()]
        lines.append("})")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    text = render(json.loads(COMPARISON.read_text()))
    if "--check" in argv:
        if TARGET.read_text() != text:
            print(f"{TARGET.relative_to(ROOT)} differs from tools/comparison.json: run tools/generate_raises.py")
            return 1
        return 0
    TARGET.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
