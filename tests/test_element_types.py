"""Each library's element types: the code registry, NumPy's generated tables, and the rules over another library's."""
from __future__ import annotations

import dataclasses
import importlib.util
import itertools
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules import _context, _tables, dtypes
from shaperules._libraries import NUMPY, codes, generated, numpy_types, raises
from shaperules._libraries.elements import Dtypes
from shaperules._libraries.records import ElementTypes, Library, Promotion
from shaperules._raises import UNMEASURED, relabel
from shaperules.outcome import Known, Refusal, Refused, Unknown

ROOT = Path(__file__).resolve().parent.parent

REGISTERED = (
    "bool ? int8 b int16 h int32 i int64 q uint8 B uint16 H uint32 I uint64 Q float16 e float32 f float64 d "
    "complex64 F complex128 D bfloat16 E complex32 c bcomplex32 C float8_e4m3fn 1 float8_e5m2 2 float8_e4m3fnuz 3 "
    "float8_e5m2fnuz 4 float8_e4m3b11fnuz 5 float8_e3m4 6 float8_e4m3 7 float8_e5m3fnu 8 float8_e8m0fnu 9"
)
"""The registry as it was when each code was given. Codes are appended after it, never changed."""


def load_generator() -> Any:
    module = sys.modules.get("generate_tables")
    if module is None:
        spec = importlib.util.spec_from_file_location("generate_tables", ROOT / "tools" / "generate_tables.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["generate_tables"] = module
        spec.loader.exec_module(module)
    return module


# --- the registry ----------------------------------------------------------


def test_codes_are_only_appended() -> None:
    words = REGISTERED.split()
    given = dict(zip(words[::2], words[1::2], strict=True))
    assert list(codes.CODES.items())[: len(given)] == list(given.items())


def test_numpys_types_keep_numpys_codes() -> None:
    assert list(codes.CODES.items())[:14] == list(_tables.CODES.items())
    assert load_generator().CODES == _tables.CODES


def test_each_code_is_one_character_of_its_own() -> None:
    assert all(len(code) == 1 for code in codes.CODES.values())
    assert len(set(codes.CODES.values())) == len(codes.CODES)
    assert not set(codes.CODES.values()) & (codes.REFUSALS | {codes.OTHER, codes.NONE})
    assert codes.NAMES == {code: name for name, code in codes.CODES.items()}


# --- NumPy's types, generated ------------------------------------------------


def test_numpys_types_are_what_this_numpy_answers() -> None:
    generator = load_generator()
    library = generator.load_libraries().numpy()
    fresh = generator.type_tables(library)
    record = NUMPY.types
    assert fresh["names"] == record.names == numpy_types.NAMES
    assert fresh["kinds"] == dict(record.kinds)
    assert fresh["aliases"] == dict(record.aliases) == {}
    assert fresh["weak_default"] == {scalar.__name__: name for scalar, name in record.weak_default.items()}
    assert fresh["promotion"] == record.promotion
    assert fresh["can_cast"] == record.can_cast
    assert fresh["weak"] == {scalar.__name__: cells for scalar, cells in record.weak.items()}


def test_the_file_is_what_the_numpy_that_made_it_writes() -> None:
    if np.__version__ != numpy_types.VERSION:
        return
    generator = load_generator()
    text = generator.render_types("numpy", generator.load_libraries().numpy())
    assert text == (ROOT / "src" / "shaperules" / "_libraries" / "numpy_types.py").read_text()


def test_the_kind_ordered_fold_is_numpys_on_every_set() -> None:
    generator = load_generator()
    library = generator.load_libraries().numpy()
    proofs = generator.prove(library, generator.type_tables(library), kind_ordered=True)
    assert proofs == {"sets": 2**14 - 14 - 1, "refused": 0, "folded": 0, "weak": 1080}


def test_numpys_record_reads_the_shipped_tables() -> None:
    types = NUMPY.types
    assert types.inputs == _tables.INPUTS
    assert types.unary == _tables.UNARY and types.binary == _tables.BINARY
    assert types.reductions == _tables.REDUCTIONS and types.methods == _tables.UFUNC_METHODS
    assert types.products == _tables.PRODUCTS
    assert types.int_values is not None and dict(types.int_values.cells) == _tables.INT_CELLS
    assert types.operators == _tables.OPERATORS and dict(types.int_values.operators) == _tables.INT_OPERATORS
    assert types.float_values is not None and dict(types.float_values.operators) == _tables.FLOAT_OPERATORS
    assert types.complex_values is not None and dict(types.complex_values.operators) == _tables.COMPLEX_OPERATORS
    assert not types.operators_reflect and not types.operators_apart and not types.result_type_pairs
    assert generated.load("numpy") is types


def test_numpys_namespace_is_the_module() -> None:
    space = NUMPY.dtypes
    assert space.DTYPE_INFO == dtypes.DTYPE_INFO
    assert space.DTYPES == dtypes.DTYPES
    assert space.NAME_OF_KIND_SIZE == dtypes.NAME_OF_KIND_SIZE
    assert space.WEAK_DEFAULT == dtypes.WEAK_DEFAULT
    names = [*dtypes.DTYPES, "longdouble", "bfloat16"]
    for a, b in itertools.product(names, repeat=2):
        assert space.promote(a, b) == dtypes.promote(a, b)
    for scalar, name in itertools.product((bool, int, float, complex, str), names):
        assert space.promote_weak(scalar, name) == dtypes.promote_weak(scalar, name)
    for kind, bits in itertools.product("biufc", (8, 12, 16, 32, 64, 128)):
        assert space.kind_bits_name(kind, bits) == dtypes.kind_bits_name(kind, bits)
    for written in ("int8", "numpy.float32", np.float16, np.dtype("c8"), np.bool_, bool, int, "datetime64", 3):
        assert space.canonical(written) == dtypes.canonical(written)


def test_can_cast_is_its_own_table() -> None:
    # NumPy's safe casting is the promotion landing on the target; another library's need not be.
    for a, b in itertools.product(dtypes.DTYPES, repeat=2):
        assert ((a, b) in NUMPY.dtypes.casts) == (dtypes.promote(a, b) == b)


def test_a_librarys_cell_is_asked_through_its_result() -> None:
    # `Library.result` is the call of one cell. An adapter makes the call unless it says otherwise, as JAX's
    # does, which traces and lowers it; `cell` reads the type or the exception from whatever `result` gives.
    generator = load_generator()
    numpy = generator.load_libraries().numpy()
    assert numpy.result(np.add, (np.int8(1), 2.5)) == 3.5
    with pytest.raises(TypeError):
        numpy.result(np.bitwise_and, (1.0, 1.0))
    asked = []

    class Asked(type(numpy)):
        def result(self, function: Any, args: tuple[Any, ...]) -> Any:
            asked.append((function, args))
            return super().result(function, args)

    library = Asked()
    args = (library.ones((1,), "int8"), 2.5)
    assert generator.cell(np.add, args, 1, library=library) == codes.CODES["float64"]
    assert generator.cell(np.bitwise_and, (1.0, 1.0), 1, library=library) == codes.ERRORS["TypeError"]
    assert asked == [(np.add, args), (np.bitwise_and, (1.0, 1.0))]


# --- the record --------------------------------------------------------------


def numpy_types_with(**changes: Any) -> ElementTypes:
    """NumPy's element types with some fields changed."""
    fields = {field.name: getattr(NUMPY.types, field.name) for field in dataclasses.fields(ElementTypes) if field.init}
    return ElementTypes(**(fields | changes))


def test_a_record_must_fit_its_types() -> None:
    with pytest.raises(ValueError, match="kind"):
        numpy_types_with(kinds={"bool": ("b", 1)})
    with pytest.raises(ValueError, match="inputs"):
        numpy_types_with(inputs=("py:int",))
    with pytest.raises(ValueError, match="promotion"):
        numpy_types_with(promotion="?")
    with pytest.raises(ValueError, match="weak"):
        numpy_types_with(weak={int: "q"})


def test_a_record_cannot_be_changed() -> None:
    with pytest.raises(TypeError):
        NUMPY.types.binary["add"] = (1, "")  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        NUMPY.types.names = ()  # type: ignore[misc]
    ints = NUMPY.types.int_values
    assert ints is not None
    with pytest.raises(TypeError):
        ints.cells["add"] = ""  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        ints.probes = ()  # type: ignore[misc]
    assert ints.cells["add"] == _tables.INT_CELLS["add"]


def test_a_record_is_compared_and_hashed_as_itself() -> None:
    ints = NUMPY.types.int_values
    assert {NUMPY.types: 1}[NUMPY.types] == 1 and {ints: 1}[ints] == 1
    assert dataclasses.replace(ints) != ints  # type: ignore[type-var]


# --- the rules over another library's types ----------------------------------

# A made-up library: NumPy's types and `bfloat16`, which promotes with the
# floats as JAX's does (with `float16` to `float32`) and is refused with the
# integers and a Python complex. Its own `can_cast`
# lets every float go to `bfloat16`; it makes `float64` as `float32`; a
# Python int is not tabulated by value; and it has `add` and `sum` only.
NAMES = (*dtypes.DTYPES, "bfloat16")
INPUTS = (*NAMES, "py:int", "py:float", "py:complex")


def _pair(a: str, b: str) -> str:
    if "bfloat16" not in (a, b):
        return _tables.CODES[dtypes.promote(a, b)]  # type: ignore[index]
    other = b if a == "bfloat16" else a
    if other in ("bfloat16", "bool"):
        return "E"
    kind, size = dtypes.DTYPE_INFO[other]
    if kind in "iu":
        return "R"
    return "f" if (kind, size) == ("f", 2) else codes.CODES[other]


def _cell(a: str, b: str) -> str:
    weak = {"py:int": int, "py:float": float, "py:complex": complex}
    if a in weak and b in weak:
        return "q"
    if a in weak or b in weak:
        scalar, strong = (weak[a], b) if a in weak else (weak[b], a)
        if strong == "bfloat16":
            return "E" if scalar is not complex else "R"
        return _tables.CODES[dtypes.promote_weak(scalar, strong)]  # type: ignore[index]
    return _pair(a, b)


MADE_UP = ElementTypes(
    version="0.0",
    names=NAMES,
    kinds={**dtypes.DTYPE_INFO, "bfloat16": ("f", 2)},
    aliases={"float64": "float32"},
    weak_default={bool: "bool", int: "int32", float: "float32", complex: "complex64"},
    inputs=INPUTS,
    promotion="".join(_pair(a, b) for a, b in itertools.product(NAMES, repeat=2)),
    can_cast="".join(
        "s" if dtypes.promote(a, b) == b or (b == "bfloat16" and a in ("bool", "float16", "float32")) else "-"
        for a, b in itertools.product(NAMES, repeat=2)
    ),
    castings=("safe",),
    weak={
        bool: "".join(codes.CODES[name] for name in NAMES),
        int: "".join("q" if name == "bool" else codes.CODES[name] for name in NAMES),
        float: "".join(codes.CODES[name] if dtypes.DTYPE_INFO.get(name, "f")[0] in "fc" else "f" for name in NAMES),
        complex: "".join(
            "R" if name == "bfloat16" else "F" if name in ("float16", "float32", "complex64") else "D" for name in NAMES
        ),
    },
    unary={"negative": (1, "".join("!" if name == "bool" else codes.CODES.get(name, "-") for name in INPUTS))},
    binary={"add": (1, "".join(_cell(a, b) for a, b in itertools.product(INPUTS, repeat=2)))},
    reductions={
        "sum": "".join("q" if name in ("bool", "int8") else "N" if name == "bfloat16" else "-" for name in NAMES),
    },
    methods={},
    products={"matmul": "".join(_cell(a, b) for a, b in itertools.product(INPUTS, repeat=2))},
    int_values=None,
    float_values=None,
    complex_values=None,
    operators={},
    operators_reflect=False,
    operators_apart={},
    result_type_pairs="",
)


@pytest.fixture(params=[Promotion.KIND_ORDERED, Promotion.LEFT_FOLD], ids=lambda p: p.value)
def made_up(request: pytest.FixtureRequest) -> Iterator[Library]:
    library = dataclasses.replace(NUMPY, name="made-up", promotion=request.param, types=MADE_UP)
    token = _context.LIBRARY.set(library)
    try:
        yield library
    finally:
        _context.LIBRARY.reset(token)


def test_the_namespace_reads_the_tables(made_up: Library) -> None:
    space = made_up.dtypes
    assert isinstance(space, Dtypes)
    assert space.DTYPES == NAMES and space.DTYPE_INFO["bfloat16"] == ("f", 2)
    assert space.kind_bits_name("f", 16) == "float16"  # the first of its kind and size
    assert space.canonical("bfloat16") == "bfloat16" and space.canonical("float64") == "float32"
    assert space.canonical("numpy.float64") == "float32" and space.canonical(np.dtype("float64")) == "float32"
    assert space.promote("bfloat16", "float16") == "float32"
    assert space.promote("bfloat16", "int8") is None
    assert space.promote_weak(float, "bfloat16") == "bfloat16"
    assert space.promote_weak(complex, "bfloat16") is None
    assert space.WEAK_DEFAULT[int] == "int32"


def test_result_type_folds_as_the_library_says(made_up: Library) -> None:
    # `int8` with `uint8` is `int16`, which with `float16` is `float32`; by kind, `float16` comes first.
    expected = "float16" if made_up.promotion is Promotion.KIND_ORDERED else "float32"
    assert sr.result_type("int8", "uint8", "float16") == Known(expected)
    assert made_up.dtypes.promote_all(["int8", "uint8", "float16"]) == expected
    assert sr.result_type("bfloat16", "float32") == Known("float32")
    assert sr.result_type("bfloat16", 1.5) == Known("bfloat16")
    assert sr.result_type("float64", "float16") == Known("float32")


def test_a_promotion_the_library_refuses(made_up: Library) -> None:
    answer = sr.result_type("bfloat16", "int8")
    assert isinstance(answer, Refused) and answer.refusal.kind == "no-promotion"
    assert "made-up" in answer.refusal.message and "bfloat16, int8" in answer.refusal.message
    assert isinstance(sr.result_type("bfloat16", 1j), Refused)
    # By kind, `bfloat16` meets `float32` before `int8`; in the order given it meets `int8` first.
    folded = "float32" if made_up.promotion is Promotion.KIND_ORDERED else None
    assert made_up.dtypes.promote_all(["bfloat16", "int8", "float32"]) == folded


def test_a_python_int_is_in_doubt_where_not_tabulated(made_up: Library) -> None:
    for operands in (("int8", 5), ("int8", int), (5,), (int, 1.0)):
        answer = sr.result_type(*operands)
        assert isinstance(answer, Unknown) and "made-up" in answer.reason, operands
    assert sr.result_type(5).likely == Known("int32")
    assert sr.result_type("int8", 5).likely == Known("int8")
    assert sr.ufunc_dtype("add", "int8", 300).likely == Known("int8")
    assert sr.product_dtype("matmul", "int8", 3).likely == Known("int8")
    assert sr.result_type(1.0, 1j) == Known("complex64")


def test_can_cast_reads_the_library_table(made_up: Library) -> None:
    assert sr.can_cast("float32", "bfloat16") == Known(True)
    assert sr.can_cast("bfloat16", "float32") == Known(False)
    assert sr.can_cast("int8", "int16") == Known(True)
    # Its `can_cast` takes only its own rule, the default.
    assert isinstance(sr.can_cast("int8", "int16", "same_kind"), Unknown)


def test_a_ufunc_cell_of_the_library(made_up: Library) -> None:
    assert sr.ufunc_dtype("add", "bfloat16", "float16") == Known("float32")
    refusal = sr.ufunc_dtype("add", "bfloat16", "int8")
    assert isinstance(refusal, Refused) and refusal.refusal.raises == "TypeError"
    assert isinstance(sr.ufunc_dtype("negative", "bool"), Refused)
    assert sr.ufunc_dtype("negative", "bfloat16") == Known("bfloat16")
    assert isinstance(sr.ufunc_dtype("negative", int), Unknown)
    assert isinstance(sr.ufunc_dtype("multiply", "int8", "int8"), Unknown)
    assert dtypes.ufunc_arity("add") == (2, 1) and dtypes.ufunc_arity("multiply") is None
    assert dtypes.ufunc_names() == ("add", "negative")


def test_the_ufunc_cache_is_per_library(made_up: Library) -> None:
    assert sr.ufunc_dtype("add", "float16", "float16") == Known("float16")
    assert sr.ufunc_dtype("add", "bfloat16", "float16") == Known("float32")
    token = _context.LIBRARY.set(NUMPY)
    try:
        assert isinstance(sr.ufunc_dtype("add", "bfloat16", "float16"), Unknown)
        assert sr.ufunc_dtype("add", "float64", "float16") == Known("float64")
    finally:
        _context.LIBRARY.reset(token)
    assert sr.ufunc_dtype("add", "float64", "float16") == Known("float32")


def test_reductions_and_products_of_the_library(made_up: Library) -> None:
    assert dtypes.reduction_names() == ("sum",)
    assert sr.reduce_dtype("sum", "int8") == Known("int64")
    assert isinstance(sr.reduce_dtype("sum", "bfloat16"), Refused)
    unknown = sr.reduce_dtype("sum", "float32")
    assert isinstance(unknown, Unknown) and "no counterpart" in unknown.reason
    assert isinstance(sr.reduce_dtype("mean", "float32"), Unknown)
    assert isinstance(dtypes.ufunc_method_dtype("add", "float32"), Unknown)
    assert dtypes.product_names() == ("matmul",)
    assert sr.product_dtype("matmul", "bfloat16", "float32") == Known("float32")
    assert isinstance(sr.product_dtype("matmul", "bfloat16", "int8"), Refused)
    assert sr.product_dtype("matmul", "float16", 1.0) == Known("float16")


def test_a_registered_ufunc_answers_over_numpys_types_only(made_up: Library) -> None:
    dtypes.register_ufunc("test.hypot", dtypes.ufunc_table(np.hypot))
    try:
        assert isinstance(sr.ufunc_dtype("test.hypot", "float32", "float32"), Unknown)
        assert "test.hypot" not in dtypes.ufunc_names()
        token = _context.LIBRARY.set(NUMPY)
        try:
            assert sr.ufunc_dtype("test.hypot", "float32", "float32") == Known("float32")
        finally:
            _context.LIBRARY.reset(token)
    finally:
        dtypes.unregister_ufunc("test.hypot")


# --- torch's, JAX's and MLX's types, generated --------------------------------

LIBRARIES = {
    "torch": Promotion.LEFT_FOLD, "jax32": Promotion.KIND_ORDERED, "jax64": Promotion.KIND_ORDERED,
    "mlx": Promotion.LEFT_FOLD, "array-api-strict": Promotion.KIND_ORDERED,
}


@pytest.mark.parametrize("name", LIBRARIES)
def test_a_librarys_tables_fit_its_types(name: str) -> None:
    types = generated.load(name)
    assert generated.load(name) is types
    count, width = len(types.names), len(types.inputs)
    assert types.names == tuple(n for n in codes.CODES if n in types.names), "in the registry's order"
    assert types.inputs[:count + 3] == (*types.names, "py:int", "py:float", "py:complex")
    # A 0-d input for each type whose array with no axes changes a cell: torch's, MLX's bool and integers,
    # array-api-strict's in its products, and none of JAX's.
    zero_d = types.inputs[count + 3:]
    assert zero_d == tuple(f"0d:{n}" for n in types.names if f"0d:{n}" in zero_d)
    assert bool(zero_d) == (name in ("torch", "mlx", "array-api-strict"))
    assert len(types.result_type_pairs) == (width**2 if zero_d else 0) and set(types.result_type_pairs) <= (
        set(codes.CODES.values()) | codes.REFUSALS | {codes.OTHER, codes.NONE})
    assert set(types.weak_default.values()) <= set(types.names)
    assert set(types.aliases.values()) <= set(types.names) and not set(types.aliases) & set(types.names)
    known = set(codes.CODES.values()) | codes.REFUSALS | {codes.OTHER, codes.VARIES, codes.NONE}
    for table, cells in [("promotion", types.promotion), *(("weak", c) for c in types.weak.values())]:
        assert set(cells) <= known, table
    assert set(types.can_cast) <= {codes.CASTINGS[c] for c in types.castings} | {codes.NONE}
    assert types.castings == (("safe",) if name in ("torch", "mlx", "array-api-strict") else tuple(codes.CASTINGS))
    for row, (nout, cells) in types.unary.items():
        assert len(cells) == nout * width and set(cells) <= known, row
    for row, (nout, cells) in types.binary.items():
        assert len(cells) == nout * width**2 and set(cells) <= known, row
    for row, cells in [*types.reductions.items(), *types.methods.items()]:
        assert len(cells) == count and set(cells) <= known, row
    for row, cells in types.products.items():
        assert len(cells) == width**2 and set(cells) <= known, row
    by_value = {"py:int": types.int_values, "py:float": types.float_values, "py:complex": types.complex_values}
    for key, values in by_value.items():
        # One character for each operand slot of the Python number, in the table's order.
        assert values is not None and len(values.probes) == len(set(map(repr, values.probes))), key
        for row, chars in values.cells.items():
            arity, (nout, _) = (1, types.unary[row]) if row in types.unary else (2, types.binary[row])
            slots = sum(keys.count(key) for keys in itertools.product(types.inputs, repeat=arity))
            assert len(chars) == slots, (key, row)
            for char in set(chars):
                profile = values.profile(char)
                assert len(profile) == nout * len(values.probes) and set(profile) <= known, (key, row)
        assert set(values.cells) == set(types.unary) | set(types.binary), key
        # The operators' rows by value are laid out as their ufuncs'.
        assert set(values.operators) == set(types.operators), key
        for row, chars in values.operators.items():
            assert len(chars) == len(values.cells[row]), (key, row)
            assert all(len(values.profile(char)) == len(values.probes) for char in set(chars)), (key, row)
    for row, cells in types.operators.items():
        arity = 1 if row in types.unary else 2
        assert row in types.unary or row in types.binary, row
        assert len(cells) == width**arity and set(cells) <= known, row
        # `-` only where every operand is a Python number.
        for keys, cell in zip(itertools.product(types.inputs, repeat=arity), cells, strict=True):
            assert (cell == codes.NONE) == all(key.startswith("py:") for key in keys), (row, keys)
    assert {"add", "less", "power", "negative", "invert", "absolute"} <= set(types.operators)
    assert types.operators_reflect == (name == "torch")
    ints = types.int_values
    assert ints is not None and len(ints.result_type) == width + 1
    assert set(ints.products) == set(types.products)
    assert all(len(chars) == 2 * width for chars in ints.products.values())
    for char in {*ints.result_type, *"".join(ints.products.values())}:
        assert len(ints.profile(char)) == len(ints.probes) and set(ints.profile(char)) <= known
    assert {"add", "true_divide", "sqrt"} <= set(types.binary) | set(types.unary)


@pytest.mark.parametrize("name", ["numpy", *LIBRARIES])
def test_an_operator_is_its_function_or_is_listed_apart(name: str) -> None:
    """Each cell of an operator's row is its function's, the swapped one's where the library reflects, or listed."""
    generator = load_generator()
    types = generated.load(name)
    reflect, apart = generator.operator_rule(dict(types.unary), dict(types.binary), dict(types.operators), types.inputs)
    assert reflect == types.operators_reflect
    assert apart == {row: dict(cells) for row, cells in types.operators_apart.items()}
    if name == "numpy":
        # By type NumPy's operators are its ufuncs: its one cell apart, `bool ** 2`, is by value.
        assert not apart and not reflect
        ints = types.int_values
        assert ints is not None
        differ = {row for row, chars in ints.operators.items() if any(
            ints.profile(a) != ints.profile(b) and set(ints.profile(a)) != {codes.NONE}
            for a, b in zip(chars, ints.cells[row], strict=True))}
        assert differ == {"power", "pow"}
    if name == "torch":
        assert apart["true_divide"]["py:complex, float16"] == codes.CODES["complex32"]


def answering_as(name: str) -> Library:
    return dataclasses.replace(NUMPY, name=name, promotion=LIBRARIES[name], types=generated.load(name))


def ask_as(name: str, rule: Any, *args: Any) -> Any:
    token = _context.LIBRARY.set(answering_as(name))
    try:
        return rule(*args)
    finally:
        _context.LIBRARY.reset(token)


def test_torch_by_example() -> None:
    assert "bfloat16" in generated.load("torch").names and "complex32" in generated.load("torch").names
    # An int with a float gives the float's type, and the fold is in the order given.
    assert ask_as("torch", sr.result_type, "int8", "uint8", "float16") == Known("float16")
    assert ask_as("torch", sr.result_type, "int32", "float16") == Known("float16")
    assert ask_as("torch", sr.ufunc_dtype, "true_divide", "int32", "int32") == Known("float32")
    assert ask_as("torch", sr.result_type, "bfloat16", "float16") == Known("float32")
    # Promotion of the wide unsigned types is refused.
    assert isinstance(ask_as("torch", sr.result_type, "uint16", "int8"), Refused)
    # `can_cast` is torch's own: float64 to float32 is allowed, as NumPy's is not.
    assert ask_as("torch", sr.can_cast, "float64", "float32") == Known(True)
    assert sr.can_cast("float64", "float32") == Known(False)
    # torch's `can_cast` takes no casting rule: the others are not answered.
    assert isinstance(ask_as("torch", sr.can_cast, "float64", "float32", "same_kind"), Unknown)
    assert ask_as("torch", sr.result_type, 1.5) == Known("float32")


def test_jax_by_example() -> None:
    narrow, wide = generated.load("jax32"), generated.load("jax64")
    assert "int64" not in narrow.names and narrow.aliases["int64"] == "int32"
    assert "int64" in wide.names and not wide.aliases
    assert {"bfloat16", "float8_e4m3fn", "float8_e5m2"} <= set(narrow.names) & set(wide.names)
    assert ask_as("jax32", sr.result_type, "int64", "float64") == Known("float32")
    assert ask_as("jax64", sr.result_type, "int64", "float64") == Known("float64")
    assert ask_as("jax32", sr.result_type, 1.5) == Known("float32")
    assert ask_as("jax64", sr.result_type, 1.5) == Known("float64")
    assert ask_as("jax64", sr.result_type, "int8", "float16") == Known("float16")
    assert isinstance(ask_as("jax64", sr.result_type, "float8_e4m3fn", "float16"), Refused)
    assert ask_as("jax64", sr.result_type, "float8_e4m3fn", "int8") == Known("float8_e4m3fn")


# --- the exceptions a table's refusal names -----------------------------------

MAPS = {"torch": raises.TORCH, "jax32": raises.JAX32, "jax64": raises.JAX64}


def raising(name: str) -> Library:
    """The library with its own exceptions, as the facade answers for it."""
    return dataclasses.replace(answering_as(name), raises=MAPS[name])


def first_refused(name: str, code: str) -> tuple[str, str, str]:
    """A binary ufunc and two of the library's types whose cell holds `code`."""
    types = generated.load(name)
    width = len(types.inputs)
    for row, (nout, cells) in types.binary.items():
        position = cells.find(code)
        if nout == 1 and position >= 0:
            return row, types.inputs[position // width], types.inputs[position % width]
    raise AssertionError(f"no cell of {name} holds {code!r}")


@pytest.mark.parametrize(("name", "code", "raised"), [
    ("torch", "R", "RuntimeError"), ("torch", "!", "TypeError"),
    ("jax64", "V", "ValueError"), ("jax64", "!", "TypeError"), ("jax32", "R", "RuntimeError"),
])
def test_a_refused_cell_names_the_class_measured(name: str, code: str, raised: str) -> None:
    row, a, b = first_refused(name, code)
    library = raising(name)
    token = _context.LIBRARY.set(library)
    try:
        python = {"py:int": int, "py:float": float, "py:complex": complex}
        answer = sr.ufunc_dtype(row, *(python.get(x, x) for x in (a, b)))
    finally:
        _context.LIBRARY.reset(token)
    if isinstance(answer, Unknown):  # a Python int, in doubt by its value
        answer = answer.likely
    assert isinstance(answer, Refused), (row, a, b, answer)
    assert answer.refusal.raises == raised and answer.refusal.measured
    for rule in ("ufunc_dtype", "ufunc_dtypes"):
        assert MAPS[name][rule, "no-loop"] == raises.AS_MEASURED
        assert relabel(answer, library, rule) is answer


@pytest.mark.parametrize(("name", "code", "raised"), [
    ("jax64", "x", "Exception"), ("jax64", "!", "TypeError"), ("jax32", "x", "Exception"), ("jax32", "!", "TypeError"),
])
def test_a_refused_method_cell_names_the_class_measured(name: str, code: str, raised: str) -> None:
    types = generated.load(name)
    row, position = next((row, cells.index(code)) for row, cells in types.methods.items() if code in cells)
    library = raising(name)
    token = _context.LIBRARY.set(library)
    try:
        answer = sr.dtypes.ufunc_method_dtype(row, types.names[position])
    finally:
        _context.LIBRARY.reset(token)
    assert isinstance(answer, Refused) and answer.refusal.measured and answer.refusal.raises == raised
    assert MAPS[name]["ufunc_method_dtype", "no-loop"] == raises.AS_MEASURED
    assert relabel(answer, library, "ufunc_method_dtype") is answer


@pytest.mark.parametrize("name", MAPS)
def test_a_refusal_not_read_from_a_cell_names_the_maps_class(name: str) -> None:
    # The same (rule, kind), given another way: the rules give none, so it is built here.
    given = Refused(Refusal("no-loop", "add has no loop for these types", "TypeError"))
    for rule in ("ufunc_dtype", "ufunc_method_dtype"):
        got = relabel(given, raising(name), rule)
        assert isinstance(got, Refused) and got.refusal.raises == UNMEASURED and not got.refusal.measured
    # A measured refusal under a pair the map does not mark keeps no class it was not given there.
    measured = Refused(Refusal("broadcast", "m", "TypeError", measured=True))
    got = relabel(measured, raising(name), "broadcast")
    assert isinstance(got, Refused) and got.refusal.raises == MAPS[name]["broadcast", "broadcast"]
    assert not got.refusal.measured


@pytest.mark.parametrize(("name", "a", "b", "raised"), [
    ("torch", "uint16", "int8", "RuntimeError"), ("jax64", "float8_e4m3fn", "float16", "ValueError"),
])
def test_a_promotion_refused_names_the_maps_class(name: str, a: str, b: str, raised: str) -> None:
    library = raising(name)
    token = _context.LIBRARY.set(library)
    try:
        answer = sr.result_type(a, b)
    finally:
        _context.LIBRARY.reset(token)
    assert isinstance(answer, Refused) and not answer.refusal.measured
    got = relabel(answer, library, "result_type")
    assert isinstance(got, Refused) and got.refusal.raises == raised


def test_numpy_names_its_own_class() -> None:
    for answer in (sr.ufunc_dtype("floor", "complex64"), sr.reduce_dtype("ptp", "bool"),
                   sr.ufunc_dtype("subtract", "bool", "bool")):
        assert isinstance(answer, Refused)
        assert answer.refusal.raises == "TypeError" and not answer.refusal.measured
    # Another library's tables without its own exceptions name NumPy's class too.
    row, a, b = first_refused("torch", "R")
    answer = ask_as("torch", sr.ufunc_dtype, row, a, b)
    assert isinstance(answer, Refused) and answer.refusal.raises == "TypeError" and not answer.refusal.measured


def test_where_the_name_came_from_is_not_part_of_the_refusal() -> None:
    measured = Refusal("no-loop", "m", "RuntimeError", measured=True)
    given = Refusal("no-loop", "m", "RuntimeError")
    assert measured == given and hash(measured) == hash(given)
    assert repr(measured) == repr(given) and "measured" not in repr(measured)



def test_numpys_refusals_by_value_are_an_overflow_or_a_negative_power() -> None:
    """The decoding of a cell by value keeps NumPy's kinds: a `ValueError` is an integer to a negative power."""
    types = NUMPY.types
    ints, floats, complexes = types.int_values, types.float_values, types.complex_values
    assert ints is not None and floats is not None and complexes is not None
    integers = {name for name in types.names if dtypes.DTYPE_INFO[name][0] in "biu"} | {"py:int"}
    for row, chars in ints.cells.items():
        arity, (nout, _) = (1, types.unary[row]) if row in types.unary else (2, types.binary[row])
        slot = 0
        for keys in itertools.product(types.inputs, repeat=arity):
            for place, key in enumerate(keys):
                if key != "py:int":
                    continue
                profile = ints.profile(chars[slot])
                slot += 1
                for at, probe in enumerate(ints.probes):
                    cell = profile[at * nout:(at + 1) * nout]
                    if cell[0] == codes.ERRORS["ValueError"]:
                        assert row in ("power", "pow", "float_power"), row
                        assert place == 1 and probe < 0 and keys[0] in integers, (row, keys, probe)
                    assert cell[0] not in codes.REFUSALS - {"O", "V", "!"}, (row, keys, probe)
    # A Python float or complex changes nothing under NumPy: every profile is one cell.
    for values in (floats, complexes):
        for row, chars in values.cells.items():
            nout = (types.unary.get(row) or types.binary[row])[0]
            assert all(values.profile(c) == values.profile(c)[:nout] * len(values.probes) for c in set(chars)), row
