"""`sr.library(...)`: every rule, answering for one library, under NumPy's names and signatures.

NumPy's dialect gives the module's answers on every call of the golden
capture, with the library unreadable outside each call. A rule a profile
does not hold answers `Unknown`, naming the library. mypy sees each rule
with its own signature.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import inspect
import math
import pickle
import sys
import textwrap
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

import shaperules as sr
from shaperules import _context, _dialect
from shaperules._dialect import PLAIN, RULES, Dialect
from shaperules._libraries import NUMPY, Library, raises
from shaperules._libraries.records import ElementTypes, EmptyOperand, Joins

ROOT = Path(__file__).resolve().parent.parent

RULE_MODULES = {
    "shaperules.adapters",
    "shaperules.axes",
    "shaperules.chains",
    "shaperules.dtypes",
    "shaperules.elementwise",
    "shaperules.functions",
    "shaperules.graph",
    "shaperules.indexing",
    "shaperules.products",
    "shaperules.repairs",
    "shaperules.reshaping",
}


def load_golden() -> Any:
    spec = importlib.util.spec_from_file_location("golden", ROOT / "tools" / "golden.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["golden"] = module
    spec.loader.exec_module(module)
    return module


golden = load_golden()
HELD: dict[str, list[str]] = golden.load()


class Unreadable:
    """A library that fails when anything reads it: set outside each call of a dialect's rule."""

    def __getattribute__(self, name: str) -> Any:
        raise AssertionError(f"the library's {name!r} was read outside a dialect's call")


DTYPES_RULES = {"ufunc_method_dtype", "ufunc_names", "ufunc_arity", "reduction_names", "product_names"}
"""The functions of `shaperules.dtypes` that read the library and are not exported at the top level."""


class Through:
    """A module as `tools/golden.py` reads it, with each rule taken from a dialect."""

    def __init__(self, module: Any, rules: Dialect) -> None:
        self.module, self.rules = module, rules

    def __getattr__(self, name: str) -> Any:
        return getattr(self.rules if name in RULES else self.module, name)


def rule_of(label: str) -> str:
    return label.partition("(")[0].removeprefix("dtypes.")


def module_rule(rule: str) -> Any:
    """The module function a rule of the dialect is."""
    return getattr(sr.dtypes, rule) if rule in DTYPES_RULES else getattr(sr, rule)


def copy(name: str = "copy", **records: object) -> Library:
    """NumPy's profile under another name, with these records in place of its own."""
    return dataclasses.replace(NUMPY, name=name, **records)


# --- the rules held ----------------------------------------------------------------


def test_the_rules_are_the_public_rules() -> None:
    """Every public function of a rule module is a rule of the dialect, with those of `dtypes` that read the library."""
    public = {
        name
        for name in sr.__all__
        if isinstance(getattr(sr, name), types.FunctionType) and getattr(sr, name).__module__ in RULE_MODULES
    }
    assert public | DTYPES_RULES == RULES
    reading = {
        name
        for name, function in vars(sr.dtypes).items()
        if isinstance(function, types.FunctionType)
        and function.__module__ == "shaperules.dtypes"
        and not name.startswith("_")
        and "LIBRARY" in inspect.getsource(function)
    }
    assert reading <= RULES, f"these read the library and are not on the dialect: {sorted(reading - RULES)}"
    assert PLAIN <= RULES


@pytest.mark.parametrize("rule", sorted(RULES))
def test_each_rule_keeps_its_name_and_signature(rule: str) -> None:
    held = getattr(sr.library("numpy"), rule)
    assert held.__name__ == rule
    assert held.__doc__ == module_rule(rule).__doc__
    assert inspect.signature(held) == inspect.signature(module_rule(rule))


def test_the_plain_rules_return_values() -> None:
    """The rules every profile must hold are those whose return type has no `Unknown` in it."""
    plain = {rule for rule in RULES if "Outcome" not in str(inspect.signature(module_rule(rule)).return_annotation)}
    assert plain == PLAIN


def test_numpy_holds_every_rule() -> None:
    rules = sr.library("numpy")
    assert rules.name == "numpy" and rules.held == RULES
    assert repr(rules) == "shaperules.library('numpy')"


def test_the_same_library_is_the_same_object() -> None:
    assert sr.library("numpy") is sr.library("numpy")
    assert isinstance(sr.library("numpy"), sr.Dialect)


# --- NumPy's answers -----------------------------------------------------------------


def test_the_golden_calls_reach_every_rule() -> None:
    reached = {rule_of(label) for group in golden.GROUPS.values() for label, _ in group()}
    assert reached >= RULES, f"the golden capture makes no call of {sorted(RULES - reached)}"


@pytest.mark.parametrize("group", sorted(golden.GROUPS))
def test_numpy_answers_as_the_module(group: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """`sr.library("numpy")` gives the golden capture's answers, down to the cases.

    Each rule of the dialect is called, and its cases written, with the
    library unreadable outside the call: so the dialect sets the library
    for the call alone, and the cases of an `Unknown` never read it.
    """
    monkeypatch.setattr(golden, "sr", Through(sr, sr.library("numpy")))
    monkeypatch.setattr(golden, "dtypes", Through(sr.dtypes, sr.library("numpy")))
    got: list[tuple[str, str]] = []
    for made in golden.GROUPS[group]():
        if rule_of(made[0]) not in RULES:
            got.append(golden.run(made))
            continue
        token = _context.LIBRARY.set(cast(Library, Unreadable()))
        try:
            got.append(golden.run(made))
        finally:
            _context.LIBRARY.reset(token)
    held = HELD[group]
    if [answer for _, answer in got] != held:
        found = golden.differences(group, held, got)
        pytest.fail("the dialect answers differently from the module; the first:\n" + "\n".join(found), pytrace=False)


# --- the library, for the call alone -------------------------------------------------


def test_a_rule_answers_for_its_library() -> None:
    """A profile whose `clip` needs a bound refuses where the module, NumPy's, does not."""
    strict = Dialect(copy(functions=dataclasses.replace(NUMPY.functions, clip_needs_a_bound=True)), RULES)
    assert isinstance(sr.clip((2, 3), None, None), sr.Known)
    answer = strict.clip((2, 3), None, None)
    assert isinstance(answer, sr.Refused) and answer.refusal.kind == "clip-bounds"
    assert _context.current() is NUMPY


def test_a_nested_rule_answers_for_the_library() -> None:
    """`hstack` joins through `concatenate`, which reads the library set by the outer call."""
    joins = Joins(empty_1d_operand=EmptyOperand.DROPPED, scalars_first=False, flat_axis=True)
    left_out = Dialect(copy(joins=joins), RULES)
    assert isinstance(sr.hstack([(0,), (0, 0)]), sr.Refused)
    assert left_out.hstack([(0,), (0, 0)]) == sr.Known(sr.shape(0, 0))


def test_the_library_is_reset_when_a_rule_raises() -> None:
    rules = Dialect(copy(), RULES)
    with pytest.raises(TypeError):
        rules.matmul((2, 3))  # type: ignore[call-arg]
    assert _context.current() is NUMPY


def test_the_library_is_restored_within_another() -> None:
    """A dialect called while another library is set leaves that one set."""
    outer, inner = copy("outer"), Dialect(copy("inner"), RULES)
    token = _context.LIBRARY.set(outer)
    try:
        inner.broadcast((2,), (2,))
        assert _context.current() is outer
    finally:
        _context.LIBRARY.reset(token)


# --- held ----------------------------------------------------------------------------


def test_a_rule_not_held_answers_unknown_naming_the_library() -> None:
    few = Dialect(copy("few"), PLAIN | {"matmul"})
    assert few.held == PLAIN | {"matmul"}
    assert few.matmul((2, 3), (3, 4)) == sr.Known(sr.shape(2, 4))
    for rule in sorted(RULES - few.held):
        answer = getattr(few, rule)
        assert answer.__name__ == rule
    answer = few.index((2, 3), 0)
    assert isinstance(answer, sr.Unknown)
    assert answer.reason == "index is not checked against few yet"
    assert answer.likely is None and answer.cases is None and answer.doubts == () and answer.partial is None
    assert few.result_type("int8", "int16") == sr.Unknown("result_type is not checked against few yet")


def test_the_plain_rules_answer_under_any_profile() -> None:
    few = Dialect(copy("few"), PLAIN)
    assert few.normalize_axis(-1, 3) == 2
    assert few.normalize_axes((0, -1), 3) == (0, 2)
    assert few.reduce_shape_names() == sr.reduce_shape_names()
    assert few.repairs("broadcast", [(2,), (3,)]) == sr.repairs("broadcast", [(2,), (3,)])


def test_a_profile_must_hold_the_plain_rules() -> None:
    with pytest.raises(ValueError, match="normalize_axis, reduce_shape_names return a value"):
        Dialect(copy("few"), RULES - {"normalize_axis", "reduce_shape_names"})


def test_a_profile_holds_only_rules() -> None:
    with pytest.raises(ValueError, match="few: no rule named fmt, shape"):
        Dialect(copy("few"), RULES | {"shape", "fmt"})


# --- the exceptions' names ------------------------------------------------------------


def spied(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The rule names the relabelling is given, with each `Refused` marked as relabelled."""
    seen: list[str] = []

    def relabel(answer: sr.Outcome[Any], library: Library, rule: str) -> sr.Outcome[Any]:
        assert library.name == "copy"
        seen.append(rule)
        if isinstance(answer, sr.Refused):
            return sr.Refused(dataclasses.replace(answer.refusal, raises="Relabelled"))
        return answer

    monkeypatch.setattr(_dialect, "_RELABEL", relabel)
    return seen


def test_each_refusal_is_relabelled_under_its_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = spied(monkeypatch)
    rules = Dialect(copy(), RULES)
    refused = rules.matmul((2, 3), (4, 5))
    assert isinstance(refused, sr.Refused) and refused.refusal.raises == "Relabelled"
    assert isinstance(rules.broadcast(("n",), (3,)), sr.Unknown)
    assert seen == ["matmul", "broadcast"]


def test_a_reduction_is_relabelled_under_its_own_name(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = spied(monkeypatch)
    rules = Dialect(copy(), RULES)
    rules.reduce_shape("sum", (2, 3), 5)
    rules.reduce_shape(name="amax", shape=(0,), axis=0)
    rules.reduce((2, 3), 5)
    assert seen == ["reduce_shape:sum", "reduce_shape:amax", "reduce"]


def test_a_known_answer_and_a_plain_value_are_not_relabelled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a `Refused` or an `Unknown` names an exception; a plain rule's `Refused` is relabelled too."""
    seen = spied(monkeypatch)
    rules = Dialect(copy(), RULES)
    assert rules.matmul((2, 3), (3, 4)) == sr.Known(sr.shape(2, 4))
    assert rules.normalize_axis(0, 2) == 0
    assert rules.normalize_axes((0, 1), 2) == (0, 1)
    assert rules.reduce_shape_names() == sr.reduce_shape_names()
    assert rules.repairs("broadcast", [(2,), (3,)]) == sr.repairs("broadcast", [(2,), (3,)])
    assert seen == []
    refused = rules.normalize_axis(5, 2)
    assert isinstance(refused, sr.Refused) and refused.refusal.raises == "Relabelled"
    assert seen == ["normalize_axis"]


def test_a_refusal_names_the_exception_its_library_raises() -> None:
    """Under a profile with torch's exceptions, a refusal names torch's; the module's stay NumPy's."""
    rules = Dialect(copy("torch-raises", raises=raises.TORCH), RULES)
    repeated = rules.reduce_shape("sum", (2, 3), (0, 0))
    assert isinstance(repeated, sr.Refused) and repeated.refusal.kind == "axis-repeated"
    assert repeated.refusal.raises == "RuntimeError"
    out_of_range = rules.arg_reduce((2, 3), 5)
    assert isinstance(out_of_range, sr.Refused) and out_of_range.refusal.raises == "IndexError"
    product = rules.matmul((2, 3), (4, 5))
    assert isinstance(product, sr.Refused) and product.refusal.raises == "RuntimeError"
    axis = rules.normalize_axis(5, 2)
    assert isinstance(axis, sr.Refused) and axis.refusal.raises == "Exception"
    module = sr.reduce_shape("sum", (2, 3), (0, 0))
    assert isinstance(module, sr.Refused) and module.refusal.raises == "ValueError"


def test_the_likely_refusal_and_its_doubt_name_the_library_exception() -> None:
    rules = Dialect(copy("torch-raises", raises=raises.TORCH), RULES)
    answer = rules.broadcast(("n",), ("n+1",))
    assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused)
    assert answer.likely.refusal.raises == "RuntimeError"
    (doubt,) = answer.doubts
    assert isinstance(doubt.likely, sr.Refused) and doubt.likely.refusal.raises == "RuntimeError"
    module = sr.broadcast(("n",), ("n+1",))
    assert isinstance(module, sr.Unknown) and isinstance(module.likely, sr.Refused)
    assert module.likely.refusal.raises == "ValueError"


def test_the_cases_name_the_library_exception() -> None:
    """The cases of an `Unknown`, written after the call, name the library's exception too."""
    rules = Dialect(copy("torch-raises", raises=raises.TORCH), RULES)
    answer = rules.broadcast(("n",), (3,))
    assert isinstance(answer, sr.Unknown)
    token = _context.LIBRARY.set(cast(Library, Unreadable()))
    try:
        written = str(answer.cases)
    finally:
        _context.LIBRARY.reset(token)
    assert "RuntimeError" in written and "ValueError" not in written
    assert "ValueError" in str(cast(sr.Unknown[Any], sr.broadcast(("n",), (3,))).cases)


# --- element types ---------------------------------------------------------------------


def fewer_types() -> Library:
    """NumPy's profile whose tables hold `negative`, `add`, `sum` and `matmul` alone."""
    held = NUMPY.types
    fields = {field.name: getattr(held, field.name) for field in dataclasses.fields(ElementTypes) if field.init}
    fields |= {
        "unary": {"negative": held.unary["negative"]},
        "binary": {"add": held.binary["add"]},
        "reductions": {"sum": held.reductions["sum"]},
        "methods": {"add": held.methods["add"]},
        "products": {"matmul": held.products["matmul"]},
    }
    return copy("fewer", types=ElementTypes(**fields))


NUMTYS_NAMES = (
    "DTYPE_INFO",
    "DTYPES",
    "NAME_OF_KIND_SIZE",
    "WEAK_DEFAULT",
    "canonical",
    "kind_bits_name",
    "promote",
    "promote_all",
    "promote_weak",
)


def test_the_element_types_are_the_librarys() -> None:
    """`dtypes` holds the library's types under numty's names, and nothing else."""
    numpy = sr.library("numpy").dtypes
    assert numpy.DTYPE_INFO == sr.dtypes.DTYPE_INFO and numpy.DTYPES == sr.dtypes.DTYPES
    assert numpy.WEAK_DEFAULT == sr.dtypes.WEAK_DEFAULT
    assert numpy.NAME_OF_KIND_SIZE == sr.dtypes.NAME_OF_KIND_SIZE
    for a in sr.dtypes.DTYPES:
        assert numpy.canonical(a) == sr.dtypes.canonical(a)
        assert numpy.promote_weak(int, a) == sr.dtypes.promote_weak(int, a)
        for b in sr.dtypes.DTYPES:
            assert numpy.promote(a, b) == sr.dtypes.promote(a, b)
    assert numpy.promote_all(["int8", "uint8", "float16"]) == sr.dtypes.promote_all(["int8", "uint8", "float16"])
    assert numpy.kind_bits_name("f", 32) == "float32"
    assert {name for name in dir(numpy) if not name.startswith("_")} == set(NUMTYS_NAMES)
    library = fewer_types()
    assert Dialect(library, RULES).dtypes.promote == library.dtypes.promote


@pytest.mark.parametrize(
    "write",
    [
        lambda d: setattr(d, "promote", lambda a, b: "float64"),
        lambda d: setattr(d, "pairs", {}),
        lambda d: delattr(d, "DTYPES"),
        lambda d: d.DTYPE_INFO.__setitem__("int8", ("f", 8)),
        lambda d: d.WEAK_DEFAULT.__setitem__(int, "int8"),
        lambda d: d.NAME_OF_KIND_SIZE.__setitem__(("f", 4), "float64"),
    ],
    ids=["method", "new-attribute", "delete", "DTYPE_INFO", "WEAK_DEFAULT", "NAME_OF_KIND_SIZE"],
)
def test_the_element_types_cannot_be_changed(write: Callable[[Any], object]) -> None:
    """The rules read the same tables, so a write through `dtypes` would change every answer in the process."""
    before = sr.result_type("int8", "int8"), sr.library("numpy").result_type(1, "int8")
    with pytest.raises((AttributeError, TypeError)):
        write(sr.library("numpy").dtypes)
    assert (sr.result_type("int8", "int8"), sr.library("numpy").result_type(1, "int8")) == before


def test_the_dtypes_functions_answer_for_the_library() -> None:
    rules = Dialect(fewer_types(), RULES)
    assert set(rules.ufunc_names()) <= {"negative", "add"} < set(sr.dtypes.ufunc_names())
    assert rules.reduction_names() == ("sum",) != sr.dtypes.reduction_names()
    assert rules.product_names() == ("matmul",) != sr.dtypes.product_names()
    assert rules.ufunc_arity("sin") is None and sr.dtypes.ufunc_arity("sin") == (1, 1)
    assert rules.ufunc_method_dtype("add", "int8") == sr.dtypes.ufunc_method_dtype("add", "int8")
    assert not isinstance(rules.ufunc_method_dtype("multiply", "int8"), sr.Known)
    assert isinstance(sr.dtypes.ufunc_method_dtype("multiply", "int8"), sr.Known)


# --- choosing a library -------------------------------------------------------------


def test_a_library_not_answered_for() -> None:
    known = "'array-api-strict', 'jax', 'mlx', 'numpy', 'torch'"
    with pytest.raises(ValueError, match=f"do not answer for 'cupy'; they answer for {known}"):
        sr.library("cupy")


def test_torch_takes_no_setting() -> None:
    assert sr.library("torch") is sr.library("torch") and sr.library("torch").name == "torch"
    with pytest.raises(TypeError, match=r"library\('torch'\) does not take the settings given: x64"):
        sr.library("torch", x64=False)


def test_mlx_takes_no_setting() -> None:
    assert sr.library("mlx") is sr.library("mlx") and sr.library("mlx").name == "mlx"
    with pytest.raises(TypeError, match=r"library\('mlx'\) does not take the settings given: x64"):
        sr.library("mlx", x64=False)


def test_array_api_strict_takes_no_setting() -> None:
    strict = sr.library("array-api-strict")
    assert strict is sr.library("array-api-strict") and strict.name == "array-api-strict"
    with pytest.raises(TypeError, match=r"library\('array-api-strict'\) does not take the settings given: api_version"):
        sr.library("array-api-strict", api_version="2024.12")


def test_numpy_takes_no_setting() -> None:
    with pytest.raises(TypeError, match=r"library\('numpy'\) does not take the settings given: x64"):
        sr.library("numpy", x64=False)


def test_a_library_is_added_with_its_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """A library's profile plugs in by name, made from its settings."""
    made: dict[bool, Dialect] = {}

    def make(*, x64: bool = False) -> Dialect:
        if x64 not in made:
            held = RULES - {"index"} if x64 else RULES
            made[x64] = Dialect(copy("wide" if x64 else "narrow"), held)
        return made[x64]

    monkeypatch.setitem(_dialect._PROFILES, "test", make)
    narrow, wide = sr.library("test"), sr.library("test", x64=True)
    assert (narrow.name, wide.name) == ("narrow", "wide")
    assert sr.library("test", x64=False) is narrow
    assert isinstance(wide.index((2,), 0), sr.Unknown) and isinstance(narrow.index((2,), 0), sr.Known)
    with pytest.raises(TypeError, match="does not take the settings given: bits"):
        sr.library("test", bits=64)
    with pytest.raises(ValueError, match="they answer for 'array-api-strict', 'jax', 'mlx', 'numpy', 'test', 'torch'"):
        sr.library("cupy")


# --- limits (#126) -------------------------------------------------------------------


def test_by_default_a_result_past_numpys_limits_is_answered() -> None:
    for rules in (sr, sr.library("numpy")):
        assert rules.expand_dims((1,) * 64, 0) == sr.Known((1,) * 65)
        assert rules.index((1,) * 64, None) == sr.Known((1,) * 65)
        assert rules.broadcast((2**62,), (2**62, 1)) == sr.Known((2**62, 2**62))


def test_too_many_axes_is_refused_with_max_axes() -> None:
    rules = sr.library("numpy", max_axes=64)
    assert rules.max_axes == 64 and rules.max_size is None
    for answer, named in (
        (rules.expand_dims((1,) * 64, 0), "ValueError"),
        (rules.reshape((1,), (1,) * 65), "ValueError"),
        (rules.broadcast((1,) * 65, (1,)), "ValueError"),
        (rules.tensordot((1,) * 40, (1,) * 40, 0), "ValueError"),
        (rules.index((1,) * 64, None), "IndexError"),
        (rules.stack([(1,) * 64, (1,) * 64]), "IndexError"),
    ):
        assert isinstance(answer, sr.Refused), answer
        assert (answer.refusal.kind, answer.refusal.raises) == ("too-many-axes", named)
    assert "maximum supported dimension" in str(rules.expand_dims((1,) * 64, 0).refusal)  # type: ignore[union-attr]
    # At the limit, below it, and where the rule refuses or does not know, the answer is the rule's.
    assert rules.expand_dims((1,) * 63, 0) == sr.Known((1,) * 64)
    assert rules.expand_dims((2, 3), 5).refusal.kind == "axis-out-of-range"  # type: ignore[union-attr]
    assert isinstance(rules.broadcast(("n",) * 65, ("m",)), sr.Unknown)
    # A run of axes counts as none: the axes beside it are counted.
    assert rules.expand_dims(("*B", *(1,) * 64), 0).refusal.kind == "too-many-axes"  # type: ignore[union-attr]
    assert isinstance(rules.expand_dims(("*B", *(1,) * 63), 0), sr.Known)
    # Values that are not shapes are not held to it.
    assert rules.result_type("int8", "int16") == sr.Known("int16")
    assert rules.normalize_axis(70, 80) == 70


def test_a_size_past_max_size_is_refused() -> None:
    rules = sr.library("numpy", max_size=2**63 - 1)
    for answer in (
        rules.broadcast((2**62,), (2**62, 1)),
        rules.broadcast((2**62,), (2, 1)),
        rules.broadcast_to((1,), (2**62, 2**62)),
    ):
        assert isinstance(answer, sr.Refused), answer
        assert (answer.refusal.kind, answer.refusal.raises) == ("size-too-large", "ValueError")
    assert rules.broadcast((2**63 - 1,), (1,)) == sr.Known((2**63 - 1,))
    capped = sr.library("numpy", max_size=100)
    for answer in (
        capped.broadcast((101,), (1,)),
        capped.broadcast_pair(101, 1),
        capped.slice_length(101, slice(None)),
    ):
        assert isinstance(answer, sr.Refused), answer
        assert (answer.refusal.kind, answer.refusal.raises) == ("size-too-large", "ValueError")
    assert capped.slice_length(101, slice(1, None)) == sr.Known(100)
    # A size that is a name may be 0 or 1: the rest are held to it alone.
    assert rules.broadcast((2**62,), ("n", 1)) == sr.Known((sr.dim("n"), 2**62))
    assert rules.broadcast((2**61, 2), ("n", 1, 1)) == sr.Known((sr.dim("n"), 2**61, 2))
    assert rules.broadcast((2**62, 4), ("n", 1, 1)).refusal.kind == "size-too-large"  # type: ignore[union-attr]
    small = sr.library("numpy", max_size=10)
    assert small.matmul((3, 4), (4, 2)) == sr.Known((3, 2))
    assert small.matmul((3, 4), (4, 4)).refusal.kind == "size-too-large"  # type: ignore[union-attr]
    assert small.reshape((11,), (-1,)).refusal.kind == "size-too-large"  # type: ignore[union-attr]


def test_a_result_with_no_element_is_held_to_max_size() -> None:
    # Issue #147: NumPy multiplies the sizes other than 0, and refuses where that passes intp.
    strict = sr.library("numpy", max_axes=64, max_size=2**63 - 1)
    for answer, made in (
        (strict.broadcast((1, 2**62, 0), (4, 1, 1)), lambda: np.broadcast_shapes((1, 2**62, 0), (4, 1, 1))),
        (strict.reshape((0,), (0, 2**62, 4)), lambda: np.empty(0, np.int8).reshape(0, 2**62, 4)),
        (strict.like((), (0, 2**62, 4)), lambda: np.zeros_like(np.empty((), np.int8), shape=(0, 2**62, 4))),
        (strict.broadcast_to((1,), (0, 2**62, 4)), lambda: np.broadcast_to(np.zeros(1, np.int8), (0, 2**62, 4))),
    ):
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "size-too-large", answer
        with pytest.raises(ValueError):
            made()
    assert strict.like((), (0, 2**62)) == sr.Known((0, 2**62))
    assert np.empty((0, 2**62), np.int8).shape == (0, 2**62)


def test_a_size_that_is_a_formula_is_held_by_its_least_value() -> None:
    # Issue #147: `n + 11` is at least 11 at every `n`; `n` may be 0 or 1, and so may an element count with it.
    tiny = sr.library("numpy", max_axes=3, max_size=10)
    for answer in (
        tiny.like((), ("n+11",)),
        tiny.like((), (0, "n+3", 4)),
        tiny.slice_length("n+11", slice(None)),
        tiny.like((), ("n",), facts=sr.Facts().at_least("n", 11)),
    ):
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "size-too-large", answer
    assert tiny.like((), ("n", 10)) == sr.Known((sr.dim("n"), 10))
    assert tiny.like((), (0, "n+2", 4)) == sr.Known((0, sr.dim("n+2"), 4))


def test_repairs_keep_the_limits() -> None:
    # Issue #147: a repair is a call the same `Dialect` proves, held to its limits.
    one = sr.library("numpy", max_axes=1)
    assert sr.repairs(sr.broadcast, [(3, 1), (2,)])[0].edits == ()
    assert one.broadcast((3, 1), (2,)).refusal.kind == "too-many-axes"  # type: ignore[union-attr]
    assert one.repairs(one.broadcast, [(3, 1), (2,)]) == ()
    strict64 = sr.library("numpy", max_axes=64)
    found = strict64.repairs(strict64.broadcast, [(1,) * 30 + (3,), (2,)])
    assert found and all(len(repair.result) <= 32 for repair in found)
    assert all(isinstance(strict64.broadcast(*repair.operands), sr.Known) for repair in found)
    # NumPy's `broadcast_shapes` takes 32 axes an operand: a repair whose operand has more is not one it proves.
    wide = [(1,) * 32 + (3,), (2,)]
    every, kept = sr.repairs(sr.broadcast, wide), strict64.repairs(strict64.broadcast, wide)
    assert kept and len(kept) < len(every)
    assert set(kept) == {repair for repair in every if max(len(shape) for shape in repair.operands) <= 32}
    small = sr.library("numpy", max_size=5)
    every, kept = sr.repairs("matmul", [(3, 2), (3, 2)]), small.repairs("matmul", [(3, 2), (3, 2)])
    assert kept and len(kept) < len(every)
    assert all(math.prod(repair.result) <= 5 for repair in kept)
    assert set(kept) == {repair for repair in every if math.prod(repair.result) <= 5}


_WIDE = (1,) * 33
"""An operand of 33 axes: past the 32 that NumPy's `dot`, `inner`, `broadcast_shapes` and `broadcast_arrays` take."""


@pytest.mark.parametrize(("rule", "operands", "numpy_call", "refused"), [
    ("dot", [_WIDE, (1,)], np.dot, True),
    ("dot", [(1,), _WIDE], np.dot, True),
    ("dot", [_WIDE, (1, 1)], np.dot, True),
    # An operand with no axes multiplies, and sizes that differ are refused first.
    ("dot", [_WIDE, ()], np.dot, False),
    ("dot", [_WIDE, (2,)], np.dot, False),
    # The result may have more than 32 axes.
    ("dot", [(1,) * 20, (1,) * 20], np.dot, False),
    ("inner", [_WIDE, (1,)], np.inner, True),
    ("inner", [(), _WIDE], np.inner, False),
    ("broadcast", [_WIDE, ()], lambda *s: np.broadcast_shapes(*s), True),
    ("broadcast", [_WIDE], lambda *s: np.broadcast_shapes(*s), True),
    # The ranks are counted before the sizes are compared.
    ("broadcast", [(1,) * 31 + (3, 2), (3,)], lambda *s: np.broadcast_shapes(*s), True),
    ("broadcast", [(1,) * 32, (1,) * 32], lambda *s: np.broadcast_shapes(*s), False),
    ("broadcast_arrays", [_WIDE, ()], lambda *s: np.broadcast_arrays(*(np.zeros(x) for x in s)), True),
    # The functions that broadcast through `broadcast` take 64 axes, as `matmul` does.
    ("where", [_WIDE, (), ()], lambda *s: np.where(*(np.zeros(x) for x in s)), False),
    ("clip", [_WIDE, (), None], lambda a, b, c: np.clip(np.zeros(a), np.zeros(b), None), False),
    ("matmul", [_WIDE, (1,)], np.matmul, False),
])
def test_numpy_takes_32_axes_an_operand_of_some_functions(
    rule: str, operands: list[Any], numpy_call: Callable[..., Any], refused: bool
) -> None:
    # Issue #163: held with the limits, as the 64 axes of a result are; the module's rules answer as they prove.
    strict = sr.library("numpy", max_axes=64)
    answer = getattr(strict, rule)(*operands)
    plain = getattr(sr, rule)(*operands)
    arrays = [x if x is None or rule in ("broadcast", "broadcast_arrays", "where", "clip") else np.zeros(x)
              for x in operands]
    try:
        numpy_call(*arrays)
    except (RuntimeError, ValueError) as error:
        raised: Exception | None = error
    else:
        raised = None
    if refused:
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "too-many-axes", answer
        assert answer.refusal.raises == "RuntimeError" and isinstance(raised, RuntimeError), raised
        assert "32 dimensions" in str(raised)
        assert not isinstance(plain, sr.Refused) or plain.refusal.kind != "too-many-axes"
    else:
        assert answer == plain, answer
        assert not isinstance(raised, RuntimeError), raised
    # Not measured under torch and JAX: none.
    assert getattr(sr.library("torch", max_axes=64), rule)(*operands) == getattr(sr.library("torch"), rule)(*operands)


def test_the_operand_limit_is_held_with_a_limit_on_axes() -> None:
    assert sr.library("numpy", max_size=2**63 - 1).dot(_WIDE, (1,)) == sr.dot(_WIDE, (1,))
    # A result past the limit on a result is refused for that first, as NumPy makes the result first.
    answer = sr.library("numpy", max_axes=64).dot((1,) * 40, (1,) * 40)
    assert isinstance(answer, sr.Refused) and answer.refusal.raises == "ValueError"
    with pytest.raises(ValueError, match="too many dimensions"):
        np.dot(np.zeros((1,) * 40), np.zeros((1,) * 40))
    # A run of axes counts as none.
    assert isinstance(sr.library("numpy", max_axes=64).broadcast(("*B",) + (1,) * 32, ()), sr.Known)


def test_the_limits_hold_under_every_library() -> None:
    limited = [sr.library("jax", max_axes=64), sr.library("jax", x64=True, max_axes=64)]
    limited.append(sr.library("torch", max_axes=64))
    for rules in limited:
        answer = rules.expand_dims((1,) * 64, 0)
        # Not measured of torch or JAX: the class every one they raise derives from.
        assert isinstance(answer, sr.Refused) and answer.refusal.kind == "too-many-axes", answer
        assert answer.refusal.raises == "Exception"
        assert rules.expand_dims((1,) * 63, 0) == sr.Known((1,) * 64)
    # A bug's guard still answers first.
    assert isinstance(sr.library("jax", max_axes=0).repeat((2,), [3, -1], 0), sr.Unknown)


def test_the_limits_are_settings_of_each_library() -> None:
    for name in ("numpy", "jax", "torch"):
        assert sr.library(name, max_axes=None, max_size=None) is sr.library(name)
        limited = sr.library(name, max_axes=64, max_size=2**63 - 1)
        assert limited is sr.library(name, max_size=2**63 - 1, max_axes=64)
        assert limited is not sr.library(name) and limited is not sr.library(name, max_axes=64)
        assert repr(limited) == f"shaperules.library({name!r}, max_axes=64, max_size={2**63 - 1})"
        assert pickle.loads(pickle.dumps(limited)) is limited
        with pytest.raises(TypeError, match="max_axes is an integer or None, not True"):
            sr.library(name, max_axes=True)
        with pytest.raises(TypeError, match="max_size is an integer or None, not 1.5"):
            sr.library(name, max_size=1.5)
        with pytest.raises(TypeError, match="max_axes is an integer or None, not '64'"):
            sr.library(name, max_axes="64")
        with pytest.raises(ValueError, match="max_size cannot be negative: -1"):
            sr.library(name, max_size=-1)
    wide = sr.library("jax", x64=True, max_axes=3)
    assert repr(wide) == "shaperules.library('jax', max_axes=3, x64=True)"
    assert pickle.loads(pickle.dumps(wide)) is wide and wide is not sr.library("jax", max_axes=3)
    assert sr.library("numpy", max_axes=np.int64(3)) is sr.library("numpy", max_axes=3)


def test_every_rule_that_answers_a_shape_or_a_size_is_held_to_the_limits() -> None:
    """A new rule is classed here: its `Known` is a shape or a size, held to the limits, or another value."""
    other = {
        "can_cast", "product_dtype", "reduce_dtype", "result_type", "ufunc_dtype", "ufunc_dtypes",
        "ufunc_method_dtype", "function_shape",
    }
    assert _dialect.SHAPED | _dialect.SIZED | other | PLAIN == RULES
    assert not _dialect.SHAPED & _dialect.SIZED


# --- sizes that may be negative (#126) --------------------------------------------------


def test_a_count_that_may_be_negative_on_an_empty_axis() -> None:
    """torch and JAX refuse a negative count given alone even on an empty axis: one that may be is Unknown there."""
    k = sr.dims.sub(sr.sym("k"), 1)
    assert sr.library("numpy").repeat((0,), "k-1", 0) == sr.Known((0,))
    assert sr.library("numpy").repeat((0, 3), k) == sr.Known((0,))
    for rules in (sr.library("torch"), sr.library("jax"), sr.library("jax", x64=True)):
        for answer in (rules.repeat((0,), "k-1", 0), rules.repeat((0, 3), k), rules.repeat((2, 0), k, 1)):
            assert isinstance(answer, sr.Unknown) and "may be negative" in answer.reason, (rules, answer)
            assert isinstance(answer.likely, sr.Known)
        assert rules.repeat((0,), "k", 0) == sr.Known((0,))
        assert rules.repeat((0,), "k-1", 0, facts=sr.Facts().at_least("k", 1)) == sr.Known((0,))
    # torch reads the count of an array with no axes before refusing the axis.
    answer = sr.library("torch").repeat((), "a-4", 0)
    assert isinstance(answer, sr.Unknown) and "may be negative" in answer.reason, answer
    assert isinstance(answer.likely, sr.Refused) and answer.likely.refusal.raises == "IndexError"
    assert sr.library("torch").repeat((), "a", 0).refusal.raises == "IndexError"  # type: ignore[union-attr]


# --- types -----------------------------------------------------------------------------


def test_mypy_keeps_each_rules_signature(tmp_path: Path) -> None:
    """mypy reads each of the dialect's rules as the module's, and checks calls against it.

    Each rule of the dialect and of the module is assigned to the other,
    which mypy allows only where the parameters, their names and the
    return types agree. The revealed type shows the dialect's is no
    signature that takes anything. Skipped where mypy is not installed, as
    in the test of the built wheel.
    """
    mypy_api = pytest.importorskip("mypy.api")
    lines = ["import shaperules as sr", "rules = sr.library('numpy')"]
    for rule in sorted(RULES):
        lines += [
            f"def same_{rule}() -> None:",
            f"    module = sr.{'dtypes.' if rule in DTYPES_RULES else ''}{rule}",
            f"    dialect = rules.{rule}",
            "    module = dialect",
            "    dialect = module",
            f"reveal_type(rules.{rule})",
        ]
    checked = """
        from typing import assert_type

        assert_type(rules.matmul((2, 3), (3, 4)), sr.Outcome[sr.Shape])
        assert_type(rules.normalize_axis(0, 2), int | sr.Refused)
        assert_type(rules.reduce_shape_names(), tuple[str, ...])
        assert_type(rules.held, frozenset[str])
        rules.matmul((2, 3))
        rules.reduce((2, 3), axs=0)
        rules.nothing
    """
    source = "\n".join(lines) + "\n" + textwrap.dedent(checked)
    out, _, _ = mypy_api.run(
        ["--strict", "--no-incremental", "--cache-dir", str(tmp_path), "--config-file", "", "-c", source]
    )
    revealed = [line.split("Revealed type is ", 1)[1] for line in out.splitlines() if "Revealed type is" in line]
    assert len(revealed) == len(RULES), out
    for rule, shown in zip(sorted(RULES), revealed, strict=True):
        assert shown.startswith('"def (') and not shown.startswith('"def (*Any, **Any)'), f"{rule}: {shown}"
    errors = [line for line in out.splitlines() if ": error:" in line]
    assert len(errors) == 3, out
    assert "Too few arguments" in errors[0]
    assert 'Unexpected keyword argument "axs"' in errors[1]
    assert '"Dialect" has no attribute "nothing"' in errors[2]
