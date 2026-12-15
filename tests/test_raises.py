"""The exceptions each library raises, and the relabelling of an answer's refusals by them.

The maps are generated from `tools/comparison.json`; `tools/check_raises.py`
checks them against torch and JAX themselves. Here: the file is what the
generator writes, each entry names a rule, a kind and a class that exist,
and `relabel` renames every refusal in an answer, the cases included,
without writing the cases and without reading the library while they are
written. Under NumPy it changes nothing.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import shaperules as sr
from shaperules import _dialect, _raises
from shaperules._libraries import NUMPY, raises
from shaperules._raises import UNMEASURED, relabel
from shaperules.cases import Case, Cases, Split

from .test_library import written_unreadable

ROOT = Path(__file__).resolve().parent.parent


def load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


generate = load("generate_raises")
MAPS = {"torch": raises.TORCH, "jax64": raises.JAX64, "jax32": raises.JAX32}
TORCH = dataclasses.replace(NUMPY, raises=raises.TORCH)


# --- the maps -------------------------------------------------------------


def test_the_maps_are_generated_from_the_comparison() -> None:
    data = json.loads(generate.COMPARISON.read_text())
    assert generate.TARGET.read_text() == generate.render(data), (
        "src/shaperules/_libraries/raises.py differs from tools/comparison.json: run tools/generate_raises.py"
    )


@pytest.mark.parametrize(("names", "base"), [
    (["ValueError"], "ValueError"),
    (["AxisError"], "AxisError"),
    (["AxisError", "ValueError"], "ValueError"),
    (["AxisError", "IndexError"], "IndexError"),
    (["NotImplementedError", "RuntimeError"], "RuntimeError"),
    (["IndexError", "RuntimeError"], "Exception"),
    (["TypeError", "ZeroDivisionError"], "Exception"),
    (["IndexError", "TypeError", "ValueError"], "Exception"),
    (["MLIRError"], "MLIRError"),
    (["MLIRError", "ValueError"], "Exception"),
])
def test_the_narrowest_common_base(names: list[str], base: str) -> None:
    assert generate.common_base(names) == base
    assert generate.common_base(names[::-1]) == base


def test_a_class_not_known_stops_the_generator() -> None:
    with pytest.raises(SystemExit, match="OWN_CLASSES"):
        generate.ancestry("XlaRuntimeError")


def listed_kinds() -> set[str]:
    page = (ROOT / "docs" / "reference" / "refusals.md").read_text()
    return set(re.findall(r"^\| `([a-z0-9-]+)` \|", page, re.MULTILINE))


@pytest.mark.parametrize("library", [*MAPS, "array-api-strict"])
def test_each_entry_names_a_rule_a_kind_and_a_class(library: str) -> None:
    rules = set(sr.__all__) | _dialect.RULES | {f"reduce_shape:{name}" for name in sr.reduce_shape_names()}
    kinds = listed_kinds()
    for (rule, kind), name in {**MAPS, "array-api-strict": raises.ARRAY_API_STRICT}[library].items():
        assert rule in rules, rule
        assert kind in kinds, kind
        assert name == raises.AS_MEASURED or generate.ancestry(name)[-1] == "Exception"


@pytest.mark.parametrize("library", MAPS)
def test_no_library_raises_axis_error(library: str) -> None:
    assert "AxisError" not in MAPS[library].values()


def test_array_api_strict_raises_numpys_axis_error() -> None:
    # It runs NumPy underneath, and an axis out of range goes through to NumPy, which raises its own class.
    assert raises.ARRAY_API_STRICT["concatenate", "axis-out-of-range"] == "AxisError"
    assert raises.ARRAY_API_STRICT["index", "index-every-axis"] == "IndexError"
    assert raises.ARRAY_API_STRICT["vecdot", "vecdot-scalar"] == "IndexError"
    assert raises.ARRAY_API_STRICT["result_type", "numbers-alone"] == "ValueError"
    assert raises.ARRAY_API_STRICT["result_type", "no-promotion"] == "TypeError"


def test_the_maps_hold_what_was_measured() -> None:
    # The design's examples: torch's RuntimeError for NumPy's ValueError, an axis out of
    # range raising different classes from one function to the next, JAX's TypeError when tracing.
    assert raises.TORCH["broadcast", "broadcast"] == "RuntimeError"
    assert raises.TORCH["concatenate", "axis-out-of-range"] == "IndexError"
    assert raises.TORCH["reduce_shape:sum", "axis-out-of-range"] == "IndexError"
    assert raises.TORCH["reduce_shape:quantile", "axis-out-of-range"] == "Exception"
    assert raises.TORCH["pad", "pad-width"] == "RuntimeError"
    assert raises.JAX64["swapaxes", "axis-out-of-range"] == "IndexError"
    assert raises.JAX64["reduce_shape:sum", "axis-out-of-range"] == "ValueError"
    assert raises.JAX64["reshape", "reshape-two-unknowns"] == "TypeError"
    assert raises.JAX64["tile", "negative-size"] == "MLIRError"


def test_a_profile_holds_its_map_read_only() -> None:
    held = TORCH.raises
    assert held == raises.TORCH
    with pytest.raises(TypeError):
        held["broadcast", "broadcast"] = "ValueError"  # type: ignore[index]
    assert NUMPY.raises is None


# --- relabelling ----------------------------------------------------------


def test_a_refusal_names_the_library_class_and_keeps_the_rest() -> None:
    answer = sr.broadcast((2,), (3,))
    assert isinstance(answer, sr.Refused)
    got = relabel(answer, TORCH, "broadcast")
    assert got == sr.Refused(dataclasses.replace(answer.refusal, raises="RuntimeError"))


def test_a_reduction_is_keyed_by_its_name() -> None:
    answer = sr.reduce_shape("sum", (2, 3), (0, 0))
    assert isinstance(answer, sr.Refused) and answer.refusal.kind == "axis-repeated"
    got = relabel(answer, TORCH, "reduce_shape:sum")
    assert isinstance(got, sr.Refused) and got.refusal.raises == "RuntimeError"
    # The bare name is in no map: the facade must build the key from the reduction's name.
    bare = relabel(answer, TORCH, "reduce_shape")
    assert isinstance(bare, sr.Refused) and bare.refusal.raises == UNMEASURED
    assert all(rule != "reduce_shape" for library in MAPS.values() for rule, _ in library)


def test_the_golden_key_of_a_reduction() -> None:
    assert key("reduce_shape('sum', (2, 3), 0)") == "reduce_shape:sum"
    assert key("reduce((2, 3), 0, False)") == "reduce"
    assert key("arg_reduce((2, 3), 0, False)") == "arg_reduce"


@pytest.mark.parametrize(("call", "rule", "torch", "jax"), [
    (lambda: sr.arg_reduce((0,), 0), "arg_reduce", "IndexError", "ValueError"),
    (lambda: sr.arg_reduce((2, 3), (0, 1)), "arg_reduce", "TypeError", "TypeError"),
    (lambda: sr.arg_reduce((2, 3), 5), "arg_reduce", "IndexError", "IndexError"),
    (lambda: sr.reduce((2, 3), (0, 0)), "reduce", "Exception", "ValueError"),
    (lambda: sr.reduce((0,), 0, needs_elements=True), "reduce", "Exception", "ValueError"),
    (lambda: sr.reduce((2, 3), 5), "reduce", "Exception", "Exception"),
])
def test_arg_reduce_and_reduce_have_entries(call: Any, rule: str, torch: str, jax: str) -> None:
    answer = call()
    assert isinstance(answer, sr.Refused)
    for library, expected in ((TORCH, torch), (dataclasses.replace(NUMPY, raises=raises.JAX64), jax)):
        got = relabel(answer, library, rule)
        assert isinstance(got, sr.Refused) and got.refusal.raises == expected


@pytest.mark.parametrize("library", MAPS)
def test_arg_reduce_and_reduce_stand_for_their_reductions(library: str) -> None:
    raised = json.loads(generate.COMPARISON.read_text())["libraries"][library]["raises"]
    searches = {"argmax", "argmin"}
    others = {name for name in sr.reduce_shape_names() if name not in generate.SEARCHES}
    for rule, members in (("arg_reduce", searches), ("reduce", others)):
        kinds = generate.STANDS_FOR[rule][1]
        for kind in kinds:
            classes = sorted({c for name in members for c in raised.get(f"reduce_shape:{name}|{kind}", [])})
            if classes:
                assert MAPS[library][rule, kind] == generate.common_base(classes)
            else:
                assert (rule, kind) not in MAPS[library]


def test_a_refusal_never_measured_names_any_exception() -> None:
    answer = sr.broadcast((2,), (3,))
    got = relabel(answer, TORCH, "broadcast_pair")
    assert isinstance(got, sr.Refused) and got.refusal.raises == UNMEASURED == "Exception"


def test_the_same_answer_where_nothing_is_renamed() -> None:
    known = sr.broadcast((2,), (2,))
    assert relabel(known, TORCH, "broadcast") is known
    joined = sr.concatenate([(2,), (3,)], axis=1)
    assert isinstance(joined, sr.Refused) and joined.refusal.raises == "AxisError"
    keeps = dataclasses.replace(NUMPY, raises={("concatenate", "axis-out-of-range"): "AxisError"})
    assert relabel(joined, keeps, "concatenate") is joined
    assert relabel(joined, NUMPY, "concatenate") is joined


def test_the_likely_refusal_and_its_doubt() -> None:
    answer = sr.broadcast(("n",), ("n+1",))
    assert isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Refused)
    got = relabel(answer, TORCH, "broadcast")
    assert isinstance(got, sr.Unknown) and isinstance(got.likely, sr.Refused)
    assert got.likely.refusal == dataclasses.replace(answer.likely.refusal, raises="RuntimeError")
    assert got.reason == answer.reason
    (doubt,) = got.doubts
    assert isinstance(doubt.likely, sr.Refused) and doubt.likely.refusal.raises == "RuntimeError"
    assert got.partial is not None and got.partial[0] is doubt


def test_the_cases_are_relabelled_when_first_read() -> None:
    answer = sr.reshape(("n",), (3,))
    assert isinstance(answer, sr.Unknown) and callable(answer._cases)
    got = relabel(answer, TORCH, "reshape")
    assert isinstance(got, sr.Unknown)
    # Neither answer's cases are written by relabelling.
    assert callable(answer._cases) and callable(got._cases)
    cases = got.cases
    assert cases is not None
    (split,) = cases.splits
    refusals = [case.then for case in split.cases if isinstance(case.then, sr.Refused)]
    assert [r.refusal.raises for r in refusals] == ["RuntimeError"]
    # The original keeps NumPy's names.
    assert answer.cases is not None and "raises='ValueError'" in repr(answer.cases)
    assert got.cases is cases


def test_cases_already_written_are_relabelled_too() -> None:
    answer = sr.index(("n",), 2)
    assert isinstance(answer, sr.Unknown) and answer.cases is not None
    got = relabel(answer, TORCH, "index")
    assert isinstance(got, sr.Unknown) and got.cases is not None
    assert "raises='IndexError'" in repr(got.cases)
    assert relabel(answer, dataclasses.replace(NUMPY, raises={}), "index").cases != answer.cases


def test_an_answer_with_no_cases_has_none() -> None:
    answer = sr.broadcast((sr.ANY,), (3,))
    assert isinstance(answer, sr.Unknown) and answer.cases is None
    got = relabel(answer, TORCH, "broadcast")
    assert isinstance(got, sr.Unknown) and got._cases is None and got.cases is None


# --- every answer of the golden capture ---------------------------------


def golden_answers(prefix: str) -> Iterator[tuple[str, sr.Outcome[Any]]]:
    golden = load("golden")
    for group, calls in golden.GROUPS.items():
        if not group.startswith(prefix):
            continue
        for text, make in calls():
            try:
                answer = make()
            except (ValueError, TypeError, IndexError, KeyError):
                continue
            if isinstance(answer, (sr.Known, sr.Refused, sr.Unknown)):
                yield key(text), answer


def key(text: str) -> str:
    """The facade's key for a call as the golden capture writes it: `reduce_shape` by its reduction's name."""
    name = text.split("(")[0]
    found = re.match(r"reduce_shape\('([a-z_]+)'", text)
    return f"reduce_shape:{found.group(1)}" if name == "reduce_shape" and found else name


def renamed(value: Any, library: Any, rule: str) -> Any:
    """`value` with every refusal in it renamed, everything written: what `relabel` must give once read."""
    if isinstance(value, sr.Refused):
        name = library.raises.get((rule, value.refusal.kind), UNMEASURED)
        if name == raises.AS_MEASURED:
            # A refusal the rule gave under NumPy was not read from another library's cell.
            assert not value.refusal.measured
            name = UNMEASURED
        return sr.Refused(dataclasses.replace(value.refusal, raises=name))
    if isinstance(value, sr.Doubt):
        return dataclasses.replace(value, likely=renamed(value.likely, library, rule))
    if type(value) is tuple:
        return tuple(renamed(v, library, rule) for v in value)
    if isinstance(value, Cases):
        return Cases(renamed(value.parts, library, rule))
    if isinstance(value, Split):
        return Split(renamed(value.cases, library, rule))
    if isinstance(value, Case):
        return Case(value.when, renamed(value.then, library, rule))
    return value


def same(got: sr.Outcome[Any], answer: sr.Outcome[Any], library: Any, rule: str) -> None:
    if not isinstance(answer, sr.Unknown):
        assert got == renamed(answer, library, rule)
        return
    assert isinstance(got, sr.Unknown)
    assert (got.reason, got.likely) == (answer.reason, renamed(answer.likely, library, rule))
    assert got.doubts == renamed(answer.doubts, library, rule)
    assert got.partial == renamed(answer.partial, library, rule)
    assert repr(got.cases) == repr(renamed(answer.cases, library, rule))


@pytest.mark.parametrize("prefix", ["symbolic/", "concrete/", "dtypes/"])
def test_every_answer_is_relabelled_whole(prefix: str) -> None:
    found = list(golden_answers(prefix))
    assert found
    relabelled = []
    for rule, answer in found:
        assert relabel(answer, NUMPY, rule) is answer
        pending = isinstance(answer, sr.Unknown) and callable(answer._cases)
        got = relabel(answer, TORCH, rule)
        # Relabelling writes no cases, of the answer or its own.
        assert not pending or (callable(answer._cases) and isinstance(got, sr.Unknown) and callable(got._cases))
        relabelled.append((rule, answer, got, pending))
    # The relabelled cases are written without reading the library.
    written_unreadable([got for _, _, got, pending in relabelled if pending])
    for rule, answer, got, _ in relabelled:
        same(got, answer, TORCH, rule)
    assert any(got != answer for _, answer, got, _ in relabelled), "no refusal was reached"
    if prefix != "dtypes/":
        # A reduction's refusals are relabelled from its own entries, not as a pair never measured.
        reduced = [got for rule, _, got, _ in relabelled
                   if rule.startswith("reduce_shape:") and isinstance(got, sr.Refused)]
        assert reduced and any(got.refusal.raises != UNMEASURED for got in reduced)


def test_the_relabelling_reads_no_library() -> None:
    # `relabel` is given the library; it never reads the one the rules answer for.
    assert "LIBRARY" not in Path(_raises.__file__).read_text()
