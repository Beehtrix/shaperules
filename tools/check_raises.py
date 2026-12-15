"""Check each library's exception map against the library itself.

`src/shaperules/_libraries/raises.py` is generated from `tools/comparison.json`.
This script makes the calls again, on the versions of
`tools/libraries-pinned.txt`, and checks that a refusal relabelled by a
library's map names a class that library raises for that call: the
exception raised is an instance of the class named.

Every call of `tools/compare_libraries.py`'s shape grid that NumPy refuses
is asked of the rules, which refuse it with a kind, and the refusal is
relabelled with the library's map. For a library with a profile, JAX in
either mode, the rules are asked under that profile first, and where they
refuse the call its kind is the one relabelled, as the generator keys the
map (`compare_libraries.own_kind`). Then the library makes the call:

- it raises an instance of the class named: the map holds;
- it raises something else: the map is wrong, and the call is printed;
- for a reduction, the same refusal is relabelled as `arg_reduce`'s or
  `reduce`'s where the map's entry for them was made from it, and checked
  the same way;
- it answers: the library takes a call NumPy refuses, which is a
  difference of shapes, not of exceptions, and is counted apart, as is a
  call the library has no counterpart for, such as a mode of `pad` that
  torch's `F.pad` does not take.

Run it where torch and JAX are installed, as `docs/contributing.md`,
"Compare with torch and JAX", says:

    .libraries/bin/python tools/check_raises.py                  torch and JAX in both modes
    .libraries/bin/python tools/check_raises.py --library torch  one library
    .libraries/bin/python tools/check_raises.py --types-only     the element-type rules alone

The element-type rules are checked apart (`check_types`), cell by cell
of the library's generated tables, `<library>_types.py`. Each cell the
tables refuse is asked of the rule (`ufunc_dtypes`, `ufunc_dtype`,
`reduce_dtype`, `product_dtype`, and `ufunc_method_dtype` by its
`reduce`, `accumulate` and `reduceat`), relabelled, and made again on the
library at each of `CHECK_SHAPES`: the two shapes the tables were made
with and one more. Each refused promotion of two types, and of a type
with a Python number, is asked of `result_type` and checked the same way.
So is each refusal by the value of a Python number: every cell of the
tables by value that is a refusal and not the table's own
(`generate_raises.value_cases`), asked with the value and made again with
it. Each refused cell of an operator's row is asked with `operator=True`
and made with the operator, and an input with no axes, `0d:int64`, is
asked as `ZeroD` and made as an array with no axes; so is each refused
cell of `result_type` of two operands that has one. A call a bug guard of `shaperules._dialect` keeps from the rule is
counted apart and not made.

Each library runs in a process of its own, since JAX's 64-bit mode is
global to a process. The exit status is 1 when any call is wrong.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import warnings
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import compare_libraries as compare  # noqa: E402
import generate_raises  # noqa: E402
import generate_tables  # noqa: E402
import libraries  # noqa: E402
import shaperules as sr  # noqa: E402
from shaperules import _context, _dialect, dtypes  # noqa: E402
from shaperules._libraries import NUMPY, codes, raises  # noqa: E402
from shaperules._raises import relabel  # noqa: E402

MAPS = {
    "torch": raises.TORCH, "jax64": raises.JAX64, "jax32": raises.JAX32, "mlx": raises.MLX,
    "array-api-strict": raises.ARRAY_API_STRICT,
}


def resolve(name: str, error: BaseException) -> bool:
    """Whether `error` is an instance of the class called `name`, by the names of the classes it derives from."""
    return name in {c.__name__ for c in type(error).__mro__}


def standing_for(rule: str, kind: str) -> list[str]:
    """The rules `arg_reduce` and `reduce` whose entry for `kind` this reduction's grid measured."""
    if not rule.startswith(generate_raises.REDUCTION):
        return []
    name = rule.removeprefix(generate_raises.REDUCTION)
    return [derived for derived, (members, kinds) in generate_raises.STANDS_FOR.items()
            if kind in kinds and (name in members if members is not None else name not in generate_raises.SEARCHES)]


CHECK_SHAPES = (*generate_tables.SHAPES, (2,))
"""The shapes each refused cell is made at: those the tables were made with, and one more."""
REDUCTION_SHAPES = ((2,), (3,), (4,))
PYTHON = {"py:int": int, "py:float": float, "py:complex": complex}


def types_profile(name: str) -> Any:
    """The library as the rules answer for it: its element types and its exceptions."""
    # The tables and the map were made with these, and the runtime reads the
    # same numbers back: a copy that drifts makes a measured cell read wrong.
    assert generate_raises.LEFT_FOLD == generate_tables.LEFT_FOLD, (
        "tools/generate_raises.py and tools/generate_tables.py disagree on LEFT_FOLD"
    )
    assert generate_raises.NEEDS_AN_ARRAY == generate_tables.NEEDS_AN_ARRAY, (
        "tools/generate_raises.py and tools/generate_tables.py disagree on NEEDS_AN_ARRAY"
    )
    assert generate_raises.NUMBERS == dtypes._NUMBERS, (
        "tools/generate_raises.py and src/shaperules/dtypes.py disagree on NUMBERS"
    )
    assert generate_raises.BESIDE == dtypes._BESIDE, (
        "tools/generate_raises.py and src/shaperules/dtypes.py disagree on BESIDE"
    )
    return generate_raises.types_profile(name, MAPS[name])


def _refused(answer: Any) -> Any:
    """The refusal of an answer, or of its likely reading where a Python int puts it in doubt."""
    if isinstance(answer, sr.Unknown):
        answer = answer.likely
    return answer if isinstance(answer, sr.Refused) else None


def check_types(name: str) -> dict[str, Any]:
    """The counts for one library's element-type rules, and the calls where the class named is not raised."""
    library = libraries.load(name)
    own = generate_tables.Own(library)
    profile = types_profile(name)
    types = profile.types
    counts: Counter[str] = Counter()
    named: Counter[str] = Counter()
    wrong: list[str] = []

    def check(rules: list[str], question: Any, args: tuple[Any, ...], calls: list[Any], text: str) -> None:
        token = _context.LIBRARY.set(profile)
        try:
            answer = _refused(question(*args))
        finally:
            _context.LIBRARY.reset(token)
        if answer is None:
            counts["the rules do not refuse"] += 1
            wrong.append(f"{text}: the rules do not refuse")
            return
        names = {rule: relabel(answer, profile, rule).refusal.raises for rule in rules}
        for call in calls:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    call()
                except libraries.NoCounterpart:
                    counts["no counterpart"] += 1
                    continue
                except Exception as error:  # noqa: BLE001 - the exception is the answer
                    for rule, class_name in names.items():
                        if resolve(class_name, error):
                            counts[f"{rule}: raises the class named"] += 1
                            named[class_name] += 1
                        else:
                            counts[f"{rule}: raises another class"] += 1
                            wrong.append(f"{text} as {rule}: named {class_name}, raised {type(error).__name__}")
                    continue
            counts["the library answers"] += 1
            wrong.append(f"{text}: the library answers")

    def refused_at(cells: str, position: int, nout: int) -> bool:
        return any(code in codes.REFUSALS for code in cells[position * nout:(position + 1) * nout])

    def rows(names: Any) -> dict[str, Any]:
        return {row: function for n in names for row, function in generate_tables._rows(n, own)}

    width = len(types.inputs)
    as_operand = generate_raises.as_operand

    def asked(keys: tuple[str, ...]) -> tuple[Any, ...]:
        return tuple(PYTHON[k] if k in PYTHON else as_operand(k) for k in keys)

    functions = rows([*types.unary, *types.binary])
    operators = {row: (1, cells) for row, cells in types.operators.items()}
    for table, operator in ((types.unary, False), (types.binary, False), (operators, True)):
        for row, (nout, cells) in table.items():
            arity = 1 if row in types.unary else 2
            rules = ["ufunc_dtypes", "ufunc_dtype"] if nout == 1 else ["ufunc_dtypes"]
            function = generate_tables.operator_of(row) if operator else functions[row]
            question = partial(dtypes.ufunc_dtypes, operator=True) if operator else dtypes.ufunc_dtypes
            for position in range(len(cells) // nout):
                if not refused_at(cells, position, nout):
                    continue
                keys = (types.inputs[position],) if arity == 1 else (
                    types.inputs[position // width], types.inputs[position % width])
                shapes = CHECK_SHAPES if any(k not in PYTHON for k in keys) else CHECK_SHAPES[:1]
                calls = [partial(function, *(generate_tables.operand(k, own, shape) for k in keys))
                         for shape in shapes]
                check(rules, question, (row, *asked(keys)), calls, f"{row}{keys}" + (" as an operator" * operator))
    functions = rows(types.reductions)
    for row, cells in types.reductions.items():
        for position, type_name in enumerate(types.names):
            if cells[position] in codes.REFUSALS:
                calls = [partial(functions[row], library.ones(shape, type_name)) for shape in REDUCTION_SHAPES]
                check(["reduce_dtype"], dtypes.reduce_dtype, (row, type_name), calls, f"{row}({type_name})")
    indices = library.native(generate_tables.np.array([0]))
    for row, cells in types.methods.items():
        for position, type_name in enumerate(types.names):
            if cells[position] not in codes.REFUSALS:
                continue
            calls = []
            for shape in REDUCTION_SHAPES:
                array = library.ones(shape, type_name)
                calls += [partial(library.call(f"{row}.reduce"), array),
                          partial(library.call(f"{row}.accumulate"), array),
                          partial(library.call(f"{row}.reduceat"), array, indices)]
            check(["ufunc_method_dtype"], dtypes.ufunc_method_dtype, (row, type_name), calls,
                  f"{row}.reduce({type_name})")
    functions = rows(types.products)
    for row, cells in types.products.items():
        function = functions[row]
        call = (lambda a, b, f=function: f(a, b, 0)) if row == "tensordot" else function
        for position in range(len(cells)):
            if cells[position] not in codes.REFUSALS:
                continue
            keys = (types.inputs[position // width], types.inputs[position % width])
            calls = [partial(call, *(generate_tables.operand(k, own, shape) for k in keys)) for shape in CHECK_SHAPES]
            check(["product_dtype"], dtypes.product_dtype, (row, *asked(keys)), calls, f"{row}{keys}")
    count = len(types.names)
    for position, code in enumerate(types.promotion):
        if code in codes.REFUSALS:
            a, b = types.names[position // count], types.names[position % count]
            check(["result_type"], sr.result_type, (a, b), [lambda a=a, b=b: library.promote(a, b)], f"promote{a, b}")
    for scalar, cells in types.weak.items():
        value = generate_tables.PYTHON_VALUES[scalar.__name__]
        for position, code in enumerate(cells):
            if code in codes.REFUSALS:
                a = types.names[position]
                check(["result_type"], sr.result_type, (a, scalar),
                      [lambda a=a, v=value: library.result_type(a, v)], f"result_type({a}, {scalar.__name__})")
    # `result_type` of two operands with a 0-d input among them: each pair the library refuses.
    weak = generate_tables.WEAK
    for position, code in enumerate(types.result_type_pairs):
        a, b = types.inputs[position // width], types.inputs[position % width]
        if code in codes.REFUSALS and generate_raises.ZERO_D in a + b:
            check(["result_type"], sr.result_type, asked((a, b)),
                  [lambda a=a, b=b: library.result_type(weak.get(a, a), weak.get(b, b))], f"result_type{a, b}")
    # The refusals by the value of a Python number: each cell of the tables by value that is a refusal.
    bugs = _dialect.MEASURED[name][1] if name in _dialect.MEASURED else {}

    def spelled(operand: Any) -> Any:
        """An operand as the adapter's `result_type` takes it: `0d:int64` for an array with no axes."""
        return generate_raises.ZERO_D + operand.dtype if isinstance(operand, dtypes.ZeroD) else operand

    def made(args: tuple[Any, ...], shape: tuple[int, ...]) -> list[Any]:
        """The operands of a call: an array of the shape for a type, one with no axes for a `ZeroD`."""
        return [
            library.ones((), a.dtype) if isinstance(a, dtypes.ZeroD)
            else library.ones(shape, a) if isinstance(a, str) else a
            for a in args
        ]
    ufuncs = rows([*types.unary, *types.binary])
    for case in generate_raises.value_cases(name):
        args = case.operands
        if case.rule == "ufunc_dtypes":
            bug = bugs.get("ufunc_dtypes")
            if bug is not None and _dialect.kept(
                profile, "ufunc_dtypes", bug, (case.row, *args), {"operator": True} if case.operator else {}
            ) is not None:
                # A bug of the library's: the facade answers `Unknown` in place of the rule's answer.
                counts["kept from the rule by a bug guard"] += 1
                continue
            rules = ["ufunc_dtypes", "ufunc_dtype"] if case.nout == 1 else ["ufunc_dtypes"]
            function = generate_tables.operator_of(case.row) if case.operator else ufuncs[case.row]
            question = partial(dtypes.ufunc_dtypes, operator=True) if case.operator else dtypes.ufunc_dtypes
            check(rules, question, (case.row, *args), [partial(function, *made(args, CHECK_SHAPES[0]))], case.text)
        elif case.rule == "result_type":
            call = partial(library.scalar_type, args[0]) if len(args) == 1 else partial(
                library.result_type, *(spelled(a) for a in args))
            check(["result_type"], sr.result_type, args, [call], case.text)
        else:
            function = functions[case.row]
            product = (lambda a, b, f=function: f(a, b, 0)) if case.row == "tensordot" else function
            check(["product_dtype"], dtypes.product_dtype, (case.row, *args),
                  [partial(product, *made(args, CHECK_SHAPES[1]))], case.text)
    return {"title": library.title, "version": library.version, "counts": dict(counts), "named": dict(named),
            "wrong": wrong}


def check_one(name: str) -> dict[str, Any]:
    """The counts for one library, and the calls where the map is wrong."""
    library = libraries.load(name)
    reference = libraries.numpy()
    numpy_rules = dataclasses.replace(NUMPY, raises=MAPS[name])
    measured = _dialect.MEASURED.get(name)
    own_profile = measured[0] if measured else None
    counts: Counter[str] = Counter()
    wrong: list[str] = []
    named: Counter[str] = Counter()
    for rule in compare.RULES:
        calls = library.calls(rule.numpy)
        numpy_call = reference.call(rule.numpy)
        for case in rule.cases():
            if not isinstance(reference.answer(case.function(numpy_call), case.operands()), BaseException):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    asked = rule.ask(case)
            except sr.UnsupportedArgument:
                # A call the rules take no argument of, `a()[[]]`: nothing to relabel.
                counts["the rules take no such argument"] += 1
                continue
            if not isinstance(asked, sr.Refused):
                counts["the rules do not refuse"] += 1
                continue
            profile = numpy_rules
            if own_profile is not None:
                token = _context.LIBRARY.set(own_profile)
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        own = rule.ask(case)
                except sr.UnsupportedArgument:
                    # The profile's rules take no such argument: NumPy's kind stands.
                    own = None
                finally:
                    _context.LIBRARY.reset(token)
                if isinstance(own, sr.Refused):
                    asked, profile = own, own_profile
            relabelled = relabel(asked, profile, rule.name)
            assert isinstance(relabelled, sr.Refused) and relabelled.refusal.kind == asked.refusal.kind
            class_name = relabelled.refusal.raises
            derived = {d: relabel(asked, profile, d) for d in standing_for(rule.name, asked.refusal.kind)}
            for call in calls:
                answer = library.answer(case.function(call.function), case.operands())
                if isinstance(answer, libraries.NoCounterpart):
                    counts["no counterpart"] += 1
                elif not isinstance(answer, BaseException):
                    counts["the library answers"] += 1
                elif resolve(class_name, answer):
                    counts["raises the class named"] += 1
                    named[class_name] += 1
                else:
                    counts["raises another class"] += 1
                    wrong.append(f"{case.text(rule.numpy)}: named {class_name}, raised {type(answer).__name__}")
                if not isinstance(answer, BaseException) or isinstance(answer, libraries.NoCounterpart):
                    continue
                for derived_rule, other in derived.items():
                    assert isinstance(other, sr.Refused)
                    if resolve(other.refusal.raises, answer):
                        counts[f"{derived_rule}: raises the class named"] += 1
                    else:
                        counts[f"{derived_rule}: raises another class"] += 1
                        wrong.append(f"{case.text(rule.numpy)} as {derived_rule}: named {other.refusal.raises}, "
                                     f"raised {type(answer).__name__}")
    return {"title": library.title, "version": library.version, "counts": dict(counts), "named": dict(named),
            "wrong": wrong}


def report(name: str, found: dict[str, Any]) -> str:
    counts = found["counts"]
    lines = [f"{found['title']} {found['version']}:"]
    labels = ("raises the class named", "raises another class", "the library answers", "no counterpart",
              "the rules do not refuse", "arg_reduce: raises the class named", "arg_reduce: raises another class",
              "reduce: raises the class named", "reduce: raises another class")
    for label in labels:
        lines.append(f"  {label}: {counts.get(label, 0)}")
    named = ", ".join(f"{c} {n}" for c, n in sorted(found["named"].items(), key=lambda item: -item[1]))
    lines.append(f"  classes named where it raised: {named}")
    lines += [f"  wrong: {line}" for line in found["wrong"][:20]]
    return "\n".join(lines)


def report_types(found: dict[str, Any]) -> str:
    lines = [f"{found['title']} {found['version']}, element types:"]
    lines += [f"  {label}: {count}" for label, count in sorted(found["counts"].items())]
    named = ", ".join(f"{c} {n}" for c, n in sorted(found["named"].items(), key=lambda item: -item[1]))
    lines.append(f"  classes named where it raised: {named}")
    lines += [f"  wrong: {line}" for line in found["wrong"][:20]]
    return "\n".join(lines)


def check_library(name: str, types_only: bool) -> dict[str, Any]:
    """Both checks of one library: the shape grid's (unless `types_only`) and the element types'."""
    found = {"types": check_types(name)}
    if not types_only:
        found["shapes"] = check_one(name)
    return found


def show(name: str, found: dict[str, Any]) -> tuple[str, bool]:
    parts = [report(name, found["shapes"])] if "shapes" in found else []
    parts.append(report_types(found["types"]))
    return "\n".join(parts), any(part["wrong"] for part in found.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", choices=sorted(MAPS))
    parser.add_argument("--json", action="store_true", help="print the result of one library as JSON")
    parser.add_argument("--types-only", action="store_true", help="check only the element-type rules")
    options = parser.parse_args()
    if options.library:
        found = check_library(options.library, options.types_only)
        text, failed = show(options.library, found)
        print(json.dumps(found) if options.json else text)
        return 1 if failed else 0
    environment = {**os.environ, "JAX_PLATFORMS": os.environ.get("JAX_PLATFORMS", "cpu")}
    failed = False
    extra = ["--types-only"] if options.types_only else []
    for name in MAPS:
        done = subprocess.run([sys.executable, __file__, "--library", name, "--json", *extra], check=False,
                              capture_output=True, text=True, env=environment)
        if done.returncode not in (0, 1):
            print(done.stderr, file=sys.stderr)
            return 2
        text, wrong = show(name, json.loads(done.stdout))
        failed |= wrong
        print(text)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
