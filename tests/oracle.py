"""NumPy as the oracle: what a rule claims is checked on real arrays.

A test draws shapes whose sizes are formulas over a few names, asks a rule,
and then makes the real NumPy call for every assignment of small sizes to
those names. What the rule may claim:

- `Known(shape)`: NumPy succeeds and gives exactly that shape, for every assignment.
- `Refused`: NumPy raises the named exception, for every assignment.
- `Unknown`: nothing, except through `likely`, which is checked where no
  name is small.

A size of `ANY` in a rule's input stands for a hidden name: the rule does
not see it, the oracle gives it every size.

A run of axes, `*B`, is given every tuple of length 0 to 3 with sizes 0 to
3, on top of the sizes of the names: `check_runs` below. `*H` is a hidden
run: the rule sees `ANY_RUN`.

Another library as the oracle, for exploring: `SHAPERULES_ORACLE=torch`
(or `jax32`, `jax64`, `mlx`, `array-api-strict`) makes the calls of
`test_shape_rules.py`, `test_runs.py` and `test_advanced_indexing.py`,
which go through `xp` and `empty`, on that library too, by its adapter in
`tools/libraries.py`. `call` makes each call on NumPy and on the library.
It returns the library's answer, and a refusal is held as any exception:
which class the library raises is measured by `tools/compare_libraries.py`.
With `SHAPERULES_RECORD=<dir>` it returns NumPy's answer instead, so that
the test carries on, and records both answers in `<dir>`, one file per
xdist worker, keyed by the pytest node id. `python
tools/compare_libraries.py --records <dir>` summarises them. The draws
change with any edit to a test, so this is for exploring, never a check.

JAX's calls are traced, not run: run, each is compiled for its shapes.
`empty` and `xp.zeros` give the adapter a shape and an element type, and
its `made` traces the call with them, or makes it eagerly where tracing
cannot answer (`_Jax.made`). `SHAPERULES_ORACLE_EAGER=1` runs every call,
the slower path: a weekly CI job takes it, since tracing cannot see what
JAX refuses only when it compiles.
"""
from __future__ import annotations

import atexit
import importlib.util
import itertools
import json
import os
import re
import sys
import warnings
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import strategies as st

import shaperules as sr
from shaperules import ANY, Known, Refused, Unknown
from shaperules.dims import Dim, Shape

NAMES = ("k", "m", "n")
HIDDEN = ("h1", "h2")
SIZES = (0, 1, 2, 3)

EXCEPTIONS: dict[str, type[BaseException]] = {
    "ValueError": ValueError,
    "IndexError": IndexError,
    "TypeError": TypeError,
    "AxisError": np.exceptions.AxisError,
    "ZeroDivisionError": ZeroDivisionError,
}


@st.composite
def formulas(draw: st.DrawFn, names: Sequence[str] = NAMES, hidden: Sequence[str] = HIDDEN) -> str:
    """A size as text: an integer, a name, or a small formula over the names."""
    name = draw(st.sampled_from(names))
    other = draw(st.sampled_from(names))
    c = draw(st.integers(1, 3))
    return draw(
        st.sampled_from(
            [
                str(draw(st.integers(0, 4))),
                str(draw(st.integers(0, 4))),
                name,
                name,
                f"{name}+{c}",
                f"{name}-{c}",
                f"{c + 1}*{name}",
                f"{c + 1}*{name}+{c}",
                f"({name}+{c})//2",
                f"{name}//{c + 1}+1",
                f"{name}*{other}",
                f"{name}+{other}",
                f"{name}*{other}+{c}",
                f"({name}+{c})*{other}",
                f"{name}//2*{other}",
                draw(st.sampled_from(hidden)) if hidden else name,
            ]
        )
    )


def shapes(min_rank: int = 0, max_rank: int = 4) -> st.SearchStrategy[tuple[str, ...]]:
    """A shape as a tuple of formulas."""
    return st.lists(formulas(), min_size=min_rank, max_size=max_rank).map(tuple)


# The kinds of integer an axis comes as: NumPy reads each with `operator.index`.
INTEGER_KINDS: tuple[Callable[[int], Any], ...] = (int, np.int64, np.intp, np.int32, np.uint8)


def integers(low: int, high: int) -> st.SearchStrategy[Any]:
    """An integer from `low` to `high`, as an `int` or as a NumPy integer that holds it."""
    def held(value: int, kind: Callable[[int], Any]) -> Any:
        return value if value < 0 and kind is np.uint8 else kind(value)

    return st.builds(held, st.integers(low, high), st.sampled_from(INTEGER_KINDS))


def concrete_shapes(min_rank: int = 0, max_rank: int = 4) -> st.SearchStrategy[tuple[int, ...]]:
    """A shape of small known sizes."""
    return st.lists(st.integers(0, 4), min_size=min_rank, max_size=max_rank).map(tuple)


def seen(shape: Sequence[str | int]) -> Shape:
    """The shape as a rule is given it: a hidden name becomes `ANY`."""
    return tuple(ANY if d in HIDDEN else sr.dim(d) for d in shape)


def assignments(*shapes_: Sequence[str | int]) -> Iterator[dict[str, int]]:
    """Every assignment of small sizes to the names the shapes mention."""
    names: set[str] = set()
    for shape in shapes_:
        for d in shape:
            names.update(sr.dims.names(sr.dim(d)))
    ordered = sorted(names)
    for values in itertools.product(SIZES, repeat=len(ordered)):
        yield dict(zip(ordered, values, strict=True))


def at(shape: Sequence[str | int], sizes: dict[str, int], limit: int = 12) -> tuple[int, ...] | None:
    """The shape under an assignment, or None where a formula goes negative."""
    out = []
    for d in shape:
        value = d if isinstance(d, int) else sr.forms.evaluate(_form(sr.dim(d)), sizes) if not isinstance(
            sr.dim(d), int
        ) else sr.dim(d)
        if value < 0 or value > limit:
            return None
        out.append(int(value))
    return tuple(out)


def _form(value: Dim) -> Any:
    return value


LIBRARY = os.environ.get("SHAPERULES_ORACLE", "numpy")
"""The library the swapped tests call beside NumPy; NumPy alone by default."""
RECORD = os.environ.get("SHAPERULES_RECORD")
HELD = os.environ.get("SHAPERULES_HELD", "")
"""`all` holds every rule for the library, to find which hold; otherwise its profile's `held` set."""
EAGER = os.environ.get("SHAPERULES_ORACLE_EAGER", "") not in ("", "0")
"""JAX's calls made eagerly, each compiled and run, rather than traced: the slow path, kept as a cross-check."""
ASKED = os.environ.get("SHAPERULES_ASKED")
"""A directory: the rules each swapped test asks of the library are written there, to find the rules to hold."""
_ASKED: dict[str, set[str]] = {}
_state: dict[str, Any] = {"backend": "numpy", "library": None, "last": ""}


def _dialect_of(name: str) -> Any:
    """The rules answering for library `name`, or None where the rules have no profile of it."""
    from shaperules import _dialect

    made = _dialect.MEASURED.get(name)
    if made is None:
        return None
    profile, bugs, held = made
    return _dialect.Dialect(profile, _dialect.RULES if HELD == "all" else held, bugs)


def _dialect_profile(name: str) -> Any:
    """The profile the rules answer for library `name` by."""
    from shaperules import _dialect

    return _dialect.MEASURED[name][0]


def _dialect_kept(profile: Any, name: str, bug: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """`_dialect.kept`: the reason a bug guard keeps a call from its rule, or None."""
    from shaperules import _dialect

    return _dialect.kept(profile, name, bug, args, kwargs)


class _Rules:
    """The module `shaperules`, its rules answering for the oracle's library: what the swapped tests ask.

    With NumPy as the oracle, or while recording, it is the module. A rule
    the library does not hold skips the test that asks it.
    """

    def __init__(self) -> None:
        self._dialect = None if LIBRARY == "numpy" or RECORD else _dialect_of(LIBRARY)

    def __getattr__(self, name: str) -> Any:
        rules = self._dialect
        if rules is None or name not in rules.__dict__ or name in ("name", "held", "dtypes"):
            return getattr(sr_module, name)
        if ASKED:
            test = os.environ.get("PYTEST_CURRENT_TEST", "?").rsplit(" (", 1)[0]
            _ASKED.setdefault(test, set()).add(name)
        if name not in rules.held:
            pytest.skip(f"{name} is not held for {LIBRARY}")
        rule = getattr(rules, name)
        bug = rules.bugs.get(name)
        if bug is None:
            return rule

        profile = _dialect_profile(LIBRARY)

        def asked(*args: Any, **kwargs: Any) -> Any:
            answer = rule(*args, **kwargs)
            if _dialect_kept(profile, name, bug, args, kwargs) is not None:
                # The guard answered, before the rule: kept by the answer itself, so its id is not reused.
                if len(_KEPT) > 4096:
                    _KEPT.clear()
                _KEPT[id(answer)] = answer
            return answer

        return asked


_KEPT: dict[int, Any] = {}
"""The answers a bug guard of the oracle's library gave, by their id: what `kept_by_guard` reads."""


sr_module = sr
rules: Any = _Rules()
"""`shaperules` for the swapped tests: `from .oracle import rules as sr`."""

numpy_only = pytest.mark.skipif(LIBRARY != "numpy", reason="NumPy's own answers, written out")
"""For a test of the swapped files that checks answers written out for NumPy, rather than against the oracle."""


def _takes_no_mask() -> bool:
    """Whether the oracle's library refuses every boolean index (`Indexing.booleans`), as MLX does."""
    from shaperules import _dialect

    made = _dialect.MEASURED.get(LIBRARY)
    return made is not None and made[0].indexing.booleans is not None


takes_masks = pytest.mark.skipif(_takes_no_mask(), reason="the library takes no boolean index")
"""For a test of the swapped files that checks answers written out for masks: none holds for MLX, which refuses them."""


def _refuses_numpy_keys() -> bool:
    """Whether the oracle's library refuses keys NumPy takes, as the Array API does (`Indexing.every_axis`)."""
    from shaperules import _dialect

    made = _dialect.MEASURED.get(LIBRARY)
    return made is not None and made[0].indexing.every_axis is not None


takes_numpy_keys = pytest.mark.skipif(_refuses_numpy_keys(), reason="the library refuses keys NumPy takes")
"""For a test of the swapped files that checks answers written out for keys the Array API leaves out.

array-api-strict refuses a key that names fewer axes than the array has,
and a slice past its axis: the answers written out for NumPy do not hold.
"""


def _library() -> Any:
    """The adapter of `LIBRARY`, loaded by path on first use: torch and JAX are not imported before."""
    if _state["library"] is None:
        path = Path(__file__).resolve().parent.parent / "tools" / "libraries.py"
        spec = importlib.util.spec_from_file_location("libraries", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("libraries", module)
        spec.loader.exec_module(module)
        _state["library"] = module.load(LIBRARY, eager=EAGER)
        _state["module"] = module
    return _state["library"]


def _numpy_function(name: str) -> Callable[..., Any]:
    if name == "index":
        return lambda a, key: a[key]
    function: Callable[..., Any] = getattr(np, name)
    return function


class _Dispatch:
    """A function of `xp`: NumPy's, or the library's while `call` makes the library's call."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, *args: Any, **keywords: Any) -> Any:
        shapes = [tuple(a.shape) for a in args if hasattr(a, "shape") and not isinstance(a, type)]
        _state["last"] = f"{self.name}{shapes}" + (f" {keywords}" if keywords else "")
        if _state["backend"] == "numpy":
            return _numpy_function(self.name)(*args, **keywords)
        library = _library()
        if self.name == "zeros":
            shape, dtype = args[0], args[1] if len(args) > 1 else keywords.get("dtype", np.float64)
            return library.operand(tuple(shape), np.dtype(dtype).name)
        if self.name == "empty":
            return library.operand(tuple(args[0]), ELEMENT.get(LIBRARY, "int8"))
        return library.made(self.name, args, keywords)


class _Namespace:
    """`xp.<name>` stands for `np.<name>` in the swapped tests: NumPy's own function by default.

    `xp.index(a, key)` is `a[key]`, with the key translated for the library.
    """

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("__"):
            raise AttributeError(name)
        if LIBRARY == "numpy":
            return _numpy_function(name)
        return _Dispatch(name)


xp = _Namespace()


def _run(function: Callable[[], Any]) -> tuple[int, ...] | BaseException:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = function()
    except Exception as error:  # noqa: BLE001 - the exception is the answer
        return error
    if _state["backend"] != "numpy":
        shape: tuple[int, ...] = _library().shape_of(result)
        return shape
    return tuple(result) if isinstance(result, tuple) else tuple(np.shape(result))


def call(function: Callable[[], Any]) -> tuple[int, ...] | BaseException:
    """The shape NumPy gives, or the exception it raises.

    Under `SHAPERULES_ORACLE`, the library's: see the module's docstring.
    """
    if LIBRARY == "numpy":
        return _run(function)
    reference = _run(function) if RECORD else None
    _state["backend"] = LIBRARY
    try:
        answer = _run(function)
    finally:
        _state["backend"] = "numpy"
    if RECORD:
        assert reference is not None
        _record(reference, answer)
        return reference
    return answer


def _outcome(reference: tuple[int, ...] | BaseException, answer: tuple[int, ...] | BaseException) -> str:
    _library()
    module = _state["module"]
    if isinstance(answer, module.NoCounterpart):
        return "no counterpart"
    if isinstance(reference, BaseException):
        return "refused" if isinstance(answer, BaseException) else "answers where NumPy refuses"
    if isinstance(answer, BaseException):
        if module.is_element_type_refusal(answer):
            return "refused for the element type"
        return "refused where NumPy answers"
    return "same shape" if reference == answer else "other shape"


_RECORDS: dict[tuple[str, str], dict[str, Any]] = {}
_SHOWN = 5  # The calls of one test and outcome written out in full; the others are counted.


def _record(reference: tuple[int, ...] | BaseException, answer: tuple[int, ...] | BaseException) -> None:
    test = os.environ.get("PYTEST_CURRENT_TEST", "?").rsplit(" (", 1)[0]
    found = _outcome(reference, answer)
    key = (test, found)
    entry = _RECORDS.setdefault(key, {"library": LIBRARY, "test": test, "outcome": found, "count": 0})
    entry["count"] += 1
    if entry["count"] <= _SHOWN and found not in ("same shape", "refused"):
        _write({**entry, "count": 1, "call": _state["last"], "numpy": _shown(reference), "answer": _shown(answer)})
        entry["shown"] = entry.get("shown", 0) + 1


def _shown(answer: tuple[int, ...] | BaseException) -> str:
    if isinstance(answer, BaseException):
        return f"{type(answer).__name__}: {str(answer).splitlines()[0][:120] if str(answer) else ''}"
    return str(answer)


def _write(line: dict[str, Any]) -> None:
    assert RECORD is not None
    directory = Path(RECORD)
    directory.mkdir(parents=True, exist_ok=True)
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    with open(directory / f"{LIBRARY}-{worker}.jsonl", "a") as out:
        out.write(json.dumps(line) + "\n")


@atexit.register
def _write_asked() -> None:
    """Write the rules each test asked, one file per xdist worker."""
    if not ASKED or not _ASKED:
        return
    directory = Path(ASKED)
    directory.mkdir(parents=True, exist_ok=True)
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    with open(directory / f"{LIBRARY}-{worker}.json", "w") as out:
        json.dump({test: sorted(names) for test, names in _ASKED.items()}, out)


@atexit.register
def _flush() -> None:
    """Write the counts of the calls not written out in full."""
    for entry in _RECORDS.values():
        rest = entry["count"] - entry.pop("shown", 0)
        if rest:
            _write({**entry, "count": rest})
    _RECORDS.clear()


def refused_as(real: object, name: str) -> bool:
    """Whether `real` is the refusal named, as the rules answering for the oracle's library name it.

    The name is a class `real` derives from: a library may raise a class of
    its own, as JAX's `MLIRError`.
    """
    return isinstance(real, BaseException) and name in {cls.__name__ for cls in type(real).__mro__}


def kept_by_guard(answer: object) -> bool:
    """Whether `answer` is the `Unknown` a bug guard of the oracle's library gave, before the rule was asked.

    Exact: `rules` asks the guard of the dialect's `bugs` again for each
    call of a guarded rule, as the facade asks it (`_dialect.kept`), and
    keeps the answers it found a bug for.
    """
    return isinstance(answer, Unknown) and _KEPT.get(id(answer)) is answer


UNKNOWN_BY_DESIGN: dict[str, tuple[str, ...]] = {
    "torch": (
        # torch takes several `...`, and which axes each stands for is not modelled.
        "an index with several '...' is taken",
        # torch's reductions differ over a tuple of axes, `axis=()` and keepdims: `reduce` has no name.
        "the reductions of torch differ",
        # torch's broadcast_to makes a tensor of a negative size where the target holds a 0.
        "broadcast_to: torch makes a tensor of a negative size",
        # torch.cat has no dim=None and torch.count_nonzero no keepdim: no call stands for them (#162).
        "torch's concatenate takes no axis=None",
        "torch's count_nonzero takes no keepdims",
    ),
    # JAX's quantile family keeps an axis for keepdims=True on an array with no axes: `reduce` has no name.
    "jax32": ("the reductions of jax differ",),
    "jax64": ("the reductions of jax differ",),
    "mlx": (
        # MLX's reductions differ over empty arrays: `argmax` refuses any, `median` one whose axes reduced are empty.
        "the reductions of mlx differ",
        "the arg reductions of mlx differ",
        # MLX's pad has the modes constant and edge only: the rules answer no other.
        "pad: mlx's pad has no mode",
        # MLX's gather from an empty axis reads some slices of the key before it and others after.
        "index: mlx takes positions",
        # MLX's slice divides by its step: a step of 0 is `(0,)` on Apple silicon and ends the process on x86-64.
        "index: mlx's slice divides by its step",
        # MLX brings a negative integer of a tuple into range twice: the rules answer an axis that may be so.
        "index: mlx brings a negative integer of a tuple into range twice",
    ),
    "array-api-strict": (
        # The Array API's zeros_like takes no shape=: no call stands for it.
        "zeros_like takes no shape=",
    ),
}
"""Phrases in the reasons a library's rules give `Unknown` for known sizes by its decisions, not for want of a rule."""


_BEFORE_VERSION = re.compile(r"is an? (\w+) before NumPy (\d+)\.(\d+)")
"""A reason of NumPy's rules for an answer that differs by NumPy's version: `... is a ValueError before NumPy 2.5`."""

NUMPY_VERSION = tuple(int(part) for part in np.__version__.split(".")[:2])
"""The version of the NumPy installed, as `(major, minor)`."""


def by_version(answer: object) -> tuple[str, tuple[int, ...]] | None:
    """The exception and the version of an `Unknown` NumPy's rules give where NumPy's answer depends on its version.

    The rules answer for every NumPy supported, not the one installed
    (#125), so a call whose answer changed between versions is `Unknown`,
    with the newer answer as the likely reading, even for known sizes
    (#229). The oracle holds it to the NumPy installed: the likely reading
    from the version named, and the exception named before it.
    """
    if LIBRARY != "numpy" or not isinstance(answer, Unknown) or answer.likely is None:
        return None
    found = _BEFORE_VERSION.search(answer.reason)
    if found is None:
        return None
    return found.group(1), (int(found.group(2)), int(found.group(3)))


def by_design(answer: object) -> bool:
    """Whether `answer` is an `Unknown` the oracle's library gives for known sizes by its profile's decisions."""
    reasons = UNKNOWN_BY_DESIGN.get(LIBRARY, ())
    return isinstance(answer, Unknown) and any(reason in answer.reason for reason in reasons)


def unmeasured(real: object) -> bool:
    """Whether the library has no counterpart of the call made, so that nothing is held against it.

    torch has no `partition`, and its `F.pad` none of NumPy's modes but
    four: the rules answer there for torch, and no call holds them. MLX
    has no `partition` either, and `pad` in the modes constant and edge;
    a slice of step 0, which ends MLX's process on x86-64, is never asked.
    """
    if LIBRARY == "numpy" or not isinstance(real, BaseException):
        return False
    _library()
    return isinstance(real, _state["module"].NoCounterpart)


def matches(claimed: Shape, sizes: dict[str, int], real: tuple[int, ...]) -> bool:
    """Whether a claimed shape is the real one under an assignment; `ANY` matches any size."""
    if len(claimed) != len(real):
        return False
    for want, got in zip(claimed, real, strict=True):
        if want is ANY:
            continue
        if sr.substitute(want, sizes) != got:
            return False
    return True


def check(
    answer: sr.Outcome[Shape],
    inputs: Sequence[Sequence[str | int]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    likely: bool = True,
    facts: sr.Facts | None = None,
) -> None:
    """Hold a rule's answer against NumPy for every assignment of the names.

    Args:
        answer: What the rule said for `inputs` (as `seen` gives them).
        inputs: The shapes drawn, as formulas.
        numpy_call: Makes the real call from the shapes under one assignment.
        likely: Also hold the likely reading of an `Unknown` against NumPy
            at large sizes. Off for slices, whose likely reading assumes
            an axis longer than the slice's bounds, whatever they are.
        facts: The facts the rule was given. Only the assignments that
            satisfy them are checked.
    """
    concrete = all(isinstance(sr.dim(d), int) for shape in inputs for d in shape)
    versions = by_version(answer) if concrete else None
    if concrete and not kept_by_guard(answer) and not by_design(answer) and versions is None:
        # Another library's rules answer Unknown for known sizes only where a guard keeps a bug of the library.
        assert not isinstance(answer, Unknown), f"no answer for known sizes: {answer}"
    if isinstance(answer, Unknown) and answer.cases is not None:
        check_cases(answer.cases, inputs, numpy_call, facts)
    for sizes in assignments(*inputs):
        if facts is not None and not satisfiable(facts, sizes):
            continue
        actual = [at(shape, sizes) for shape in inputs]
        if any(shape is None for shape in actual):
            continue
        real = call(lambda actual=actual: numpy_call(actual))  # type: ignore[misc]
        if unmeasured(real):
            continue
        where = f"at {sizes}, shapes {actual}: numpy gave {real!r}, rule said {answer}"
        if isinstance(answer, Known):
            assert not isinstance(real, BaseException), where
            assert matches(answer.value, sizes, real), where
        elif isinstance(answer, Refused):
            assert refused_as(real, answer.refusal.raises), where
        elif versions is not None:
            raises, since = versions
            likely = answer.likely
            if NUMPY_VERSION < since:
                assert refused_as(real, raises), where
            elif isinstance(likely, Refused):
                assert refused_as(real, likely.refusal.raises), where
            else:
                assert isinstance(likely, Known) and not isinstance(real, BaseException), where
                assert matches(likely.value, sizes, real), where
    if facts is not None and not facts.holds(LARGE):
        return
    if likely and isinstance(answer, Unknown) and answer.likely is not None and not _mentions_hidden(inputs):
        _check_likely(answer, inputs, numpy_call)


LARGE = {"k": 7, "m": 8, "n": 9}


def check_cases(
    cases: sr.Cases,
    inputs: Sequence[Sequence[str | int]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    facts: sr.Facts | None = None,
) -> None:
    """Hold the cases of an `Unknown` against NumPy at every assignment of small sizes.

    At each place exactly one case holds, its printed condition evaluated
    as Python agrees, and NumPy does what the cases say: the shape, or the
    exception. Unlike `likely`, the cases are checked everywhere.
    """
    for sizes in assignments(*inputs):
        if facts is not None and not satisfiable(facts, sizes):
            continue
        actual = [at(shape, sizes) for shape in inputs]
        if any(shape is None for shape in actual):
            continue
        for split in cases.splits:
            for case in split.cases:
                held = case.when.holds(sizes)
                assert eval(str(case.when), {}, dict(sizes)) == held, f"{case.when} printed differs at {sizes}"
            holding = [case for case in split.cases if case.when.holds(sizes)]
            assert len(holding) == 1, f"at {sizes}: {len(holding)} cases of {split} hold"
        claimed = cases.at(sizes)
        real = call(lambda actual=actual: numpy_call(actual))  # type: ignore[misc]
        if unmeasured(real):
            continue
        where = f"at {sizes}, shapes {actual}: numpy gave {real!r}, the cases said {claimed}"
        if isinstance(claimed, Known):
            assert not isinstance(real, BaseException), where
            assert matches(claimed.value, sizes, real), where
        else:
            assert refused_as(real, claimed.refusal.raises), where


def satisfiable(facts: sr.Facts, sizes: dict[str, int]) -> bool:
    """Whether the facts hold at an assignment, for some sizes of the names it leaves out.

    A fact can tie the names of the shapes through a name they do not
    mention: with `m <= n` and `n <= k - 1`, `k = m = 1` is not allowed.
    """
    missing = [name for name in NAMES if name not in sizes]
    return any(
        facts.holds({**sizes, **dict(zip(missing, values, strict=True))})
        for values in itertools.product(range(8), repeat=len(missing))
    )


def _check_likely(
    answer: Unknown[Shape],
    inputs: Sequence[Sequence[str | int]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
) -> None:
    """Hold the likely reading against NumPy where no name is small or equal to another."""
    actual = [at(shape, LARGE, limit=64) for shape in inputs]
    if any(shape is None for shape in actual):
        return
    if sum(int(np.prod(shape)) for shape in actual if shape is not None) > 200_000:
        return
    real = call(lambda: numpy_call(actual))  # type: ignore[arg-type]
    if unmeasured(real):
        return
    if isinstance(real, TooLarge):
        return
    where = f"likely reading at {LARGE}, shapes {actual}: numpy gave {real!r}, rule said {answer}"
    likely = answer.likely
    if isinstance(likely, Refused):
        assert refused_as(real, likely.refusal.raises), where
    elif isinstance(likely, Known) and not isinstance(real, BaseException):
        assert matches(likely.value, LARGE, real), where


def _mentions_hidden(inputs: Sequence[Sequence[str | int]]) -> bool:
    return any(d in HIDDEN for shape in inputs for d in shape)


MOST_ELEMENTS = 10**8
"""The most elements a test lets the library make in one result.

The likely reading is held at large sizes, where a product of two arrays
of 200,000 elements, or a tile of one by large repetitions, holds billions:
gigabytes that starved CI's runner. At the small sizes no result comes near.
"""


class TooLarge(Exception):
    """The call would make more than `MOST_ELEMENTS` elements, and was not made.

    The likely checks skip such a call. Anywhere else it fails the test, as
    an exception where the rule answered a shape: the small sizes never
    reach it, so no check there is weakened.
    """


def at_most_elements(*sizes: int) -> None:
    """Raise `TooLarge` where a result of these sizes holds more than `MOST_ELEMENTS` elements."""
    if int(np.prod([max(size, 0) for size in sizes], dtype=object)) > MOST_ELEMENTS:
        raise TooLarge(f"a result of {sizes} would hold more than {MOST_ELEMENTS:,} elements")


ELEMENT = {"torch": "float32", "mlx": "float32", "array-api-strict": "float32"}
"""The element type of `empty`'s arrays in a library whose functions refuse `int8` for its type, not for a shape.

torch's `mean`, `std` and `var` refuse an integer tensor with `NotImplementedError`,
and `quantile` with `RuntimeError`; `median` takes one. MLX's `matmul`,
and so `inner`, `dot` and `tensordot`, refuse integers with `ValueError`.
The Array API's `mean`, `std` and `var` take floats only, `TypeError`.
"""


REDUCED_TYPES: tuple[type, ...] = (np.float64,) if LIBRARY in ("torch", "array-api-strict") else (np.float64, np.int8)
"""The element types the named reductions are held at: torch's `mean`, `std` and others refuse an integer tensor."""


def empty(shape: tuple[int, ...], dtype: str = "int8") -> Any:
    """An array of a shape, with nothing in it worth reading: of the library `call` is making the call on."""
    if _state["backend"] != "numpy":
        return _library().operand(tuple(shape), ELEMENT.get(LIBRARY, dtype) if dtype == "int8" else dtype)
    return np.zeros(shape, dtype=dtype)


# Runs of axes.

RUN_NAMES = ("B", "C")
HIDDEN_RUN = "H"
RUN_SIZE_NAMES = ("m", "n")
LONG_RUNS = {"B": (10, 11, 12), "C": (13, 14, 15), "H": (16, 17, 18)}
"""The runs of the likely reading: long enough, and no size small or equal to another."""


def long_enough(*axes: object) -> dict[str, tuple[int, ...]]:
    """`LONG_RUNS`, grown so each axis is in range for a shape that is its run alone.

    A likely reading is the refusal of a long run. A run of three leaves an
    axis of 3 or 4 out of range for that shape, so the probe is too short
    to meet the reading (#250). It grows until every axis is in range. The
    added sizes are 2, 3, and so on: above 1, distinct from each other and
    from the sizes already there, and small enough that the arrays stay
    under the element cap.
    """
    need = 3
    for value in axes:
        for axis in _axis_integers(value):
            need = max(need, abs(axis) + 1)
    if need == 3:
        return LONG_RUNS
    extra = tuple(range(2, 2 + need - 3))
    return {name: run + extra for name, run in LONG_RUNS.items()}


def _axis_integers(value: object) -> list[int]:
    """The integers in an axis argument, a tuple of them, or none."""
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, (tuple, list)):
        return [axis for item in value for axis in _axis_integers(item)]
    return []


def _tuples(longest: int) -> list[tuple[int, ...]]:
    return [t for n in range(longest + 1) for t in itertools.product(SIZES, repeat=n)]


EVERY_RUN = _tuples(3)
SHORT_RUNS = _tuples(2)


@st.composite
def run_shapes(draw: st.DrawFn, runs: Sequence[str] = ("B", "B", "B", "C", "H"), most: int = 2) -> tuple[str, ...]:
    """A shape with a run: a few sizes before it and after it, over the names `m` and `n`."""
    sized = formulas(RUN_SIZE_NAMES, ())
    head = draw(st.lists(sized, max_size=1))
    tail = draw(st.lists(sized, max_size=most))
    return (*head, f"*{draw(st.sampled_from(runs))}", *tail)


def sized_shapes(max_rank: int = 3) -> st.SearchStrategy[tuple[str, ...]]:
    """A shape without a run, over the names `m` and `n`."""
    return st.lists(formulas(RUN_SIZE_NAMES, ()), max_size=max_rank).map(tuple)


def some_shapes(max_rank: int = 3) -> st.SearchStrategy[tuple[str, ...]]:
    """A shape with a run or without one."""
    return st.one_of(run_shapes(), run_shapes(), sized_shapes(max_rank))


def length_three() -> st.SearchStrategy[dict[str, tuple[int, ...]]]:
    """A tuple of three sizes for each run, for the examples with two runs."""
    three = st.tuples(*[st.sampled_from(SIZES)] * 3)
    return st.fixed_dictionaries({name: three for name in (*RUN_NAMES, HIDDEN_RUN)})


def seen_runs(shape: Sequence[str | int]) -> sr.Shape:
    """The shape as a rule is given it: `*H` becomes `ANY_RUN`."""
    return tuple(sr.dims.ANY_RUN if d == f"*{HIDDEN_RUN}" else sr.as_shape([d])[0] for d in shape)


def _runs_of(inputs: Sequence[Sequence[str | int]]) -> list[str]:
    return sorted({d[1:] for shape in inputs for d in shape if isinstance(d, str) and d.startswith("*")})


def _names_of(inputs: Sequence[Sequence[str | int]]) -> list[str]:
    found: set[str] = set()
    for shape in inputs:
        for d in shape:
            if not (isinstance(d, str) and d.startswith("*")):
                found.update(sr.dims.names(sr.dim(d)))
    return sorted(found)


def run_assignments(
    inputs: Sequence[Sequence[str | int]], long: dict[str, tuple[int, ...]]
) -> Iterator[tuple[dict[str, int], dict[str, tuple[int, ...]]]]:
    """Every assignment of small sizes to the names, and of small tuples to the runs.

    One run is given every tuple of length 0 to 3. Two runs are given every
    pair of tuples of length 0 to 2, and the tuple of length 3 drawn for
    each, `long`, with each of the other's.
    """
    names = _names_of(inputs)
    runs = _runs_of(inputs)
    choices = [EVERY_RUN] if len(runs) <= 1 else [[*SHORT_RUNS, long[run]] for run in runs]
    for values in itertools.product(SIZES, repeat=len(names)):
        sizes = dict(zip(names, values, strict=True))
        for tuples in itertools.product(*choices[: len(runs)]):
            yield sizes, dict(zip(runs, tuples, strict=True))


def at_runs(
    shape: Sequence[str | int], sizes: dict[str, int], runs: dict[str, tuple[int, ...]], limit: int = 12
) -> tuple[int, ...] | None:
    """The shape under an assignment, a run replaced by its sizes; None where a formula goes negative."""
    out: list[int] = []
    for d in shape:
        if isinstance(d, str) and d.startswith("*"):
            out.extend(runs[d[1:]])
            continue
        one = at([d], sizes, limit)
        if one is None:
            return None
        out.extend(one)
    return tuple(out)


def matches_runs(
    claimed: sr.Shape, sizes: dict[str, int], runs: dict[str, tuple[int, ...]], real: tuple[int, ...]
) -> bool:
    """Whether a claimed shape is the real one; `ANY` matches any size and `ANY_RUN` any sizes."""
    at_ = sr.dims.run_at(claimed)
    if at_ is not None and claimed[at_] == sr.dims.ANY_RUN:
        head, tail = claimed[:at_], claimed[at_ + 1:]
        if len(real) < len(head) + len(tail):
            return False
        return matches(head, sizes, real[: len(head)]) and matches(tail, sizes, real[len(real) - len(tail):])
    expanded = sr.dims.substitute_shape(claimed, sizes, runs)
    return matches(expanded, sizes, real)


def check_runs(
    answer: sr.Outcome[sr.Shape],
    inputs: Sequence[Sequence[str | int]],
    numpy_call: Callable[[list[tuple[int, ...]]], Any],
    long: dict[str, tuple[int, ...]],
    facts: sr.Facts | None = None,
    likely: bool = True,
    likely_runs: dict[str, tuple[int, ...]] | None = None,
) -> None:
    """Hold a rule's answer for shapes with runs against NumPy.

    `Known` and `Refused` are checked at every assignment of the names and
    the runs that the facts allow. The likely reading of an `Unknown` is
    checked where every run is long and no size is small or equal to
    another. `likely_runs` is that long run when three axes would still
    leave a drawn axis out of range (`long_enough`); None uses `LONG_RUNS`.
    """
    if isinstance(answer, (Known, Refused)):
        for sizes, runs in run_assignments(inputs, long):
            if facts is not None and not (facts.holds(sizes, runs) and satisfiable(facts, sizes)):
                continue
            actual = [at_runs(shape, sizes, runs) for shape in inputs]
            if any(shape is None for shape in actual):
                continue
            real = call(lambda actual=actual: numpy_call(actual))  # type: ignore[misc]
            if unmeasured(real):
                continue
            where = f"at {sizes} {runs}, shapes {actual}: numpy gave {real!r}, rule said {answer}"
            if isinstance(answer, Known):
                assert not isinstance(real, BaseException), where
                assert matches_runs(answer.value, sizes, runs, real), where
            else:
                assert refused_as(real, answer.refusal.raises), where
        return
    if not likely or answer.likely is None:
        return
    runs = LONG_RUNS if likely_runs is None else likely_runs
    if facts is not None and not facts.holds(LARGE, runs):
        return
    actual = [at_runs(shape, LARGE, runs, limit=64) for shape in inputs]
    if any(shape is None for shape in actual):
        return
    if sum(int(np.prod(shape)) for shape in actual if shape is not None) > 400_000:
        return
    real = call(lambda: numpy_call(actual))  # type: ignore[arg-type]
    if unmeasured(real):
        return
    if isinstance(real, TooLarge):
        return
    where = f"likely reading at {LARGE} {runs}, shapes {actual}: numpy gave {real!r}, rule said {answer}"
    if isinstance(answer.likely, Refused):
        assert refused_as(real, answer.likely.refusal.raises), where
    elif not isinstance(real, BaseException):
        assert matches_runs(answer.likely.value, LARGE, runs, real), where
