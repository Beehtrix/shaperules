"""Match symbolic shapes against concrete ones: bind the names, check the formulas.

The rules answer before a call, from shapes with names in them. A client
that runs the call has the concrete shapes too, and asks the other
question: do these arrays fit the shapes it was written for, and what are
the names then? `match_shapes` answers it, as a rule does:

    >>> import shaperules as sr
    >>> sr.match_shapes(
    ...     {"x": ("batch", "2*c"), "w": ("c", "out")},
    ...     {"x": (8, 6), "w": (3, 16)},
    ... )
    Known(value=Bindings(dims={'batch': 8, 'c': 3, 'out': 16}, runs={}))
    >>> print(sr.match_shapes(
    ...     {"x": ("batch", "2*c"), "w": ("c", "out")},
    ...     {"x": (8, 5), "w": (3, 16)},
    ... ).refusal)
    x axis 1: 5 is not 2*c for any size c: c would be 5/2

- `Known(Bindings(...))`: every name and every named run is bound, and
  every axis holds under the bindings.
- `Refused(refusal)`: no sizes of the names make the shapes fit. The
  refusal's `kind` starts with `match-`.
- `Unknown(reason)`: the shapes fit for some sizes, and they do not fix
  every name, as an axis of size 5 written `a + b` does not.

It is pure arithmetic over the shapes: no NumPy, no other library.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from . import forms
from ._read import is_scalar_int
from .dims import AnyDim, Dim, Run, Shape, ShapeLike, _integers, _run_sizes, as_shape, fmt, fmt_shape, normalize, run_at
from .facts import Facts
from .forms import PolyForm
from .outcome import Known, Outcome, Refused, Unknown, refused

KINDS = (
    "match-rank",
    "match-size",
    "match-name",
    "match-divisible",
    "match-negative",
    "match-run",
    "match-facts",
)
"""The kinds of refusal `match_shapes` gives, each listed in the reference."""


@dataclass(frozen=True, init=False)
class Bindings:
    """The sizes of the names and the axes of the runs that make the shapes fit.

    Immutable and hashable. Both mappings are read-only and sorted by name.

    Attributes:
        dims: The size of each name, those of `known` included.
        runs: The axes of each named run, a tuple of sizes, those of
            `known_runs` included. `ANY_RUN` binds nothing.
    """

    dims: Mapping[str, int]
    runs: Mapping[str, tuple[int, ...]]

    def __init__(
        self, dims: Mapping[str, int] | None = None, runs: Mapping[str, Sequence[int]] | None = None
    ) -> None:
        sizes = _integers({} if dims is None else dims)
        axes = _runs({} if runs is None else runs, "runs")
        object.__setattr__(self, "dims", MappingProxyType(dict(sorted(sizes.items()))))
        object.__setattr__(self, "runs", MappingProxyType(dict(sorted(axes.items()))))

    def __repr__(self) -> str:
        return f"Bindings(dims={dict(self.dims)!r}, runs={dict(self.runs)!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Bindings):
            return NotImplemented
        return dict(self.dims) == dict(other.dims) and dict(self.runs) == dict(other.runs)

    def __hash__(self) -> int:
        return hash((tuple(self.dims.items()), tuple(self.runs.items())))

    def __reduce__(self) -> tuple[type[Bindings], tuple[dict[str, int], dict[str, tuple[int, ...]]]]:
        # A read-only mapping is not pickled: the bindings are rebuilt from plain ones.
        return (Bindings, (dict(self.dims), dict(self.runs)))


@dataclass(frozen=True, slots=True)
class _Axis:
    """An axis whose size in the pattern is a formula, waiting for its names."""

    operand: str
    axis: int
    size: PolyForm
    actual: int

    @property
    def where(self) -> str:
        return f"{self.operand} axis {self.axis}"


_DONE, _BOUND, _WAIT = "done", "bound", "wait"


def match_shapes(
    patterns: Mapping[str, ShapeLike | str],
    actual: Mapping[str, Sequence[int]],
    *,
    known: Mapping[str, int] | None = None,
    known_runs: Mapping[str, Sequence[int]] | None = None,
    facts: Facts | None = None,
) -> Outcome[Bindings]:
    """Bind the names of symbolic shapes to the sizes of concrete ones, and check every axis.

    Each operand's pattern is matched against its concrete shape. A shape
    without a run must have as many axes as the pattern; one with a run at
    least as many as the pattern's other axes, and the run takes the axes
    between those before it and those after it. Then:

    - an integer must be the size; `ANY` takes any size and binds nothing;
    - a name takes the size the first time it is met, and must be that
      size wherever it is met again, in any operand;
    - a named run takes its axes the first time, and must be the same
      tuple wherever it is met again; `ANY_RUN` takes any axes;
    - a formula whose names are all bound is evaluated, and must be the
      size;
    - a formula with one name not yet bound, `a*n + c`, is solved for it:
      the size less `c` must be a multiple of `a`, and `n` not negative;
    - any other formula waits for its names to be bound elsewhere, and is
      refused at once where no sizes of the names left can give the size
      (`a + b + 2` is never 1).

    The operands are read in order, each axis from the first, and every
    formula left waiting is tried again once a name is bound, until no
    name is. Any waiting axes that remain are solved jointly with Z3:
    a system with no solution is refused, and names forced to one
    unique integer are bound and propagation resumes. If `facts` are
    given and axes still wait, Z3 solves the remaining axes together
    with the facts, binding only names that appear in the patterns.

    Args:
        patterns: The symbolic shape of each operand, by name, as
            `as_shape` reads it: `{"x": ("batch", "2*c"), "w": "c, out"}`.
        actual: The concrete shape of each operand, by the same names: a
            tuple or a list of integers, not negative, as `arr.shape` is.
        known: Sizes already bound, by name, as `substitute` takes them,
            from a scope the shapes come from. Each is checked like a
            binding of the patterns, and is in the result.
        known_runs: The axes of runs already bound, by name: `{"B": (2,
            3)}`. Each is checked, and is in the result.
        facts: Facts about the names. The bindings must keep to them, as
            `Facts.holds` checks them; under `Unknown`, those bound so far.
            None states none.

    Returns:
        `Known(Bindings)` when every name is bound and every axis holds;
        `Refused` when the shapes cannot fit, with a refusal whose `kind`
        starts with `match-`; `Unknown` when they fit for some sizes and
        do not fix every name. Its `reason` names the names left, the
        axes that hold them and the names bound; it has no likely reading.

    Raises:
        TypeError: When `patterns`, `actual`, `known` or `known_runs` is
            not a mapping, an operand's name is not text, a concrete shape
            is not a tuple or a list, or a size is not an integer (a bool
            among them); when `facts` is neither a `Facts` nor None; when
            a pattern is not a shape, as `as_shape` says.
        ValueError: When `actual` leaves out an operand of `patterns`, or
            names one it does not hold; when a size is negative; when a
            pattern is not a shape, as `as_shape` says.
    """
    shapes = _patterns(patterns)
    concrete = _actual(actual, shapes)
    if facts is not None and not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    sizes: dict[str, int] = dict(_integers({} if known is None else known))
    origin = dict.fromkeys(sizes, "known")
    runs = _runs({} if known_runs is None else known_runs, "known_runs")
    run_origin = dict.fromkeys(runs, "known_runs")

    for name, pattern in shapes.items():
        got = concrete[name]
        at = run_at(pattern)
        fixed = len(pattern) - (at is not None)
        if (len(got) != fixed) if at is None else (len(got) < fixed):
            least = "" if at is None else "at least "
            return refused(
                "match-rank",
                f"{name}: {fmt_shape(got)} has {_axes(len(got))}, {fmt_shape(pattern)} has {least}{fixed}",
                sizes=(fixed, len(got)),
            )

    waiting: list[_Axis] = []
    for name, pattern in shapes.items():
        got = concrete[name]
        at = run_at(pattern)
        placed: list[tuple[int, Dim | Run]] = list(enumerate(pattern))
        if at is not None:
            after = len(pattern) - at - 1
            run = pattern[at]
            assert isinstance(run, Run)
            stretch = got[at:len(got) - after]
            if run.name is not None:
                held = runs.setdefault(run.name, stretch)
                run_origin.setdefault(run.name, name)
                if held != stretch:
                    was = f"{fmt_shape(held)} from {run_origin[run.name]}"
                    return refused(
                        "match-run",
                        f"{name}: *{run.name} is {fmt_shape(stretch)}, not {was}",
                        sizes=(held, stretch),
                    )
            placed = placed[:at] + [(len(got) - after + i, d) for i, d in enumerate(pattern[at + 1:])]
        for axis, size in placed:
            value = got[axis]
            if isinstance(size, AnyDim):
                continue
            if isinstance(size, int):
                if size != value:
                    return refused(
                        "match-size", f"{name} axis {axis}: {value} is not {size}", axis=axis, sizes=(size, value)
                    )
                continue
            assert isinstance(size, PolyForm)
            item = _Axis(name, axis, size, value)
            step = _step(item, sizes, origin)
            if isinstance(step, Refused):
                return step
            if step == _WAIT:
                waiting.append(item)

    def _drain() -> Refused | None:
        nonlocal waiting
        bound = True
        while waiting and bound:
            bound = False
            left = []
            for item in waiting:
                step = _step(item, sizes, origin)
                if isinstance(step, Refused):
                    return step
                if step == _WAIT:
                    left.append(item)
                bound = bound or step == _BOUND
            waiting = left
        return None

    drained = _drain()
    if drained is not None:
        return drained

    if waiting:
        clash = _clash(waiting, sizes, origin)
        if clash is not None:
            return clash
        solved = _smt_solve(waiting, sizes, origin)
        if isinstance(solved, Refused):
            return solved
        if solved:
            drained = _drain()
            if drained is not None:
                return drained
    if facts is not None:
        broken = _broken(facts, sizes, origin, runs, run_origin)
        if broken is not None:
            return broken
        if waiting:
            solved = _smt_solve(waiting, sizes, origin, facts=facts)
            if isinstance(solved, Refused):
                return solved
            if solved:
                drained = _drain()
                if drained is not None:
                    return drained
                broken = _broken(facts, sizes, origin, runs, run_origin)
                if broken is not None:
                    return broken
    if waiting:
        return Unknown(_open(waiting, sizes))
    return Known(Bindings(sizes, runs))


def _smt_solve(
    waiting: list[_Axis],
    sizes: dict[str, int],
    origin: dict[str, str],
    *,
    facts: Facts | None = None,
) -> Refused | bool:
    """Solve waiting axes (optionally with `facts`) via Z3; bind uniquely pinned pattern names."""
    from . import _smt

    eqs: list[tuple[Dim | int, Dim | int]] = []
    free_names: set[str] = set()
    by_name: dict[str, list[str]] = {}
    for item in waiting:
        rest = forms.substitute(item.size, sizes)
        eqs.append((rest, item.actual))
        # A name may leave the formula with the sizes in it, as `m` leaves `n*m` where `n` is 0, and the facts fix it.
        for n in forms.names(item.size):
            if n not in sizes:
                free_names.add(n)
                by_name.setdefault(n, []).append(item.where)
    stated = facts._stated if facts is not None else ()
    if facts is not None:
        # Constrain already-bound names in Z3 as well so facts linking them to free names apply.
        for name, value in sizes.items():
            eqs.append((forms.atom(name), value))
    verdict, pinned = _smt.solve_unique(eqs, free_names, stated=stated)
    if verdict == "unsat":
        axes = "; ".join(
            f"{item.where}: {item.actual} = {fmt(normalize(forms.substitute(item.size, sizes)))}" for item in waiting
        )
        if facts is not None:
            return refused("match-facts", f"no sizes satisfy {axes} and {facts!r}")
        return refused("match-size", f"no sizes satisfy {axes}")
    if not pinned:
        return False
    for name, value in pinned.items():
        sizes[name] = value
        where = ", ".join(dict.fromkeys(by_name[name]))
        origin[name] = where if facts is None else f"{where} and facts"
    return True


def _step(item: _Axis, sizes: dict[str, int], origin: dict[str, str]) -> Refused | str:
    """Check one axis whose pattern is a formula, or bind the one name it leaves.

    Returns:
        A refusal; `_DONE` when the axis holds under the bindings; `_BOUND`
        when it bound a name, and then holds; `_WAIT` when it needs more
        names bound.
    """
    form, value = item.size, item.actual
    named = forms.names(form)
    free = [n for n in named if n not in sizes]
    if not free:
        found = forms.evaluate(form, sizes)
        if found == value:
            return _DONE
        given = _given(named, sizes, origin)
        if found < 0:
            return refused(
                "match-negative",
                f"{item.where}: {fmt(form)} is {found} {given}, and no size is negative",
                axis=item.axis,
                sizes=(found, value),
            )
        if forms.as_name(form) is not None:
            return refused(
                "match-name", f"{item.where}: {value} is not {fmt(form)}, {given}", axis=item.axis, sizes=(found, value)
            )
        return refused(
            "match-size",
            f"{item.where}: {value} is not {fmt(form)}, which is {found} {given}",
            axis=item.axis,
            sizes=(found, value),
        )
    rest = forms.substitute(form, sizes)
    given = _given(named, sizes, origin, lead=", ")
    linear = forms.as_linear(rest) if len(free) == 1 else None
    if linear is not None:
        name, times, plus = linear
        share, left = divmod(value - plus, times)
        if left:
            top, bottom = (value - plus, times) if times > 0 else (plus - value, -times)
            return refused(
                "match-divisible",
                f"{item.where}: {value} is not {fmt(form)} for any size {name}{given}: {name} would be {top}/{bottom}",
                axis=item.axis,
                sizes=(normalize(rest), value),
            )
        if share < 0:
            return refused(
                "match-negative",
                f"{item.where}: {value} is not {fmt(form)} for any size {name}{given}: {name} would be {share}",
                axis=item.axis,
                sizes=(normalize(rest), value),
            )
        sizes[name] = share
        origin[name] = item.where
        return _BOUND
    if not forms.can_equal(rest, value):
        some = f"size {free[0]}" if len(free) == 1 else "sizes of " + ", ".join(free)
        return refused(
            "match-size",
            f"{item.where}: {value} is not {fmt(form)} for any {some}{given}",
            axis=item.axis,
            sizes=(normalize(rest), value),
        )
    return _WAIT


def _clash(waiting: list[_Axis], sizes: Mapping[str, int], origin: Mapping[str, str]) -> Refused | None:
    """The refusal of two axes left waiting with one formula and two sizes, or None."""
    seen: dict[PolyForm, _Axis] = {}
    for item in waiting:
        rest = forms.substitute(item.size, sizes)
        first = seen.setdefault(rest, item)
        if first.actual != item.actual:
            given = _given(forms.names(item.size), sizes, origin, lead=", ")
            return refused(
                "match-size",
                f"{item.where}: {item.actual} is not {fmt(item.size)}{given}, "
                f"which {first.where} gives as {first.actual}",
                axis=item.axis,
                sizes=(first.actual, item.actual),
            )
    return None


def _broken(
    facts: Facts,
    sizes: Mapping[str, int],
    origin: Mapping[str, str],
    runs: Mapping[str, tuple[int, ...]],
    run_origin: Mapping[str, str],
) -> Refused | None:
    """The refusal of bindings that break the facts, or None."""
    if facts.holds(sizes, runs):
        return None
    for name, value in sizes.items():
        if not facts.holds({name: value}):
            why = f"{name} = {value} from {origin[name]}"
            break
    else:
        for name, axes in runs.items():
            if not facts.holds({}, {name: axes}):
                why = f"*{name} = {fmt_shape(axes)} from {run_origin[name]}"
                break
        else:
            why = ", ".join(f"{name} = {value} from {origin[name]}" for name, value in sizes.items())
    return refused("match-facts", f"{why} breaks {facts!r}")


def _open(waiting: list[_Axis], sizes: Mapping[str, int]) -> str:
    """The reason of an `Unknown`: the names left, the axes that hold them, and the names bound."""
    left = sorted({n for item in waiting for n in forms.names(item.size) if n not in sizes})
    axes = "; ".join(
        f"{item.where} is {item.actual} = {fmt(normalize(forms.substitute(item.size, sizes)))}" for item in waiting
    )
    bound = ", ".join(f"{name} = {value}" for name, value in sorted(sizes.items()))
    return f"the shapes do not fix {', '.join(left)}: {axes}" + (f"; bound: {bound}" if bound else "")


def _given(named: Sequence[str], sizes: Mapping[str, int], origin: Mapping[str, str], lead: str = "") -> str:
    """The bindings of the names a formula reads, and where each came from: `with c = 3 from w axis 0`."""
    held = [f"{n} = {sizes[n]} from {origin[n]}" for n in named if n in sizes]
    return f"{lead}with {', '.join(held)}" if held else ""


def _axes(count: int) -> str:
    return "1 axis" if count == 1 else f"{count} axes"


def _patterns(patterns: Mapping[str, ShapeLike | str]) -> dict[str, Shape]:
    """Each operand's pattern, read by `as_shape`."""
    if not isinstance(patterns, Mapping):
        raise TypeError(f"patterns must be a mapping from operand names to shapes, not {type(patterns).__name__}")
    out: dict[str, Shape] = {}
    for name, pattern in patterns.items():
        if type(name) is not str:
            raise TypeError(f"an operand's name is a str, not {type(name).__name__}")
        out[name] = as_shape(pattern)
    return out


def _actual(actual: Mapping[str, Sequence[int]], shapes: Mapping[str, Shape]) -> dict[str, tuple[int, ...]]:
    """Each operand's concrete shape, checked to be integers that are not negative, for the operands of `shapes`."""
    if not isinstance(actual, Mapping):
        raise TypeError(f"actual must be a mapping from operand names to shapes, not {type(actual).__name__}")
    missing = [name for name in shapes if name not in actual]
    if missing:
        raise ValueError(f"actual has no shape for {', '.join(map(repr, missing))}")
    extra = [name for name in actual if name not in shapes]
    if extra:
        raise ValueError(f"actual has a shape for {', '.join(map(repr, extra))}, which patterns do not name")
    return {name: _concrete(actual[name], f"the shape of {name!r}") for name in shapes}


def _runs(runs: Mapping[str, Sequence[int]], what: str) -> dict[str, tuple[int, ...]]:
    """The axes of runs by name, each name read as `Run` reads it and each size checked."""
    if not isinstance(runs, Mapping):
        raise TypeError(f"{what} must be a mapping from run names to shapes, not {type(runs).__name__}")
    out: dict[str, tuple[int, ...]] = {}
    for name, axes in _run_sizes(runs).items():
        if type(name) is not str:
            raise TypeError(f"a run's name is a str, not {type(name).__name__}")
        held = Run(name).name
        assert held is not None
        out[held] = _concrete(axes, f"the axes of *{held}")
    return out


def _concrete(value: Any, what: str) -> tuple[int, ...]:
    """A concrete shape: a tuple or a list of integers, not negative."""
    if not isinstance(value, (tuple, list)):
        raise TypeError(f"{what} is a tuple or a list of integers, not {type(value).__name__}")
    out = []
    for size in value:
        if not is_scalar_int(size):
            raise TypeError(f"{what} holds {size!r}, not an integer")
        whole = int(size)
        if whole < 0:
            raise ValueError(f"{what} holds {whole}, and a size is not negative")
        out.append(whole)
    return tuple(out)
