"""Rules that remove, add or reorder axes: reductions, running totals, transposes, squeezes."""
from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from functools import partial
from typing import NamedTuple, cast

from ._assemble import apart_when_large, assemble, guarded, nonempty_split
from ._cases import Later, either, later, with_cases
from ._context import ACTIVE, LIBRARY, current
from ._gate import gated, ungated
from ._libraries.records import (
    AxesTaken,
    Decision,
    Empty,
    EmptyTuple,
    Library,
    Reduction,
    RepeatedAxisOrder,
    SqueezeOther,
    ZeroDAxis,
)
from ._read import (
    C_INT,
    INTP,
    axes_listed,
    casts,
    integer,
    is_bool,
    is_one,
    keepdims_read,
    one_axis,
    ravelled,
    several_axes,
    wide_axes,
)
from ._runs import in_run, min_rank, place, settle
from .cases import FALSE, TRUE, Condition, compare
from .dims import (
    AnyDim,
    Dim,
    Run,
    Shape,
    ShapeLike,
    Sizes,
    as_shape,
    at_least,
    at_most,
    fmt,
    fmt_shape,
    prod,
    ranked,
    run_at,
)
from .facts import Facts, uses_facts
from .outcome import Known, Outcome, Refused, Unknown, refused

Axis = int | Sequence[int] | None
"""An `axis` argument: one axis, several, or None."""


@gated
def normalize_axis(axis: int, rank: int) -> int | Refused:
    """Bring one axis into `range(rank)`, the way NumPy counts from the end.

    Args:
        axis: The axis, negative to count from the last.
        rank: The number of axes.

    Returns:
        The axis as a non-negative index, or the refusal NumPy's
        `AxisError` stands for. Under NumPy, an axis that does not fit a C
        `int` is refused as `argument-overflow`, with the `OverflowError`
        of NumPy's `normalize_axis_index`.
    """
    axis = _index(axis)
    if not -C_INT <= axis < C_INT and LIBRARY.get().arguments.c_integers is not None:
        return refused("argument-overflow", f"axis {axis} does not fit a C int", "OverflowError")
    return _normalize_axis(axis, rank)


def _normalize_axis(axis: int, rank: int) -> int | Refused:
    """`normalize_axis` as the rules use it, once they have read the axis: every integer is in range or not."""
    axis = _index(axis)
    if not -rank <= axis < rank:
        return refused(
            "axis-out-of-range",
            f"axis {axis} is out of bounds for an array of {rank} dimension{'s' if rank != 1 else ''}",
            "AxisError",
            axis=axis,
        )
    return axis % rank if rank else 0


@gated
def normalize_axes(axis: Axis, rank: int) -> tuple[int, ...] | Refused:
    """Bring an `axis` argument to a tuple of distinct non-negative axes.

    Every axis is brought into range before one named twice is looked
    for, as NumPy's `normalize_axis_tuple` and its reductions do: `(0, 0, 5)`
    of two axes is refused for axis 5.

    Args:
        axis: One axis, several, or None for all of them.
        rank: The number of axes.

    Returns:
        The axes in the order given, or the refusal for an axis out of
        range (`AxisError`) or named twice (`ValueError`). Under NumPy, an
        axis that does not fit a C `int` is refused as `argument-overflow`
        when it is reached, with the `OverflowError` of NumPy's
        `normalize_axis_tuple`: `(5, 2**70)` of one axis is refused for
        axis 5, and `(2**70, 5)` for the overflow.
    """
    if axis is None:
        return tuple(range(rank))
    wanted = (axis,) if _is_one_axis(axis) else tuple(cast(Sequence[int], axis))
    for one in wanted:
        fixed = _normalize_axis_rule(_index(one), rank)
        if isinstance(fixed, Refused):
            return fixed
    return _in_turn(axis, rank)


def _in_turn(axis: Axis, rank: int) -> tuple[int, ...] | Refused:
    """`normalize_axes` with the axes walked in turn, each brought into range and then compared with those before it.

    NumPy's `squeeze` and `transpose` check in this order, so `(0, 0, 5)`
    is refused for axis 0 named twice.
    """
    if axis is None:
        return tuple(range(rank))
    wanted = (axis,) if _is_one_axis(axis) else tuple(cast(Sequence[int], axis))
    out: list[int] = []
    for one in wanted:
        fixed = _normalize_axis(_index(one), rank)
        if isinstance(fixed, Refused):
            return fixed
        if fixed in out:
            return refused("axis-repeated", f"axis {one} is named twice", axis=_index(one))
        out.append(fixed)
    return tuple(out)


@gated
@uses_facts
def reduce(
    shape: ShapeLike | str,
    axis: Axis = None,
    keepdims: bool = False,
    *,
    needs_elements: bool = False,
    scalar_axis: bool = True,
    facts: Facts | None = None,
) -> Outcome[Shape]:
    """The shape of a reduction: `sum`, `prod`, `any`, `max`, `mean`, and the like.

    For a shape with a run of axes, an axis is settled when it falls before
    the run, counted from the front, or after it, counted from the back:
    `axis=-1` of `(*B, n)` is `n` for every length of `B`, and `axis=0`
    is not. The run is kept in the result.

    Args:
        shape: The shape of the operand.
        axis: The axis or axes reduced, or None for all of them.
        keepdims: Keep each reduced axis with size 1.
        needs_elements: True for a reduction with no value for an empty
            input (`max`, `min`, `ptp`): NumPy raises `ValueError` when
            the axes reduced hold no element.
        scalar_axis: Whether the function accepts `axis=0` or `axis=-1`
            for an array with no axes, where the axis names nothing.
            `sum`, `prod`, `max`, `min`, `any`, `all`, `ptp` and
            `count_nonzero` do. Pass False for `mean`, `std`, `var`,
            `median` and `average`, which raise `AxisError` there.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the result. `Unknown`, with that shape as the likely
        answer, where the library's reductions answer differently: under
        torch, a tuple of axes, which `torch.max` refuses and `torch.amax`
        takes; `axis=()`, every axis for `sum` and none for `any`;
        `keepdims=True`, which `torch.count_nonzero` does not take; and
        `keepdims=True` with no axis, which `torch.max` refuses. Under
        JAX, `keepdims=True` on an array with no axes, which `median`
        gives one axis. Ask `reduce_shape` by name there.

    Raises:
        TypeError: When an axis is not an integer. A bool is not one.
    """
    library = LIBRARY.get()
    spelled = several_axes("reduce", axis)
    if spelled is not None:
        return spelled
    # NumPy's reductions written in C convert `keepdims` before the axes.
    kept = keepdims_read("reduce", keepdims)
    if isinstance(kept, (Refused, Unknown)):
        return kept
    in_turn = library.axes.reduce_repeated_axis is not RepeatedAxisOrder.RANGE_FIRST
    wide = wide_axes("reduce", axis, _rank(shape, axis), in_turn)
    if wide is not None:
        return wide
    keepdims = kept
    return _family(library, False, shape, axis, keepdims, _reduce(shape, axis, keepdims, needs_elements, scalar_axis))


_ARG_REDUCTIONS = frozenset({"argmax", "argmin", "nanargmax", "nanargmin"})
"""The reductions `arg_reduce` stands for; `reduce` stands for the others."""


class _Difference(NamedTuple):
    """A way the members of a family of reductions may answer one call differently: one row of `_DIFFERENCES`."""

    fields: tuple[str, ...]
    """The fields of the members' `ReductionRule`s: they differ where any of them is not one value among them."""
    asked: Callable[[ShapeLike | str, Axis, bool], bool]
    """Whether a call, `(shape, axis, keepdims)` with `keepdims` read, is one the fields decide."""
    reason: str
    keeps_likely: bool
    """Whether the family's answer stays the likely reading: not where the members read the axes otherwise."""


def _tuple_of_axes(axis: Axis) -> bool:
    return axis is not None and not _is_one_axis(axis)


_DIFFERENCES: tuple[_Difference, ...] = (
    _Difference(
        ("empty_tuple",),
        lambda shape, axis, keepdims: _tuple_of_axes(axis) and not axis,
        "axis=(), which is every axis for some and none for others",
        False,
    ),
    _Difference(
        ("axes", "repeated_axis"),
        lambda shape, axis, keepdims: _tuple_of_axes(axis),
        "a tuple of axes, which some take and some refuse",
        True,
    ),
    _Difference(
        ("keepdims_taken",),
        lambda shape, axis, keepdims: keepdims,
        "keepdims=True, which some do not take",
        True,
    ),
    _Difference(
        ("keepdims_needs_an_axis",),
        lambda shape, axis, keepdims: keepdims and axis is None,
        "keepdims=True with no axis, which some refuse",
        True,
    ),
    _Difference(
        ("keepdims_scalar_one",),
        lambda shape, axis, keepdims: keepdims and as_shape(shape) == (),
        "keepdims=True on an array with no axes, which some give one axis",
        True,
    ),
)
"""Where the members of a family of reductions differ, in the order `reduce` and `arg_reduce` ask: the first that
applies to a call answers `Unknown`. `axis=()` comes first, since its members read the axes otherwise."""

_READ_WITH_A_TUPLE = frozenset({"repeated_axis", "empty_tuple"})
"""The fields of a reduction read only where it takes a tuple of axes (`AxesTaken.ANY`)."""


@functools.cache
def _members_differ(library: Library, arg: bool, field: str) -> bool:
    """Whether the members of a family of `library`'s reductions hold `field` at more than one value.

    The family is that of `arg_reduce` with `arg`, that of `reduce`
    without. A field read only beside a tuple of axes is compared among
    the members that take one.
    """
    rules = [rule for name, rule in library.reductions.items() if (name in _ARG_REDUCTIONS) == arg]
    if field in _READ_WITH_A_TUPLE:
        rules = [rule for rule in rules if rule.axes is AxesTaken.ANY]
    return len({getattr(rule, field) for rule in rules}) > 1


@functools.cache
def _members_need_an_element(library: Library, arg: bool) -> bool:
    """Whether every member of a family of `library`'s reductions refuses an empty array (`Empty.REFUSE_ANY_EMPTY`).

    The family is that of `arg_reduce` with `arg`, that of `reduce`
    without, as `_members_differ` reads it.
    """
    rules = [rule for name, rule in library.reductions.items() if (name in _ARG_REDUCTIONS) == arg]
    return bool(rules) and all(rule.empty is Empty.REFUSE_ANY_EMPTY for rule in rules)


def _family(
    library: Library, arg: bool, shape: ShapeLike | str, axis: Axis, keepdims: bool, answer: Outcome[Shape]
) -> Outcome[Shape]:
    """`answer` of the family `reduce` (or with `arg`, `arg_reduce`) stands for, or `Unknown` where its members differ.

    The first row of `_DIFFERENCES` that applies to the call and whose
    fields the members of `library`'s family hold at several values
    answers, with `answer` as the likely reading where the row keeps it.
    """
    for difference in _DIFFERENCES:
        if difference.asked(shape, axis, keepdims) and any(
            _members_differ(library, arg, field) for field in difference.fields
        ):
            likely = (answer.likely if isinstance(answer, Unknown) else answer) if difference.keeps_likely else None
            family = "arg reductions" if arg else "reductions"
            reason = f"the {family} of {library.name} differ for {difference.reason}: ask reduce_shape by name"
            return Unknown(reason, likely)
    return answer


def _reduce(
    shape: ShapeLike | str, axis: Axis, keepdims: bool, needs_elements: bool, scalar_axis: bool,
    range_first: bool | None = None, empty_refusal: Refused | None = None,
) -> Outcome[Shape]:
    """`reduce`, for `reduce_shape` to call without the keywords and the facts again.

    `range_first` is the reduction's own order, None for the library's.
    """
    operand = as_shape(shape)
    if range_first is None:
        range_first = LIBRARY.get().axes.reduce_repeated_axis is RepeatedAxisOrder.RANGE_FIRST
    if Run in map(type, operand):
        found = _settled_axes("reduce", operand, cast(int, run_at(operand)), axis, range_first=range_first)
        if not isinstance(found, tuple):
            if axis is None and not keepdims:
                # Every axis goes, the run's too.
                return _with_run_reduced(operand, needs_elements)
            if axis is None:
                return Unknown(f"reduce with keepdims: the run of {fmt_shape(operand)} becomes as many 1s, "
                               "which have no spelling")
            return found
        axes = found
    else:
        wanted = axis if operand else _no_axes(axis, scalar_axis, range_first)
        if isinstance(wanted, Refused):
            return wanted
        axes_found = (_normalize_axes if range_first else _in_turn)(wanted, len(operand))
        if isinstance(axes_found, Refused):
            return axes_found
        axes = axes_found
    out: Shape = tuple(
        d if i not in axes else 1
        for i, d in enumerate(operand)
        if keepdims or i not in axes
    )
    if not needs_elements:
        return Known(out)
    return _needing_elements(cast("list[Dim]", [operand[i] for i in axes]), out, empty_refusal)


@gated
@uses_facts
def arg_reduce(
    shape: ShapeLike | str, axis: int | None = None, keepdims: bool = False, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `argmax` or `argmin`.

    Args:
        shape: The shape of the operand.
        axis: The one axis searched, or None to search the flattened array.
        keepdims: Keep the searched axes with size 1.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the result. NumPy raises `ValueError` for an empty
        search, and this answers `Refused` there.
    """
    if axis is not None and not _is_one_axis(axis):
        return refused("axis-not-integer", "argmax and argmin take one axis", "TypeError")
    if ravelled("arg_reduce", axis):
        axis = None
    wide = wide_axes("arg_reduce", axis)
    if wide is not None:
        return wide
    kept = keepdims_read("arg_reduce", keepdims)
    if isinstance(kept, (Refused, Unknown)):
        return kept
    keepdims = kept
    # Not `reduce`'s family, whose doubts are of the other reductions: torch's `max` refuses `keepdims=True` with
    # no axis, and its `argmax` takes it.
    library = LIBRARY.get()
    answer = _family(library, True, shape, axis, keepdims, _reduce(shape, axis, keepdims, True, True))
    if _members_need_an_element(library, True) and not isinstance(answer, Refused):
        # MLX's `argmax` and `argmin` refuse an empty array whatever the axis searched.
        answer = _holding_an_element("arg_reduce", shape, answer)
    return answer


def reduce_shape_names() -> tuple[str, ...]:
    """The reductions `reduce_shape` knows, by their NumPy names.

    Returns:
        The names, sorted.
    """
    return tuple(sorted(current().reductions))


@gated
@uses_facts
def reduce_shape(
    name: str, shape: ShapeLike | str, axis: Axis = None, keepdims: bool = False, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of a reduction, by the name NumPy gives it.

    The reductions agree on the shape of a valid call and differ in what
    they refuse. `numpy.max` raises for an empty axis and `numpy.sum`
    does not. `numpy.mean` and `numpy.median` raise for `axis=0` on an
    array with no axes, where `numpy.sum` and `numpy.nanmean` accept it.
    `numpy.argmax` takes one axis only. `numpy.average` raises
    `ZeroDivisionError` when its result has no elements. `numpy.nanmean`,
    `numpy.nanstd` and `numpy.nanvar` accept `axis=0` on an array with
    no axes when it holds floats and raise when it holds integers, so
    the answer there is `Unknown`. So is `numpy.median` over several
    axes, or over none, when an axis that stays may have size 0: NumPy
    before 2.5 raises there. This rule knows which is which, so a
    caller does not pass the flags of `reduce` itself.

    The shape assumes an element type the reduction accepts: `numpy.ptp`
    of a `bool` array and `numpy.quantile` of a `bool` or complex array
    raise `TypeError` whatever the shape. `reduce_dtype` is the check for
    the element type.

    Args:
        name: The reduction's NumPy name: `"sum"`, `"nanmax"`, `"median"`.
            `reduce_shape_names` lists them.
        shape: The shape of the operand.
        axis: The axis or axes reduced, or None for all of them.
        keepdims: Keep each reduced axis with size 1.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the result. `Unknown` when the name is not covered.

    Raises:
        TypeError: When an axis is not an integer. A bool is not one.

    Example:
        >>> from shaperules import reduce_shape
        >>> reduce_shape("sum", (), axis=0)
        Known(value=())
        >>> reduce_shape("median", (), axis=0).refusal.raises
        'AxisError'
        >>> reduce_shape("max", (0, 3), axis=0).refusal.kind
        'reduce-empty'
    """
    library = LIBRARY.get()
    plans = _PLANS.get(library)
    plan = (_plans(library) if plans is None else plans).get(name)
    if plan is None:
        return Unknown(f"reduction {name!r} is not covered")
    rule = f"reduce_shape:{name}"
    answer = _reduce_shape(name, plan, rule, shape, axis, keepdims)
    if rule in library.arguments.empty_in_c:
        return _empty_in_c(name, shape, axis, keepdims, answer)
    return answer


def _reduce_shape(
    name: str, plan: _Plan, rule: str, shape: ShapeLike | str, axis: Axis, keepdims: bool
) -> Outcome[Shape]:
    """`reduce_shape` of a covered reduction, as it reads its arguments where the array holds an element."""
    library = LIBRARY.get()
    spelled = several_axes(rule, axis)
    if spelled is not None:
        return spelled
    # A reduction of one axis refuses a sequence before it reads the axes in it.
    reads_axes = plan.one_axis is None or axis is None or _is_one_axis(axis)
    if reads_axes and ravelled(rule, axis):
        axis = None
    axes_first = rule in library.arguments.keepdims_after_range
    if not axes_first:
        # A reduction written in C converts `keepdims` before the axes.
        kept = keepdims_read(rule, keepdims, axis is None)
        if isinstance(kept, (Refused, Unknown)):
            return kept
    if reads_axes:
        range_first = plan.range_first
        if range_first is None:
            range_first = library.axes.reduce_repeated_axis is RepeatedAxisOrder.RANGE_FIRST
        wide = wide_axes(rule, axis, _rank(shape, axis), not range_first)
        if wide is not None:
            return wide
    if axes_first:
        kept = keepdims_read(rule, keepdims, axis is None)
        if isinstance(kept, (Refused, Unknown)):
            # NumPy's `mean`, `var` and the rest bring each axis into range in Python, and all but `mean` look for
            # one named twice, before the reduction in C converts `keepdims`.
            if axis is not None and reads_axes:
                early = _reduce(shape, axis, False, False, plan.scalar_axis, plan.range_first)
                kinds = {"axis-out-of-range"}
                if rule in library.arguments.keepdims_after_repeated:
                    kinds.add("axis-repeated")
                if isinstance(early, Refused) and early.refusal.kind in kinds:
                    return early
            return kept
    keepdims = kept
    if keepdims and not plan.keepdims_taken:
        return Unknown(f"{library.name}'s {name} takes no keepdims: keepdims=True has no counterpart")
    if keepdims and axis is None and plan.keepdims_needs_an_axis:
        return refused("keepdims-no-axis", f"{name} keeps the dims only of an axis given", "TypeError")
    if axis is not None and not isinstance(axis, int) and not _is_one_axis(axis):
        if plan.one_axis is not None:
            return _one_axis(name, plan.one_axis, shape, axis)
        if plan.empty_tuple_all and not axis:
            axis = None
    # The reasons given for `DEPENDS` here and in `_one_axis` and `_several_axes_empty_kept` are NumPy's,
    # the one library that has these values; a library that has them too brings its own words.
    if (
        plan.scalar_axis_depends
        and axis is not None
        and _names_nothing(axis)
        and not as_shape(shape)
        and library.axes.zero_d is ZeroDAxis.PER_FUNCTION
    ):
        reduced = _reduce(shape, axis, keepdims, plan.needs_elements, True, plan.range_first)
        taken = _after(name, plan, shape, axis, keepdims, reduced)
        return Unknown(
            f"{name} of an array with no axes takes axis={_index(axis)} for a float array "
            "and raises AxisError for an integer one",
            taken.likely if isinstance(taken, Unknown) else taken,
        )
    needs_elements = plan.needs_elements or (plan.on_an_axis and axis is not None)
    empty_refusal = (
        refused("quantile-empty", f"{name}: the axes reduced hold no element", "IndexError")
        if plan.index_empty else None
    )
    answer = _reduce(shape, axis, keepdims, needs_elements, plan.scalar_axis, plan.range_first, empty_refusal)
    return answer if plan.plain else _after(name, plan, shape, axis, keepdims, answer)


_IN_C = "reduce_shape:nanmean"
"""The reduction NumPy's `nanmedian` and the `nan` quantiles hand an empty array to (`Arguments.empty_in_c`)."""


def _empty_in_c(
    name: str, shape: ShapeLike | str, axis: Axis, keepdims: object, answer: Outcome[Shape]
) -> Outcome[Shape]:
    """The answer of a reduction that hands an empty array to `nanmean`, as NumPy's `nanmedian` does.

    `nanmean` of a float array reads `keepdims` and then the axis as `sum`
    does; of an integer array it reads an axis from 2**31 as `mean` does,
    `OverflowError`, which is `Unknown` here. Where the array may hold
    an element, a refusal of these readings is `Unknown`, likely the
    answer for an array that does.
    """
    operand = as_shape(shape)
    sizes = [d for d in operand if not isinstance(d, Run)]
    if len(sizes) == len(operand) and all(at_least(d, 1) for d in sizes):
        return answer
    kept = keepdims_read(_IN_C, keepdims)
    found: Outcome[Shape] | None = kept if isinstance(kept, (Refused, Unknown)) else None
    if found is None and axis is not None:
        found = several_axes(_IN_C, axis)
    if found is None and axis is not None:
        wide = wide_axes(_IN_C, axis)
        if wide is not None and wide.refusal.raises != "OverflowError":
            found = Unknown(
                f"{name} of an empty array refuses an axis from 2**31 with {wide.refusal.raises} for a float array "
                "and OverflowError for an integer one",
                wide,
            )
        else:
            found = wide
    if found is None:
        return answer
    message = f"{name} of an empty array reads its axis and keepdims as nanmean"
    if isinstance(found, Refused):
        text = found.refusal.message.removeprefix("nanmean: ")
        found = refused(found.refusal.kind, f"{message}: {text}", found.refusal.raises)
    got = guarded(operand, found, answer, lambda listing: f"{message}, and {listing} may be 0")
    if (
        isinstance(got, Unknown)
        and len(sizes) == len(operand)
        and _settled_outcome(found)
        and _settled_outcome(answer)
    ):
        return with_cases(
            got,
            [partial(nonempty_split, cast(Sizes, operand), cast("Known[Sizes] | Refused", answer),
                     cast("Known[Sizes] | Refused", found))],
        )
    return got


class _Plan(NamedTuple):
    """A `Reduction` record as the plain values `reduce_shape` tests, so a call pays no enum comparison."""

    one_axis: AxesTaken | None
    """None where any axes are taken."""
    needs_elements: bool
    index_empty: bool
    zero_division: bool
    on_an_axis: bool
    """Whether the axes reduced must hold an element only where an axis is given."""
    any_empty: bool
    """Whether the array must hold an element, whatever the axes reduced."""
    keepdims_needs_an_axis: bool
    keepdims_taken: bool
    scalar_axis: bool
    """Whether `axis=0` on no axes is taken, where it does not depend."""
    scalar_axis_depends: bool
    empty_tuple_all: bool
    keepdims_scalar_one: bool
    several_axes_empty_kept: Decision | None
    """None where it is taken."""
    range_first: bool | None
    """The reduction's own order of an axis named twice and one out of range; None for the library's."""
    plain: bool
    """Whether the answer of `reduce` stands as it is, with nothing for `_after` to change."""


def _plan(rule: Reduction) -> _Plan:
    several = rule.several_axes_empty_kept
    return _Plan(
        one_axis=None if rule.axes is AxesTaken.ANY else rule.axes,
        needs_elements=rule.empty is Empty.REFUSE or rule.empty is Empty.REFUSE_INDEX,
        index_empty=rule.empty is Empty.REFUSE_INDEX,
        zero_division=rule.empty is Empty.RESULT_ZERO_DIVISION,
        on_an_axis=rule.empty is Empty.REFUSE_ON_AN_AXIS,
        any_empty=rule.empty is Empty.REFUSE_ANY_EMPTY,
        keepdims_needs_an_axis=rule.keepdims_needs_an_axis,
        keepdims_taken=rule.keepdims_taken,
        scalar_axis=rule.scalar_axis is not Decision.REFUSE,
        scalar_axis_depends=rule.scalar_axis is Decision.DEPENDS,
        empty_tuple_all=rule.empty_tuple is EmptyTuple.ALL,
        keepdims_scalar_one=rule.keepdims_scalar_one,
        several_axes_empty_kept=None if several is Decision.ACCEPT else several,
        range_first=None if rule.repeated_axis is None else rule.repeated_axis is RepeatedAxisOrder.RANGE_FIRST,
        plain=rule.empty in (Empty.FINE, Empty.REFUSE, Empty.REFUSE_ON_AN_AXIS)
        and not rule.keepdims_scalar_one
        and several is Decision.ACCEPT,
    )


# Each library's plans, by the library: a profile is hashed by identity, and there are few.
_PLANS: dict[Library, dict[str, _Plan]] = {}


def _plans(library: Library) -> dict[str, _Plan]:
    plans = _PLANS.get(library)
    if plans is None:
        plans = _PLANS[library] = {name: _plan(rule) for name, rule in library.reductions.items()}
    return plans


def _one_axis(name: str, taken: AxesTaken, shape: ShapeLike | str, axis: Sequence[int]) -> Outcome[Shape]:
    """A tuple of axes to a reduction that takes one: refused, for a reason that may depend on the element type."""
    several = refused("axis-not-integer", f"{name} takes one axis", "TypeError")
    if taken is AxesTaken.ONE:
        return several
    operand = as_shape(shape)
    at = run_at(operand)
    valid = _normalize_axes(axis, len(operand)) if at is None else _settled_axes(name, operand, at, axis)
    if not isinstance(valid, tuple):
        # NumPy looks for NaN along the axes first, for a float array.
        return Unknown(
            f"{name} of axes that are not valid raises AxisError or ValueError for a float array "
            "and TypeError for an integer one",
            several,
        )
    return several


def _after(
    name: str, plan: _Plan, shape: ShapeLike | str, axis: Axis, keepdims: bool, answer: Outcome[Shape]
) -> Outcome[Shape]:
    """The answer of `reduce`, changed where the record says more of empty arrays and arrays with no axes."""
    if plan.index_empty and isinstance(answer, Refused) and answer.refusal.kind == "reduce-empty":
        answer = refused("quantile-empty", f"{name}: the axes reduced hold no element", "IndexError")
    if plan.zero_division and isinstance(answer, Known):
        answer = _with_an_element(name, answer.value)
    if plan.any_empty and not isinstance(answer, Refused):
        answer = _holding_an_element(name, shape, answer)
    if plan.keepdims_scalar_one and keepdims and isinstance(answer, Known) and not as_shape(shape):
        answer = Known((1,))
    if plan.several_axes_empty_kept is None:
        return answer
    return _several_axes_empty_kept(name, plan.several_axes_empty_kept, shape, axis, answer)


def _several_axes_empty_kept(
    name: str, decision: Decision, shape: ShapeLike | str, axis: Axis, answer: Outcome[Shape]
) -> Outcome[Shape]:
    """A reduction over several axes, or none, that may keep an axis of size 0, where the library does not take it.

    NumPy 2.1 to 2.4 run `median` and the quantiles through one helper
    that raises `ValueError` there, and NumPy 2.5 gives the answer the
    other reductions give: `DEPENDS`, where the answer is `Unknown` and
    the likely reading is the newer one. A library that always raises
    there is `REFUSE`: refused where a kept axis is 0, and `Unknown`
    where one may be.
    """
    if axis is None or _is_one_axis(axis):
        return answer
    operand = as_shape(shape)
    at = run_at(operand)
    axes = _normalize_axes(axis, len(operand)) if at is None else _settled_axes(name, operand, at, axis)
    if not isinstance(axes, tuple):
        return answer
    kept = [d for i, d in enumerate(operand) if i not in axes]
    if len(axes) == 1 or all(not isinstance(d, Run) and at_least(d, 1) for d in kept):
        return answer
    if isinstance(answer, Unknown):
        # Where a kept axis may be empty, the non-empty branch still depends on the NumPy version,
        # so the cases of the reduced axes alone do not hold across versions.
        return Unknown(answer.reason, answer.likely, answer.doubts, answer.partial)
    if decision is Decision.REFUSE:
        message = f"{name} over several axes or none raises ValueError when an axis kept is empty"
        if any(not isinstance(d, Run) and at_most(d, 0) for d in kept):
            return refused("reduce-empty-kept", message, "ValueError")
        return Unknown(message, answer)
    return Unknown(
        f"{name} over several axes or none, with an empty axis kept, is a ValueError before NumPy 2.5",
        answer,
    )


def _settled_outcome(outcome: Outcome[Shape]) -> bool:
    """Whether an outcome can stand as a case: a refusal, or a `Known` shape with no run of axes."""
    return isinstance(outcome, Refused) or (isinstance(outcome, Known) and run_at(outcome.value) is None)


def _with_an_element(name: str, out: Shape) -> Outcome[Shape]:
    """A reduction that divides by the number of results, as `numpy.average` does: none is a ZeroDivisionError."""
    refusal = refused("average-empty", f"{name}: the result has no elements", "ZeroDivisionError")
    answer = guarded(
        out,
        refusal,
        Known(out),
        lambda listing: f"{name} needs a result with an element: {listing} must not be 0",
    )
    if isinstance(answer, Unknown) and run_at(out) is None:
        return with_cases(answer, [partial(nonempty_split, cast(Sizes, out), Known(cast(Sizes, out)), refusal)])
    return answer


def _holding_an_element(name: str, shape: ShapeLike | str, answer: Outcome[Shape]) -> Outcome[Shape]:
    """A reduction of an array that must hold an element whatever its axes reduced, as torch's `quantile`."""
    operand = as_shape(shape)
    refusal = refused("reduce-empty-array", f"{name}: the array holds no element", "ValueError")
    got = guarded(
        operand,
        refusal,
        answer,
        lambda listing: f"{name} needs an array with an element: {listing} must not be 0",
    )
    if isinstance(got, Unknown) and run_at(operand) is None and _settled_outcome(answer):
        return with_cases(
            got, [partial(nonempty_split, cast(Sizes, operand), cast("Known[Sizes] | Refused", answer), refusal)]
        )
    return got


def _needing_elements(reduced: list[Dim], out: Shape, refusal: Refused | None = None) -> Outcome[Shape]:
    """A reduction with no identity: refused where the axes reduced hold no element."""
    refusal = refusal or refused("reduce-empty", "the reduction has no identity and its axes hold no element")
    answer = guarded(
        reduced,
        refusal,
        Known(out),
        lambda listing: f"the reduction needs an element: {listing} must not be 0",
    )
    if isinstance(answer, Unknown) and run_at(out) is None:
        return with_cases(answer, [partial(nonempty_split, reduced, Known(cast(Sizes, out)), refusal)])
    return answer


@gated
@uses_facts
def cumulative(shape: ShapeLike | str, axis: int | None = None, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of a running total: `cumsum`, `cumprod`.

    Args:
        shape: The shape of the operand.
        axis: The axis accumulated along, or None to accumulate over the
            flattened array.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The operand's shape with an axis, else one axis holding every element.
    """
    operand = ranked(shape)
    if ravelled("cumulative", axis):
        axis = None
    if axis is None:
        return Known((prod(operand),))
    wide = one_axis("cumulative", axis) or wide_axes("cumulative", axis)
    if wide is not None:
        return wide
    if not operand:
        zero_d = LIBRARY.get().axes.zero_d
        if zero_d is ZeroDAxis.RANK_ONE:
            # torch reads the axis against one axis and keeps the scalar.
            fixed = _normalize_axis(_index(axis), 1)
            return fixed if isinstance(fixed, Refused) else Known(())
        # NumPy treats a scalar as one element along axis 0 or -1.
        if zero_d is ZeroDAxis.PER_FUNCTION and _index(axis) in (0, -1):
            return Known((1,))
        return _as_refused(_normalize_axis(axis, 0))
    fixed = _normalize_axis(_index(axis), len(operand))
    if isinstance(fixed, Refused):
        return fixed
    return Known(operand)


@gated
@uses_facts
def transpose(
    shape: ShapeLike | str, axes: Sequence[int] | None = None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of a transpose: `a.T`, `numpy.transpose`.

    Args:
        shape: The shape of the operand.
        axes: The new order of the axes, or None to reverse them.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The reordered shape. NumPy raises `ValueError` for a wrong count
        or a repeated axis, `AxisError` for an axis out of range.
    """
    operand = as_shape(shape)
    arguments = LIBRARY.get().arguments
    if axes is not None and is_one(axes):
        # Only where the library takes one (`Arguments.int_as_axes`): the gate takes it nowhere else.
        axes = (axes,)  # type: ignore[assignment]
    if axes is not None and arguments.c_integers is not None:
        # NumPy reads each axis into intp, then into a C int, where it wraps around.
        wrapped: list[int] = []
        for one in axes:
            value = integer(one)
            if not -INTP <= value < INTP:
                return refused("argument-overflow", f"transpose: axis {value} does not fit intp")
            wrapped.append((value + C_INT) % (2 * C_INT) - C_INT)
        axes = wrapped
    if run_at(operand) is not None:
        if axes is not None and len(tuple(axes)) < min_rank(operand):
            return refused(
                "transpose-count",
                f"transpose: {len(tuple(axes))} axes given for an array of {fmt_shape(operand)}, "
                f"which has at least {min_rank(operand)}",
            )
        return Unknown(f"transpose: the run of {fmt_shape(operand)} would be reordered, and that has no spelling")
    if axes is None:
        return Known(operand[::-1])
    order = tuple(axes)
    if len(order) != len(operand):
        return refused(
            "transpose-count",
            f"transpose: {len(order)} axes given for an array of {len(operand)} dimensions",
        )
    range_first = LIBRARY.get().axes.transpose_repeated_axis is RepeatedAxisOrder.RANGE_FIRST
    fixed = (_normalize_axes if range_first else _in_turn)(order, len(operand))
    if isinstance(fixed, Refused):
        return fixed
    return Known(tuple(operand[i] for i in fixed))


@gated
@uses_facts
def swapaxes(shape: ShapeLike | str, axis1: int, axis2: int, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape after two axes change places: `numpy.swapaxes`.

    Args:
        shape: The shape of the operand.
        axis1: One axis.
        axis2: The other.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape with the two sizes exchanged.

    Raises:
        TypeError: When an axis is not an integer, as a float or None. A
            bool is not one. NumPy converts both axes before it brings
            either into range, so under NumPy this is raised before an
            axis out of range is refused.
    """
    operand = list(as_shape(shape))
    converts = LIBRARY.get().arguments.c_integers is not None
    for axis in (axis1, axis2):
        wide = one_axis("swapaxes", axis)
        if wide is None and converts:
            # NumPy converts both axes to a C int, in turn, before it brings either into range: a float or None
            # raises TypeError there.
            _index(axis)
        wide = wide or wide_axes("swapaxes", axis)
        if wide is not None:
            return wide
    if not operand and LIBRARY.get().axes.zero_d is ZeroDAxis.RANK_ONE:
        return _on_one_axis([axis1, axis2])
    at = run_at(tuple(operand))
    if at is not None:
        found = _settled_axes("swapaxes", tuple(operand), at, (axis1, axis2), repeats=True)
        if not isinstance(found, tuple):
            return found
        i, j = found
        operand[i], operand[j] = operand[j], operand[i]
        return Known(tuple(operand))
    first = _normalize_axis(_index(axis1), len(operand))
    if isinstance(first, Refused):
        return first
    second = _normalize_axis(_index(axis2), len(operand))
    if isinstance(second, Refused):
        return second
    operand[first], operand[second] = operand[second], operand[first]
    return Known(tuple(operand))


@gated
@uses_facts
def moveaxis(
    shape: ShapeLike | str,
    source: int | Sequence[int],
    destination: int | Sequence[int],
    *, facts: Facts | None = None,
) -> Outcome[Shape]:
    """The shape after axes move to new places: `numpy.moveaxis`.

    Args:
        shape: The shape of the operand.
        source: The axis or axes to move.
        destination: Where each goes, in the result.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape with those axes moved and the others kept in order.
    """
    operand = as_shape(shape)
    library_axes = LIBRARY.get().axes
    if library_axes.moveaxis_one_axis and not (_is_one_axis(source) and _is_one_axis(destination)):
        return refused("moveaxis-one-axis", "moveaxis: source and destination are one axis each", "TypeError")
    if library_axes.moveaxis_alike and _is_one_axis(source) != _is_one_axis(destination):
        return refused(
            "moveaxis-alike", "moveaxis: source and destination are both one axis or both sequences", "TypeError"
        )
    spelled = several_axes("moveaxis", source) or several_axes("moveaxis", destination)
    if spelled is not None:
        return spelled
    at = run_at(operand)
    one_axis_read = not operand and library_axes.zero_d is ZeroDAxis.RANK_ONE
    if at is not None or one_axis_read:
        wide = wide_axes("moveaxis", source) or wide_axes("moveaxis", destination)
        if wide is not None:
            return wide
    if one_axis_read:
        moved, places = _listed(source), _listed(destination)
        if len(moved) != len(places):
            return refused("moveaxis-count", "moveaxis: source and destination name different numbers of axes")
        for listed in (moved, places):
            fixed = _in_turn(listed, 1)
            if isinstance(fixed, Refused):
                return fixed
        return Known(())
    if at is not None:
        return _moveaxis_run(operand, at, _listed(source), _listed(destination))
    # NumPy converts every source and brings it into range before it looks for one named twice, then the
    # destinations.
    sources = wide_axes("moveaxis", source, len(operand)) or _normalize_axes(_listed(source), len(operand))
    if isinstance(sources, Refused):
        return sources
    targets = wide_axes("moveaxis", destination, len(operand)) or _normalize_axes(_listed(destination), len(operand))
    if isinstance(targets, Refused):
        return targets
    if len(sources) != len(targets):
        return refused("moveaxis-count", "moveaxis: source and destination name different numbers of axes")
    order = [i for i in range(len(operand)) if i not in sources]
    for target, origin in sorted(zip(targets, sources, strict=True)):
        order.insert(target, origin)
    return Known(tuple(operand[i] for i in order))


@gated
@uses_facts
def squeeze(shape: ShapeLike | str, axis: Axis = None, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape with axes of size 1 removed: `numpy.squeeze`.

    Args:
        shape: The shape of the operand.
        axis: The axes to remove, each of which must have size 1, or None
            to remove every axis of size 1.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The squeezed shape. With `axis=None` a size that may or may not be
        1 makes the answer `Unknown`: the rank itself depends on it, and
        the cases say which axes go for which sizes. Under a library whose
        `squeeze` needs its axes named, as the Array API's, `axis=None` is
        refused before the shape's sizes are read (`Axes.squeeze_needs_an_axis`).
    """
    # The facts are read in one place: each "size is 1" is a condition,
    # and the facts settle it or leave it to the cases. They are the facts
    # set for the call, which a rule calling this one may have set.
    known = ACTIVE.get()
    needs = LIBRARY.get().axes.squeeze_needs_an_axis
    if axis is None and needs is not None:
        as_shape(shape)  # The operand is checked to be a shape, a run too, though its sizes are not read.
        return Refused(needs)
    operand = ranked(shape)
    if axis is None:
        # `_squeezed` with every axis, written out: this is the common call.
        kept: list[Dim] = []
        pieces: list[Later] = []
        doubtful: list[Dim] = []
        for d in operand:
            one = _is_one(d, known)
            if one is True:
                continue
            kept.append(d)
            if one is False:
                pieces.append(d)
                continue
            doubtful.append(d)
            pieces.append(None if one is None else partial(either, one, Known(()), Known((d,))))
        if not doubtful:
            return Known(tuple(kept))
        listing = ", ".join(fmt(d) for d in doubtful)
        answer = Unknown(f"an axis is removed only when its size is 1: {listing}", Known(tuple(kept)))
        return later(answer, pieces)
    spelled = several_axes("squeeze", axis) or wide_axes("squeeze", axis, len(operand), True)
    if spelled is not None:
        return spelled
    wanted = axis if operand else _no_axes(axis, True)
    if isinstance(wanted, Refused):
        return wanted
    range_first = LIBRARY.get().axes.squeeze_repeated_axis is RepeatedAxisOrder.RANGE_FIRST
    axes = (_normalize_axes if range_first else _in_turn)(wanted, len(operand))
    if isinstance(axes, Refused):
        return axes
    parts: list[Dim | Outcome[Dim] | Outcome[Shape]] = []
    pieces = []
    for i, d in enumerate(operand):
        if i not in axes:
            parts.append(d)
            pieces.append(d)
            continue
        refusal = refused(
            "squeeze-size",
            f"squeeze: axis {i} of {fmt_shape(operand)} has size {fmt(d)}, not 1",
            axis=i,
        )
        one = _is_one(d, known)
        if one is True:
            continue
        if LIBRARY.get().axes.squeeze_other is SqueezeOther.IGNORE:
            # The axes named go where their size is 1 and stay where it is not, as every axis does with no axis named.
            return _squeezed(operand, known, set(axes))
        if one is False:
            return refusal
        # A size that is 1 only where a name is 0 or 1, as `n` is: the likely reading is the refusal.
        parts.append(Unknown(f"squeeze: {fmt(d)} must be 1", refusal if apart_when_large(d, 1) else Known(())))
        pieces.append(None if one is None else partial(either, one, Known(()), refusal))
    return later(assemble(parts), pieces)


def _squeezed(operand: Sequence[Dim], known: Facts | None, axes: set[int]) -> Outcome[Shape]:
    """The shape with those of these axes that have size 1 removed, and the others kept."""
    kept: list[Dim] = []
    pieces: list[Later] = []
    doubtful: list[Dim] = []
    for i, d in enumerate(operand):
        one = _is_one(d, known) if i in axes else False
        if one is True:
            continue
        kept.append(d)
        if one is False:
            pieces.append(d)
            continue
        doubtful.append(d)
        pieces.append(None if one is None else partial(either, one, Known(()), Known((d,))))
    if not doubtful:
        return Known(tuple(kept))
    listing = ", ".join(fmt(d) for d in doubtful)
    answer = Unknown(f"an axis is removed only when its size is 1: {listing}", Known(tuple(kept)))
    return later(answer, pieces)


def _is_one(size: Dim, facts: Facts | None) -> Condition | bool | None:
    """Whether a size is 1: True or False when the facts settle it, else the condition, or None for `ANY`."""
    if isinstance(size, int):
        return size == 1
    if isinstance(size, AnyDim):
        return None
    one = compare(size, "==", 1)
    # With no facts, `compare` has already settled what it can.
    verdict = one.under(facts) if facts is not None else True if one == TRUE else False if one == FALSE else None
    return one if verdict is None else verdict


@gated
@uses_facts
def expand_dims(shape: ShapeLike | str, axis: int | Sequence[int], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape with new axes of size 1: `numpy.expand_dims`.

    Args:
        shape: The shape of the operand.
        axis: Where the new axes go, counted in the result.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The expanded shape. A sequence of axes is refused, raising
        `TypeError`, under a library whose `expand_dims` takes one axis.
    """
    operand = as_shape(shape)
    if LIBRARY.get().functions.expand_dims_one_axis and not _is_one_axis(axis):
        return refused("axis-not-integer", "expand_dims takes one axis", "TypeError")
    spelled = several_axes("expand_dims", axis)
    if spelled is None:
        # The axes are counted in the result, of as many more axes as are named.
        rank = None if run_at(operand) is not None else len(operand) + len(axes_listed(axis))
        spelled = wide_axes("expand_dims", axis, rank)
    if spelled is not None:
        return spelled
    answer = _expand_dims(operand, axis)
    if casts() and isinstance(axis, (tuple, list)) and type(axis) not in (tuple, list):
        # NumPy 2.1 reads anything but a tuple or a list as one axis, which a subclass of them is not; 2.5 takes it.
        reason = "expand_dims: NumPy 2.1 refuses a subclass of tuple or list as axes with TypeError, and 2.5 takes it"
        return Unknown(reason, answer.likely if isinstance(answer, Unknown) else answer)
    return answer


def _expand_dims(operand: Shape, axis: int | Sequence[int]) -> Outcome[Shape]:
    """`expand_dims` once the spelling of the axes is checked."""
    wanted = _listed(axis)
    at = run_at(operand)
    if at is not None:
        return _placed("expand_dims", operand, at, [(_index(a), 1) for a in wanted])
    axes = _normalize_axes(wanted, len(operand) + len(wanted))
    if isinstance(axes, Refused):
        return axes
    rest = iter(operand)
    return Known(tuple(1 if i in axes else next(rest) for i in range(len(operand) + len(wanted))))


def _no_axes(axis: Axis, taken: bool, range_first: bool = False) -> Axis | Refused:
    """An `axis` argument to an array with no axes, as the library reads it.

    Where each function decides, as in NumPy, `taken` says whether this one
    lets a single 0 or -1 through. torch reads the array as having one axis,
    in every function and inside a tuple too, and keeps it with none; JAX
    refuses every axis. With `range_first`, the axes of a tuple are brought
    into range before one named twice is looked for.
    """
    zero_d = LIBRARY.get().axes.zero_d
    if zero_d is ZeroDAxis.PER_FUNCTION:
        return _scalar_axis((), axis) if taken else axis
    if zero_d is ZeroDAxis.REFUSE or axis is None:
        return axis
    found = (_normalize_axes if range_first else _in_turn)(axis, 1)
    return found if isinstance(found, Refused) else ()


def _on_one_axis(axes: list[int]) -> Outcome[Shape]:
    """`swapaxes` on an array with no axes read as having one: each axis must be 0 or -1."""
    for one in axes:
        fixed = _normalize_axis(_index(one), 1)
        if isinstance(fixed, Refused):
            return fixed
    return Known(())


def _scalar_axis(operand: Shape, axis: Axis) -> Axis:
    """An `axis` argument as NumPy reads it for an array with no axes.

    NumPy lets a single axis of 0 or -1 through for a scalar, where it
    names nothing; the same axis inside a tuple is out of range.
    """
    if not operand and _names_nothing(axis):
        return ()
    return axis


def _names_nothing(axis: Axis) -> bool:
    """Whether `axis` is the one axis, 0 or -1, that NumPy lets through for a scalar."""
    return _is_one_axis(axis) and not is_bool(axis) and _index(axis) in (0, -1)


def _listed(axis: int | Sequence[int]) -> tuple[int, ...]:
    return (cast(int, axis),) if _is_one_axis(axis) else tuple(cast(Sequence[int], axis))


def _is_one_axis(axis: object) -> bool:
    """Whether an `axis` argument is one axis rather than several.

    NumPy reads anything `operator.index` takes as one axis: an `int`, a
    NumPy integer, an integer array with no axes. A bool, Python's or
    NumPy's, counts as one here, so that `_index` refuses it as it refuses
    it elsewhere.
    """
    return is_one(axis)


def _rank(shape: ShapeLike | str, axis: object) -> int | None:
    """The number of axes of a shape, for `wide_axes` to read several axes in turn by.

    None where it holds a run, whose length is not known, and where `axis`
    is not several axes, which leaves nothing to read before the one.
    """
    if axis is None or _is_one_axis(axis):
        return None
    operand = as_shape(shape)
    return None if Run in map(type, operand) else len(operand)


def _index(value: object) -> int:
    """One axis as an `int`: a bool, Python's or NumPy's, is refused with `TypeError`."""
    return integer(value)


def _as_refused(value: int | Refused) -> Refused:
    assert isinstance(value, Refused)
    return value


def _settled_axes(
    rule: str, operand: Shape, at: int, axis: Axis, repeats: bool = False, *, range_first: bool = False
) -> tuple[int, ...] | Refused | Unknown[Shape]:
    """The entries an `axis` argument names in a shape whose run is at `at`.

    Args:
        rule: The rule, for the message.
        operand: The shape.
        at: The index of its run.
        axis: One axis, several, or None for all of them.
        repeats: Whether one axis may be named twice, as in `swapaxes`.
        range_first: Whether every axis is placed before one named twice
            is refused (`RepeatedAxisOrder.RANGE_FIRST`).

    Returns:
        The indices of the entries, never the run's. `Unknown` when an axis
        falls in the run or moves with its length; `Refused` when one entry
        is named twice and that is not allowed.
    """
    if axis is None:
        return Unknown(f"{rule}: every axis of {fmt_shape(operand)} is named, the run's too")
    wanted = _listed(axis)
    if range_first:
        # An axis is in range at every length of the run when the fewest axes the shape has hold it.
        least = min_rank(operand)
        if any(not -least <= _index(one) < least for one in wanted):
            return in_run(rule, next(one for one in wanted if settle(_index(one), operand, at) is None), operand)
        if not repeats:
            # Then two axes that name one entry are refused for that, wherever the others fall.
            seen: set[int] = set()
            for one in wanted:
                fixed = settle(_index(one), operand, at)
                if fixed in seen:
                    return refused("axis-repeated", f"axis {one} is named twice", axis=_index(one))
                if fixed is not None:
                    seen.add(fixed)
    out: list[int] = []
    for one in wanted:
        fixed = settle(_index(one), operand, at)
        if fixed is None:
            return in_run(rule, one, operand)
        if fixed in out and not repeats:
            return refused("axis-repeated", f"axis {one} is named twice", axis=_index(one))
        out.append(fixed)
    return tuple(out)


def _with_run_reduced(operand: Shape, needs_elements: bool) -> Outcome[Shape]:
    """A reduction over every axis of a shape with a run: no axes left."""
    if not needs_elements:
        return Known(())
    return guarded(
        operand,
        refused("reduce-empty", "the reduction has no identity and its axes hold no element"),
        Known(()),
        f"the reduction needs an element: the sizes of the run of {fmt_shape(operand)} must not be 0",
    )


def _placed(
    rule: str, operand: Shape, at: int, placed: list[tuple[int, Dim | Run]], shown: Shape | None = None
) -> Outcome[Shape]:
    """New axes put at axes of the result, around the run: `expand_dims`, a moved axis.

    Every axis is brought into range before one named twice is looked
    for, as NumPy's `normalize_axis_tuple` does. An axis is in range at
    every length of the run where it is for the fewest axes the result
    can have, and at long runs whatever it is: one out of range while the
    run is short makes an axis named twice `Unknown`, likely refused for
    it, as at long runs.
    """
    wanted = [a for a, _ in placed]
    twice = _named_twice(wanted)
    if twice is not None:
        repeated = refused("axis-repeated", f"axis {twice} is named twice", axis=twice)
        short = _out_of_range_while_short(wanted, min_rank(operand) + len(placed))
        if short is None:
            return repeated
        return Unknown(
            f"{rule}: axis {twice} is named twice, and axis {short} is out of range while the run of "
            f"{fmt_shape(shown or operand)} is short",
            repeated,
        )
    out = place(list(operand), at, placed)
    if out is None:
        where = ", ".join(str(a) for a, _ in placed)
        return Unknown(
            f"{rule}: axis {where} of the result falls in the run of {fmt_shape(shown or operand)}, or past it"
        )
    return Known(tuple(out))


def _moveaxis_run(operand: Shape, at: int, sources: tuple[int, ...], targets: tuple[int, ...]) -> Outcome[Shape]:
    """`moveaxis` of a shape with a run: settled axes moved to places before or after it.

    NumPy brings every source into range and looks for one named twice,
    then does the same for the destinations, and then compares their
    numbers, as without a run. Where an axis is out of range while the run
    is short, or two axes name one axis at some length of it, NumPy raises
    for that there, and a refusal that follows is `Unknown`, likely itself,
    as at long runs.
    """
    least = min_rank(operand)
    short: int | None = None
    read = [_index(one) for one in sources], [_index(one) for one in targets]
    for listed, what in zip(read, ("source", "destination"), strict=True):
        short = short if short is not None else _out_of_range_while_short(listed, least)
        twice = _named_twice(listed)
        if twice is not None:
            repeated = refused("axis-repeated", f"axis {twice} is named twice in `{what}`", axis=twice)
            if short is None:
                return repeated
            return Unknown(
                f"moveaxis: axis {twice} is named twice in `{what}`, and axis {short} is out of range while the run "
                f"of {fmt_shape(operand)} is short",
                repeated,
            )
    if len(sources) != len(targets):
        count = refused("moveaxis-count", "moveaxis: source and destination name different numbers of axes")
        doubt = _doubtful_axes(read[0], least) or _doubtful_axes(read[1], least)
        if doubt is None:
            return count
        return Unknown(
            f"moveaxis: source and destination name different numbers of axes, and {doubt} of {fmt_shape(operand)}",
            count,
        )
    found = _settled_axes("moveaxis", operand, at, sources)
    if not isinstance(found, tuple):
        return found
    moved = [(_index(target), operand[i]) for target, i in zip(targets, found, strict=True)]
    kept = tuple(d for i, d in enumerate(operand) if i not in found)
    return _placed("moveaxis", kept, at - sum(1 for i in found if i < at), moved, operand)


def _named_twice(axes: Sequence[int]) -> int | None:
    """The first axis written twice, which names one axis at every length of a run, or None."""
    seen: set[int] = set()
    for axis in axes:
        if axis in seen:
            return axis
        seen.add(axis)
    return None


def _out_of_range_while_short(axes: Sequence[int], least: int) -> int | None:
    """The first axis out of range for `least` axes, the fewest a shape with a run can have, or None.

    It is in range once the run is long enough, as every axis is.
    """
    return next((axis for axis in axes if not -least <= axis < least), None)


def _doubtful_axes(axes: Sequence[int], least: int) -> str | None:
    """Why axes of a shape with a run, of at least `least` axes, are refused at some lengths of the run, or None.

    An axis out of range while the run is short, or an axis from the front
    and one from the back that name one axis at some length.
    """
    short = _out_of_range_while_short(axes, least)
    if short is not None:
        return f"axis {short} is out of range while the run is short"
    for a in axes:
        for b in axes:
            # `a` and `b` name one axis at the rank `a - b`, which the shape has at some length where that is `least`
            # or more.
            if a >= 0 > b and a - b >= least:
                return f"axes {a} and {b} name one axis at some length of the run"
    return None


_normalize_axis_rule = ungated(normalize_axis)
_normalize_axes = ungated(normalize_axes)
"""The two rules, called from the others, whose arguments the gate has read."""
