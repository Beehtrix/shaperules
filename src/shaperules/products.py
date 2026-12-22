"""Products other than `matmul`: `dot`, `inner`, `outer`, `tensordot`, `vecdot`."""
from __future__ import annotations

import operator
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import partial
from typing import cast

from ._assemble import (
    assemble,
    at_once,
    batch_constraints,
    batch_refusal,
    between,
    broadcast_constraints,
    check_only,
    checked_first,
    forced,
    joint_conflict,
    joint_unsat,
    meet,
    meet_split,
    stretch,
    stretch_split,
)
from ._cases import Later, with_cases
from ._context import ACTIVE, LIBRARY
from ._gate import gated
from ._libraries.records import AxesSpelling, RepeatedAxisOrder
from ._read import (
    INTP,
    casts,
    checks_intp,
    is_array,
    is_numpy_scalar,
    one_axis,
    wide_axes,
)
from ._runs import in_run, min_rank, settle
from .axes import _index, _is_one_axis, _normalize_axis, _reduce
from .dims import (
    ANY,
    AnyDim,
    Dim,
    Run,
    Shape,
    ShapeLike,
    any_run,
    as_shape,
    can_be,
    equal,
    fmt_shape,
    prod,
    run_at,
    substitute,
    unequal,
)
from .elementwise import _with_runs, batch
from .facts import Facts, uses_facts
from .outcome import Known, Outcome, Refusal, Refused, Unknown, refused

TensordotAxes = int | tuple[int | Sequence[int], int | Sequence[int]] | Sequence[int | Sequence[int]]
"""The `axes` argument of `tensordot`: a count, or the axes of each operand."""


@gated
@uses_facts
def dot(a: ShapeLike | str, b: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.dot`.

    With an operand that has no axes, `dot` multiplies, and the result has
    the other operand's shape. Otherwise it sums over the last axis of `a`
    and the last-but-one of `b` (the only axis of `b`, when it has one).
    The other axes are kept in order, those of `a` first, and nothing
    broadcasts. This differs from `matmul` for operands of three or more
    axes, and for an operand with none.

    An operand with a run of axes is answered when the axis it sums comes
    after the run: the last axis of `a`, and the last-but-one of `b`,
    which must then have two axes after its run. A result that would hold
    the runs of both operands is `Unknown`, once their summed sizes fit.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where this
        answers `Refused`. A library whose `dot` takes only operands of one
        axis, as torch's does, refuses any other.

    Example:
        >>> from shaperules import dot, fmt_shape
        >>> fmt_shape(dot((2, 3, "n"), (5, "n", 6)).value)
        '(2, 3, 5, 6)'
        >>> fmt_shape(dot(("*B", 3), (3, 5)).value)
        '(*B, 5)'
    """
    left, right = as_shape(a), as_shape(b)
    if LIBRARY.get().products.dot_vectors_only:
        vectors = _vectors(left, right)
        if vectors is None:
            return Unknown(
                f"dot: takes operands of one axis each, and {fmt_shape(left)} and {fmt_shape(right)} have one "
                "only for some lengths of their runs"
            )
        if not vectors:
            return _not_vectors("dot", left, right)
    if not left:
        return Known(right)
    if not right:
        return Known(left)
    for operand, after in ((left, 1), (right, 2)):
        if not _summed_settled(operand, after):
            return _summed_in_run("dot", operand)
    summed = right[-2] if len(right) >= 2 else right[-1]
    refusal = Refusal(
        "dot-core",
        f"dot: shapes {fmt_shape(left)} and {fmt_shape(right)} are not aligned: "
        f"the last axis of the first must equal the last-but-one of the second",
    )
    sizes = [_size(left[-1]), _size(summed)]
    core = meet(sizes, refusal, "the summed sizes of the product")
    kept = left[:-1] + (right[:-2] + right[-1:] if len(right) >= 2 else ())
    answer = _product("dot", left, right, [core], kept)
    if any_run((left, right)):
        return answer
    return with_cases(answer, [partial(meet_split, sizes, refusal, keep=False), *kept])


@gated
@uses_facts
def inner(a: ShapeLike | str, b: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.inner`.

    With an operand that has no axes, `inner` multiplies. Otherwise it
    sums over the last axis of each, and the result has the other axes
    of `a` followed by those of `b`.

    An operand with a run of axes is answered when its last axis comes
    after the run. A result that would hold the runs of both operands is
    `Unknown`, once their last sizes fit.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where this
        answers `Refused`.

    Example:
        >>> from shaperules import fmt_shape, inner
        >>> fmt_shape(inner((2, "n"), (4, 5, "n")).value)
        '(2, 4, 5)'
    """
    left, right = as_shape(a), as_shape(b)
    if not left:
        return Known(right)
    if not right:
        return Known(left)
    for operand in (left, right):
        if not _summed_settled(operand, 1):
            return _summed_in_run("inner", operand)
    refusal = Refusal(
        "inner-core",
        f"inner: shapes {fmt_shape(left)} and {fmt_shape(right)} are not aligned: their last axes differ",
    )
    sizes = [_size(left[-1]), _size(right[-1])]
    core = meet(sizes, refusal, "the last sizes of the product")
    kept = left[:-1] + right[:-1]
    answer = _product("inner", left, right, [core], kept)
    if any_run((left, right)):
        return answer
    return with_cases(answer, [partial(meet_split, sizes, refusal, keep=False), *kept])


@gated
@uses_facts
def outer(a: ShapeLike | str, b: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.outer`.

    Each operand is flattened first, so the result has two axes: the
    number of elements of `a`, then that of `b`. NumPy never refuses it.

    An operand with a run of axes has as many elements as the product of
    the run's sizes and its other sizes, which is no size that can be
    written: the answer is `Unknown`, most likely of two axes with `ANY`
    for that operand's, unless one of its other sizes is 0.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. A library whose `outer` takes only
        operands of one axis, as torch's does, refuses any other.

    Example:
        >>> from shaperules import fmt_shape, outer
        >>> fmt_shape(outer((2, "n"), ()).value)
        '(2*n, 1)'
        >>> fmt_shape(outer(("*B", 3), (4,)).likely.value)
        '(?, 4)'
    """
    left, right = as_shape(a), as_shape(b)
    if LIBRARY.get().products.outer_vectors_only:
        vectors = _vectors(left, right)
        if vectors is None:
            return Unknown(
                f"outer: takes operands of one axis each, and {fmt_shape(left)} and {fmt_shape(right)} have one "
                "only for some lengths of their runs"
            )
        if not vectors:
            return _not_vectors("outer", left, right)
    counts = [_elements(left), _elements(right)]
    if counts[0] is not None and counts[1] is not None:
        return Known((counts[0], counts[1]))
    held = " and ".join(fmt_shape(s) for s, count in zip((left, right), counts, strict=True) if count is None)
    return Unknown(
        f"outer: the number of elements of {held} is a product over the sizes of a run, which is not "
        "written as a size",
        Known(tuple(ANY if count is None else count for count in counts)),
    )


def _elements(shape: Shape) -> Dim | None:
    """The number of elements of a shape: None when it holds a run and no size of it is 0."""
    sizes = [d for d in shape if not isinstance(d, Run)]
    count = prod(sizes)
    if len(sizes) == len(shape) or (isinstance(count, int) and count == 0):
        return count
    return None


@gated
@uses_facts
def tensordot(
    a: ShapeLike | str, b: ShapeLike | str, axes: TensordotAxes = 2, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.tensordot`.

    `axes` is a count `n`, which sums over the last `n` axes of `a` and
    the first `n` of `b`, or a pair: the axes of `a` and the axes of `b`,
    summed in pairs. Each pair of sizes must be equal, with no stretching
    of a 1, except under a library where a 1 broadcasts, as in torch. The
    result has the other axes of `a`, then the other axes of `b`, each in
    order.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        axes: A count, or the axes summed over in each operand. A count of
            0 or less sums over nothing: the result is the outer product.
            A library that refuses a negative count, as torch does,
            refuses it.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where the sizes
        differ, where the two lists of axes have different lengths and
        where an axis is named twice, and `IndexError` for an axis out of
        range.

    Example:
        >>> from shaperules import fmt_shape, tensordot
        >>> fmt_shape(tensordot((2, "n", "m"), ("m", "n", 5), ([1, 2], [1, 0])).value)
        '(2, 5)'
    """
    return _tensordot(a, b, axes)


def _tensordot(a: ShapeLike | str, b: ShapeLike | str, axes: TensordotAxes) -> Outcome[Shape]:
    left, right = as_shape(a), as_shape(b)
    if _is_one_axis(axes) and checks_intp() and operator.index(axes) >= INTP:  # type: ignore[arg-type]
        return refused("argument-overflow", f"tensordot: the count {axes!r} does not fit intp", "OverflowError")
    products = LIBRARY.get().products
    spelling = products.axes_spelling
    if spelling is not AxesSpelling.ANY_INTEGERS and not _spelled(axes, spelling):
        written = {
            AxesSpelling.PYTHON_INT_OR_PAIR: "a Python int, or a pair of ints or of lists of them",
            AxesSpelling.ANY_INTEGERS_TWO_SEQUENCES: "an integer, or a pair of sequences of them",
        }.get(spelling, "a Python int, or a pair of lists of them")
        return refused("tensordot-axes", f"tensordot: axes is {written}, not {axes!r}", "TypeError")
    if casts():
        read = _numpy_axes(axes)
        if read is not None:
            return read
    axes_a, axes_b = _tensordot_axes(axes, left)
    # Only a count of 0 or less, or two empty lists, sums over nothing.
    if not axes_a and not axes_b and products.negative_count_refused and _negative(axes):
        return refused("tensordot-axes", f"tensordot: the count of axes summed must not be negative, not {axes}")
    listing = f"{fmt_shape(left)} and {fmt_shape(right)}"
    duplicated = len(set(axes_a)) != len(axes_a) or len(set(axes_b)) != len(axes_b)
    if duplicated:
        message = f"tensordot: an axis is named twice in {axes!r}"
        # In range at the fewest axes a run allows is in range at every length.
        in_range = all(_in_range(x, left) for x in axes_a) and all(_in_range(x, right) for x in axes_b)
        if in_range or len(axes_a) != len(axes_b):
            return refused("tensordot-axes", message)
        order = products.repeated_axis_out_of_range
        if order is RepeatedAxisOrder.REPEATED_FIRST:
            return refused("tensordot-axes", message)
        if order is RepeatedAxisOrder.DEPENDS:
            # NumPy 2.5 checks for a repeated axis first; 2.1 indexes the shapes first and raises IndexError, or
            # ValueError for sizes that differ before it. The likely reading is the newest version's.
            return Unknown(
                f"{message}, and one is out of range: the exception depends on the NumPy version",
                refused("tensordot-axes", message),
            )
        if all(_in_range_somewhere(x, left) for x in axes_a) and all(_in_range_somewhere(x, right) for x in axes_b):
            # Each axis out of range is so only while a run is short: once it is long, every axis is in range
            # and the repeat is refused, where a short run is walked as below.
            return Unknown(
                f"{message}, and one is out of range only while a run is short: the exception depends on the run's "
                "length"
            )
        # RANGE_FIRST: the pairs are walked below, and meet the axis out of range before the repeat is seen.
    if len(axes_a) != len(axes_b):
        return refused(
            "tensordot-axes", f"tensordot: {len(axes_a)} axes of the first operand and {len(axes_b)} of the second"
        )
    broadcasts = products.contracted_one_broadcasts
    summed, unless = (stretch, ", and neither is 1") if broadcasts else (meet, "")
    checks: list[Outcome[Dim]] = []
    check_pieces: list[Later] = []
    # The pairs of sizes in doubt, by their axes as written: the call is valid only where each pair fits.
    pending: list[tuple[int, int, Dim, Dim]] = []
    doubtful = False
    # The refusal of the first pair of sizes in doubt, which NumPy raises wherever they differ, where they likely
    # differ (`apart_when_large`, `n` and 0); None where the first doubt is which sizes a run puts there, or where
    # the pair may well meet: `k - 3` and 4 meet at `k = 7`, where NumPy goes on to an axis out of range and raises
    # IndexError (#231), and `k + n` and `2*m` wherever `k + n = 2*m`.
    first_apart: Refused | None = None
    in_runs: list[Unknown[Shape]] = []
    fixed_a: list[int] = []
    fixed_b: list[int] = []
    for x, y in zip(axes_a, axes_b, strict=True):
        found = [_tensordot_axis(x, left, "first"), _tensordot_axis(y, right, "second")]
        # Both axes of the pair are read before their sizes are compared: one out of range at every length
        # is refused, even where the other is out of range only while its run is short.
        for one in found:
            if isinstance(one, Refused):
                if doubtful:
                    # Sizes that turn out to differ raise ValueError first, as they do wherever they differ.
                    unknown: Outcome[Shape] = Unknown(
                        f"{one.refusal.message}, unless sizes summed before it differ", first_apart
                    )
                    if any_run((left, right)):
                        return unknown
                    return with_cases(unknown, [*check_pieces, one])
                return one
        for one in found:
            if isinstance(one, Unknown):
                # Out of range for a short run: IndexError there, and the walk goes on for a long one.
                return one
        if any(one is None for one in found):
            # In range at every length, so the walk goes on, but which sizes meet depends on the run.
            in_runs.append(in_run("tensordot", x if found[0] is None else y, left if found[0] is None else right))
            doubtful = True
            continue
        i, j = found
        assert isinstance(i, int) and isinstance(j, int)
        refusal = Refusal(
            "tensordot-size",
            f"tensordot: shapes {listing} differ at axes {x} and {y}, which are summed{unless}",
        )
        sizes = _size(left[i]), _size(right[j])
        check = summed(list(sizes), refusal, f"the sizes summed at axes {x} and {y}")
        if isinstance(check, Refused):
            return check
        if isinstance(check, Unknown):
            if not doubtful and isinstance(check.likely, Refused):
                first_apart = between(refusal, *sizes)
            doubtful = True
            pending.append((x, y, *sizes))
            # Each pair may fit on its own and no size fit them all: NumPy then raises at one of them, every time.
            all_sizes = [d for d in (*left, *right) if not isinstance(d, Run)]
            never = _never_all(pending, broadcasts, listing, unless, proof=True, sizes=all_sizes)
            if never is not None:
                return never
            if broadcasts:
                check_pieces.append(partial(stretch_split, list(sizes), refusal, keep=False))
            else:
                check_pieces.append(partial(meet_split, list(sizes), refusal, keep=False))
        checks.append(check)
        fixed_a.append(i)
        fixed_b.append(j)
    if len(set(fixed_a)) != len(fixed_a) or len(set(fixed_b)) != len(fixed_b):
        # Two spellings of one axis, such as 1 and -1: the transposition
        # raises, and so would differing sizes.
        return refused("tensordot-axes", f"tensordot: an axis is named twice in {axes!r}")
    if in_runs:
        reasons = [c.reason for c in checks if isinstance(c, Unknown)] + [u.reason for u in in_runs]
        doubts = tuple(d for c in checks if isinstance(c, Unknown) for d in c.doubts)
        return Unknown("; ".join(dict.fromkeys(reasons)), None, doubts)
    kept = [d for i, d in enumerate(left) if i not in fixed_a] + [d for j, d in enumerate(right) if j not in fixed_b]
    answer = _product("tensordot", left, right, checks, tuple(kept))
    two_runs = sum(isinstance(d, Run) for d in kept) > 1
    if not isinstance(answer, Unknown) or two_runs:
        return answer
    if not isinstance(answer.likely, Refused):
        # The likely reading sets a 1 aside, so where a 1 broadcasts the pairs fit only if they are all equal.
        all_sizes = [d for d in (*left, *right) if not isinstance(d, Run)]
        never = _never_all(pending, broadcasts, listing, unless, proof=False, sizes=all_sizes)
        if never is not None:
            answer = Unknown(answer.reason, never, answer.doubts, answer.partial)
        else:
            others = [d for d in (*left, *right) if not isinstance(d, Run)]
            if answer.likely is None and _all_fit(pending, broadcasts, others):
                # Two names summed, as `n` and `m`, have no likely size on their own; here another pair gives them one.
                answer = Unknown(answer.reason, Known(tuple(kept)), answer.doubts, answer.partial)
    if any_run((left, right)):
        return answer
    return with_cases(answer, [*check_pieces, *kept])


@gated
@uses_facts
def vecdot(a: ShapeLike | str, b: ShapeLike | str, axis: int = -1, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.vecdot`.

    The dot product of vectors along `axis`, which is removed. The two
    sizes there must be equal, with no stretching of a 1, and the other
    axes broadcast.

    An operand with a run of axes is answered when `axis` falls before or
    after the run at every length of it. The other axes broadcast as
    `broadcast` broadcasts runs.

    Args:
        a: The shape of the first operand.
        b: The shape of the second.
        axis: The axis summed over, in each operand.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where this
        answers `Refused`, and `AxisError` for an axis out of range. A
        library that broadcasts first, as torch does, broadcasts the
        operands whole and removes `axis` from the result, counted in it,
        as a sum over it would; two operands of one axis each must then be
        of one size, whatever the axis. A library that pads the operands,
        as the Array API does, takes a negative axis only, and reads it on
        the operands padded with 1s in front to one rank
        (`Products.vecdot_pads`).

    Example:
        >>> from shaperules import fmt_shape, vecdot
        >>> fmt_shape(vecdot(("batch", "n", 3), ("n", 3)).value)
        '(batch, n)'
        >>> fmt_shape(vecdot(("*B", 3), (3,)).value)
        '(*B,)'
    """
    left, right = as_shape(a), as_shape(b)
    decided = LIBRARY.get().products
    broadcasts_first = decided.vecdot_broadcasts_first
    if not broadcasts_first and not decided.vecdot_pads and (not left or not right):
        # NumPy refuses an operand with no axes before it reads the axis: a sequence, or one past a C int, too.
        which = 0 if not left else 1
        return refused("vecdot-scalar", f"vecdot: operand {which} has no axes")
    wide = one_axis("vecdot", axis) or wide_axes("vecdot", axis)
    if wide is not None:
        return wide
    if broadcasts_first:
        return _vecdot_broadcast(left, right, axis)
    if decided.vecdot_pads:
        padded = _vecdot_padded(left, right, _index(axis))
        if not isinstance(padded, tuple):
            return padded
        left, right = padded
    for operand in (left, right):
        if min_rank(operand) == 0:
            # NumPy refuses an operand with no axes before it reads the axis.
            return Unknown(f"vecdot: {fmt_shape(operand)} has no axes when its run is empty")
    i, j = _entry("vecdot", axis, left), _entry("vecdot", axis, right)
    # The axis is one number for both operands, so whichever NumPy finds out of range first, it raises
    # the same AxisError: one operand that refuses it decides, even where the other's run hides the axis.
    for found in (i, j):
        if isinstance(found, Refused):
            return found
    if not isinstance(i, int):
        return i
    if not isinstance(j, int):
        return j
    refusal = Refusal(
        "vecdot-core",
        f"vecdot: shapes {fmt_shape(left)} and {fmt_shape(right)} differ at the axis summed over",
    )
    core_sizes = [_size(left[i]), _size(right[j])]
    core = meet(core_sizes, refusal, "the sizes summed over")
    rest_a = left[:i] + left[i + 1:]
    rest_b = right[:j] + right[j + 1:]
    leading, leading_pieces = batch(rest_a, rest_b, left, right, "vecdot")
    # NumPy's gufunc checks the sizes summed over before the leading axes, as with integer sizes.
    apart = between(refusal, *core_sizes)
    answer = checked_first(check_only(core), leading, apart)
    if any_run((left, right)):
        return answer
    if isinstance(answer, Unknown) and not isinstance(core, Refused) and not isinstance(leading, Refused):
        by_axis = batch_constraints(rest_a, rest_b)
        all_sizes = [d for s in (left, right) for d in s if not isinstance(d, Run)]
        facts = ACTIVE.get()
        if isinstance(core, Known):
            conflict = joint_conflict(by_axis, sizes=all_sizes, facts=facts)
            if conflict is not None:
                return Refused(batch_refusal("vecdot", left, right, conflict))
            if not isinstance(answer.likely, Refused):
                conflict = joint_conflict(by_axis, sizes=all_sizes, facts=facts, assume_large=True)
                if conflict is not None:
                    never = Refused(batch_refusal("vecdot", left, right, conflict))
                    answer = Unknown(answer.reason, never, answer.doubts, answer.partial)
        elif isinstance(core, Unknown):
            # Issue #150: return Refused("vecdot-core") only when core itself never holds.
            core_pair = (
                [("meet", core_sizes[0], core_sizes[1])]
                if not isinstance(core_sizes[0], AnyDim) and not isinstance(core_sizes[1], AnyDim)
                else []
            )
            if core_pair and joint_unsat(core_pair, sizes=all_sizes, facts=facts):
                return Refused(refusal)
            constraints = [*core_pair, *(c for _, cs in by_axis for c in cs)]
            if not isinstance(answer.likely, Refused) and constraints and (
                joint_unsat(constraints, sizes=all_sizes, facts=facts)
                or joint_unsat(constraints, sizes=all_sizes, facts=facts, assume_large=True)
            ):
                answer = Unknown(answer.reason, Refused(refusal), answer.doubts, answer.partial)
    core_pieces: list[Later] = (
        [partial(meet_split, core_sizes, refusal, keep=False)] if isinstance(core, Unknown) else []
    )
    return with_cases(answer, [*core_pieces, *leading_pieces])


def _vecdot_padded(left: Shape, right: Shape, axis: int) -> tuple[Shape, Shape] | Refused | Unknown[Shape]:
    """The operands of `vecdot` as the Array API reads them, padded with 1s in front to one rank, or its refusal.

    The axis must be negative, and at least `-max(1, rank)` of the larger
    rank, each a `ValueError`; two operands with no axes are refused,
    `IndexError`. Where each operand has the axis among its own last axes,
    a run's too, they are given back as they are, and NumPy's reading
    follows: padding changes nothing there. Elsewhere a run leaves the
    padding open.
    """
    name = LIBRARY.get().name
    if axis >= 0:
        return refused("vecdot-axis", f"vecdot: {name} takes a negative axis only, not {axis}")

    def own(shape: Shape) -> bool:
        at = run_at(shape)
        return (len(shape) if at is None else len(shape) - at - 1) >= -axis

    if own(left) and own(right):
        return left, right
    listing = f"{fmt_shape(left)} and {fmt_shape(right)}"
    if any_run((left, right)):
        return Unknown(f"vecdot: {name} pads {listing} to one rank, which a run leaves open, before it reads the axis")
    rank = max(len(left), len(right))
    if -axis > max(1, rank):
        message = f"vecdot: axis {axis} is out of range for {listing}, padded to {rank} axes"
        return refused("axis-out-of-range", message, "AxisError", axis=axis)
    if not rank:
        message = f"vecdot: {name} finds no axis {axis} in two operands with no axes"
        return refused("vecdot-scalar", message, "IndexError")
    return (1,) * (rank - len(left)) + left, (1,) * (rank - len(right)) + right


def _vecdot_broadcast(left: Shape, right: Shape, axis: int) -> Outcome[Shape]:
    """`vecdot` as torch computes it: the operands broadcast whole, and the result summed over `axis`.

    Two operands of one axis each are `vdot`'s instead, whatever the axis.
    """
    axis = _index(axis)
    if any_run((left, right)):
        return _vecdot_broadcast_runs(left, right, axis)
    listing = f"{fmt_shape(left)} and {fmt_shape(right)}"
    if len(left) == 1 and len(right) == 1:
        # Two vectors go to vdot, which takes no axis and stretches no 1.
        refusal = Refusal("vecdot-core", f"vecdot: shapes {listing} differ at the axis summed over")
        sizes = [_size(left[0]), _size(right[0])]
        return with_cases(
            check_only(meet(sizes, refusal, "the sizes summed over")),
            [partial(meet_split, sizes, refusal, keep=False)],
        )
    rank = max(len(left), len(right))
    if not rank:
        # The sum of an array with no axes, which the library's axis rules settle.
        return _reduce((), axis, False, False, True)
    parts: list[Outcome[Dim]] = []
    columns: list[tuple[list[Dim], Refusal]] = []
    for t in range(rank):
        back = rank - t
        column = [_size(s[len(s) - back]) for s in (left, right) if len(s) >= back]
        # Counted from the end of the result, as `broadcast` counts it.
        refusal = Refusal("vecdot-batch", f"vecdot: shapes {listing} do not broadcast", axis=t - rank)
        parts.append(stretch(column, refusal, "the sizes broadcast"))
        columns.append((column, refusal))
    # The refusal nearest the last axis, as `broadcast` gives it.
    for part in reversed(parts):
        if isinstance(part, Refused):
            return part
    place = _normalize_axis(axis, rank)
    if isinstance(place, Refused):
        if all(isinstance(part, Known) for part in parts):
            return place
        # Shapes that turn out not to broadcast are refused first, with another exception.
        pieces: list[Later] = [
            partial(stretch_split, column, refusal, keep=False)
            for part, (column, refusal) in zip(parts, columns, strict=True)
            if isinstance(part, Unknown)
        ]
        unknown: Unknown[Shape] = Unknown(f"{place.refusal.message}, unless the shapes do not broadcast", place)
        return with_cases(unknown, [*pieces, place])
    answer = assemble([check_only(part) if t == place else part for t, part in enumerate(parts)])
    if isinstance(answer, Unknown):
        by_axis = [
            (t - rank, broadcast_constraints(column))
            for t, (part, (column, _)) in enumerate(zip(parts, columns, strict=True))
            if isinstance(part, Unknown)
        ]
        all_sizes = [d for s in (left, right) for d in s if not isinstance(d, Run)]
        facts = ACTIVE.get()

        def never(axes: tuple[int, ...]) -> Refused:
            refusal = columns[axes[-1]][1]
            if len(axes) == 1:
                return Refused(refusal)
            message = f"vecdot: shapes {listing} do not broadcast: no sizes fit {at_once(axes)} at once"
            return Refused(replace(refusal, message=message, axis=None))

        conflict = joint_conflict(by_axis, sizes=all_sizes, facts=facts)
        if conflict is not None:
            return never(conflict)
        if not isinstance(answer.likely, Refused):
            conflict = joint_conflict(by_axis, sizes=all_sizes, facts=facts, assume_large=True)
            if conflict is not None:
                answer = Unknown(answer.reason, never(conflict), answer.doubts, answer.partial)
    kept_pieces: list[Later] = []
    for t, (part, (column, refusal)) in enumerate(zip(parts, columns, strict=True)):
        if t == place:
            if isinstance(part, Unknown):
                kept_pieces.append(partial(stretch_split, column, refusal, keep=False))
        else:
            kept_pieces.append(partial(stretch_split, column, refusal) if isinstance(part, Unknown) else part)
    return with_cases(answer, kept_pieces)


def _vecdot_broadcast_runs(left: Shape, right: Shape, axis: int) -> Outcome[Shape]:
    """`_vecdot_broadcast` for operands with a run of axes: settled where the axis falls before or after the run."""
    listing = f"{fmt_shape(left)} and {fmt_shape(right)}"
    if _vectors(left, right) is not False:
        return Unknown(
            f"vecdot: {listing} each have one axis for some lengths of their runs, and are then summed as vdot "
            "sums them"
        )
    whole = _with_runs([left, right], "vecdot-batch", f"vecdot: shapes {listing}")
    if isinstance(whole, Refused):
        return whole
    shape = whole.value if isinstance(whole, Known) else whole.best()
    if shape is None:
        return whole
    at = run_at(shape)
    place = _normalize_axis(axis, len(shape)) if at is None else settle(axis, shape, at)
    if place is None:
        return in_run("vecdot", axis, shape)
    if isinstance(place, Refused):
        if isinstance(whole, Known):
            return place
        return Unknown(f"{place.refusal.message}, unless the shapes do not broadcast", place)
    summed = shape[:place] + shape[place + 1:]
    if isinstance(whole, Known):
        return Known(summed)
    partial = whole.partial
    if partial is not None and len(partial) == len(shape):
        partial = partial[:place] + partial[place + 1:]
    else:
        partial = None
    return Unknown(whole.reason, Known(summed), whole.doubts, partial)


def _vectors(left: Shape, right: Shape) -> bool | None:
    """Whether both shapes have one axis: None when that depends on the length of a run."""
    if any((min_rank(s) > 1) if run_at(s) is not None else len(s) != 1 for s in (left, right)):
        return False
    return None if any_run((left, right)) else True


def _summed_settled(shape: Shape, after: int) -> bool:
    """Whether a shape has no run, or `after` axes after its run, so that the axis summed is settled."""
    at = run_at(shape)
    return at is None or len(shape) - at - 1 >= after


def _summed_in_run(rule: str, shape: Shape) -> Unknown[Shape]:
    return Unknown(f"{rule}: the axis summed over in {fmt_shape(shape)} falls in its run, or moves with its length")


def _size(entry: Dim | Run) -> Dim:
    """An entry of a shape that is a size: one settled around a run, or of a shape without one."""
    assert not isinstance(entry, Run)
    return entry


def _entry(rule: str, axis: int, shape: Shape) -> int | Refused | Unknown[Shape]:
    """The entry of `shape` that `axis` names, as `normalize_axis` finds it, around a run where there is one."""
    at = run_at(shape)
    if at is None:
        return _normalize_axis(axis, len(shape))
    found = settle(_index(axis), shape, at)
    return in_run(rule, axis, shape) if found is None else found


def _product(
    rule: str, left: Shape, right: Shape, checks: Sequence[Outcome[Dim]], kept: Shape
) -> Outcome[Shape]:
    """The answer of a product whose summed sizes are `checks` and whose result is `kept`."""
    for check in checks:
        if isinstance(check, Refused):
            return check
    if sum(isinstance(d, Run) for d in kept) > 1:
        doubts = tuple(d for c in checks if isinstance(c, Unknown) for d in c.doubts)
        return Unknown(
            f"{rule}: the result would hold the runs of both {fmt_shape(left)} and {fmt_shape(right)}, and a shape "
            "holds one at most",
            None,
            doubts,
        )
    return assemble([*(check_only(c) for c in checks), *kept])


def _in_range(axis: int, shape: Shape) -> bool:
    """Whether an axis is in range for a shape at every length of its run."""
    rank = min_rank(shape)
    return -rank <= axis < rank


def _in_range_somewhere(axis: int, shape: Shape) -> bool:
    """Whether an axis is in range for a shape at some length of its run: any axis is, once the run is long."""
    return run_at(shape) is not None or _in_range(axis, shape)


def _never_all(
    pending: Sequence[tuple[int, int, Dim, Dim]],
    broadcasts: bool,
    listing: str,
    unless: str,
    *,
    proof: bool,
    sizes: Sequence[Dim] = (),
) -> Refused | None:
    """The refusal of `tensordot` when no value of the names fits every pair of summed sizes at once.

    Each pair on its own may fit. Taken together, `(n, n)` summed against
    `(2, 3)` needs `n` to be 2 and 3. A name met by an integer takes it in
    every other pair, until no more are found, and a pair that then never
    fits is refused; when propagation cannot decide, Z3 checks the whole
    system.
    """
    equations = _equations(pending, broadcasts, proof)
    values = forced(equations)
    if values is not None:
        for x, y, a, b in equations:
            if not unequal(substitute(a, values), substitute(b, values)):
                continue
            given = ", ".join(f"{name} = {value}" for name, value in values.items())
            return refused(
                "tensordot-size",
                f"tensordot: shapes {listing} differ at axes {x} and {y}, which are summed{unless}, once the other "
                f"summed sizes make {given}",
                sizes=(a, b),
            )
    if len(pending) >= 2:
        kind = "broadcast" if broadcasts else "meet"
        pairs = [
            (i, [(kind, a, b)])
            for i, (_, _, a, b) in enumerate(pending)
            if not isinstance(a, AnyDim) and not isinstance(b, AnyDim)
        ]
        conflict = joint_conflict(pairs, sizes=sizes, facts=ACTIVE.get(), assume_large=not proof)
        if conflict is not None:
            return refused(
                "tensordot-size",
                f"tensordot: shapes {listing} cannot agree at every summed axis{unless}",
                sizes=pending[conflict[0]][2:] if len(conflict) == 1 else (),
            )
    return None


def _all_fit(pending: Sequence[tuple[int, int, Dim, Dim]], broadcasts: bool, sizes: Sequence[Dim]) -> bool:
    """Whether every pair of summed sizes fits once the values the pairs force are given, a 1 set aside.

    `sizes` are the operands' other sizes, which those values must not make negative. Only a name met
    by an integer is fixed, as `meet` takes no formula's value for its likely size, and not to 0, as
    the likely reading takes no name to be 0.
    """
    equations = _equations(pending, broadcasts, proof=False)
    values = forced(equations, sizes, linear=False)
    if values is None or 0 in values.values():
        return False
    return all(equal(substitute(a, values), substitute(b, values)) for _, _, a, b in equations)


def _equations(
    pending: Sequence[tuple[int, int, Dim, Dim]], broadcasts: bool, proof: bool
) -> list[tuple[int, int, Dim, Dim]]:
    """The pairs of summed sizes that must be equal for the call to be valid.

    Where a 1 broadcasts, a pair is an equation only when neither size can
    be 1, for a proof; for the likely reading, which sets a 1 aside, when
    neither is the integer 1.
    """
    if not broadcasts:
        return list(pending)
    if proof:
        return [p for p in pending if not can_be(p[2], 1) and not can_be(p[3], 1)]
    return [p for p in pending if 1 not in (p[2], p[3])]


def _not_vectors(name: str, left: Shape, right: Shape) -> Refused:
    return refused(
        f"{name}-vectors", f"{name}: takes operands of one axis each, not {fmt_shape(left)} and {fmt_shape(right)}"
    )


def _tensordot_axes(axes: TensordotAxes, left: Shape) -> tuple[list[int], list[int]]:
    """The axes of each operand, as NumPy reads the `axes` argument, before they are brought into range.

    A count larger than the axes of `left`, which has no run, gives the
    first pair only: its first axis is out of range, which the walk over
    the pairs refuses before any other, and the lists NumPy builds for a
    count such as 10**6 are not built.
    """
    if isinstance(axes, bool) or _is_one_axis(axes):
        # A bool is a count, as NumPy and torch read it: True sums one axis. NumPy negates the count as
        # given: an unsigned NumPy integer wraps around, and the first operand then has no axes summed over.
        # A library that reads no count through NumPy's conversions, MLX, reads it as a Python int.
        count = operator.index(axes)  # type: ignore[arg-type]
        if casts():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                negated = operator.index(-axes)  # type: ignore[operator]
        else:
            negated = -count
        if negated == -count and count > len(left) and run_at(left) is None:
            return [negated], [0]
        return list(range(negated, 0)), list(range(count))
    first, second = axes  # type: ignore[misc]
    return _listed(first), _listed(second)


def _numpy_axes(axes: object) -> Outcome[Shape] | None:
    """NumPy's refusals of `axes` that the walk over the pairs does not make, or None.

    NumPy puts the axes listed in a set, which a 0-d array does not allow
    from NumPy 2.5; NumPy 2.1 reads one as its integer.
    """
    if _is_one_axis(axes):
        return None
    listed = _axes_listed(axes)
    if any(getattr(x, "ndim", None) == 0 and not is_numpy_scalar(x) for x in listed):
        refusal = refused("argument-type", f"tensordot: an axis listed in {axes!r} is an array", "TypeError")
        reason = "tensordot: NumPy 2.5 refuses a 0-d array among the axes, and 2.1 reads it as an integer"
        return Unknown(reason, refusal)
    return None


def _axes_listed(axes: object) -> list[object]:
    """Each axis listed in a pair of `axes`, as written: the parts' items, or a part that is one axis."""
    listed: list[object] = []
    for part in cast("Iterable[object]", axes):
        several = isinstance(part, (tuple, list)) or is_array(part)
        listed.extend(cast("Iterable[object]", part) if several else [part])
    return listed


def _spelled(axes: object, spelling: AxesSpelling) -> bool:
    """Whether `axes` is spelled as a library that reads only some spellings takes it: JAX, torch or MLX."""
    if spelling is AxesSpelling.ANY_INTEGERS_TWO_SEQUENCES:
        # MLX reads a count as NumPy does, and a pair only as two sequences.
        return not (isinstance(axes, (tuple, list)) and len(axes) == 2 and any(map(_is_one_axis, axes)))
    if type(axes) is int or (isinstance(axes, int) and spelling is AxesSpelling.INT_OR_TWO_SEQUENCES):
        # torch takes a subclass of int, a bool and an `IntEnum` too; JAX only an int itself.
        return True
    if not isinstance(axes, (tuple, list)) or len(axes) != 2:
        return False
    first, second = axes
    ints = isinstance(first, int) and isinstance(second, int) and spelling is AxesSpelling.PYTHON_INT_OR_PAIR
    lists = isinstance(first, (tuple, list)) and isinstance(second, (tuple, list))
    if spelling is AxesSpelling.INT_OR_TWO_SEQUENCES and lists:
        # torch reads each axis of the lists as an int, and refuses a bool there.
        return not any(isinstance(axis, bool) for axis in (*first, *second))
    return ints or (isinstance(first, (tuple, list)) and isinstance(second, (tuple, list)))


def _negative(axes: TensordotAxes) -> bool:
    """Whether `axes` is a negative count."""
    return not isinstance(axes, bool) and _is_one_axis(axes) and operator.index(axes) < 0  # type: ignore[arg-type]


def _listed(value: object) -> list[int]:
    if isinstance(value, Sequence) or is_array(value):
        return [operator.index(x) for x in value]  # type: ignore[attr-defined]
    return [operator.index(value)]  # type: ignore[arg-type]


def _tensordot_axis(axis: int, shape: Shape, which: str) -> int | Refused | Unknown[Shape] | None:
    """The entry of `shape` that a summed axis names.

    Returns:
        The entry; the refusal for an axis out of range; `Unknown` for one
        out of range only while the shape's run is short; None for one in
        range at every length of the run that falls in it, or moves with
        its length.
    """
    at = run_at(shape)
    rank = len(shape) if at is None else min_rank(shape)
    if not -rank <= axis < rank:
        message = f"tensordot: axis {axis} is out of range for the {which} operand, of {rank} dimensions"
        if at is not None:
            return Unknown(
                f"tensordot: axis {axis} is out of range for the {which} operand, {fmt_shape(shape)}, unless its run "
                "is long enough"
            )
        return refused("axis-out-of-range", message, "IndexError", axis=axis)
    if at is None:
        return axis % rank
    return settle(axis, shape, at)
