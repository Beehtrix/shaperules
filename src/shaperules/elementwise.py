"""Broadcasting, the functions that broadcast their operands, and the matrix product."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

from . import _fast
from ._assemble import (
    AxisConstraints,
    apart_when_large,
    assemble,
    at_once,
    batch_constraints,
    batch_refusal,
    between,
    broadcast_constraints,
    check_only,
    checked_first,
    fits_pinned,
    is_one,
    joint_conflict,
    joint_unsat,
    meet,
    meet_split,
    stretch,
    stretch_split,
    stretch_to_split,
)
from ._cases import Later, with_cases
from ._context import ACTIVE, LIBRARY
from ._gate import gated, ungated
from ._read import as_integer, is_bool, past_intp_in, shape_argument
from ._read import is_one as is_integer
from ._runs import min_rank
from .dims import (
    AnyDim,
    Dim,
    DimLike,
    Run,
    Shape,
    ShapeLike,
    Sizes,
    any_run,
    as_shape,
    at_most,
    can_be,
    dim,
    equal,
    fmt,
    fmt_shape,
    never_negative,
    rank_low,
    run_at,
    same_run,
    unequal,
)
from .facts import Facts, _given, uses_facts
from .forms import PolyForm
from .outcome import Doubt, Known, Outcome, Refusal, Refused, Unknown, refused


@gated
@uses_facts
def broadcast_pair(a: DimLike, b: DimLike, *, facts: Facts | None = None) -> Outcome[Dim]:
    """The size two sizes broadcast to along one axis.

    Args:
        a: The size on one operand.
        b: The size on the other.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        `Known` when the result is certain (`3` and `1`, `n` and `n`),
        `Refused` when they never broadcast (`3` and `4`, `n + 2` and
        `n + 3`), else `Unknown` (`n` and `3`, `n` and `m`, `n` and `n - 1`).
    """
    x, y = dim(a), dim(b)
    refusal = Refusal("broadcast", f"sizes {fmt(x)} and {fmt(y)} do not broadcast")
    return stretch([x, y], refusal, "sizes")


@gated
@uses_facts
def match_pair(a: DimLike, b: DimLike, *, facts: Facts | None = None) -> Outcome[Dim]:
    """The size of two sizes that must be equal.

    For the places where NumPy does not stretch a 1: the inner sizes of a
    matrix product, the other axes of a concatenation.

    Args:
        a: One size.
        b: The other.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        `Known` when they are provably equal, `Refused` when they provably
        differ, else `Unknown`.
    """
    x, y = dim(a), dim(b)
    refusal = Refusal("mismatch", f"sizes {fmt(x)} and {fmt(y)} differ")
    return meet([x, y], refusal, "sizes")


@gated
def broadcast(*shapes: ShapeLike | str, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape several shapes broadcast to: `numpy.broadcast_shapes`.

    Shapes align at their last axis. Along each axis the sizes that are
    not 1 must agree, and a missing leading axis counts as 1.

    A shape may hold a run of axes. The axes after it are counted from the
    back, as every axis is here, so they line up. One run lines up with
    itself when every shape that holds it has as many axes after it. The
    answer is `Unknown` where an axis of the result falls in a run that
    meets another size, another run, or itself at other axes.

    Args:
        *shapes: The shapes of the operands. None at all gives `()`,
            and is refused under a library that needs a shape. One
            integer is a shape of one axis, as `numpy.broadcast_shapes`
            reads it: a Python int under every library but such a one,
            and a NumPy integer where the library takes one as a shape.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The broadcast shape. NumPy raises `ValueError` where this answers
        `Refused`.

    Example:
        >>> from shaperules import broadcast, fmt_shape
        >>> fmt_shape(broadcast((8, 1, 3), ("n", 3)).value)
        '(8, n, 3)'
        >>> fmt_shape(broadcast(("*B", "n"), ("*B", 1)).value)
        '(*B, n)'
    """
    # No shape at all is the general path's: a library may need one.
    fast = _fast.broadcast(shapes) if shapes else None
    if fast is not None:
        return fast
    return _given(facts, general_broadcast, *shapes)


def _one_axis(shape: object) -> object:
    """A shape of `broadcast` as written, with one integer read as a shape of one axis.

    A Python int is one under every library, as `numpy.broadcast_shapes`,
    `torch.broadcast_shapes` and JAX's read it; a NumPy integer, or an
    array with no axes, where the library takes one integer as a shape.
    A bool is left to `as_shape`, which refuses it.
    """
    if type(shape) is int or (
        not isinstance(shape, (tuple, list, str)) and is_integer(shape) and not is_bool(shape)
        and "broadcast" in LIBRARY.get().functions.int_as_shape
    ):
        return (as_integer(shape),)
    return shape


def general_broadcast(*shapes: ShapeLike | str) -> Outcome[Shape]:
    """`broadcast` without the fast path for integer shapes; the same answer, slower."""
    if LIBRARY.get().functions.broadcast_needs_shapes:
        if not shapes:
            return refused("broadcast-no-shape", "broadcast: no shape, where one at least is needed", "ValueError")
        if any(not isinstance(s, (tuple, list, str)) and is_integer(s) and not is_bool(s) for s in shapes):
            return refused("broadcast-int-shape", "broadcast: an integer is not a shape here", "RuntimeError")
    every = [as_shape(_one_axis(s)) for s in shapes]  # type: ignore[arg-type]
    listing = " ".join(fmt_shape(s) for s in every)
    if any_run(every):
        return _with_runs(every, "broadcast", f"shapes {listing}")
    operands = cast("list[Sizes]", every)
    rank = max((len(s) for s in operands), default=0)
    parts: list[Outcome[Dim]] = []
    pieces: list[Later] = []
    doubtful: dict[int, Refusal] = {}
    constraints: list[AxisConstraints] = []
    for axis in range(rank):
        back = rank - axis
        column = [s[len(s) - back] for s in operands if len(s) >= back]
        refusal = Refusal(
            "broadcast",
            f"shapes {listing} do not broadcast: they disagree at axis {axis - rank}",
            axis=axis - rank,
        )
        part = stretch(column, refusal, f"sizes at axis {axis - rank}")
        parts.append(part)
        if isinstance(part, Unknown):
            constraints.append((axis - rank, broadcast_constraints(column)))
            doubtful[axis - rank] = refusal
            pieces.append(partial(stretch_split, column, refusal))
        else:
            pieces.append(part)
    answer = assemble(_last_refusal_first(parts))
    if isinstance(answer, Unknown):
        all_sizes = [d for s in operands for d in s]
        facts = ACTIVE.get()

        def never(axes: tuple[int, ...]) -> Refused:
            if len(axes) == 1:
                return Refused(doubtful[axes[0]])
            return refused(
                "broadcast", f"shapes {listing} do not broadcast: no sizes fit {at_once(axes)} at once"
            )

        conflict = joint_conflict(constraints, sizes=all_sizes, facts=facts)
        if conflict is not None:
            return never(conflict)
        if not isinstance(answer.likely, Refused):
            conflict = joint_conflict(constraints, sizes=all_sizes, facts=facts, assume_large=True)
            if conflict is not None:
                answer = Unknown(answer.reason, never(conflict), answer.doubts, answer.partial)
    return with_cases(answer, pieces)


@gated
@uses_facts
def broadcast_arrays(*shapes: ShapeLike | str, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of every array `numpy.broadcast_arrays` returns.

    They all have one shape, `broadcast` of the operands.

    Args:
        *shapes: The shapes of the operands.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The common shape, with `broadcast`'s answers, and `()` for no
        operand under every library.
    """
    return _broadcast(*shapes) if shapes else Known(())


def _sizes_kept(source: Shape, wanted: tuple[object, ...]) -> Outcome[Shape] | tuple[object, ...]:
    """A target with a negative size, where -1 keeps the array's size at its own axes, as torch's `expand` does.

    The target with each such -1 written as the size, or the answer: a
    -1 at a leading axis is refused, and any other negative size too,
    except where the target, its -1s written as sizes, holds a 0 or a
    name that may be one: torch then makes a tensor of the negative size
    rather than refusing it, and the answer is `Unknown`. Too many axes
    are refused first, then a size of the array that never stretches to
    the target's at its axis, a negative one included, as torch's
    `expand` checks the axes from the last before it makes the tensor.
    """
    goal = as_shape(cast("list[DimLike]", [d for d in wanted if not (isinstance(d, int) and d < 0)]))
    if run_at(source) is not None or run_at(goal) is not None:
        return Unknown("broadcast_to: a negative size in the target beside a run of axes is not modelled")
    lead = len(wanted) - len(source)
    if lead < 0:
        return refused(
            "broadcast-to-rank",
            f"broadcast_to: {fmt_shape(source)} has more axes than the target {tuple(wanted)}",
        )
    for i in range(len(wanted) - 1, lead - 1, -1):
        d, have = wanted[i], cast(Dim, source[i - lead])
        if (isinstance(d, int) and d == -1) or can_be(have, 1):
            continue
        if (isinstance(d, int) and d < 0) or unequal(have, dim(cast(DimLike, d))):
            return refused(
                "broadcast-to",
                f"broadcast_to: {fmt_shape(source)} does not stretch to {tuple(wanted)} at axis {i - len(wanted)}",
                axis=i - len(wanted),
                sizes=(have, cast(Dim, d)),
            )
    out: list[object] = []
    for i, d in enumerate(wanted):
        if not (isinstance(d, int) and d < 0):
            out.append(d)
        elif d == -1 and i >= lead:
            out.append(source[i - lead])
        elif d == -1 and source:
            return refused(
                "broadcast-to-negative", f"broadcast_to: -1 in the target {wanted} stands at an axis the array has not"
            )
        else:
            out.append(d)
    if not any(isinstance(d, int) and d < 0 for d in out):
        return tuple(out)
    # A size kept by -1 counts: torch makes `(-2, 0)` of `(0,)` and `(-2, -1)`. A name may be 0.
    if any(not isinstance(d, int) or d == 0 for d in out):
        return Unknown(f"broadcast_to: torch makes a tensor of a negative size for the target {wanted}, "
                       "which holds a 0 or may, rather than refusing it")
    return refused("broadcast-to-negative", f"broadcast_to: the target {wanted} has a negative size")
    return tuple(out)


@gated
@uses_facts
def broadcast_to(
    shape: ShapeLike | str, target: ShapeLike | str | int, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.broadcast_to`: the target, when the array stretches to it.

    Unlike `broadcast`, only the array's sizes stretch. Aligned at the last
    axis, each of its sizes must equal the target's or be 1, and it may not
    have more axes than the target.

    The shape and the target may hold a run of axes. The sizes after a run
    are counted from the back, so they meet as they do without one: a size
    that never stretches there is refused at every length of the run,
    unless the array has more axes than the target at some lengths, where
    NumPy refuses the ranks first: that is `Unknown`, likely the refusal
    of long runs. A
    size of the array that meets the target's run fits only when it is 1;
    the array's run fits the target when the target holds the same run with
    as many axes after it. Elsewhere the answer is `Unknown`, most likely
    the target.

    Args:
        shape: The shape of the array.
        target: The shape asked for. An integer is a shape of one axis,
            where the library takes one. Where the library keeps a size
            for -1, as torch does, -1 at an axis of the array is its size.
            A size that may be negative, such as `n - 1`, answers
            `Unknown`, as `like` does, unless the call is refused where
            it is a size: then it is refused where it is negative too.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The target shape. NumPy raises `ValueError` where this answers
        `Refused`: a size that never fits, too many axes, or a negative
        size in the target. An `Unknown` for sizes that may not fit has a
        `Doubt` of kind `broadcast-to` for each axis in doubt, with the
        array's size and the target's.

    Example:
        >>> from shaperules import broadcast_to, fmt_shape
        >>> fmt_shape(broadcast_to((1, "n"), ("m", "n")).value)
        '(m, n)'
        >>> broadcast_to((2, 3), (3,)).refusal.kind
        'broadcast-to-rank'
        >>> fmt_shape(broadcast_to((3,), ("*B", 3)).value)
        '(*B, 3)'
    """
    source = as_shape(shape)
    if (is_integer(target) or isinstance(target, (PolyForm, AnyDim))) and "broadcast_to" not in (
        LIBRARY.get().functions.int_as_shape
    ):
        message = f"broadcast_to: the target {target!r} is one size, not a sequence"
        return refused("shape-not-a-tuple", message, "TypeError")
    wanted: Any = shape_argument(target)
    too_large = past_intp_in("broadcast_to", wanted)
    if too_large is not None:
        return too_large
    if not isinstance(wanted, str) and any(isinstance(d, int) and d < 0 for d in wanted):
        if not LIBRARY.get().functions.broadcast_to_keeps_size:
            return refused("broadcast-to-negative", f"broadcast_to: the target {tuple(wanted)} has a negative size")
        kept = _sizes_kept(source, tuple(wanted))
        if not isinstance(kept, tuple):
            return kept
        wanted = cast("tuple[DimLike, ...]", kept)
    goal = as_shape(wanted)
    sizes = [size for size in goal if not isinstance(size, Run)]
    if not LIBRARY.get().functions.broadcast_to_keeps_size and any(at_most(size, -1) for size in sizes):
        return refused("broadcast-to-negative", f"broadcast_to: the target {fmt_shape(goal)} has a negative size")
    answer = _broadcast_to(source, goal)
    doubtful = [size for size in sizes if not isinstance(size, AnyDim) and not never_negative(size)]
    if not doubtful:
        return answer
    if isinstance(answer, Refused) and not LIBRARY.get().functions.broadcast_to_keeps_size:
        # Where a size is negative it is refused before the array is read, so every reading is refused.
        return answer
    # A size such as `n - 1`: refused where it is negative, or under torch read as -1, which a size is not likely to be.
    reason = f"broadcast_to: the size {fmt(doubtful[0])} in {fmt_shape(goal)} may be negative"
    if isinstance(answer, Unknown):
        return Unknown(reason, answer.likely, answer.doubts, answer.partial)
    return Unknown(reason, answer)


def _broadcast_to(source: Shape, goal: Shape) -> Outcome[Shape]:
    """`broadcast_to` once the target is read, its sizes taken as sizes whatever their sign."""
    at, goal_at = run_at(source), run_at(goal)
    if (goal_at is None and min_rank(source) > len(goal)) or (_one_run(source, goal) and len(source) > len(goal)):
        return refused(
            "broadcast-to-rank",
            f"broadcast_to: {fmt_shape(source)} has more axes than the target {fmt_shape(goal)}",
        )
    tail = source if at is None else source[at + 1:]
    goal_tail = goal if goal_at is None else goal[goal_at + 1:]
    shared = min(len(tail), len(goal_tail))
    back: list[Dim | Outcome[Dim]] = []
    pieces: list[Later] = []
    doubtful: dict[int, Refusal] = {}
    constraints: list[AxisConstraints] = []
    no_runs = at is None and goal_at is None
    for p in range(shared, 0, -1):
        have, want = _size(tail[-p]), _size(goal_tail[-p])
        part = _stretch_to(have, want, source, goal, -p)
        if isinstance(part, Refused):
            return _ranks_first(source, goal, part)
        back.append(part)
        refusal = Refusal(
            "broadcast-to",
            f"broadcast_to: {fmt_shape(source)} does not stretch to {fmt_shape(goal)} at axis {-p}",
            axis=-p,
            sizes=(have, want),
        )
        if isinstance(part, Unknown):
            if not isinstance(have, AnyDim) and not isinstance(want, AnyDim):
                constraints.append((-p, [("broadcast_to", have, want)]))
                doubtful[-p] = refusal
        if no_runs:
            pieces.append(partial(stretch_to_split, have, want, refusal) if isinstance(part, Unknown) else part)
    all_sizes = [d for s in (source, goal) for d in s if not isinstance(d, Run)]

    def never(axes: tuple[int, ...]) -> Refused:
        if len(axes) == 1:
            return Refused(doubtful[axes[0]])
        return refused(
            "broadcast-to",
            f"broadcast_to: {fmt_shape(source)} does not stretch to {fmt_shape(goal)}: "
            f"no sizes fit {at_once(axes)} at once",
        )

    conflict = joint_conflict(constraints, sizes=all_sizes, facts=ACTIVE.get())
    if conflict is not None:
        return _ranks_first(source, goal, never(conflict))
    if no_runs:
        lead = cast(Sizes, goal[: len(goal) - shared])
        answer = assemble([*lead, *back])
        if isinstance(answer, Unknown) and not isinstance(answer.likely, Refused):
            conflict = joint_conflict(constraints, sizes=all_sizes, facts=ACTIVE.get(), assume_large=True)
            if conflict is not None:
                answer = Unknown(answer.reason, never(conflict), answer.doubts, answer.partial)
        return with_cases(answer, [*lead, *pieces])
    return _broadcast_to_runs(source, goal, back)


def _ranks_first(source: Shape, goal: Shape, refusal: Refused) -> Outcome[Shape]:
    """A size of the array that never stretches to the target's, at every length of a run, once the ranks are read.

    NumPy compares the ranks before the sizes. Where a run makes the array
    hold more axes than the target at some of its lengths, NumPy refuses
    the ranks there: the answer is `Unknown`, likely the refusal of long
    runs, the ranks' where the array holds the run and the sizes' where
    the target does.
    """
    at, goal_at = run_at(source), run_at(goal)
    if at is not None and goal_at is None:
        most = len(goal) - min_rank(source)
        ranks = refused(
            "broadcast-to-rank",
            f"broadcast_to: {fmt_shape(source)} has more axes than the target {fmt_shape(goal)} where its run has "
            f"more than {most}",
        )
        return Unknown(f"{ranks.refusal.message}, and where it has {most} or fewer: {refusal.refusal.message}", ranks)
    if at is None and goal_at is not None and len(source) > min_rank(goal):
        return Unknown(
            f"broadcast_to: {fmt_shape(source)} has more axes than the target {fmt_shape(goal)} while the target's "
            f"run is short, and where it is long: {refusal.refusal.message}",
            refusal,
        )
    if at is not None and goal_at is not None and not _one_run(source, goal):
        return Unknown(
            f"broadcast_to: {fmt_shape(source)} may have more axes than the target {fmt_shape(goal)}, by the lengths "
            f"of their runs, and where it has not: {refusal.refusal.message}",
            refusal,
        )
    return refusal


def _stretch_to(have: Dim, want: Dim, source: Shape, goal: Shape, where: int | None) -> Dim | Outcome[Dim]:
    """One size of `broadcast_to`'s array against the target's.

    `where` is the axis counted from the back, or None for a size before a
    run, whose axis from the back depends on the run's length.
    """
    if equal(have, want) or is_one(have) or fits_pinned(have, want):
        return want
    place = f"at axis {where}" if where is not None else "before the run"
    refusal = Refusal(
        "broadcast-to",
        f"broadcast_to: {fmt_shape(source)} does not stretch to {fmt_shape(goal)} {place}",
        axis=where,
        sizes=(have, want),
    )
    if unequal(have, want) and not can_be(have, 1):
        return Refused(refusal)
    # A target of 1 takes only a 1: "must be 1", not "must be 1 or 1".
    reason = f"size {fmt(have)} {place} must be {'1' if is_one(want) else f'{fmt(want)} or 1'}"
    # Sizes never equal fit only where the array's is 1, and sizes that fit only where a name is 0 or 1 fit
    # nowhere else: as for `broadcast`, the likely reading is the refusal.
    never = unequal(have, want) or (apart_when_large(have, want) and apart_when_large(have, 1))
    likely: Known[Dim] | Refused = Refused(refusal) if never else Known(want)
    doubt = Doubt("broadcast-to", (have, want), where, likely)
    return Unknown(reason, likely, (doubt,), (doubt,))


def _one_run(source: Shape, goal: Shape) -> bool:
    """Whether the array and the target each hold a run, and it is one run."""
    at, goal_at = run_at(source), run_at(goal)
    if at is None or goal_at is None:
        return False
    return same_run(cast(Run, source[at]), cast(Run, goal[goal_at]))


def _broadcast_to_runs(source: Shape, goal: Shape, back: list[Dim | Outcome[Dim]]) -> Outcome[Shape]:
    """`broadcast_to` where the array or the target holds a run, once the sizes after the runs fit or may.

    Args:
        source: The array's shape.
        goal: The target.
        back: The answer at each axis after the runs that both have,
            counted from the back.
    """
    at, goal_at = run_at(source), run_at(goal)
    shared = len(back)
    likely = Known(goal)
    doubts = [d for part in back if isinstance(part, Unknown) for d in part.doubts]
    if at is None:
        # The array's sizes before the target's sizes after its run meet the
        # run, or the sizes before it: only a 1 fits them all.
        run = cast(Run, goal[cast(int, goal_at)])
        reaching = cast(Sizes, source[: len(source) - shared])
        found = [
            Doubt("broadcast-to", (have, run), i - len(source))
            for i, have in enumerate(reaching)
            if not is_one(have)
        ]
        if found:
            listing = ", ".join(f"{fmt(d.sizes[0])} at axis {d.axis}" for d in found)
            return Unknown(
                f"broadcast_to: {listing} of {fmt_shape(source)} must be 1, or equal the sizes of the target that "
                f"meet it in or before its run {fmt(run)}",
                likely,
                (*doubts, *found),
            )
        parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = [*goal[: len(goal) - shared], *back]
        if len(source) > len(goal) - 1 + rank_low(run):
            parts.append(Unknown(
                f"broadcast_to: {fmt_shape(source)} has more axes than the target {fmt_shape(goal)} unless the run "
                f"{fmt(run)} has at least {len(source) - len(goal) + 1} of them",
                Known(()),
            ))
        return assemble(parts)
    run = cast(Run, source[at])
    tail = source[at + 1:]
    if not _one_run(source, goal) or len(tail) != shared or len(goal) - cast(int, goal_at) - 1 != shared:
        return Unknown(
            f"broadcast_to: which sizes of the target {fmt_shape(goal)} the run {fmt(run)} of {fmt_shape(source)} "
            "must stretch to depends on the lengths of the runs",
            likely,
            tuple(doubts),
        )
    # One run, with as many axes after it in each: the sizes before it meet
    # those of the target, counted back from the run.
    head, goal_head = cast(Sizes, source[:at]), cast(Sizes, goal[: cast(int, goal_at)])
    front: list[Dim | Outcome[Dim]] = list(goal_head[: len(goal_head) - len(head)])
    for q in range(len(head), 0, -1):
        part = _stretch_to(head[-q], goal_head[-q], source, goal, None)
        if isinstance(part, Refused):
            return part
        front.append(part)
    return assemble([*front, run, *back])


@gated
@uses_facts
def where(
    condition: ShapeLike | str, x: ShapeLike | str, y: ShapeLike | str, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.where(condition, x, y)`: the three operands broadcast.

    The element type is `result_type(x, y)`. That gives the type only: a
    Python number among `x` and `y` that the library refuses by its value
    is each library's own check, which `result_type` does not judge for
    `where`. With one operand, `np.where` is `np.nonzero`, which is not
    this rule.

    Args:
        condition: The shape of the condition.
        x: The shape of the values taken where it holds.
        y: The shape of the values taken where it does not.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The broadcast shape, with `broadcast`'s answers.
    """
    return _broadcast(condition, x, y)


@gated
@uses_facts
def clip(
    a: ShapeLike | str, a_min: ShapeLike | str | None, a_max: ShapeLike | str | None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.clip`: the array and the bounds given broadcast.

    A bound of None is left out. The element type is `result_type` of the
    array and the bounds given, a Python number among them as its type.
    That gives the type only: a bound that the library refuses by its
    value, as NumPy does a Python int that does not fit the array's type,
    is each library's own check, which `result_type` does not judge for
    `clip`.

    Args:
        a: The shape of the array.
        a_min: The shape of the lower bound, or None.
        a_max: The shape of the upper bound, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The broadcast shape, with `broadcast`'s answers. Two bounds of None
        are refused under a library whose `clip` needs a bound.
    """
    if a_min is None and a_max is None and LIBRARY.get().functions.clip_needs_a_bound:
        return refused("clip-bounds", "clip: a_min and a_max are both None")
    operands: Sequence[ShapeLike | str] = [s for s in (a, a_min, a_max) if s is not None]
    return _broadcast(*operands)


@gated
def matmul(a: ShapeLike | str, b: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of a matrix product: `a @ b`, `numpy.matmul`.

    A one-dimensional operand is a row on the left and a column on the
    right, and its axis is dropped from the result. The last axis of `a`
    must equal the last-but-one of `b`, with no stretching of a 1. The
    axes before the last two broadcast.

    An operand with a run of axes is answered when its last two axes come
    after the run, so that it is a stack of matrices for every length of
    the run. Its leading axes then broadcast as `broadcast` does. A left
    operand with one axis after its run paired with a 1D or 2D right
    operand without a run is also answered: `(*B, k) @ (k,)` is `(*B,)`
    and `(*B, k) @ (k, m)` is `(*B, m)` for every length of `B`.

    Args:
        a: The shape of the left operand.
        b: The shape of the right operand.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of the product. NumPy raises `ValueError` where this
        answers `Refused`.
    """
    fast = _fast.matmul(a, b)
    if fast is not None:
        return fast
    return _given(facts, general_matmul, a, b)


def general_matmul(a: ShapeLike | str, b: ShapeLike | str) -> Outcome[Shape]:
    """`matmul` without the fast path for integer shapes; the same answer, slower."""
    left, right = as_shape(a), as_shape(b)
    # NumPy checks that each operand has an axis, then the sizes multiplied, then the leading axes. The first
    # two may be settled where a run leaves the rest to its length: an operand with no axes, or sizes
    # multiplied that are settled around the runs and never equal, are refused at every length.
    if not left or not right:
        which = 0 if not left else 1
        return refused("matmul-scalar", f"matmul: operand {which} has no axes; use * for a scalar")
    refusal = Refusal(
        "matmul-core",
        f"matmul: shapes {fmt_shape(left)} and {fmt_shape(right)} do not align: "
        f"the last axis of the first must equal the last-but-one of the second",
    )
    left_at, right_at = run_at(left), run_at(right)
    if left_at is not None and len(left) - left_at == 2 and right_at is None and len(right) in (1, 2):
        core_sizes = [_size(left[-1]), _size(right[0])]
        core = meet(core_sizes, refusal, "the inner sizes of the product")
        result_tail: tuple[Dim, ...] = () if len(right) == 1 else (_size(right[1]),)
        return assemble([check_only(core), *left[:-1], *result_tail])
    for operand in (left, right):
        at = run_at(operand)
        if at is not None and len(operand) - at < 3:
            multiplied = _multiplied(left, right)
            if multiplied is not None:
                settled = meet(list(multiplied), refusal, "the inner sizes of the product")
                if isinstance(settled, Refused):
                    return settled
            return Unknown(
                f"matmul: the last two axes of {fmt_shape(operand)} are not both after its run, so which sizes "
                "are multiplied depends on the run's length"
            )
    left_vector, right_vector = len(left) == 1, len(right) == 1
    rows = (1,) + left if left_vector else left
    columns = right + (1,) if right_vector else right
    core_sizes = [_size(rows[-1]), _size(columns[-2])]
    core = meet(core_sizes, refusal, "the inner sizes of the product")
    leading, leading_pieces = batch(rows[:-2], columns[:-2], left, right)
    parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = [leading]
    tail: list[Dim | Run] = []
    if not left_vector:
        tail.append(rows[-2])
    if not right_vector:
        tail.append(columns[-1])
    parts.extend(tail)
    # The sizes multiplied are checked before the leading axes, which may refuse where they are in doubt.
    apart = between(refusal, *core_sizes)
    answer = checked_first(check_only(core), assemble(parts), apart)
    if any_run((left, right)):
        return answer
    if isinstance(answer, Unknown) and not isinstance(core, Refused) and not isinstance(leading, Refused):
        by_axis = batch_constraints(rows[:-2], columns[:-2])
        all_sizes = [d for s in (left, right) for d in s if not isinstance(d, Run)]
        facts = ACTIVE.get()
        if isinstance(core, Known):
            conflict = joint_conflict(by_axis, sizes=all_sizes, facts=facts)
            if conflict is not None:
                return Refused(batch_refusal("matmul", left, right, conflict))
            if not isinstance(answer.likely, Refused):
                conflict = joint_conflict(by_axis, sizes=all_sizes, facts=facts, assume_large=True)
                if conflict is not None:
                    never = Refused(batch_refusal("matmul", left, right, conflict))
                    answer = Unknown(answer.reason, never, answer.doubts, answer.partial)
        elif isinstance(core, Unknown):
            # Issue #150: return Refused("matmul-core") only when core itself never holds.
            # When core can hold on some assignment and only core+batch is unsat, keep Unknown
            # with likely=Refused(core) so the refusal kind matches every assignment.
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
    return with_cases(answer, [*core_pieces, *leading_pieces, *tail])


def _multiplied(left: Shape, right: Shape) -> tuple[Dim, Dim] | None:
    """The two sizes `matmul` multiplies, where they are the same entries at every length of the runs.

    The last axis of `left`, and the last-but-one of `right`, or its one
    axis, must each be a size rather than its run, at every length: after
    the run, or in a shape without one. None where either is not.
    """
    if isinstance(left[-1], Run):
        return None
    at = run_at(right)
    if at is None:
        return _size(left[-1]), _size(right[-2] if len(right) > 1 else right[-1])
    if len(right) - at < 3:
        return None
    return _size(left[-1]), _size(right[-2])


def batch(a: Shape, b: Shape, left: Shape, right: Shape, name: str = "matmul") -> tuple[Outcome[Shape], list[Later]]:
    """The broadcast of the leading axes of a generalized ufunc's two operands, and the pieces for its cases.

    Args:
        a: The leading axes of the first operand. They may hold a run.
        b: The leading axes of the second.
        left: The whole first operand, for the message.
        right: The whole second operand, for the message.
        name: The function, which names the refusal: `matmul-batch`.

    Returns:
        The broadcast shape (or the refusal nearest the last axis), and
        the pieces that write its cases when neither operand holds a run.
    """
    if any_run((a, b)):
        return (
            _with_runs(
                [a, b], f"{name}-batch", f"{name}: the leading axes of {fmt_shape(left)} and {fmt_shape(right)}"
            ),
            [],
        )
    rank = max(len(a), len(b))
    parts: list[Outcome[Dim]] = []
    pieces: list[Later] = []
    message = f"{name}: the leading axes of {fmt_shape(left)} and {fmt_shape(right)} do not broadcast"
    for axis in range(rank):
        back = rank - axis
        column = [_size(s[len(s) - back]) for s in (a, b) if len(s) >= back]
        # Counted from the end of the leading axes: -1 is the last of them.
        refusal = Refusal(f"{name}-batch", message, axis=axis - rank)
        part = stretch(column, refusal, "leading sizes")
        parts.append(part)
        pieces.append(partial(stretch_split, column, refusal) if isinstance(part, Unknown) else part)
    answer = assemble(_last_refusal_first(parts))
    return answer, ([answer] if isinstance(answer, Refused) else pieces)


def _last_refusal_first(parts: list[Outcome[Dim]]) -> list[Outcome[Dim]]:
    """The parts, or the one refusal nearest the last axis when there is any.

    Shapes align at their last axis, so that is where a reader looks
    first: of several axes that do not broadcast, the last is reported.
    """
    for part in reversed(parts):
        if isinstance(part, Refused):
            return [part]
    return parts


def _size(entry: Dim | Run) -> Dim:
    """An entry of a shape that is a size: one before or after a run, or of a shape without one."""
    assert not isinstance(entry, Run)
    return entry


@dataclass(frozen=True)
class _InRun:
    """The size of a run at a place counted from the run's end: 1 is its last."""

    run: Run
    place: int

    def fits(self, other: object) -> bool:
        return isinstance(other, _InRun) and other.place == self.place and same_run(other.run, self.run)


def _with_runs(operands: Sequence[Shape], kind: str, what: str) -> Outcome[Shape]:
    """Broadcast shapes some of which hold a run of axes.

    The axes after every run are counted from the back in each operand, so
    those line up. One run lines up with itself when every operand that
    holds it has as many axes after it; then the axes before it line up
    too. An operand without a run that reaches past the axes after the run
    meets its sizes: that is settled only for a 1, and only when the run,
    and the axes before it, are long enough to take it.

    Args:
        operands: The shapes, at least one with a run.
        kind: The refusal and the doubt: `broadcast`, `matmul-batch`.
        what: The operands in words, for the messages.
    """
    tails: list[Sizes] = []
    runs: list[Run | None] = []
    heads: list[Sizes] = []
    for s in operands:
        at = run_at(s)
        if at is None:
            tails.append(cast(Sizes, s))
            runs.append(None)
            continue
        run = s[at]
        assert isinstance(run, Run)
        heads.append(cast(Sizes, s[:at]))
        runs.append(run)
        tails.append(cast(Sizes, s[at + 1:]))
    held = [(run, tail) for run, tail in zip(runs, tails, strict=True) if run is not None]
    shortest = min(len(tail) for _, tail in held)
    back: list[Outcome[Dim]] = []
    for p in range(shortest, 0, -1):
        column = [tail[-p] for tail in tails if len(tail) >= p]
        refusal = Refusal(kind, f"{what} do not broadcast: they disagree at axis {-p}", axis=-p)
        back.append(stretch(column, refusal, f"sizes at axis {-p}"))
    for part in reversed(back):
        if isinstance(part, Refused):
            return part
    run = held[0][0]
    stop = max(len(tail) + (run is not None) for run, tail in zip(runs, tails, strict=True))
    found = _first_doubt(runs, tails, shortest + 1, stop, kind)
    one = len(held) == 1 or all(same_run(other, run) for other, _ in held)
    if not one or any(len(tail) != shortest for _, tail in held):
        doubts = [d for part in back if isinstance(part, Unknown) for d in part.doubts]
        reason = f"{what}: the runs are not one" if not one else f"{what}: the run {fmt(run)} is at other axes in each"
        reason += ", so the rank of the result is not known"
        if found is not None:
            doubts.append(found)
            reason += f"; at axis {found.axis}, {_meeting(found)} must be equal or 1"
        return Unknown(reason, None, tuple(doubts), None)
    # One run at the same axes in each operand that holds it: the axes
    # before it line up, counted back from it.
    width = max(len(head) for head in heads)
    front: list[Outcome[Dim]] = []
    for q in range(width, 0, -1):
        column = [head[-q] for head in heads if len(head) >= q]
        refusal = Refusal(kind, f"{what} do not broadcast: they disagree before the run {fmt(run)}")
        front.append(stretch(column, refusal, f"sizes before the run {fmt(run)}"))
    parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = [*front, run, *back]
    if found is not None:
        parts.append(Unknown(
            f"{what}: at axis {found.axis}, {_meeting(found)} must be equal or 1, unless the run {fmt(run)} "
            "is too short to reach it",
            None, (found,), None,
        ))
    else:
        reach = max((len(tail) - shortest for tail, r in zip(tails, runs, strict=True) if r is None), default=0)
        if reach > width + rank_low(run):
            parts.append(Unknown(
                f"{what}: the result has the axes of the run {fmt(run)} only when it has at least "
                f"{reach - width} of them",
                Known(()),
            ))
    return assemble(parts)


def _first_doubt(runs: Sequence[Run | None], tails: Sequence[Sizes], start: int, stop: int, kind: str) -> Doubt | None:
    """The first axis from the back, from `start` to `stop`, where a size of a run may not fit.

    Each run is taken to be long enough to reach the axis. The sizes meet
    as broadcasting has them: a 1 fits anything, and the sizes of runs fit
    only where they are the same size of one run.
    """
    for p in range(start, stop + 1):
        column: list[Dim | _InRun] = []
        for run, tail in zip(runs, tails, strict=True):
            if p <= len(tail):
                column.append(tail[-p])
            elif run is not None:
                column.append(_InRun(run, p - len(tail)))
        rest = [e for e in column if not is_one(e)]
        first = rest[0] if rest else None
        if len(rest) <= 1 or (isinstance(first, _InRun) and all(first.fits(e) for e in rest)):
            continue
        sizes: list[Dim | Run] = []
        for e in rest:
            if isinstance(e, _InRun):
                sizes.append(e.run)
            elif not any(not isinstance(seen, Run) and equal(e, seen) for seen in sizes):
                sizes.append(e)
        return Doubt(kind, tuple(sizes), -p)
    return None


def _meeting(doubt: Doubt) -> str:
    return " and ".join(f"a size of {fmt(d)}" if isinstance(d, Run) else fmt(d) for d in doubt.sizes)


_broadcast = ungated(broadcast)
"""`broadcast`, called from the other rules, whose arguments the gate has read."""
