"""Rules for single functions: `pad`, `diff`, `tile`, `repeat`, `searchsorted`, `partition`, `*_like`, and found rules.

A found rule is one `find_rule` finds by calling a function on small
shapes and fitting a formula to each axis of the result. It is data, as an
`UfuncTable` is. `register` makes `function_shape` answer from it, and the
package ships rules found for a few NumPy functions that have no
hand-written rule (`function_names`).
"""
from __future__ import annotations

import functools
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple, cast

from . import forms
from ._assemble import (
    apart_when_large,
    assemble,
    at_least_when_large,
    below_when_large,
    check_only,
    doubted_empty,
    guarded,
    meet,
    meet_split,
)
from ._cases import Later, either, holding, split, with_cases
from ._context import LIBRARY
from ._gate import gated
from ._libraries.records import PadNegative, ScalarRepeat
from ._read import (
    INTP,
    as_integer,
    casts,
    checks_intp,
    element_kind,
    is_bool,
    is_numpy_scalar,
    is_one,
    one_axis,
    past_intp_in,
    ravelled,
    shape_argument,
    wide_axes,
)
from .axes import _index, _normalize_axis
from .cases import TRUE, Case, Condition, Split, all_of, any_of, compare, negate
from .dims import (
    ANY,
    AnyDim,
    Dim,
    DimLike,
    Shape,
    ShapeLike,
    Sizes,
    add,
    as_shape,
    at_least,
    at_most,
    can_be,
    dim,
    equal,
    fmt,
    fmt_shape,
    mul,
    never_negative,
    normalize,
    parse,
    prod,
    ranked,
    sub,
    substitute,
    unequal,
)
from .dims import names as dim_names
from .facts import Facts, uses_facts
from .forms import PolyForm
from .outcome import Known, Outcome, Refusal, Refused, Unknown, refused
from .reshaping import _concatenate, _joined_parts

Count = DimLike
"""A width of `pad`, a repetition of `tile` or a count of `repeat`: an integer, or a size such as `"k"`."""

PadWidth = Count | Sequence[Count] | Sequence[Sequence[Count]]
"""The `pad_width` argument of `pad`: one width, one pair, or one pair per axis."""

Kth = int | Sequence[int]
"""The `kth` argument of `partition`: one index, or several."""

PAD_MODES = (
    "constant", "edge", "linear_ramp", "maximum", "mean", "median", "minimum", "reflect", "symmetric", "wrap", "empty",
)
"""The modes of `numpy.pad`."""


@gated
@uses_facts
def like(
    shape: ShapeLike | str, new_shape: ShapeLike | str | int | None = None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.zeros_like`, `ones_like`, `empty_like` and `full_like`.

    The operand's shape, or `new_shape` when it is given. The element type
    is the operand's, or `dtype=` when it is given.

    Args:
        shape: The shape of the operand.
        new_shape: The `shape=` argument. An integer is a shape of one
            axis. A size that may be negative, such as `n - 1`, answers
            `Unknown`.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. `Refused`, raising `ValueError`, for a negative size.
        Under a library whose `zeros_like` takes no `shape=`, as the Array
        API's, a shape given has no counterpart: `Unknown` (`Functions.like_shape`).
    """
    if new_shape is None:
        return Known(ranked(shape))
    as_shape(shape)  # The operand is checked to be a shape even where its sizes are not read.
    wanted = shape_argument(new_shape)
    library = LIBRARY.get()
    if not library.functions.like_shape:
        return Unknown(f"like: {library.name}'s zeros_like takes no shape=, so no call stands for this one")
    too_large = past_intp_in("like", wanted)
    if too_large is not None:
        return too_large
    if not isinstance(wanted, str) and any(isinstance(d, int) and d < 0 for d in wanted):  # type: ignore[attr-defined]
        return refused("negative-size", f"the shape {tuple(wanted)} has a negative size")  # type: ignore[arg-type]
    out = ranked(wanted)  # type: ignore[arg-type]
    if any(at_most(size, -1) for size in out):
        return refused("negative-size", f"the shape {fmt_shape(out)} has a negative size")
    doubtful = [size for size in out if not isinstance(size, AnyDim) and not never_negative(size)]
    if doubtful:
        # A size such as `n - 1`: refused where it is negative, which a size is not likely to be.
        return Unknown(f"like: the size {fmt(doubtful[0])} in {fmt_shape(out)} may be negative", Known(out))
    return Known(out)


@gated
@uses_facts
def pad(
    shape: ShapeLike | str, pad_width: PadWidth, mode: str = "constant", *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.pad`.

    Each axis grows by the widths before and after it. `pad_width` is read
    as NumPy reads it: one integer for every side, one pair `(before,
    after)` for every axis, or one pair per axis; a sequence of one-element
    sequences gives each axis one width on both sides.

    Every mode but `"constant"` and `"empty"` reads the array, so it
    refuses to pad an axis that holds no element.

    Args:
        shape: The shape of the array.
        pad_width: The widths: integers, or sizes such as `"k"`. A size
            that may be negative, such as `k - 1`, answers `Unknown`.
        mode: The `mode=` argument.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The padded shape. NumPy raises `ValueError` where this answers
        `Refused`: a negative width, widths that do not fit the number of
        axes, or an empty axis padded in a mode that reads the array. The
        library's `Functions` record says which modes pad every axis, what
        a negative width does and whether one-element sequences are taken.

    Example:
        >>> from shaperules import fmt_shape, pad
        >>> fmt_shape(pad(("b", "h", "w"), ((0, 0), (1, 1), (2, 2))).value)
        '(b, h+2, w+4)'
    """
    operand = ranked(shape)
    library = LIBRARY.get()
    if library.arguments.pad_width_signed:
        typed = _pad_width_typed(pad_width)
        if typed is not None:
            return typed
    elif mode not in PAD_MODES:
        return Unknown(f"pad: mode {mode!r} is not covered")
    functions = library.functions
    if functions.pad_modes is not None and mode in PAD_MODES and mode not in functions.pad_modes:
        return Unknown(f"pad: {library.name}'s pad has no mode {mode!r}")
    if mode in PAD_MODES and mode != "constant" and functions.pad_constant_only:
        return refused("pad-mode", f"pad: mode {mode!r} does not pad every axis; only 'constant' does")
    refuse_negative = functions.pad_negative is PadNegative.REFUSED
    read = _pad_pairs(pad_width, len(operand), refuse_negative, functions.pad_single_widths)
    if isinstance(read, Refused):
        return read
    pairs, widths = read
    # NumPy refuses a negative width before it looks up the mode or reads the array: one that may be negative
    # leaves the refusal that follows in doubt.
    maybe_negative: str | None = None
    if refuse_negative and not all(isinstance(width, AnyDim) or never_negative(width) for width in widths):
        maybe_negative = f"pad: a width in {_written(pad_width)} may be negative, which is refused first"
    negative_refusal = refused("pad-width", f"pad: a negative width in {_written(pad_width)}")
    if mode not in PAD_MODES:
        unsupported = refused("pad-mode", f"pad: mode {mode!r} is not supported")
        if maybe_negative is None:
            return unsupported
        return with_cases(
            Unknown(maybe_negative, unsupported),
            [partial(_pad_split, operand, pairs, widths, negative_refusal, (), None, unsupported)],
        )
    parts: list[Dim | Outcome[Dim]] = []
    crop_pieces: list[Later] = []
    empty_refusals: list[Refused | None] = []
    doubt: str | None = None
    likely_refused: Refused | None = None
    has_crop = False
    crop_unsure = False
    if maybe_negative is not None and not operand:
        # Refused wherever it is written, so on an array with no axes too.
        doubt = f"pad: a width in {_written(pad_width)} may be negative, which is refused"
    for axis, (size, (before, after)) in enumerate(zip(operand, pairs, strict=True)):
        if at_most(before, -1) or at_most(after, -1):
            if functions.pad_negative is not PadNegative.CROPS or mode != "constant":
                return negative_refusal
            cropped, crop_piece, unsure = _cropped(size, before, after, axis)
            parts.append(cropped)
            crop_pieces.append(crop_piece)
            empty_refusals.append(None)
            has_crop = True
            crop_unsure = crop_unsure or unsure
            continue
        out_axis = add(add(size, before), after)
        parts.append(out_axis)
        crop_pieces.append(out_axis)
        if not all(isinstance(width, AnyDim) or never_negative(width) for width in (before, after)):
            doubt = doubt or f"pad: the widths {_written((before, after))} of axis {axis} may be negative"
            crop_unsure = True
        if mode in ("constant", "empty") or (before == 0 and after == 0) or not can_be(size, 0):
            empty_refusals.append(None)
            continue
        refusal = refused(
            "pad-empty-axis",
            f"pad: axis {axis} of {fmt_shape(operand)} holds no element, and mode {mode!r} reads the array",
            axis=axis,
        )
        if not at_most(size, 0):
            doubt = doubt or f"pad: mode {mode!r} refuses to extend axis {axis}, of size {fmt(size)}, when it is 0"
            empty_refusals.append(refusal)
            if likely_refused is None and below_when_large(size, 1) and not (
                below_when_large(before, 1) and below_when_large(after, 1)
            ):
                # Empty wherever no name is 0 or 1, as an axis of `2 - m` is: the likely reading is the refusal.
                likely_refused = refusal
        elif can_be(before, 0) and can_be(after, 0):
            # Widths that are sizes, as `k`: refused unless both are 0.
            doubt = doubt or f"pad: mode {mode!r} refuses to extend axis {axis}, which holds no element, by " + (
                f"the widths {_written((before, after))}, unless both are 0"
            )
            empty_refusals.append(refusal)
        else:
            # An axis of size 0, or one the facts hold to 0.
            if maybe_negative is None:
                return refusal
            return with_cases(
                Unknown(maybe_negative, refusal),
                [partial(_pad_split, operand, pairs, widths, negative_refusal, (), None, refusal)],
            )
    answer = assemble(parts)
    if has_crop:
        if isinstance(answer, Unknown) and not crop_unsure:
            return with_cases(answer, crop_pieces)
        return answer
    if doubt is not None and isinstance(answer, Known):
        unknown = Unknown(doubt, answer if likely_refused is None else likely_refused)
        if functions.pad_negative is PadNegative.CROPS:
            return unknown
        checked_widths = widths if refuse_negative else [w for pair in pairs for w in pair]
        return with_cases(
            unknown,
            [partial(_pad_split, operand, pairs, checked_widths, negative_refusal, empty_refusals,
                     cast(Sizes, answer.value))],
        )
    return answer


def _count(value: object) -> Dim:
    """One width, repetition or count as written: an integer of either sign, or a size.
    """
    if isinstance(value, str):
        return parse(value)
    if isinstance(value, (PolyForm, AnyDim)):
        return normalize(value)
    return operator.index(value)  # type: ignore[arg-type]


def _one_count(value: object) -> bool:
    """Whether an argument is one count, rather than a sequence of them: a form is a tuple, but one size.

    An integer of any kind is one, an array with no axes too.
    """
    return isinstance(value, (int, str, PolyForm, AnyDim)) or not isinstance(value, Iterable) or is_one(value)


def _leaves(value: object, depth: int = 0) -> tuple[list[object], int]:
    """The counts of an argument nested in sequences, and how deep the deepest stands: 0 for one count."""
    if _one_count(value):
        return [value], depth
    found: list[object] = []
    deepest = depth + 1
    for item in cast("Iterable[object]", value):
        leaves, at = _leaves(item, depth + 1)
        found.extend(leaves)
        deepest = max(deepest, at)
    return found, deepest


def _pad_width_typed(pad_width: object) -> Refused | None:
    """NumPy's checks of `pad_width` as the array it makes of it: regular, of a signed integer type, two deep at most.

    NumPy raises `ValueError` for widths it cannot make a regular array of,
    such as `([1], 1)`; `TypeError` for an array of a type other than a
    signed integer, which an unsigned integer, an integer past `int64` and
    an empty sequence make; and `ValueError` for one of more than two axes, which no shape of
    pairs is broadcast from, and for an empty array of integers, whose
    least width it cannot find.
    """
    if hasattr(pad_width, "dtype") and not is_numpy_scalar(pad_width):
        dtype: Any = cast(Any, pad_width).dtype
        kind = "f" if dtype.kind == "u" and dtype.itemsize == 8 else dtype.kind
        depth, size = int(cast(Any, pad_width).ndim), int(cast(Any, pad_width).size)
    else:
        nested = _regular(pad_width)
        if nested is None:
            return refused("pad-width", f"pad: pad_width {_written(pad_width)} is not a regular array")
        leaves, sizes = nested
        kind, depth, size = element_kind(leaves), len(sizes), len(leaves)
    if kind != "i":
        message = f"pad: pad_width {_written(pad_width)} is not of a signed integer type"
        return refused("pad-width", message, "TypeError")
    if depth > 2:
        return refused("pad-width", f"pad: pad_width {_written(pad_width)} is nested more than two deep")
    if size == 0:
        return refused("pad-width", f"pad: pad_width {_written(pad_width)} holds no width")
    return None


def _regular(value: object) -> tuple[list[object], tuple[int, ...]] | None:
    """The items of a value nested in sequences and the shape NumPy makes of them, or None where it is ragged."""
    if _one_count(value) or getattr(value, "ndim", None) == 0:
        return [value], ()
    leaves: list[object] = []
    shapes: set[tuple[int, ...]] = set()
    items = list(cast("Iterable[object]", value))
    for item in items:
        found = _regular(item)
        if found is None:
            return None
        leaves.extend(found[0])
        shapes.add(found[1])
    if len(shapes) > 1:
        return None
    return leaves, (len(items), *next(iter(shapes), ()))


def _counts(value: object) -> list[Dim]:
    """One count or several, as written."""
    if _one_count(value):
        return [_count(value)]
    return [_count(item) for item in cast("Iterable[object]", value)]


def _written(value: object) -> str:
    """Counts as the caller wrote them, for a message: each size in its one spelling, the rest by `repr`."""
    if isinstance(value, (PolyForm, AnyDim)):
        return fmt(value)
    if isinstance(value, list):
        return "[" + ", ".join(_written(item) for item in value) + "]"
    if isinstance(value, tuple):
        inner = ", ".join(_written(item) for item in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    return repr(value)


@gated
@uses_facts
def diff(
    shape: ShapeLike | str,
    n: int = 1,
    axis: int = -1,
    prepend: ShapeLike | str | None = None,
    append: ShapeLike | str | None = None,
    *, facts: Facts | None = None,
) -> Outcome[Shape]:
    """The shape of `numpy.diff`.

    `prepend` and `append` are joined to the array along `axis` first; one
    with no axes counts as one element there, unless the library takes
    only ends with the array's axes, as torch does. Each of the `n`
    differences then makes that axis one shorter, down to 0.

    Args:
        shape: The shape of the array.
        n: How many times the difference is taken.
        axis: The axis it is taken along.
        prepend: The shape of the `prepend=` values, or None.
        append: The shape of the `append=` values, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. NumPy raises `ValueError` for a negative `n`, an array
        with no axes, or values to join that do not fit, and `AxisError`
        for an axis out of range. With `n` 0 the array comes back as it is,
        unless the library's `diff` needs an axis.

    Example:
        >>> from shaperules import diff, fmt_shape
        >>> fmt_shape(diff(("m", "n + 2"), n=2).value)
        '(m, n)'
    """
    operand = ranked(shape)
    functions = LIBRARY.get().functions
    if casts() and not functions.diff_needs_an_axis and not functions.diff_axis_first and not (
        functions.diff_ends_strict and (prepend is not None or append is not None)
    ):
        early = _numpy_diff_order(operand, n, axis)
        if early is not None:
            return early
    wide = one_axis("diff", axis) or wide_axes("diff", axis)
    if wide is not None:
        return wide
    n = as_integer(n)  # type: ignore[assignment]
    if not operand and functions.diff_needs_an_axis:
        # Such a library checks the array before the order, so a negative `n` is refused for it too.
        return refused("diff-scalar", "diff: the array has no axes")
    if functions.diff_axis_first and operand:
        # Such a library brings the axis into range before it reads `n`, even at 0.
        first = _normalize_axis(axis, len(operand))
        if isinstance(first, Refused):
            return first
    strict = functions.diff_ends_strict and (prepend is not None or append is not None)
    if n == 0 and not strict:
        return Known(operand)
    if n < 0:
        return refused("diff-order", f"diff: the order must be non-negative, not {n}")
    if not operand:
        return refused("diff-scalar", "diff: the array has no axes")
    fixed = _normalize_axis(axis, len(operand))
    if isinstance(fixed, Refused):
        return fixed
    if strict:
        # The axis, then the ends' axes, then their sizes, read even at `n` 0.
        if any(end is not None and len(ranked(end)) != len(operand) for end in (prepend, append)):
            return refused("diff-ends", "diff: prepend and append must have as many axes as the array")
        if n == 0:
            ends = [ranked(end) for end in (prepend, append) if end is not None]
            all_ops = [*ends, operand]
            fits = _concatenate(list(all_ops), fixed)
            if isinstance(fits, Refused):
                return fits
            if isinstance(fits, Known):
                return Known(operand)
            listing = " ".join(fmt_shape(s) for s in all_ops)
            check_pieces: list[Later] = [
                partial(
                    meet_split,
                    [s[i] for s in all_ops],
                    Refusal(
                        "join-mismatch",
                        f"concatenate: shapes {listing} differ at axis {i}, which is not the axis joined",
                        axis=i,
                    ),
                    keep=False,
                )
                for i in range(len(operand))
                if i != fixed
            ]
            return with_cases(Unknown(fits.reason, Known(operand)), [*check_pieces, *operand])
    joined: Outcome[Shape] = Known(operand)
    operands: list[Sizes] = []
    if prepend is not None or append is not None:
        edge = operand[:fixed] + (1,) + operand[fixed + 1:]
        if prepend is not None:
            operands.append(ranked(prepend) or edge)
        operands.append(operand)
        if append is not None:
            operands.append(ranked(append) or edge)
        # torch's diff refuses a `(0,)` its `cat` would drop, so the join here is NumPy's whatever the
        # library. A strict library has refused an end with no axes above, so `edge` is NumPy's and JAX's.
        joined = _concatenate(list(operands), fixed)
    if isinstance(joined, Refused):
        return joined
    if isinstance(joined, Unknown):
        likely = joined.likely
        if isinstance(likely, Known):
            shortened = _shorten(cast(Sizes, likely.value), fixed, n)
            likely = shortened if isinstance(shortened, Known) else shortened.likely  # type: ignore[union-attr]
        out_unknown = Unknown(joined.reason, likely)
        if any(len(op) != len(operand) for op in operands):
            return holding(out_unknown, joined._cases) if joined._cases is not None else out_unknown
        listing = " ".join(fmt_shape(s) for s in operands)
        _, pieces = _joined_parts(operands, fixed, listing)
        total = cast(Dim, pieces[fixed])
        if at_most(total, n):
            pieces[fixed] = 0
        elif at_least(total, n):
            pieces[fixed] = sub(total, n)
        else:
            pieces[fixed] = partial(_shorten_split, total, n)
        return with_cases(out_unknown, pieces)
    return _shorten(cast(Sizes, joined.value), fixed, n)


def _numpy_diff_order(operand: Sizes, n: object, axis: object) -> Outcome[Shape] | None:
    """NumPy's `diff` up to its reading of the axis, in its order, or None where it goes on.

    NumPy compares `n` with 0 in Python and returns the array as it is at
    0, before it reads the axis. It refuses a negative `n` with
    `ValueError`, then an array with no axes, and reads the axis.
    """
    if n == 0:
        return Known(operand)
    if n < 0:  # type: ignore[operator]
        return refused("diff-order", f"diff: the order must be non-negative, not {n!r}")
    if not operand:
        return refused("diff-scalar", "diff: the array has no axes")
    wide = one_axis("diff", axis) or wide_axes("diff", axis)
    if wide is not None:
        return wide
    fixed = _normalize_axis(axis, len(operand))  # type: ignore[arg-type]
    return fixed if isinstance(fixed, Refused) else None


@gated
@uses_facts
def tile(shape: ShapeLike | str, reps: Count | Sequence[Count], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.tile`.

    The array and `reps` are brought to one length by putting 1s in front
    of the shorter, and each size is multiplied by its repetition.

    Args:
        shape: The shape of the array.
        reps: One repetition, or one per axis, counted from the last: an
            integer, or a size such as `"k"`. A size that may be
            negative, such as `k - 1`, answers `Unknown`.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. `Refused`, raising `ValueError`, for a negative
        repetition of an array that holds elements, or of any array where
        the library refuses one wherever it is written.

    Example:
        >>> from shaperules import fmt_shape, tile
        >>> fmt_shape(tile(("n", 3), (2, 1, 2)).value)
        '(2, n, 6)'
    """
    operand = ranked(shape)
    if _one_count(reps) and "tile" not in LIBRARY.get().functions.int_as_shape:
        message = f"tile: the repetitions {reps!r} are one count, not a sequence"
        return refused("shape-not-a-tuple", message, "TypeError")
    if not casts():
        return _tiled(operand, reps)
    read = _numpy_reps(reps)
    answer = _tiled(operand, read.shaped)
    return _numpy_tile(operand, read, _written(reps), answer)


def _tiled(operand: Sizes, reps: object) -> Outcome[Shape]:
    """`tile` of repetitions read as integers and sizes, as each library but NumPy reads them."""
    counts = _counts(reps)
    rank = max(len(operand), len(counts))
    operand = (1,) * (rank - len(operand)) + operand
    counts = [1] * (rank - len(counts)) + counts
    out = tuple(mul(size, count) for size, count in zip(operand, counts, strict=True))
    # The result where every size the facts hold to 0 is written as 0: the product of any repetition.
    emptied = tuple(0 if at_most(size, 0) else d for size, d in zip(operand, out, strict=True))
    wide = next((count for count in counts if type(count) is int and not -INTP <= count < INTP), None)
    if wide is not None and checks_intp():
        # NumPy repeats the elements by each count, which it reads into intp; an empty array it only reshapes.
        return guarded(
            operand,
            refused("argument-overflow", f"tile: the repetition {wide} does not fit intp", "OverflowError"),
            Known(emptied),
            f"tile: the repetition {wide} does not fit intp, which is refused unless the array is empty",
            refused_when="nonempty",
        )
    if all(isinstance(count, AnyDim) or never_negative(count) for count in counts):
        return Known(out)
    refuses = LIBRARY.get().functions.tile_negative_refused
    # An empty array is only reshaped: a repetition of either sign of a size that is 0 makes 0.
    unread = not refuses and all(
        at_most(size, 0)
        for size, count in zip(operand, counts, strict=True)
        if not isinstance(count, AnyDim) and not never_negative(count)
    )
    message = f"tile: a negative repetition in {_written(tuple(counts))}"
    negative = refused("negative-size", message)
    if not any(at_most(count, -1) for count in counts):
        if unread:
            return Known(emptied)
        # A size such as `n - 1`: refused where it is negative, which a size is not likely to be.
        return with_cases(
            Unknown(f"tile: a repetition in {_written(tuple(counts))} may be negative", Known(out)),
            [partial(_tile_split, operand, counts, refuses, negative)],
        )
    if refuses:
        return negative
    total = prod(operand)
    if at_least(total, 1):
        return negative
    # An empty array is only reshaped to the sizes times the repetitions,
    # which is refused where one of them is negative: a negative
    # repetition of a size that is not 0.
    if any(at_least(size, 1) for size, count in zip(operand, counts, strict=True) if at_most(count, -1)):
        return negative
    if unread:
        return Known(emptied)
    if at_most(total, 0) and all(
        at_most(size, 0) for size, count in zip(operand, counts, strict=True) if at_most(count, -1)
    ):
        # Empty at every size, and each repetition negative at every size is of a size that may be 0: refused only
        # where a repetition that may be negative, such as `k - 1`, is negative beside a size that is not 0.
        return with_cases(
            Unknown(f"{message}: refused where one that may be negative is, beside a size that is not 0",
                    Known(emptied)),
            [partial(_tile_split, operand, counts, refuses, negative)],
        )
    likely: Known[Shape] | Refused = negative
    if all(below_when_large(size, 1) for size, count in zip(operand, counts, strict=True) if at_most(count, -1)):
        # Each negative repetition is of a size that is 0 wherever no name is 0 or 1, as `2 - m` is: the empty
        # array is only reshaped, and each axis repeated a negative number of times is 0 wherever it fits.
        likely = Known(tuple(0 if at_most(count, -1) else d for d, count in zip(emptied, counts, strict=True)))
    return with_cases(
        Unknown(f"{message}: refused unless the array is empty", likely),
        [partial(_tile_split, operand, counts, refuses, negative)],
    )


class _Reps(NamedTuple):
    """`reps` as NumPy's `tile` reads them, at the two places it reads them."""

    walked: list[object]
    """Each repetition as `repeat` reads it, for an array that holds an element: an integer, wrapped around into
    `intp` as `repeat` converts a NumPy `uint64`, or a size."""
    shaped: list[object]
    """Each repetition as the sizes of the result are multiplied by it, for the rule: an integer or a size."""


def _numpy_reps(reps: object) -> _Reps:
    """`reps` as NumPy's `tile` reads them, in Python.

    NumPy makes a tuple of `reps`, or a tuple of one where it is not a
    sequence, and returns the array as it is where every repetition
    compares equal to 1. `_numpy_tile` reads the rest.
    """
    if isinstance(reps, (str, PolyForm, AnyDim)):
        return _Reps([reps], [reps])
    one = _one_count(reps) or getattr(reps, "ndim", None) == 0
    items = [reps] if one else list(cast("Iterable[object]", reps))
    if all(not isinstance(item, (str, PolyForm, AnyDim)) and item == 1 for item in items):
        return _Reps([1] * len(items), [1] * len(items))
    walked: list[object] = []
    shaped: list[object] = []
    for item in items:
        # Each is a size or an integer in `intp` (the gate takes no other).
        whole = _count(item)
        shaped.append(whole)
        walked.append(whole)
    return _Reps(walked, shaped)


def _numpy_tile(operand: Sizes, reps: _Reps, written: str, answer: Outcome[Shape]) -> Outcome[Shape]:
    """NumPy's `tile` in its order, where `answer` is the rule's reading of the repetitions as integers.

    For an array that holds an element NumPy repeats it along each axis
    in turn whose repetition is not 1, as `repeat` reads that repetition:
    a negative one is refused with `ValueError` and one past `intp` with
    `OverflowError`, whichever comes first. It then reshapes the result to
    the sizes times the repetitions. An empty array is only reshaped: a
    size past `intp` refuses with `ValueError`, and then a negative one
    with `ValueError`. `written` is `reps` as the caller wrote them.
    """
    rank = max(len(operand), len(reps.walked))
    sizes = (1,) * (rank - len(operand)) + operand
    pad = rank - len(reps.walked)
    walked = [1] * pad + reps.walked
    shaped = [1] * pad + reps.shaped
    negative = refused("negative-size", f"tile: a negative repetition in {written}")
    full: Refused | None = None
    for count in walked:
        if isinstance(count, int):
            if count == 1:
                continue
            if not -INTP <= count < INTP:
                full = refused("argument-overflow", f"tile: the repetition {count} does not fit intp", "OverflowError")
                break
            if count < 0:
                full = negative
                break
            continue
        if at_most(cast(Dim, count), -1):
            full = negative
            break
        if not isinstance(count, AnyDim) and not never_negative(cast(Dim, count)):
            # A size such as `k - 1`: the rule's answer says what follows from it.
            break
    empty: Refused | None = None
    for size, count in zip(sizes, shaped, strict=True):
        if isinstance(size, int) and isinstance(count, int) and not -INTP <= size * count < INTP:
            empty = refused("argument-overflow", f"tile: the size {size * count} does not fit intp")
            break
    if empty is None and any(
        at_most(cast(Dim, count), -1) and at_least(size, 1) for size, count in zip(sizes, shaped, strict=True)
    ):
        empty = negative
    if LIBRARY.get().functions.tile_negative_refused:
        # A library that refuses a negative repetition wherever it is written reads an empty array as a full one.
        empty = full
    total = prod(sizes)
    if at_least(total, 1):
        return _kept(full, answer)
    if at_most(total, 0):
        return _kept(empty, answer)
    if full == empty:
        return _kept(full, answer)
    # The array is likely empty where a size is below 1 wherever no name is 0 or 1, as `2 - m` is.
    reading: Outcome[Shape] | None = empty if any(below_when_large(size, 1) for size in sizes) else full
    if reading is None:
        reading = answer
    likely = reading.likely if isinstance(reading, Unknown) else reading
    if isinstance(answer, Unknown) and (answer.likely == likely or _alike(likely, answer.likely)):
        return answer
    reason = f"tile: the repetitions {written} are read one way where the array holds an element and another where "
    return Unknown(reason + "it is empty", likely)


def _alike(one: object, other: object) -> bool:
    """Whether two answers are refusals of one kind and one exception, whatever their messages."""
    return (
        isinstance(one, Refused) and isinstance(other, Refused)
        and (one.refusal.kind, one.refusal.raises) == (other.refusal.kind, other.refusal.raises)
    )


def _kept(reading: Outcome[Shape] | None, answer: Outcome[Shape]) -> Outcome[Shape]:
    """NumPy's `reading` where it differs from the rule's `answer`, and `answer` where they agree, or it is None."""
    if reading is None or _alike(reading, answer):
        return answer
    return reading


def _numpy_repeats(repeats: object) -> object:
    """`repeats` as NumPy's `repeat` reads them into an `intp` array, or the refusal of what it cannot.

    An array is cast safely: one of a type that does not cast to `intp`,
    a `uint64` array, raises `TypeError`. A NumPy `uint64` given alone
    wraps around into `intp`; in a sequence it is converted as a Python
    int, past `intp` refused with `OverflowError`.
    """
    if isinstance(repeats, (str, PolyForm, AnyDim)):
        return repeats
    if hasattr(repeats, "dtype") and not is_numpy_scalar(repeats):
        dtype: Any = cast(Any, repeats).dtype
        if dtype.kind not in ("b", "i") and not (dtype.kind == "u" and dtype.itemsize < 8):
            return refused("argument-type", f"repeat: counts of type {dtype} do not cast safely to intp", "TypeError")
        return repeats
    if isinstance(repeats, (list, tuple)):
        return type(repeats)(_numpy_count(item, listed=True) for item in repeats)
    return _numpy_count(repeats)


def _numpy_count(value: object, listed: bool = False) -> object:
    """One count as NumPy converts it to `intp`.

    A NumPy integer is converted to an int: one of a sequence (`listed`)
    by its value, and a `uint64` given alone wrapped around into `intp`.
    A size, an int and an array are left to the rule.
    """
    if not is_numpy_scalar(value):
        return value
    whole = int(cast(Any, value))
    if listed:
        return whole
    dtype: Any = cast(Any, value).dtype
    if dtype.kind == "u" and dtype.itemsize == 8:
        return whole - 2 * INTP if whole >= INTP else whole
    return value


@gated
@uses_facts
def repeat(
    shape: ShapeLike | str, repeats: Count | Sequence[Count], axis: int | None = None, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.repeat`.

    With no axis the array is flattened first. An array with no axes counts
    as one of one element. `repeats` is one count for every element, or
    one count per element along the axis, whose sum is the new size.

    Args:
        shape: The shape of the array.
        repeats: One count, or a sequence of counts: integers, or sizes
            such as `"k"`. A size that may be negative, such as `k - 1`,
            answers `Unknown`.
        axis: The axis repeated along, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. NumPy raises `ValueError` for a negative count and for
        a sequence whose length is neither 1 nor the size of the axis, and
        `AxisError` for an axis out of range. The library's `Functions`
        record says how an array with no axes takes an axis, and whether a
        negative count is refused on an empty axis too.

    Example:
        >>> from shaperules import fmt_shape, repeat
        >>> fmt_shape(repeat(("n", 3), 2, axis=0).value)
        '(2*n, 3)'
        >>> fmt_shape(repeat(("n", 3), [1, 2, 3], axis=1).value)
        '(n, 6)'
    """
    operand = ranked(shape)
    if LIBRARY.get().functions.repeat_one_count and not _one_count(repeats):
        return refused("repeat-one-count", f"repeat: the counts {_written(repeats)} are not one count", "TypeError")
    if ravelled("repeat", axis):
        axis = None
    wide = one_axis("repeat", axis) or wide_axes("repeat", axis)
    if wide is not None:
        return wide
    if casts():
        read = _numpy_repeats(repeats)
        if isinstance(read, Refused):
            return read
        repeats = read  # type: ignore[assignment]
    if checks_intp():
        written = [as_integer(count) for count in _leaves(repeats)[0]]
        large = next((count for count in written if type(count) is int and not -INTP <= count < INTP), None)
        if large is not None:
            return refused("argument-overflow", f"repeat: the count {large} does not fit intp", "OverflowError")
    functions = LIBRARY.get().functions
    if axis is None:
        operand, fixed = (prod(operand),), 0
    elif not operand and functions.repeat_scalar_axis is ScalarRepeat.IGNORED:
        _index(axis)
        operand, fixed = (1,), 0
    else:
        if functions.repeat_scalar_axis is ScalarRepeat.ONE_AXIS:
            operand = operand or (1,)
        found = _normalize_axis(axis, len(operand))
        if isinstance(found, Refused):
            if not operand and functions.repeat_negative_refused and _one_count(repeats):
                # A library that refuses every axis of an array with no axes checks the counts first, as torch does.
                count = _count(repeats)
                if at_most(count, -1):
                    return refused("negative-size", f"repeat: a negative count in {_written(repeats)}")
                if not isinstance(count, AnyDim) and not never_negative(count):
                    neg = refused("negative-size", f"repeat: a negative count in {_written(repeats)}")
                    return with_cases(
                        Unknown(f"repeat: the count {fmt(count)} may be negative", found),
                        [partial(either, compare(count, ">=", 0), found, neg)],
                    )
            return found
        fixed = found
    counts = _counts(repeats)
    size = operand[fixed]
    before, after = operand[:fixed], operand[fixed + 1:]
    negative = refused("negative-size", f"repeat: a negative count in {_written(repeats)}")
    if len(counts) == 1:
        count = counts[0]
        always_refused = functions.repeat_negative_refused and _one_count(repeats)
        if at_most(count, -1) and always_refused:
            return negative
        answer: Known[Shape] = Known(before + (mul(size, count),) + after)
        # NumPy reads a count once for each element repeated: none for an empty axis. A library
        # that refuses a negative count given alone wherever it is written reads it there too.
        unread = at_most(size, 0) and not always_refused
        if isinstance(count, AnyDim) or never_negative(count):
            return answer
        if unread:
            # The facts may hold a size to 0 that is a name: the result is 0 whatever the count.
            return Known(before + (0,) + after)
        if not at_most(count, -1):
            # A size such as `n - 1`: refused where it is negative, which a size is not likely to be.
            return with_cases(
                Unknown(f"repeat: the count {fmt(count)} may be negative", answer),
                [partial(_repeat_one_split, before, size, after, count, always_refused, negative)],
            )
        if at_least(size, 1):
            return negative
        return with_cases(
            doubted_empty(
                (size,),
                negative,
                Known(before + (0,) + after),
                f"repeat: a negative count, refused unless axis {fixed} is empty",
                refused_when="nonempty",
            ),
            [partial(_repeat_one_split, before, size, after, count, always_refused, negative)],
        )
    message = f"repeat: {len(counts)} counts for an axis of size {fmt(size)}"
    mismatch = refused("repeat-count", message, sizes=(size, len(counts)))
    # NumPy broadcasts the counts against the axis before it reads them for a negative one.
    if unequal(size, len(counts)):
        return mismatch
    if any(at_most(count, -1) for count in counts):
        if equal(size, len(counts)):
            return negative
        # Refused for the number of counts at every size but one.
        return with_cases(
            Unknown(f"{message}, and where they fit, one is negative", mismatch),
            [partial(_repeat_many_split, before, size, after, counts, None, mismatch, negative)],
        )
    total: Dim = 0
    for count in counts:
        total = add(total, count)
    likely: Known[Shape] | Refused = Known(before + (total,) + after)
    if apart_when_large(size, len(counts)):
        # The counts fit the axis only where a name is 0 or 1, as no counts fit `n`: likely refused.
        likely = mismatch
    doubtful = [count for count in counts if not isinstance(count, AnyDim) and not never_negative(count)]
    if doubtful:
        message = f"repeat: the count {fmt(doubtful[0])} may be negative" + (
            "" if equal(size, len(counts)) else f"; {message}"
        )
        return with_cases(
            Unknown(message, likely),
            [partial(_repeat_many_split, before, size, after, counts, total, mismatch, negative)],
        )
    if equal(size, len(counts)):
        return Known(before + (total,) + after)
    return with_cases(
        Unknown(message, likely),
        [partial(_repeat_many_split, before, size, after, counts, total, mismatch, negative)],
    )


@gated
@uses_facts
def searchsorted(a: ShapeLike | str, v: ShapeLike | str, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.searchsorted(a, v)`: that of `v`.

    The element type is the index type, `int64`.

    Args:
        a: The shape of the sorted array, which must have one axis.
        v: The shape of the values looked for.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape of `v`. `Refused`, raising `ValueError`, when `a` does
        not have exactly one axis. A library that takes a batch of sorted
        arrays takes an `a` of several axes whose axes before the last are
        those of `v`.
    """
    sorted_ = ranked(a)
    if len(sorted_) == 1:
        return Known(ranked(v))
    if not sorted_ or not LIBRARY.get().functions.searchsorted_batched:
        return refused("searchsorted-rank", f"searchsorted: the sorted array {fmt_shape(sorted_)} must have one axis")
    values = ranked(v)
    if len(values) != len(sorted_):
        return refused(
            "searchsorted-rank",
            f"searchsorted: the sorted array {fmt_shape(sorted_)} must have one axis, or as many as the values "
            f"{fmt_shape(values)}",
        )
    refusal = Refusal(
        "searchsorted-batch",
        f"searchsorted: the axes before the last of {fmt_shape(sorted_)} and {fmt_shape(values)} differ",
    )
    pairs = zip(sorted_[:-1], values[:-1], strict=True)
    checks = [check_only(meet([x, y], refusal, "the batch sizes of searchsorted")) for x, y in pairs]
    return assemble([*checks, *values])


@gated
@uses_facts
def partition(
    shape: ShapeLike | str, kth: Kth, axis: int | None = -1, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.partition`: that of the array.

    With `axis=None` the array is flattened first. Each index of `kth`
    must fall in the axis, a negative one counted from its end, unless
    the array holds no element, where NumPy checks none of them.

    Args:
        shape: The shape of the array.
        kth: The index, or the indices, of the elements put in place.
            An integer of any kind is read as NumPy reads it.
        axis: The axis partitioned along, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape. NumPy raises `AxisError` for an axis out of range, an
        array with no axes among them, `TypeError` for an index that is not
        an integer, and `ValueError` for one out of bounds or a bool.
        `Unknown` when an index is in bounds for some sizes only.

    Raises:
        TypeError: When the axis is not an integer. A bool is not one.

    Example:
        >>> from shaperules import Facts, fmt_shape, partition
        >>> fmt_shape(partition(("n", 5), 2).value)
        '(n, 5)'
        >>> partition(("k",), 2).reason
        'partition: kth 2 needs k to be at least 3, or the array to be empty'
        >>> fmt_shape(partition(("k",), 2, facts=Facts().at_least("k", 3)).value)
        '(k,)'
    """
    return _partition("partition", ranked(shape), kth, axis)


@gated
@uses_facts
def argpartition(
    shape: ShapeLike | str, kth: Kth, axis: int | None = -1, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.argpartition`: that of the array.

    As `partition`, except for an array with no axes, which NumPy reads as
    one of one element whatever the axis: the result is `(1,)`.

    Args:
        shape: The shape of the array.
        kth: The index, or the indices, of the elements put in place.
        axis: The axis partitioned along, or None.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The shape, as `partition` gives it.

    Raises:
        TypeError: When the axis is not an integer. A bool is not one.
    """
    return _partition("argpartition", ranked(shape) or (1,), kth, axis)


def _partition(name: str, operand: Sizes, kth: Kth, axis: int | None) -> Outcome[Shape]:
    wide = one_axis(name, axis)
    if wide is not None:
        return wide
    if ravelled(name, axis):
        axis = None
    wide = wide_axes(name, axis)
    if wide is not None:
        return wide
    flattened = axis is None
    if axis is None:
        operand, axis = (prod(operand),), -1
    indices = _kth(name, kth)
    fixed = _normalize_axis(_index(axis), len(operand))
    if isinstance(fixed, Refused):
        return fixed
    # The axis as written, which a refusal of an index carries: None for the flattened array.
    written = None if flattened else _index(axis)
    if isinstance(indices, Refused):
        return indices
    return _in_bounds(name, operand, fixed, written, indices)


def _in_bounds(name: str, operand: Sizes, fixed: int, written: int | None, indices: list[int]) -> Outcome[Shape]:
    """The array's shape where each index falls in axis `fixed`, or the array is empty."""
    size = operand[fixed]
    out = Known(operand)
    needs = [(k, k + 1 if k >= 0 else -k) for k in indices]
    most = max((need for _, need in needs), default=0)
    total = prod(operand)
    if at_least(size, most) or (isinstance(total, int) and total == 0):
        # NumPy checks no index of an array that holds no element.
        return out
    fits: Condition | None = None
    if not any(isinstance(d, AnyDim) for d in operand):
        fits = compare(size, ">=", most)
        for d in operand:
            fits = fits | compare(d, "==", 0)
        if fits == TRUE:
            # As for `(5*n,)` and kth 2: either n is 0 or 5*n is at least 5.
            return out
    late = next(((k, need) for k, need in needs if at_most(size, need - 1)), None)
    if late is not None:
        refusal = _out_of_bounds(name, late[0], size, fixed, written)
        if at_least(total, 1):
            return refusal
        answer: Unknown[Shape] = Unknown(f"{refusal.refusal.message}: refused unless the array is empty", refusal)
    else:
        k, need = next((k, need) for k, need in needs if not at_least(size, need))
        unless = "" if at_least(total, 1) else ", or the array to be empty"
        reason = f"{name}: kth {k} needs {fmt(size)} to be at least {need}{unless}"
        past = next((k for k, need in needs if need >= INTP), None)
        if past is not None:
            # No axis is as long as intp has values, as `2**63` read into intp asks: likely refused.
            answer = Unknown(reason, _out_of_bounds(name, past, size, fixed, written))
        else:
            answer = Unknown(reason, out)
    if fits is None:
        return answer
    held, first = fits, next(k for k, need in needs if need == most)
    return with_cases(answer, [lambda: either(held, out, _out_of_bounds(name, first, size, fixed, written))])


def _out_of_bounds(name: str, k: int, size: Dim, axis: int, written: int | None) -> Refused:
    """The refusal of an index `k` outside an axis, carrying the axis as written and `(size, k)`.

    `k` is the first index, in the order written, outside the axis at every
    size the refusal covers.
    """
    return refused(
        "kth-out-of-bounds",
        f"{name}: kth {k} is out of bounds for axis {axis} of size {fmt(size)}",
        axis=written,
        sizes=(size, k),
    )


def _kth(name: str, kth: object) -> list[int] | Refused:
    """The indices of a `kth` argument, as NumPy reads them into `intp`.

    `kth` is one integer or a sequence or an array of them (the gate takes
    no other): an empty list makes an array of floats, and an integer past
    `uint64` an array of objects, which NumPy refuses.
    """
    not_integer = refused("kth-not-integer", f"{name}: kth must be an integer or a sequence of integers", "TypeError")
    one = not isinstance(kth, (tuple, list)) and not getattr(kth, "ndim", None)
    items = [kth] if one else list(cast(Sequence[object], kth))
    if not items:
        # An empty list is an array of floats; an empty array of integers is no index at all.
        return [] if getattr(getattr(kth, "dtype", None), "kind", None) in ("i", "u") else not_integer
    if element_kind(items) not in ("i", "u"):
        # A float array, as an int past int64 beside one that fits makes, or an object one, past uint64.
        return not_integer
    # NumPy reads an integer up to 2**64 into intp, where it wraps around.
    return [k - 2**64 if k >= 2**63 else k for k in (operator.index(cast(int, item)) for item in items)]


def _shorten(shape: Sizes, axis: int, n: int) -> Outcome[Shape]:
    """The shape with one axis `n` shorter, down to 0."""
    size = shape[axis]
    if at_most(size, n):
        length: Dim | Outcome[Dim] = 0
    elif at_least(size, n):
        length = sub(size, n)
    else:
        reason = f"diff: axis {axis}, of size {fmt(size)}, is {fmt(sub(size, n))} long only when it is at least {n}"
        length = Unknown(reason, Known(sub(size, n)))
    answer = assemble([*shape[:axis], length, *shape[axis + 1:]])
    if isinstance(length, Unknown):
        return with_cases(answer, [*shape[:axis], partial(_shorten_split, size, n), *shape[axis + 1:]])
    return answer


def _shorten_split(size: Dim, n: int) -> Split | Known[Sizes] | Refused | None:
    """The cases of one axis shortened by `n`, down to 0, for `diff`."""
    if isinstance(size, AnyDim):
        return None
    return either(compare(size, ">=", n), Known((sub(size, n),)), Known((0,)))


def _tile_split(
    operand: Sizes, counts: Sequence[Dim], refuses: bool, negative: Refused
) -> Split | Known[Sizes] | Refused | None:
    """The cases of `tile` where a repetition is or may be negative."""
    if any(isinstance(c, AnyDim) for c in counts):
        return None
    if not refuses and any(
        isinstance(size, AnyDim) for size, count in zip(operand, counts, strict=True) if not never_negative(count)
    ):
        return None
    checks = [
        compare(count, ">=", 0) if refuses else any_of(compare(count, ">=", 0), compare(size, "==", 0))
        for size, count in zip(operand, counts, strict=True)
        if not never_negative(count)
    ]
    fits = all_of(*checks)
    out = tuple(
        0 if at_most(count, -1) else mul(size, count)
        for size, count in zip(operand, counts, strict=True)
    )
    return either(fits, Known(out), negative)


def _repeat_one_split(
    before: Sizes, size: Dim, after: Sizes, count: Dim, always_refused: bool, negative: Refused
) -> Split | Known[Sizes] | Refused | None:
    """The cases of `repeat` by one count that is or may be negative."""
    if isinstance(count, AnyDim) or (not always_refused and isinstance(size, AnyDim)):
        return None
    fits = compare(count, ">=", 0) if always_refused else any_of(compare(count, ">=", 0), compare(size, "==", 0))
    new_size: Dim = 0 if at_most(count, -1) else mul(size, count)
    return either(fits, Known(before + (new_size,) + after), negative)


def _repeat_many_split(
    before: Sizes, size: Dim, after: Sizes, counts: Sequence[Dim],
    total: Dim | None, mismatch: Refused, negative: Refused,
) -> Split | Known[Sizes] | Refused | None:
    """The cases of `repeat` by a sequence of counts: count length first, then non-negative counts."""
    if isinstance(size, AnyDim) or any(isinstance(c, AnyDim) for c in counts):
        return None
    right_len = compare(size, "==", len(counts))
    if total is None:
        return split([Case(negate(right_len), mismatch), Case(right_len, negative)])
    nonneg = all_of(*(compare(c, ">=", 0) for c in counts if not never_negative(c)))
    return split([
        Case(all_of(right_len, nonneg), Known(before + (total,) + after)),
        Case(negate(right_len), mismatch),
        Case(all_of(right_len, negate(nonneg)), negative),
    ])


def _pad_split(
    operand: Sizes,
    pairs: Sequence[tuple[Dim, Dim]],
    checked_widths: Sequence[Dim],
    negative: Refused,
    empty_refusals: Sequence[Refused | None],
    out: Sizes | None,
    always_refused: Refused | None = None,
) -> Split | Known[Sizes] | Refused | None:
    """The cases of `pad`: non-negative widths first, then non-empty extended axes in reading modes."""
    if any(isinstance(w, AnyDim) for w in checked_widths):
        return None
    nonneg = all_of(*(compare(w, ">=", 0) for w in checked_widths if not never_negative(w)))
    if always_refused is not None:
        return split([Case(negate(nonneg), negative), Case(nonneg, always_refused)])
    assert out is not None
    cases: list[Case[Sizes]] = []
    if nonneg != TRUE:
        cases.append(Case(negate(nonneg), negative))
    prefix = nonneg
    for (size, (before, after)), refusal in zip(zip(operand, pairs, strict=True), empty_refusals, strict=True):
        if refusal is None:
            continue
        if isinstance(size, AnyDim) or isinstance(before, AnyDim) or isinstance(after, AnyDim):
            return None
        ok = any_of(compare(size, ">=", 1), all_of(compare(before, "==", 0), compare(after, "==", 0)))
        cases.append(Case(all_of(prefix, negate(ok)), refusal))
        prefix = all_of(prefix, ok)
    cases.insert(0, Case(prefix, Known(out)))
    return split(cases)


def _pad_pairs(
    pad_width: PadWidth, rank: int, negative_refused: bool = True, single_widths: bool = True
) -> tuple[list[tuple[Dim, Dim]], list[Dim]] | Refused:
    """The widths before and after each axis, read the way NumPy's `pad` reads them, and every width written.

    A width is an integer or a size. `negative_refused` refuses a width
    that is negative whatever its names are, wherever it is written;
    otherwise the pairs may hold one. `single_widths` takes a sequence of
    one-element sequences.
    """
    written = _written(pad_width)
    negative = refused("pad-width", f"pad: a negative width in {written}")
    if _one_count(pad_width):
        rows: list[list[Dim]] = [[_count(pad_width)]]
        shape: tuple[int, ...] = ()
    else:
        items = list(cast("Iterable[object]", pad_width))
        if not items:
            return refused("pad-width", "pad: pad_width is empty", "TypeError")
        if all(_one_count(item) for item in items):
            rows = [[_count(item) for item in items]]
            shape = (len(items),)
        else:
            rows = [[_count(x) for x in cast("Iterable[object]", item)] for item in items]
            if len({len(row) for row in rows}) != 1:
                return refused("pad-width", f"pad: pad_width {written} is not rectangular")
            shape = (len(rows), len(rows[0]))
            if shape[1] == 1 and not single_widths:
                return refused("pad-width", f"pad: pad_width {written} holds widths that are not pairs")
    flat = [x for row in rows for x in row]
    if negative_refused and any(at_most(x, -1) for x in flat):
        return negative
    if len(flat) == 1:
        return [(flat[0], flat[0])] * rank, flat
    if len(flat) == 2 and shape != (2, 1):
        return [(flat[0], flat[1])] * rank, flat
    if len(shape) == 1:
        shape, rows = (1, shape[0]), rows
    count, width = shape
    if count not in (1, rank) or width not in (1, 2):
        return refused("pad-width", f"pad: pad_width {written} does not fit an array of {rank} dimensions")
    out = []
    for axis in range(rank):
        row = rows[0 if count == 1 else axis]
        out.append((row[0], row[-1]))
    return out, flat


def _cropped(size: Dim, before: Dim, after: Dim, axis: int) -> tuple[Dim | Outcome[Dim], Later, bool]:
    """An axis padded in constant mode by widths of which one is negative, as torch's `F.pad` crops it.

    The negative widths cut the axis first, and must leave it at least 0
    long; the others then pad it. A width that may be negative, and is
    not known to be, is taken as a pad, with a doubt.
    """
    cut: Dim = 0
    for width in (before, after):
        if at_most(width, -1):
            cut = sub(cut, width)
    out = add(add(size, before), after)
    widths = _written((before, after))
    refusal = refused("pad-width", f"pad: the widths {widths} cut axis {axis}, of size {fmt(size)}, below 0", axis=axis)
    if isinstance(cut, int):
        if at_least(size, cut):
            fits: bool | None = True
        else:
            fits = False if at_most(size, cut - 1) else None
    else:
        rest = sub(size, cut)
        fits = True if never_negative(rest) else False if at_most(rest, -1) else None
    if fits is False:
        return refusal, refusal, False
    unsure = [
        width
        for width in (before, after)
        if not at_most(width, -1) and not isinstance(width, AnyDim) and not never_negative(width)
    ]
    if fits is None:
        unknown = Unknown(
            f"pad: the widths {widths} cut axis {axis}, of size {fmt(size)}, below 0 unless it is at least {fmt(cut)}",
            Known(out),
        )
        piece: Later = (
            None
            if unsure or isinstance(size, AnyDim) or isinstance(cut, AnyDim)
            else partial(either, compare(size, ">=", cut), Known((out,)), refusal)
        )
        return unknown, piece, bool(unsure)
    if unsure:
        return Unknown(f"pad: the widths {widths} of axis {axis} may be negative", Known(out)), None, True
    return out, out, False


# Rules found by asking the function.

_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_CLASSES = "012+*"


@dataclass(frozen=True)
class FoundRule:
    """A shape rule found by calling a function on small shapes, as `find_rule` finds one.

    It holds only strings, integers and the settings, so a client can store
    its `repr` and build it again without NumPy. Its sizes are named by
    position: the first operand's axes are `a0`, `a1`, ..., the second's
    `b0`, `b1`, ..., and an operand that is an integer and not an array is
    one size, `a`, `b`, ... (`names`).

    A found rule is evidence and not a proof. `function_shape` answers
    from it with `Unknown`, the formula as the likely result.

    Attributes:
        ranks: The number of axes of each operand, or None for an operand
            that is an integer argument, such as the `n` of
            `numpy.triu_indices(n)`.
        results: The shape of each result, a formula per axis over the
            names: `(("a0*b0", "a1*b1"),)` for `numpy.kron`.
        many: Whether the function returns a tuple of arrays, as
            `numpy.meshgrid` does, rather than one.
        settings: The other arguments, held fixed while the rule was
            found, as `(keyword, value)` pairs sorted by keyword.
        same: Sizes that must be equal: `(name, other, exception)`, where
            `name` must equal `other` and the function raises `exception`
            when it does not.
        raises: Where the function raises: `(pattern, exception)`. A
            pattern holds one character per name, in the order of `names`:
            `0` for a size of 0, `1` for 1, `2` for 2 or more, `+` for 1
            or more and `*` for any size. `("0*+", "IndexError")` is: the
            first name 0 and the third at least 1.
    """

    ranks: tuple[int | None, ...]
    results: tuple[tuple[str, ...], ...]
    many: bool = False
    settings: tuple[tuple[str, Any], ...] = ()
    same: tuple[tuple[str, str, str], ...] = ()
    raises: tuple[tuple[str, str], ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the sizes, in order: `a0`, `a1` for an operand of two axes, `a` for an integer."""
        return _rule_names(self.ranks)

    def check(self) -> None:
        """Raise unless the rule is one `function_shape` can answer from.

        Raises:
            ValueError: When a formula is not one, names a size the operands
                do not have, a pattern does not fit the names, or the
                settings are not sorted by keyword, each keyword once, as
                `function_shape` looks them up.
            TypeError: When a setting's keyword is not text or its value
                is not hashable, such as a list where a tuple is meant.
        """
        names = self.names
        if len(self.ranks) > len(_LETTERS) or any(r is not None and r < 0 for r in self.ranks):
            raise ValueError(f"not the ranks of operands: {self.ranks!r}")
        if not self.many and len(self.results) != 1:
            raise ValueError("a rule of one result has one shape in results")
        for result in self.results:
            for formula in result:
                stray = set(dim_names(parse(formula))) - set(names)
                if stray:
                    raise ValueError(f"the formula {formula!r} names {sorted(stray)}, which are not among {names}")
        for name, other, _ in self.same:
            if name not in names or other not in names or name == other:
                raise ValueError(f"not two of the names {names}: {name!r}, {other!r}")
        for pattern, _ in self.raises:
            if len(pattern) != len(names) or any(ch not in _CLASSES for ch in pattern):
                raise ValueError(f"the pattern {pattern!r} is not one of {_CLASSES!r} per name of {names}")
        for keyword, value in self.settings:
            if not isinstance(keyword, str):
                raise TypeError(f"a setting's keyword is text, not {type(keyword).__name__}: {keyword!r}")
            try:
                hash(value)
            except TypeError:
                raise TypeError(
                    f"a setting's value is hashable, a tuple and not a list, since the registry looks rules up by it: "
                    f"{keyword}={value!r}"
                ) from None
        keywords = [keyword for keyword, _ in self.settings]
        if len(set(keywords)) != len(keywords):
            raise ValueError(f"the settings name a keyword twice: {tuple(keywords)!r}")
        if keywords != sorted(keywords):
            raise ValueError(
                f"the settings are (keyword, value) pairs sorted by keyword, as function_shape looks them up: "
                f"{tuple(keywords)!r}"
            )

    def _at(self, sizes: Sequence[int]) -> tuple[str | None, tuple[tuple[int, ...], ...]]:
        """What the rule says at integer sizes, one per name: the exception, or the shapes."""
        named = dict(zip(self.names, sizes, strict=True))
        for name, other, exception in self.same:
            if named[name] != named[other]:
                return exception, ()
        for pattern, exception in self.raises:
            if all(_in_class(ch, size) for ch, size in zip(pattern, sizes, strict=True)):
                return exception, ()
        return None, tuple(
            tuple(cast(int, substitute(parse(formula), named)) for formula in result) for result in self.results
        )


class RuleNotFound(ValueError):
    """`find_rule` found no rule: no formula fits, or one that fits fails on sizes it was not fitted to."""


def find_rule(
    function: Callable[..., Any],
    ranks: Sequence[int | None],
    *,
    settings: Mapping[str, Any] | None = None,
    dtypes: Sequence[str] | None = None,
) -> FoundRule:
    """Find a shape rule by calling a function on small shapes.

    This needs NumPy, and the function's library: it calls the function on
    arrays of zeros. The search is this:

    1. Every mix of the sizes 0 to 3. Two sizes that are equal wherever the
       function returns must be equal, as the inner sizes of a matrix
       product.
    2. Every mix of the sizes 0 to 11, or 4096 of them drawn at random when
       there are more than three sizes left. Where the function raises is described
       by which sizes are 0, 1, or 2 and more. Each axis of each result is
       fitted with a polynomial of degree 2 at most in the sizes, with
       rational coefficients, plus floored divisions of one size by 2 or 3.
    3. The rule is held to the function at 48 mixes of sizes up to 20, each
       with a size above 11, which the fit never saw.

    Nothing else is in the search: the larger or the smaller of two sizes
    is not, and a function that needs it has no rule found.

    Args:
        function: The function. It is called with one argument per operand,
            positionally, and the settings as keywords.
        ranks: The number of axes of each operand, or None for an operand
            that is a non-negative integer and not an array.
        settings: The other arguments, held fixed: `{"axis": 0}`. The
            function is called with them as given, and the rule holds a
            list, or a NumPy array with axes, as a tuple, since the
            registry looks rules up by them: `function_shape` matches a
            list or an array to the tuple.
        dtypes: The element type of each array operand, `"float64"` when
            None. An operand of positions, as for `numpy.take`, wants an
            integer type: the arrays hold zeros.

    Returns:
        The rule, for `register`.

    Raises:
        RuleNotFound: When the function raises for every size probed, its
            results change in number or rank with the sizes, where it
            raises is not described by which sizes are 0, 1 or more, no
            formula fits an axis, or the rule fails on the sizes it was
            held to.
        ValueError: When there are more than six sizes.
        TypeError: When a setting's keyword is not text, or its value is
            not hashable once its lists are tuples.

    Example:
        >>> import numpy as np
        >>> from shaperules import functions
        >>> functions.find_rule(np.kron, (2, 2)).results
        (('a0*b0', 'a1*b1'),)
    """
    from . import _find

    fixed = dict(settings or {})
    for keyword, value in fixed.items():
        if not isinstance(keyword, str):
            raise TypeError(f"a setting's keyword is text, not {type(keyword).__name__}: {keyword!r}")
        try:
            hash(_held(value))
        except TypeError:
            raise TypeError(
                f"a setting's value is hashable, since the registry looks rules up by it: {keyword}={value!r}"
            ) from None
    kinds = tuple(dtypes) if dtypes is not None else tuple("float64" for r in ranks if r is not None)
    if len(kinds) != sum(r is not None for r in ranks):
        raise ValueError(f"{len(kinds)} element types for {sum(r is not None for r in ranks)} array operands")
    return _find.find(function, tuple(ranks), fixed, kinds)


def _held(value: object) -> object:
    """A setting's value as a found rule holds it: a list, a tuple or an array with axes as a tuple, at any depth."""
    if _has_axes(value):
        value = cast(Any, value).tolist()
    if isinstance(value, (tuple, list)):
        return tuple(_held(item) for item in value)
    return value


def _has_axes(value: object) -> bool:
    """Whether a value is an array with one axis or more, as a NumPy array is, rather than one value."""
    ndim = getattr(value, "ndim", None)
    return isinstance(ndim, int) and ndim > 0 and callable(getattr(value, "tolist", None))


def _function_name(name: object) -> str:
    if not isinstance(name, str):
        raise TypeError(f"a function's name is text, such as 'numpy.kron', not {type(name).__name__}: {name!r}")
    return name


def register(name: str, rule: FoundRule, replace: bool = False) -> None:
    """Make `function_shape` answer for a function, from a found rule.

    The registry is one for the process. A name holds one rule for each
    mix of ranks and settings. A name is dotted, as
    `"scipy.signal.fftconvolve"`, as the names of `register_ufunc` are.

    Args:
        name: The name to answer under, with at least one dot.
        rule: The rule, from `find_rule` or built again from its `repr`.
        replace: Whether to replace a rule registered under the name for
            the same ranks and settings.

    Raises:
        ValueError: When the name has no dot, a rule is registered for the
            same ranks and settings and `replace` is false, or the rule is
            not one (`FoundRule.check`).
        TypeError: When the name is not text, or the rule is not a
            `FoundRule`.

    Example:
        >>> from shaperules import FoundRule, fmt_shape, function_shape, functions
        >>> rule = FoundRule(ranks=(1, 1), results=(("a0+b0-1",),), raises=(("0*", "ValueError"), ("*0", "ValueError")))
        >>> functions.register("mylib.convolve", rule)
        >>> fmt_shape(function_shape("mylib.convolve", ("n",), ("m",)).likely.value)
        '(m+n-1,)'
        >>> functions.unregister("mylib.convolve")
    """
    _function_name(name)
    if not isinstance(rule, FoundRule):
        raise TypeError(f"a rule is a FoundRule, as find_rule returns, not {type(rule).__name__}: {rule!r}")
    if "." not in name.strip("."):
        raise ValueError(f"a registered function has a dotted name, such as 'scipy.signal.fftconvolve': {name!r}")
    rule.check()
    held = _REGISTERED.setdefault(name, {})
    key = (rule.ranks, rule.settings)
    if key in held and not replace:
        raise ValueError(f"a rule for {name!r} at these ranks and settings is registered already; pass replace=True")
    held[key] = rule


def unregister(name: str) -> None:
    """Forget every rule registered under a name with `register`.

    Args:
        name: The name.

    Raises:
        KeyError: When no rule is registered under it.
    """
    del _REGISTERED[name]


def function_names() -> tuple[str, ...]:
    """The names `function_shape` answers for: those with a rule shipped, and those registered."""
    return tuple(sorted(set(_shipped()) | set(_REGISTERED)))


def found_rules(name: str) -> tuple[FoundRule, ...]:
    """The rules `function_shape` answers from for a name: shipped, or registered, which win.

    Args:
        name: The name.

    Returns:
        One rule for each mix of ranks and settings, none for a name with no rule.

    Raises:
        TypeError: When the name is not text.
    """
    _function_name(name)
    rules = {(r.ranks, r.settings): r for r in _shipped().get(name, ())}
    rules.update(_REGISTERED.get(name, {}))
    return tuple(rules.values())


@gated
@uses_facts
def function_shape(
    name: str,
    *operands: ShapeLike | str | DimLike,
    settings: Mapping[str, Any] | None = None,
    facts: Facts | None = None,
) -> Outcome[Any]:
    """The shape of a call to a function that has a found rule.

    The rule is the one for the operands' ranks and the settings. Its answer
    is never `Known`: a rule found by calling the function is evidence on
    the sizes it was found and held to, not a proof. It is `Unknown`, with
    as its likely reading the shape the formula gives, or a `Refused` (of
    kind `found`) where the sizes are among those the function raised
    for.

    Args:
        name: The name the rule is shipped or registered under, such as
            `"numpy.kron"`.
        *operands: The shape of each array operand, and a size for an
            operand that is an integer.
        settings: The other arguments of the call. They must be those the
            rule was found with.
        facts: Facts about the names, which the comparisons use.

    Returns:
        `Unknown`, likely the shape of the result, or a tuple of shapes for
        a function that returns several arrays. `Unknown` with no likely
        reading where no rule is found for the name, the ranks or the
        settings.

    Raises:
        TypeError: When the name is not text, `settings` is not a mapping,
            a setting's keyword is not text, or a setting the rule holds
            as one value is given an array with axes, as NumPy raises for
            `kind=` of `numpy.sort`.

    Example:
        >>> import shaperules as sr
        >>> sr.fmt_shape(sr.function_shape("numpy.kron", ("n", "m"), (2, 3)).likely.value)
        '(2*n, 3*m)'
        >>> sr.function_shape("numpy.convolve", (0,), (5,)).likely.refusal.raises
        'ValueError'
    """
    _function_name(name)
    if settings is not None and not isinstance(settings, Mapping):
        raise TypeError(f"settings is a mapping from argument names to values, not {type(settings).__name__}")
    for keyword in settings or {}:
        if not isinstance(keyword, str):
            raise TypeError(f"a setting's keyword is text, not {type(keyword).__name__}: {keyword!r}")
    wanted = tuple(sorted((settings or {}).items()))
    found = found_rules(name)
    rules = [rule for rule in found if _same_settings(rule.settings, wanted)]
    if not rules:
        if not found:
            return Unknown(f"{name} has no rule")
        keywords = [keyword for keyword, _ in wanted]
        for rule in found:
            if [keyword for keyword, _ in rule.settings] != keywords:
                continue
            for (keyword, value), (_, given) in zip(rule.settings, wanted, strict=True):
                if _has_axes(given) and not isinstance(value, (tuple, list)):
                    # NumPy reads such a setting as one value and refuses an array: `sort(kind=array([...]))`.
                    shape = tuple(getattr(given, "shape", ()))
                    raise TypeError(f"{name}: the setting {keyword}= is one value, not an array of shape {shape}")
        return Unknown(f"{name} has no rule found for the settings {dict(wanted)!r}")
    for rule in rules:
        sizes = _read_operands(rule.ranks, operands)
        if sizes is not None:
            return _answer(name, rule, sizes)
    return Unknown(f"{name} has no rule found for {len(operands)} operands of these ranks")


def _same_settings(found: Sequence[tuple[str, Any]], given: Sequence[tuple[str, Any]]) -> bool:
    """Whether settings given are those a rule was found with: the same names, each value of the same kind.

    An integer matches an integer of any type, not a float or a bool, which
    NumPy refuses where it reads an integer: `axis=0.0` and `axis=False`
    are not `axis=0`.
    """
    return len(found) == len(given) and all(
        name == other and _same_value(value, wanted)
        for (name, value), (other, wanted) in zip(found, given, strict=True)
    )


def _same_value(found: object, given: object) -> bool:
    if _has_axes(given):
        if not isinstance(found, (tuple, list)):
            return False
        given = cast(Any, given).tolist()
    if isinstance(found, (tuple, list)):
        return (
            isinstance(given, (tuple, list)) and len(found) == len(given)
            and all(_same_value(a, b) for a, b in zip(found, given, strict=True))
        )
    if is_bool(found) or is_bool(given):
        return is_bool(found) and is_bool(given) and bool(found) == bool(given)
    if isinstance(found, int):
        return is_one(given) and as_integer(given) == found
    if isinstance(found, str):
        # NumPy reads text settings, `kind=` and `order=`, as text only: not a NumPy array of text.
        return isinstance(given, str) and found == given
    try:
        return bool(found == given)
    except (TypeError, ValueError):
        return False


def _rule_names(ranks: Sequence[int | None]) -> tuple[str, ...]:
    out: list[str] = []
    for letter, rank in zip(_LETTERS, ranks, strict=False):
        out.extend([letter] if rank is None else [f"{letter}{axis}" for axis in range(rank)])
    return tuple(out)


def _read_operands(ranks: tuple[int | None, ...], operands: Sequence[object]) -> list[Dim] | None:
    """The sizes of the operands, one per name, or None when they do not fit the ranks."""
    if len(operands) != len(ranks):
        return None
    sizes: list[Dim] = []
    for rank, operand in zip(ranks, operands, strict=True):
        if rank is None:
            if isinstance(operand, (tuple, list)):
                return None
            sizes.append(dim(cast(DimLike, operand)))
            continue
        shape = ranked(cast(ShapeLike, operand))
        if len(shape) != rank:
            return None
        sizes.extend(shape)
    return sizes


def _answer(name: str, rule: FoundRule, sizes: list[Dim]) -> Outcome[Any]:
    names = rule.names
    named = dict(zip(names, sizes, strict=True))
    reason = f"{name}: a rule found by calling the function on small sizes, not a proof"
    doubts: list[str] = []
    likely_raises: Refused | None = None
    for first, other, exception in rule.same:
        a, b = named[first], named[other]
        message = f"{name}: {fmt(a)} and {fmt(b)} must be equal"
        if unequal(a, b):
            return Unknown(reason, refused("found", message, exception, sizes=(a, b)))
        if not equal(a, b):
            doubts.append(f"raises {exception} unless {fmt(a)} == {fmt(b)}")
            if likely_raises is None and apart_when_large(a, b):
                # Equal only where a name is 0 or 1, as `2*m` and `m` are: as for `meet`, likely refused.
                likely_raises = refused("found", message, exception, sizes=(a, b))
    for pattern, exception in rule.raises:
        held = [_maybe_in_class(ch, size) for ch, size in zip(pattern, sizes, strict=True)]
        if False in held:
            continue
        at = ", ".join(f"{n}={fmt(s)}" for ch, n, s in zip(pattern, names, sizes, strict=True) if ch != "*")
        if all(held):
            where = " and ".join(_class_text(ch, n) for ch, n in zip(pattern, names, strict=True) if ch != "*")
            message = f"{name}: the function raised {exception} where {where}, as at {at}"
            return Unknown(reason, refused("found", message, exception))
        where = " and ".join(_class_text(ch, fmt(s)) for ch, s in zip(pattern, sizes, strict=True) if ch != "*")
        doubts.append(f"raises {exception} where {where}")
        if likely_raises is None and all(
            h or _in_class_when_large(ch, s) for h, ch, s in zip(held, pattern, sizes, strict=True)
        ):
            # It raises wherever no name is 0 or 1, as `numpy.take` of `k` positions from no rows does.
            where = " and ".join(_class_text(ch, n) for ch, n in zip(pattern, names, strict=True) if ch != "*")
            likely_raises = refused("found", f"{name}: the function raised {exception} where {where}, as at {at}",
                                    exception)
    values = {n: s for n, s in named.items() if not isinstance(s, AnyDim)}
    shapes: list[Shape] = []
    for result in rule.results:
        out: list[Dim] = []
        for formula in result:
            form = parse(formula)
            if isinstance(form, int):
                out.append(form)
                continue
            if isinstance(form, AnyDim) or any(n not in values for n in dim_names(form)):
                out.append(ANY)
                continue
            size = normalize(forms.substitute(form, cast(Mapping[str, int | PolyForm], values)))
            if isinstance(size, int) and size < 0:
                return Unknown(f"{reason}; its formula {formula} is negative here")
            out.append(size)
        shapes.append(tuple(out))
    if doubts:
        reason += "; it " + "; it ".join(doubts)
    if likely_raises is not None:
        return Unknown(reason, likely_raises)
    return Unknown(reason, Known(tuple(shapes) if rule.many else shapes[0]))


def _in_class(ch: str, size: int) -> bool:
    return ch == "*" or (ch == "0" and size == 0) or (ch == "1" and size == 1) or (
        ch == "2" and size >= 2) or (ch == "+" and size >= 1)


def _maybe_in_class(ch: str, size: Dim) -> bool | None:
    """Whether a size is in a class for every assignment (True), for none (False), or for some (None)."""
    if ch == "*":
        return True
    if isinstance(size, int):
        return _in_class(ch, size)
    if isinstance(size, AnyDim):
        return None
    low, high = {"0": (0, 0), "1": (1, 1), "2": (2, None), "+": (1, None)}[ch]
    if at_least(size, low) and (high is None or at_most(size, high)):
        return True
    if (high is not None and at_least(size, high + 1)) or (low > 0 and at_most(size, low - 1)):
        return False
    return None


def _in_class_when_large(ch: str, size: Dim) -> bool:
    """Whether a size is likely in a class: in it wherever no name is 0 or 1, or for `+` not always 0 there.

    `k` is 1 or more, and 2 or more, where no name is 0 or 1. A size that
    may be 1 or more there, `k - 2` or `k//3`, is likely 1 or more, as an
    array of positions is likely not empty for `index`; `2 - k` is at most
    0 there, and is not. A name the facts of the rule hold below 2 proves
    nothing, as for `below_when_large` and `at_least_when_large`.
    """
    if ch not in "+2" or isinstance(size, AnyDim):
        return False
    if ch == "+":
        return not below_when_large(size, 1)
    return at_least_when_large(size, 2)


def _class_text(ch: str, size: str) -> str:
    return size + {"0": " == 0", "1": " == 1", "2": " >= 2", "+": " >= 1"}[ch]


@functools.cache
def _shipped() -> dict[str, tuple[FoundRule, ...]]:
    from . import _found

    return _found.RULES


_REGISTERED: dict[str, dict[tuple[tuple[int | None, ...], tuple[tuple[str, Any], ...]], FoundRule]] = {}
