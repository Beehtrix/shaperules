"""Rules that regroup elements: reshape, concatenate, stack, and the stacks built on concatenate."""
from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Sequence
from functools import partial
from itertools import combinations, product
from math import gcd
from typing import Any, Literal, cast

from . import forms
from ._assemble import (
    apart_when_large,
    assemble,
    at_least_when_large,
    at_once,
    between,
    checked_first,
    first_doubt,
    forced,
    joint_conflict,
    meet,
    meet_split,
)
from ._cases import Later, either, split, with_cases
from ._context import ACTIVE, LIBRARY
from ._gate import gated, ungated
from ._libraries.records import CheckOrder, EmptyOperand
from ._read import INTP, as_integer, casts, checks_intp, is_one, one_axis, ravelled, wide_axes
from ._runs import in_run, min_rank, place, settle
from .axes import _index, _normalize_axis
from .cases import FALSE, TRUE, Case, Condition, Split, _divides, all_of, compare, divides
from .dims import (
    ANY,
    AnyDim,
    Dim,
    DimLike,
    Run,
    RunNotModelled,
    Shape,
    ShapeLike,
    Sizes,
    _formula,
    add,
    as_shape,
    at_least,
    dim,
    equal,
    exact_div,
    floordiv,
    fmt,
    fmt_shape,
    listed,
    names,
    never_negative,
    prod,
    ranked,
    run_at,
    same_run,
    sub,
    substitute,
    unequal,
)
from .facts import Facts, uses_facts
from .forms import PolyForm
from .outcome import Known, Outcome, Refusal, Refused, Unknown, refused


@gated
@uses_facts
def reshape(
    shape: ShapeLike | str, newshape: Sequence[DimLike] | DimLike, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape after `numpy.reshape`.

    Args:
        shape: The shape of the operand.
        newshape: The shape asked for. One size may be -1, to be worked
            out from the number of elements; NumPy reads any negative size
            so, and a library that reads only -1 so refuses the others. A
            single size stands for a one-axis shape. A size that may be
            negative, such as `n - 1`, is read both ways, each where its
            sign holds.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The new shape, with -1 replaced. NumPy raises `ValueError` where
        this answers `Refused`: the element counts differ, two sizes are
        -1, or -1 has no one value. Where a size that may be negative
        changes the answer, it is `Unknown`, its likely reading the one
        where no size is negative, and its cases hold each reading under
        the signs of the sizes.
    """
    operand = ranked(shape)
    if newshape is None and casts():
        # `ndarray.reshape(None)` returns the array as it is; `numpy.reshape(a, None)` does on NumPy 2.5, not 2.1.
        return Unknown("reshape: NumPy 2.5 returns the array for the shape None, and 2.1 refuses it", Known(operand))
    if _one_size(newshape) and "reshape" not in LIBRARY.get().functions.int_as_shape:
        return refused("shape-not-a-tuple", f"reshape: the shape {newshape!r} is one size, not a sequence", "TypeError")
    arguments = LIBRARY.get().arguments
    if arguments.c_integers is not None:
        for item in _items(newshape):
            value = _text_integer(item) if isinstance(item, str) else as_integer(item)
            if type(value) is int and not -INTP <= value < INTP:
                return refused("argument-overflow", f"reshape: the size {value} does not fit intp")
    asked = _asked(newshape, arguments.negative_size)
    holes = [i for i, d in enumerate(asked) if d is None]
    if len(holes) > 1:
        return refused("reshape-two-unknowns", "reshape: only one size can be -1")
    wanted = "(" + ", ".join("-1" if d is None else fmt(d) for d in asked) + ("," if len(asked) == 1 else "") + ")"
    negative = next((d for d in asked if isinstance(d, int) and d < 0), None)
    if negative is not None:
        # A library that reads -1 alone as the size to work out refuses every other negative size.
        return refused("reshape-size", f"reshape: the size {negative} in {wanted} is negative")
    doubtful = [i for i, d in enumerate(asked) if d is not None and not isinstance(d, AnyDim) and not never_negative(d)]
    if doubtful:
        return _signed(operand, asked, doubtful, wanted, arguments.negative_size)
    return _reshape(operand, asked, wanted)


def _reshape(operand: Sizes, asked: Sequence[Dim | None], wanted: str) -> Outcome[Shape]:
    """`reshape` once the sizes asked are read, at most one of them None for -1, each a size: none negative.

    `wanted` is the new shape as the caller wrote it, for the messages.
    """
    holes = [i for i, d in enumerate(asked) if d is None]
    total = prod(operand)
    given: list[Dim] = [d for d in asked if d is not None]
    rest = prod(given)
    mismatch = Refusal(
        "reshape-size",
        f"reshape: cannot reshape {fmt_shape(operand)} ({fmt(total)} elements) into {wanted}",
    )
    if not holes:
        target: Sizes = tuple(given)
        if equal(total, rest):
            return Known(target)
        if unequal(total, rest):
            return Refused(mismatch)
        reason = f"reshape: {fmt(total)} elements must be {fmt(rest)}"
        if isinstance(total, AnyDim) or isinstance(rest, AnyDim):
            fits: Later = None
        else:
            fits = partial(_two_cases, compare, (total, "==", rest), Known(target), Refused(mismatch))
        if forms.provably_ne(total, rest, nonzero=True) or apart_when_large(total, rest):
            # Equal only where a name is 0 or 1: `2*n` elements into `(n,)`,
            # `(n + 1)*m` into `n*m`, `n` into `(n, n)`.
            return with_cases(Unknown(reason, Refused(mismatch)), [fits])
        return with_cases(Unknown(reason, Known(target)), [fits])

    def filled(size: Dim) -> Sizes:
        return tuple(size if d is None else d for d in asked)

    if isinstance(rest, int) and rest == 0:
        # With a 0 among the other sizes, -1 could be any size at all.
        return Refused(mismatch)
    if isinstance(total, AnyDim) or isinstance(rest, AnyDim):
        return Unknown("reshape: the number of elements is not known", Known(filled(ANY)))
    known = ACTIVE.get()
    if known is not None and known._fixed:
        # A name the facts fix is written as its value: with `k == 4`, 1 element into `(-1, k)` never divides,
        # and with `k == 3`, 6 elements into `(k, -1)` are `(k, 2)`.
        fixed_total, fixed_rest = known.simplify(total), known.simplify(rest)
        if _never_fits(fixed_total, fixed_rest):
            return Refused(mismatch)
        fixed = 0 if isinstance(fixed_total, int) and fixed_total == 0 else exact_div(fixed_total, fixed_rest)
        if (
            (fixed_rest != rest or not isinstance(rest, int))
            and fixed is not None
            and (isinstance(fixed, AnyDim) or never_negative(fixed))
            and set(names(fixed)) <= {*names(total), *names(rest)}
        ):
            # Only where the facts fix a name of the other sizes, or the other sizes are not an integer.
            if at_least(fixed_rest, 1):
                return Known(filled(fixed))
            return with_cases(
                Unknown(f"reshape: {fmt(rest)} must not be 0 for -1 to have a value", Known(filled(fixed))),
                [partial(_two_cases, compare, (rest, ">=", 1), Known(filled(fixed)), Refused(mismatch))],
            )
        if (
            isinstance(fixed_rest, int)
            and fixed_rest != rest
            and fixed_rest > 0
            and _divides(fixed_total, fixed_rest, known) is True
        ):
            hole = floordiv(total, fixed_rest)
            if not isinstance(hole, AnyDim) and never_negative(hole):
                return Known(filled(hole))
    quotient = 0 if isinstance(total, int) and total == 0 else exact_div(total, rest)
    if quotient is not None:
        if at_least(rest, 1):
            return Known(filled(quotient))
        return with_cases(
            Unknown(f"reshape: {fmt(rest)} must not be 0 for -1 to have a value", Known(filled(quotient))),
            [partial(_two_cases, compare, (rest, ">=", 1), Known(filled(quotient)), Refused(mismatch))],
        )
    if _never_divides(total, _content(rest)):
        # Every value of the other sizes is a multiple of one integer that the elements never are: 3 elements
        # into `(n - 1, 2, -1)`.
        return Refused(mismatch)
    if isinstance(rest, int) and rest > 0:
        divides = _divides(total, rest, known or Facts())
        if divides is False:
            return Refused(mismatch)
        if divides is True:
            hole = floordiv(total, rest)
            if not isinstance(hole, AnyDim) and never_negative(hole):
                return Known(filled(hole))
    if _a_multiple_of(rest, total):
        # `p` elements into `(2 * p, -1)`: half an element a row. And
        # where `p` is 0 the other sizes multiply to 0, so -1 has no one
        # value. NumPy raises either way.
        return Refused(mismatch)
    reduced = None if isinstance(rest, int) else _reduce_quotient(total, rest)
    if reduced is not None and _never_divides(reduced[1], reduced[2]):
        # After cancelling a common factor, the remaining integer divisor never divides the numerator:
        # `(6, b)` into `(4, b, -1)` gives `3 / 2` where `b >= 1`, and refuses `b == 0` too.
        return Refused(mismatch)
    if not isinstance(rest, int) and known is not None and (known._divisors or known._fixed):
        factored = _factored_reshape(total, rest, known)
        if factored is False:
            return Refused(mismatch)
        if factored is not None:
            return Known(filled(factored))
    reason = f"reshape: {fmt(total)} elements must divide by {fmt(rest)}"
    if _fewer_when_large(total, rest):
        # Fewer elements than the other sizes hold, and some, wherever no name is 0 or 1: 1 element into
        # `(-1, k)`. -1 has no value there, so the likely reading is the refusal.
        answer: Unknown[Shape] = Unknown(reason, Refused(mismatch))
    else:
        answer = Unknown(reason, Known(filled(ANY)))
    if isinstance(rest, int):
        return with_cases(answer, [partial(_divided, total, rest, asked, Refused(mismatch))])
    if reduced is not None:
        base, q, k = reduced
        return with_cases(answer, [partial(_divided_factored, base, q, k, asked, Refused(mismatch))])
    # `n` elements into `(m, -1)` gives `n / m`, which is not a size formula.
    return answer


def _reduce_quotient(total: Dim, rest: Dim) -> tuple[Dim, Dim, int] | None:
    """Cancel a symbolic common factor from `total / rest`, returning `(base, q, k)` with `q / k` for `base >= 1`.

    `rest` is a non-integer `Dim` written as `k0 * base` where `k0 = _content(rest) >= 2`.
    When `base` divides `total` exactly, `q = total / base` and `(q, k0)` are reduced by
    their integer gcd. Returns None when no symbolic common factor leaves an integer divisor `k >= 2`.
    """
    k = _content(rest)
    if k <= 1:
        return None
    base = exact_div(rest, k)
    if base is None or isinstance(base, AnyDim):
        return None
    q = exact_div(total, base)
    if q is None or isinstance(q, AnyDim):
        return None
    g = gcd(_content(q), k)
    if g > 1:
        reduced_q = exact_div(q, g)
        if reduced_q is None or isinstance(reduced_q, AnyDim):
            return None
        q, k = reduced_q, k // g
    if k <= 1:
        return None
    return base, q, k


def _factored_reshape(total: Dim, rest: Dim, known: Facts) -> Dim | Literal[False] | None:
    """Resolve `-1` when `rest` is `k * base` and `known`'s divisors or equalities settle `total / rest`."""
    allowed = {*names(total), *names(rest)}
    pairs: list[tuple[Dim, Dim]] = [(total, rest)]
    if known._fixed:
        fixed_total, fixed_rest = known.simplify(total), known.simplify(rest)
        if (fixed_total, fixed_rest) != (total, rest):
            pairs.append((fixed_total, fixed_rest))
    for num, den in pairs:
        if isinstance(num, AnyDim) or isinstance(den, AnyDim):
            continue
        k = _content(den)
        if k <= 1:
            continue
        if _divides(num, k, known) is False:
            return False
        base = exact_div(den, k)
        if base is None:
            continue
        q = exact_div(num, base)
        if q is None:
            continue
        verdict = _divides(q, k, known)
        if verdict is False:
            return False
        if verdict is True and at_least(den, 1) and (isinstance(q, AnyDim) or never_negative(q)):
            hole = floordiv(q, k)
            if not isinstance(hole, AnyDim) and set(names(hole)) <= allowed:
                return hole
    return None


def _two_cases(
    condition: Callable[..., Condition], arguments: tuple[Any, ...], then: Known[Sizes], otherwise: Refused
) -> Split | Known[Sizes] | Refused:
    """The two cases of a check, written when they are read: `then` where it holds, else `otherwise`."""
    return either(condition(*arguments), then, otherwise)


def _divided(total: Dim, rest: int, asked: Sequence[Dim | None], mismatch: Refused) -> Split | Known[Sizes] | Refused:
    """The cases of -1 over a whole number of rows: `total // rest` where `rest` divides `total`."""
    shared = tuple(floordiv(total, rest) if d is None else d for d in asked)
    return either(divides(total, rest), Known(shared), mismatch)


def _divided_factored(
    base: Dim, q: Dim, k: int, asked: Sequence[Dim | None], mismatch: Refused
) -> Split | Known[Sizes] | Refused | None:
    """The cases of -1 after cancelling a common factor: `q // k` where `base >= 1` and `k` divides `q`."""
    hole = floordiv(q, k)
    if isinstance(hole, AnyDim):
        return None
    shared = tuple(hole if d is None else d for d in asked)
    return either(all_of(compare(base, ">=", 1), divides(q, k)), Known(shared), mismatch)


def _one_size(newshape: object) -> bool:
    """Whether a new shape is written as one size rather than a sequence of them."""
    if isinstance(newshape, str):
        return "," not in newshape
    return isinstance(newshape, (AnyDim, PolyForm)) or is_one(newshape)


def _items(newshape: object) -> Sequence[object]:
    """The sizes of a new shape as written: one, or each of a sequence or a text."""
    if isinstance(newshape, str) and "," in newshape:
        return listed(newshape)
    if isinstance(newshape, (str, AnyDim, PolyForm)) or is_one(newshape):
        return [newshape]
    return list(cast("Iterable[object]", newshape))


def _text_integer(item: str) -> object:
    """A size written as text: the integer it spells, such as `"-2"` or `"-2*1"`, or the text, to be read as a size."""
    try:
        return int(item.strip())
    except ValueError:
        pass
    try:
        value = _formula(item)
    except ValueError:
        return item
    return value if type(value) is int else item


def _asked(newshape: Sequence[DimLike] | DimLike, any_negative: bool = False) -> list[Dim | None]:
    """The sizes asked for, with None where the caller wrote -1, or any negative size with `any_negative`.

    Without `any_negative` a negative integer other than -1 stays as it
    is, for the rule to refuse.
    """
    out: list[Dim | None] = []
    for item in _items(newshape):
        if isinstance(item, Run) or (isinstance(item, str) and item.strip().startswith("*")):
            raise RunNotModelled(as_shape([item]))
        value = _text_integer(item) if isinstance(item, str) else as_integer(item)
        if (type(value) is int and (value == -1 or (any_negative and value < 0))) or item == "-1":
            out.append(None)
        elif type(value) is int and value < 0:
            out.append(value)
        else:
            out.append(dim(value))  # type: ignore[arg-type]
    return out


def _never_fits(total: Dim, rest: Dim) -> bool:
    """Whether -1 has no value for any assignment: the other sizes hold 0, never divide, or are a multiple."""
    if isinstance(rest, int):
        return rest == 0 or _never_divides(total, rest)
    return _never_divides(total, _content(rest)) or _a_multiple_of(rest, total)


def _fewer_when_large(total: Dim, rest: Dim) -> bool:
    """Whether `0 < total < rest` wherever no name is 0 or 1, so that `rest` never divides `total` there."""
    return at_least_when_large(total, 1) and at_least_when_large(sub(rest, total), 1)


_SIGNED_MOST = 3
"""The most sizes that may be negative `reshape` reads at each sign; past it the answer is `Unknown`, with no cases."""


def _signed(
    operand: Sizes, asked: Sequence[Dim | None], doubtful: Sequence[int], wanted: str, any_negative: bool
) -> Outcome[Shape]:
    """`reshape` where the sizes asked at `doubtful` may be negative, such as `n - 1`.

    Where such a size is negative it is not a size: NumPy reads it as -1,
    to be worked out (`any_negative`), and a library that reads only -1 so
    refuses any other. Each reading has its condition on the signs of the
    sizes. Where every reading refuses, so does the call; where every one
    gives one shape, that is the answer; otherwise the answer is `Unknown`,
    its likely reading the one where no size is negative, and its cases
    those of each reading under its condition.
    """
    first = fmt(cast(Dim, asked[doubtful[0]]))
    reason = f"reshape: the size {first} in {wanted} may be negative, where it is not the size of its axis"
    plain = _reshape(operand, asked, wanted)
    likely = plain.likely if isinstance(plain, Unknown) else plain
    if len(doubtful) > _SIGNED_MOST:
        return Unknown(reason, likely)
    facts = ACTIVE.get()
    holes = sum(1 for d in asked if d is None)
    two = refused("reshape-two-unknowns", "reshape: only one size can be -1")
    readings: list[tuple[Condition, Outcome[Shape]]] = []
    for signs in product((False, True), repeat=len(doubtful)):
        below = [i for i, sign in zip(doubtful, signs, strict=True) if sign]
        when = all_of(*(
            compare(cast(Dim, asked[i]), "<=" if sign else ">=", -1 if sign else 0)
            for i, sign in zip(doubtful, signs, strict=True)
        ))
        found: list[tuple[Condition, Outcome[Shape]]] = []
        if not below:
            found.append((when, plain))
        elif any_negative:
            if len(below) + holes > 1:
                found.append((when, two))
            else:
                hole = _reshape(operand, [None if j == below[0] else d for j, d in enumerate(asked)], wanted)
                found.append((when, hole))
        else:
            # Only -1 is the size to work out: two of them are refused first, then any size of -2 or less,
            # as the rule refuses them asked with the sizes written out.
            for ones in product((True, False), repeat=len(below)):
                within = all_of(*(
                    compare(cast(Dim, asked[i]), "==" if one else "<=", -1 if one else -2)
                    for i, one in zip(below, ones, strict=True)
                ))
                minus = [i for i, one in zip(below, ones, strict=True) if one]
                if len(minus) + holes > 1:
                    found.append((when & within, two))
                elif len(minus) < len(below):
                    size = cast(Dim, asked[next(i for i, one in zip(below, ones, strict=True) if not one)])
                    message = f"reshape: the size {fmt(size)} in {wanted} is negative"
                    found.append((when & within, refused("reshape-size", message)))
                else:
                    hole = _reshape(operand, [None if j == minus[0] else d for j, d in enumerate(asked)], wanted)
                    found.append((when & within, hole))
        readings.extend((condition, answer) for condition, answer in found if condition.under(facts) is not False)
    answers = [answer for _, answer in readings]
    if answers and all(isinstance(answer, Refused) for answer in answers):
        return answers[0]
    if answers and all(isinstance(answer, Known) and answer == answers[0] for answer in answers):
        return answers[0]
    return with_cases(Unknown(reason, likely), [partial(_signed_cases, tuple(readings))])


def _signed_cases(readings: Sequence[tuple[Condition, Outcome[Shape]]]) -> Split | Known[Sizes] | Refused | None:
    """The cases of `_signed`, as one place: each reading's cases, under its condition."""
    cases: list[Case[Sizes]] = []
    for when, answer in readings:
        if isinstance(answer, Unknown):
            written = answer.cases
            if written is None:
                return None
            cases.extend(Case(when & case.when, case.then) for case in written.expanded())
        else:
            cases.append(Case(when, cast("Known[Sizes] | Refused", answer)))
    return split(cases)


def _a_multiple_of(rest: Dim, total: Dim) -> bool:
    """Whether `rest` is `total` times a whole number greater than 1, for every assignment."""
    if isinstance(rest, AnyDim) or isinstance(total, AnyDim) or isinstance(total, int):
        return False
    times = exact_div(rest, total)
    return isinstance(times, int) and times > 1


def _content(size: Dim) -> int:
    """The greatest integer that divides every value of a size: the gcd of its coefficients, 1 for `ANY`."""
    if isinstance(size, int):
        return abs(size) or 1
    if isinstance(size, PolyForm):
        return gcd(*(c for _, c in size.terms)) or 1
    return 1


def _never_divides(total: Dim, divisor: int) -> bool:
    """Whether `total` leaves a remainder by `divisor` for every assignment."""
    if isinstance(total, int):
        return total % divisor != 0
    if isinstance(total, PolyForm):
        return all(c % divisor == 0 for m, c in total.terms if m) and forms.constant(total) % divisor != 0
    return False


_DROPPED = EmptyOperand.DROPPED


@gated
@uses_facts
def concatenate(
    shapes: Sequence[ShapeLike | str], axis: int | None = 0, *, facts: Facts | None = None
) -> Outcome[Shape]:
    """The shape of `numpy.concatenate`.

    Args:
        shapes: The shapes of the arrays joined.
        axis: The axis they are joined along, or None to flatten each first.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape: the sizes along `axis` added, every other size
        as it is. NumPy raises `ValueError` where the other sizes differ,
        the ranks differ, an array has no axes, or no array is given, and
        `AxisError` for an axis out of range. Sizes that may each agree,
        but agree at no value of their names at once, are refused: in
        `(a, m, 3)` and `(b, 2, m)` joined along axis 0, axis 1 needs `m`
        to be 2 and axis 2 needs it to be 3.

        Shapes with a run of axes are answered when each holds one run at
        the same axes and the axis joined falls before it, counted from
        the front, or after it, counted from the back. Shapes that each
        hold the same run with different numbers of other axes are
        refused, since their ranks differ at every length of the run, and
        so is a first shape with no run beside a shape with a run that
        always has more axes. A first array with no axes is refused
        whatever the others hold.

        A library that leaves out each operand of shape `(0,)`, as torch
        does, joins the others, and gives `(0,)` when none is left. An
        operand that may have that shape is read both ways, for up to
        three such operands. Where every reading gives one shape, or every
        one refuses for one reason, that is the answer; otherwise it is
        `Unknown`, for that reason even where the shapes leave it open for
        another. torch brings the axis into range for the first operand it
        keeps, so an axis out of range for an operand that may be `(0,)`
        is in doubt.
    """
    if ravelled("concatenate", axis):
        axis = None
    wide = one_axis("concatenate", axis) or wide_axes("concatenate", axis)
    if wide is not None:
        return wide
    library = LIBRARY.get()
    if axis is None and not library.joins.flat_axis:
        return Unknown(f"{library.name}'s concatenate takes no axis=None: it has no counterpart")
    if axis is not None and checks_intp():
        # NumPy converts the axis to a C int before it looks at the arrays: a float is a TypeError first.
        _index(axis)
    every = [as_shape(s) for s in shapes]
    if not every:
        return refused("join-empty", "concatenate: need at least one array")
    if axis is not None and library.joins.empty_1d_operand is _DROPPED:
        return _dropping(every, axis)
    return _concatenate(every, axis)


def _concatenate(every: list[Shape], axis: int | None) -> Outcome[Shape]:
    """`concatenate` of one or more shapes, each joined, whatever the library."""
    # NumPy looks at the first array for no axes and brings the axis into range for it, then compares each
    # other array with it in turn, its rank and then its sizes. torch looks at every array for no axes first.
    # An array with no axes is refused so at every length of another's run.
    if axis is not None and (not every[0] or (LIBRARY.get().joins.scalars_first and any(not s for s in every))):
        return refused("join-scalar", "concatenate: an array with no axes cannot be concatenated")
    if any(run_at(s) is not None for s in every):
        return _concatenate_runs(every, axis)
    operands = cast("list[Sizes]", every)
    if axis is None:
        return Known((_sum(prod(s) for s in operands),))
    rank = len(operands[0])
    fixed = _normalize_axis(axis, rank)
    if isinstance(fixed, Refused):
        return fixed
    listing = " ".join(fmt_shape(s) for s in operands)
    apart = next((k for k, s in enumerate(operands) if len(s) != rank), None)
    if apart is not None:
        # The arrays before it are compared first: sizes that differ there are refused for that.
        before, before_pieces = _joined_parts(operands[:apart], fixed, listing)
        ranks = refused("join-rank", f"concatenate: the arrays have different numbers of dimensions: {listing}")
        # Where the sizes of the arrays before it may differ, NumPy names them at every value but one.
        sizes = first_doubt(
            before, lambda i: f"concatenate: shapes {listing} differ at axis {i}, which is not the axis joined"
        )
        return with_cases(checked_first(before, ranks, sizes), [*before_pieces, ranks])
    return _joined(operands, fixed, listing)


def _joined(operands: Sequence[Sizes], fixed: int, listing: str) -> Outcome[Shape]:
    """`concatenate` of shapes of one rank along the axis `fixed`, in range; `listing` names every operand."""
    answer, pieces = _joined_parts(operands, fixed, listing)
    return with_cases(answer, pieces)


def _joined_parts(operands: Sequence[Sizes], fixed: int, listing: str) -> tuple[Outcome[Shape], list[Later]]:
    """`_joined`, together with the pieces that write its cases."""
    rank = len(operands[0])
    parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = []
    columns: list[tuple[int, list[Dim]]] = []
    pieces: list[Later] = []
    for i in range(rank):
        column = [s[i] for s in operands]
        if i == fixed:
            total = _sum(column)
            parts.append(total)
            pieces.append(total)
            continue
        refusal = Refusal(
            "join-mismatch",
            f"concatenate: shapes {listing} differ at axis {i}, which is not the axis joined",
            axis=i,
        )
        part = meet(column, refusal, f"sizes at axis {i}")
        parts.append(part)
        columns.append((i, column))
        pieces.append(partial(meet_split, column, refusal) if isinstance(part, Unknown) else part)
    if any(isinstance(part, Refused) for part in parts):
        return _first_apart(operands, fixed, parts, listing), []
    never = _never_all(parts, columns)
    if never is not None:
        return _join_never(listing, *never), []
    return assemble(parts), pieces


def _first_apart(
    operands: Sequence[Sizes], fixed: int, parts: Sequence[Dim | Run | Outcome[Dim] | Outcome[Shape]], listing: str
) -> Refused:
    """The refusal of the axis NumPy names, where an axis not joined differs at every size: the call is refused.

    NumPy compares each array with the first in turn, axis by axis, and
    names the first pair that differs. Where a pair before every pair that
    differs at every size may or may not be equal, NumPy names it wherever
    its sizes differ, at all but the sizes where they are equal, and a
    later axis there: the refusal names that pair, as the likely reading
    would, and its message the axis that differs at every size.
    """
    certain = assemble(list(parts))
    assert isinstance(certain, Refused)
    head = operands[0]
    for s in operands[1:]:
        for i, (a, b) in enumerate(zip(head, s, strict=True)):
            if i == fixed or equal(a, b):
                continue
            part = parts[i]
            if unequal(a, b) and isinstance(part, Refused) or certain.refusal.axis == i:
                return part if isinstance(part, Refused) else certain
            later = f"axis {certain.refusal.axis}" if certain.refusal.axis is not None else "a later axis"
            message = (
                f"concatenate: shapes {listing} differ at axis {i}, which is not the axis joined, wherever {fmt(a)} "
                f"and {fmt(b)} differ; where they are equal, at {later}, where the sizes differ at every value"
            )
            return between(Refusal("join-mismatch", message, axis=i), a, b)
    return certain


@gated
@uses_facts
def stack(shapes: Sequence[ShapeLike | str], axis: int = 0, *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.stack`.

    Args:
        shapes: The shapes of the arrays stacked, which must all be one shape.
        axis: Where the new axis goes, counted in the result.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The stacked shape: the common shape with a new axis holding the
        number of arrays. Shapes whose sizes may each agree, but agree at
        no value of their names at once, are refused: `(m, 3)` and
        `(2, m)` need `m` to be 2 and 3. Shapes with a run of axes are
        answered when each holds one run at the same axes and the new axis
        falls before it, counted from the front, or after it, counted from
        the back. Shapes that each hold the same run with different numbers
        of other axes are refused, since their ranks differ at every length
        of the run, and so are a shape with no run and one with a run that
        differ at every length of it: by their ranks, or by a size before
        the run or after it.
    """
    spelled = one_axis("stack", axis) or wide_axes("stack", axis)
    every = [as_shape(s) for s in shapes]
    if not every:
        return refused("join-empty", "stack: need at least one array")
    axis_first = LIBRARY.get().axes.check_order is CheckOrder.AXIS_FIRST
    if spelled is not None and (axis_first or any(run_at(s) is not None for s in every)):
        return spelled
    head = every[0]
    if axis_first and run_at(head) is None:
        # torch places the new axis among the first array's axes before it compares the shapes.
        fixed = _normalize_axis(axis, len(head) + 1)
        if isinstance(fixed, Refused):
            return fixed
    if any(run_at(s) is not None for s in every):
        answer = _stack_runs(every, axis)
        if axis_first and isinstance(answer, Refused) and not _always_in_range(head, axis):
            return Unknown(
                f"stack: axis {axis} may be out of range for {fmt_shape(head)}, which is checked before the shapes",
                answer,
            )
        return answer
    operands = cast("list[Sizes]", every)
    rank = len(operands[0])
    listing = " ".join(fmt_shape(s) for s in operands)
    if any(len(s) != rank for s in operands):
        return refused("stack-mismatch", f"stack: all arrays must have one shape: {listing}")
    parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = []
    pieces: list[Later] = []
    # NumPy compares the shapes before it looks at the axis.
    for i in range(rank):
        column = [s[i] for s in operands]
        refusal = Refusal("stack-mismatch", f"stack: all arrays must have one shape: {listing}", axis=i)
        part = meet(column, refusal, f"sizes at axis {i}")
        if isinstance(part, Refused):
            return part
        parts.append(part)
        pieces.append(partial(meet_split, column, refusal) if isinstance(part, Unknown) else part)
    never = _never_all(parts, [(i, [s[i] for s in operands]) for i in range(rank)])
    if never is not None:
        return _stack_never(listing, *never)
    # NumPy compares the shapes before it converts the axis too: a sequence or an axis past a C int is refused here.
    fixed = spelled if spelled is not None else _normalize_axis(axis, rank + 1)
    if isinstance(fixed, Refused):
        # Shapes that turn out to differ are refused first, for that: which refusal holds depends on the sizes.
        checked = assemble(parts)
        apart = first_doubt(checked, lambda _: f"stack: all arrays must have one shape: {listing}")
        return with_cases(checked_first(checked, fixed, apart), [*pieces, fixed])
    parts.insert(fixed, len(operands))
    pieces.insert(fixed, len(operands))
    return with_cases(assemble(parts), pieces)


@gated
@uses_facts
def hstack(shapes: Sequence[ShapeLike | str], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.hstack`.

    Each array gets at least one axis. Arrays of one axis are joined along
    it; others along their second axis.

    Args:
        shapes: The shapes of the arrays joined.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape, with `concatenate`'s refusals.
    """
    operands = [_at_least(ranked(s), 1) for s in shapes]
    if not operands:
        return refused("join-empty", "hstack: need at least one array")
    return _concatenate_rule(operands, 0 if len(operands[0]) == 1 else 1)


@gated
@uses_facts
def vstack(shapes: Sequence[ShapeLike | str], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.vstack`: each array gets at least two axes, and they are joined along the first.

    A shape `(n,)` becomes `(1, n)`.

    Args:
        shapes: The shapes of the arrays joined.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape, with `concatenate`'s refusals.
    """
    return _concatenate_rule([_at_least(ranked(s), 2) for s in shapes], 0)


@gated
@uses_facts
def dstack(shapes: Sequence[ShapeLike | str], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.dstack`: each array gets at least three axes, and they are joined along the third.

    A shape `(n,)` becomes `(1, n, 1)` and `(m, n)` becomes `(m, n, 1)`.

    Args:
        shapes: The shapes of the arrays joined.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape, with `concatenate`'s refusals.
    """
    return _concatenate_rule([_at_least(ranked(s), 3) for s in shapes], 2)


@gated
@uses_facts
def column_stack(shapes: Sequence[ShapeLike | str], *, facts: Facts | None = None) -> Outcome[Shape]:
    """The shape of `numpy.column_stack`.

    An array of one axis becomes a column, `(n,)` to `(n, 1)`; one with no
    axes becomes `(1, 1)`. The arrays are joined along their second axis.

    Args:
        shapes: The shapes of the arrays joined.
        facts: Facts about the names, which the proofs use. None states none.

    Returns:
        The joined shape, with `concatenate`'s refusals.
    """
    operands: list[Sizes] = []
    for s in shapes:
        operand = ranked(s)
        operands.append(operand if len(operand) >= 2 else (operand or (1,)) + (1,))
    if not operands:
        return refused("join-empty", "column_stack: need at least one array")
    return _concatenate_rule(operands, 1)


def _at_least(shape: Sizes, rank: int) -> Sizes:
    """The shape `numpy.atleast_1d`, `atleast_2d` or `atleast_3d` gives."""
    if len(shape) >= rank:
        return shape
    if rank == 1 or not shape:
        return (1,) * (rank - len(shape)) + shape
    if rank == 2:
        return (1,) + shape
    return ((1,) + shape + (1,)) if len(shape) == 1 else (shape + (1,))


def _never_all(
    parts: Sequence[Dim | Run | Outcome[Dim] | Outcome[Shape]], columns: Sequence[tuple[int, Sequence[Dim]]]
) -> tuple[tuple[int, ...], Dim, Dim, str] | None:
    """Where the sizes that must be equal at each axis fit no value of the names at once.

    Each axis may fit on its own, and no size fit them all: `(M, 3)`
    stacked with `(2, M)` needs `M` to be 2 at axis 0 and 3 at axis 1, so
    NumPy raises for every `M`. A name met by an integer, or differing
    from a size by a multiple of it, takes that value at every other axis,
    as `tensordot` takes it for the sizes it sums, until no more are found.
    The first axis whose sizes then never agree is returned, with its two
    sizes as written and the values, written out. Where only the axes
    together show it, all those that take part are; None where there is
    none, where no part is in doubt, and where one is refused already.

    Args:
        parts: The answers of the axes, which `meet` gave.
        columns: Each axis that must agree, as it is named, and its sizes
            across the operands.
    """
    if any(isinstance(part, Refused) for part in parts) or not any(isinstance(part, Unknown) for part in parts):
        return None
    equations: list[tuple[int, int, Dim, Dim]] = []
    for axis, column in columns:
        named = [d for d in dict.fromkeys(column) if not isinstance(d, AnyDim)]
        equations += [(axis, axis, named[0], d) for d in named[1:]]
    values = forced(equations)
    if values:
        for axis, _, a, b in equations:
            if unequal(substitute(a, values), substitute(b, values)):
                return (axis,), a, b, ", ".join(f"{name} = {value}" for name, value in values.items())
    if len(equations) >= 2:
        by_axis: dict[int, list[tuple[str, Dim, Dim]]] = {}
        for axis, _, a, b in equations:
            if not isinstance(b, AnyDim):
                by_axis.setdefault(axis, []).append(("meet", a, b))
        all_sizes = [d for _, column in columns for d in column if not isinstance(d, AnyDim)]
        conflict = joint_conflict(list(by_axis.items()), sizes=all_sizes, facts=ACTIVE.get())
        if conflict is not None:
            _, a, b = by_axis[conflict[0]][0]
            return conflict, a, b, ""
    return None


def _join_never(listing: str, axes: tuple[int, ...], a: Dim, b: Dim, given: str) -> Refused:
    """`concatenate`'s refusal where the sizes of the axes not joined fit no value of the names at once."""
    if len(axes) > 1:
        return refused(
            "join-mismatch",
            f"concatenate: shapes {listing} differ: no sizes make {at_once(axes)}, "
            "which are not the axis joined, agree at once",
        )
    axis = axes[0]
    detail = f", once the other axes make {given}" if given else ""
    return refused(
        "join-mismatch",
        f"concatenate: shapes {listing} differ at axis {axis}, which is not the axis joined{detail}",
        axis=axis,
        sizes=(a, b),
    )


def _stack_never(listing: str, axes: tuple[int, ...], a: Dim, b: Dim, given: str) -> Refused:
    """`stack`'s refusal where the sizes of the shapes fit no value of the names at once."""
    if len(axes) > 1:
        return refused(
            "stack-mismatch",
            f"stack: all arrays must have one shape: {listing}; no sizes make {at_once(axes)} agree at once",
        )
    axis = axes[0]
    detail = f" once the other axes make {given}" if given else ""
    return refused(
        "stack-mismatch",
        f"stack: all arrays must have one shape: {listing}; they differ at axis {axis}{detail}",
        axis=axis,
        sizes=(a, b),
    )


def _sum(dims: Iterable[Dim]) -> Dim:
    out: Dim = 0
    for d in dims:
        out = add(out, d)
    return out


def _lined_up(operands: Sequence[Shape]) -> int | None:
    """Where the one run of every shape is, when they hold it at the same axes.

    Every shape must hold a run, one run of one name (or be the only
    shape), at the same index and with as many axes after it.
    """
    at = run_at(operands[0])
    if at is None:
        return None
    run = operands[0][at]
    assert isinstance(run, Run)
    for s in operands[1:]:
        other = s[at] if len(s) == len(operands[0]) else None
        if not isinstance(other, Run) or not same_run(other, run):
            return None
    return at


def _rank_apart(operands: Sequence[Shape]) -> Run | None:
    """The run of shapes whose ranks differ at every length of it.

    Every shape must hold one run, the same in each, and two of them a
    different number of other axes. A shape's rank is then the length of
    the run plus a count that differs between the two.
    """
    at = run_at(operands[0])
    if at is None:
        return None
    run = operands[0][at]
    assert isinstance(run, Run)
    for s in operands[1:]:
        where = run_at(s)
        if where is None or not same_run(cast(Run, s[where]), run):
            return None
    return run if len({len(s) for s in operands}) > 1 else None


def _concatenate_runs(operands: list[Shape], axis: int | None) -> Outcome[Shape]:
    """`concatenate` of shapes with a run of axes."""
    listing = " ".join(fmt_shape(s) for s in operands)
    if axis is None:
        return Unknown(f"concatenate with no axis: the number of elements of a run is not a size yet: {listing}")
    run = _rank_apart(operands)
    if run is not None:
        return _ranks_apart(operands, axis, listing, run)
    at = _lined_up(operands)
    if at is None:
        apart = _rank_never_first(operands, axis, listing)
        if apart is not None:
            return apart
        return Unknown(f"concatenate: the shapes do not hold one run at the same axes: {listing}")
    first = operands[0]
    fixed = settle(_index(axis), first, at)
    if fixed is None:
        return in_run("concatenate", axis, first)
    parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = []
    columns: list[tuple[int, list[Dim]]] = []
    for i, entry in enumerate(first):
        if i == at:
            parts.append(entry)
            continue
        column = [cast(Dim, s[i]) for s in operands]
        if i == fixed:
            parts.append(_sum(column))
            continue
        where = i if i < at else i - len(first)
        refusal = Refusal(
            "join-mismatch",
            f"concatenate: shapes {listing} differ at axis {where}, which is not the axis joined",
            axis=where,
        )
        parts.append(meet(column, refusal, f"sizes at axis {where}"))
        columns.append((where, column))
    never = _never_all(parts, columns)
    if never is not None:
        return _join_never(listing, *never)
    return assemble(parts)


def _ranks_apart(operands: list[Shape], axis: int, listing: str, run: Run) -> Outcome[Shape]:
    """`concatenate` of shapes that hold one run beside different numbers of other axes: their ranks always differ.

    The ranks are compared once the first array is read: NumPy looks at
    it for no axes and brings the axis into range for it, and torch looks
    at every array for no axes first. A shape that is its run alone has no
    axes where the run is empty, and an axis may be in range for the first
    array only once its run is long enough, so the ranks are refused at
    every length only where neither can happen. Otherwise NumPy raises
    another refusal while the run is short, and the answer is `Unknown`,
    likely the refusal of long runs. The arrays before the first of
    another rank are compared first, as they are without a run.
    """
    ranks = refused(
        "join-rank",
        f"concatenate: the arrays have different numbers of dimensions at every length of {fmt(run)}: {listing}",
    )
    first = operands[0]
    other = next(k for k, s in enumerate(operands) if len(s) != len(first))
    answer: Outcome[Shape] = ranks
    if other > 1:
        before = _concatenate_runs(operands[:other], axis)
        sizes = first_doubt(
            before, lambda i: f"concatenate: shapes {listing} differ at axis {i}, which is not the axis joined"
        )
        answer = checked_first(before, ranks, sizes)
    looked_at = operands if LIBRARY.get().joins.scalars_first else operands[:1]
    scalar = next((s for s in looked_at if min_rank(s) == 0), None)
    least = min_rank(first)
    if scalar is not None:
        reason = f"concatenate: {fmt_shape(scalar)} has no axes where its run is empty"
    elif not -least <= _index(axis) < least:
        reason = f"concatenate: axis {axis} is out of range for {fmt_shape(first)} while its run is short"
    else:
        return answer
    likely = answer.likely if isinstance(answer, Unknown) else answer
    return Unknown(f"{reason}, and the ranks of {listing} differ at every length of {fmt(run)}", likely)


def _rank_never_first(operands: Sequence[Shape], axis: int, listing: str) -> Refused | None:
    """`concatenate`'s refusal where the first shape has no run and a later one never has its rank.

    NumPy brings the axis into range for the first array, then compares
    each other array with it in turn, its rank and then its sizes. A shape
    with a run whose fewest axes are more than the first's has another rank
    at every length of the run. Where every array before it has no run,
    the refusal is the one those arrays give, or the ranks'. None where
    the first shape holds a run, or an array with a run comes first.
    """
    first = operands[0]
    if run_at(first) is not None:
        return None
    rank = len(first)
    fixed = _normalize_axis(axis, rank)
    if isinstance(fixed, Refused):
        return fixed
    for k, s in enumerate(operands):
        if run_at(s) is None and len(s) == rank:
            continue
        if run_at(s) is not None and min_rank(s) <= rank:
            return None
        before = _joined(cast("list[Sizes]", operands[:k]), fixed, listing)
        if isinstance(before, Refused):
            return before
        return refused("join-rank", f"concatenate: the arrays have different numbers of dimensions: {listing}")
    return None


def _never_one_shape(a: Shape, b: Shape) -> bool:
    """Whether two shapes, one with a run and one without, differ at every length of the run.

    The shape without a run has fewer axes than the other can have, or a
    size before the run or after it never equals the size it stands
    against.
    """
    if run_at(a) is None:
        a, b = b, a
    at = run_at(a)
    if at is None or run_at(b) is not None:
        return False
    if len(b) < min_rank(a):
        return True
    head, tail = cast("Sizes", a[:at]), cast("Sizes", a[at + 1:])
    pairs = [*zip(head, b[:len(head)], strict=True), *zip(tail, b[len(b) - len(tail):], strict=True)]
    return any(unequal(x, cast(Dim, y)) for x, y in pairs)


_MOST_DOUBTFUL = 3
"""The most operands that may have shape `(0,)` whose readings `_dropping` compares."""


def _dropping(every: list[Shape], axis: int) -> Outcome[Shape]:
    """`concatenate` under a library that leaves out each operand of shape `(0,)`.

    An operand that may have that shape is read both ways. Where the
    answer that joins it, with its size 0, is the answer that leaves it
    out, the answer that joins it holds whatever its size; otherwise, or
    past `_MOST_DOUBTFUL` such operands, the answer is `Unknown`, most
    likely the one that joins them, since a named size is seldom 0. An
    answer that is itself `Unknown` agrees with none.
    """
    known = ACTIVE.get()
    marks = [_empty_1d(s, known) for s in every]
    doubtful = [i for i, mark in enumerate(marks) if mark is not True and mark is not False]

    def reading(empty: Collection[int], joined: bool) -> Outcome[Shape]:
        """The answer where the operands `empty` have shape `(0,)`, joined as they are or left out."""
        kept: list[Shape] = []
        for i, s in enumerate(every):
            if marks[i] is True:
                continue
            if i in empty:
                if joined:
                    kept.append((0,))
                continue
            kept.append(s)
        return _concatenate(kept, axis) if kept else Known((0,))

    answer = reading((), True)
    if not doubtful:
        return answer
    listing = " ".join(fmt_shape(every[i]) for i in doubtful)
    reason = f"concatenate: {listing} may have shape (0,), and an operand of that shape is left out"
    likely = answer if isinstance(answer, (Known, Refused)) else answer.likely
    if len(doubtful) > _MOST_DOUBTFUL:
        return Unknown(reason, likely)
    empties = [empty for r in range(1, len(doubtful) + 1) for empty in combinations(doubtful, r)]
    if all(_agree(reading(empty, True), reading(empty, False)) for empty in empties):
        return answer
    unknown = Unknown(reason, likely)
    mark = marks[doubtful[0]]
    left_out = reading(doubtful, False)
    if len(doubtful) == 1 and isinstance(mark, Condition) and _settled(likely) and _settled(left_out):
        then, otherwise = cast("Known[Sizes] | Refused", left_out), cast("Known[Sizes] | Refused", likely)
        return with_cases(unknown, [partial(either, mark, then, otherwise)])
    return unknown


def _empty_1d(shape: Shape, known: Facts | None) -> Condition | bool | None:
    """Whether a shape is `(0,)`: True or False when the facts settle it, else the condition.

    None for a shape with a run, which is `(0,)` only at some lengths, or with `ANY`.
    """
    if run_at(shape) is None:
        return len(shape) == 1 and _is_zero(cast(Dim, shape[0]), known)
    if min_rank(shape) > 1 or any(not isinstance(d, Run) and _is_zero(d, known) is False for d in shape):
        return False
    return None


def _is_zero(size: Dim, known: Facts | None) -> Condition | bool | None:
    """Whether a size is 0: True or False when the facts settle it, else the condition, or None for `ANY`."""
    if isinstance(size, int):
        return size == 0
    if isinstance(size, AnyDim):
        return None
    zero = compare(size, "==", 0)
    verdict = zero.under(known) if known is not None else True if zero == TRUE else False if zero == FALSE else None
    return zero if verdict is None else verdict


def _settled(answer: Outcome[Shape] | None) -> bool:
    """Whether an answer can be a case: refused, or a shape of sizes."""
    return isinstance(answer, Refused) or isinstance(answer, Known) and run_at(answer.value) is None


def _agree(one: Outcome[Shape], other: Outcome[Shape]) -> bool:
    """Whether two answers are one: the same shape, or both refused for one reason, as an axis out of range."""
    if isinstance(one, Known) and isinstance(other, Known):
        return one.value == other.value
    return isinstance(one, Refused) and isinstance(other, Refused) and one.refusal.kind == other.refusal.kind


def _always_in_range(shape: Shape, axis: int) -> bool:
    """Whether a new axis at `axis` is in range for a shape with a run, whatever the run's length.

    It is for every length when it is for the fewest axes the shape can have.
    """
    fewest = min_rank(shape) + 1
    return -fewest <= _index(axis) < fewest


def _stack_runs(operands: list[Shape], axis: int) -> Outcome[Shape]:
    """`stack` of shapes with a run of axes."""
    listing = " ".join(fmt_shape(s) for s in operands)
    run = _rank_apart(operands)
    if run is not None:
        return refused(
            "stack-mismatch",
            f"stack: all arrays must have one shape; these differ in rank at every length of {fmt(run)}: {listing}",
        )
    at = _lined_up(operands)
    if at is None:
        if any(_never_one_shape(a, b) for a, b in combinations(operands, 2)):
            # NumPy refuses shapes that differ before it looks at the axis: these differ at every length.
            return refused("stack-mismatch", f"stack: all arrays must have one shape at every length of a run: "
                           f"{listing}")
        return Unknown(f"stack: the shapes do not hold one run at the same axes: {listing}")
    first = operands[0]
    parts: list[Dim | Run | Outcome[Dim] | Outcome[Shape]] = []
    columns: list[tuple[int, list[Dim]]] = []
    for i, entry in enumerate(first):
        if i == at:
            parts.append(entry)
            continue
        where = i if i < at else i - len(first)
        column = [cast(Dim, s[i]) for s in operands]
        parts.append(meet(
            column,
            Refusal("stack-mismatch", f"stack: all arrays must have one shape: {listing}", axis=where),
            f"sizes at axis {where}",
        ))
        columns.append((where, column))
    # NumPy compares the shapes before it looks at the axis.
    for part in parts:
        if isinstance(part, Refused):
            return part
    never = _never_all(parts, columns)
    if never is not None:
        return _stack_never(listing, *never)
    placed = place(parts, at, [(_index(axis), len(operands))])
    if placed is None:
        return Unknown(f"stack: axis {axis} of the result falls in the run of {fmt_shape(first)}, or past it")
    return assemble(placed)


_concatenate_rule = ungated(concatenate)
"""`concatenate`, called from the stacks, whose arguments the gate has read."""
