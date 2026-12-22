"""Putting per-axis answers together into the answer for a whole shape."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from math import isqrt
from typing import Any, Literal, cast

from . import forms
from ._cases import split
from ._context import ACTIVE
from .cases import Case, Condition, Split, all_of, any_of, compare, negate
from .dims import (
    ANY,
    AnyDim,
    Dim,
    Run,
    Shape,
    Sizes,
    at_least,
    at_most,
    can_be,
    equal,
    fmt,
    fmt_shape,
    normalize,
    prod,
    sub,
    substitute,
    unequal,
)
from .facts import Facts
from .forms import PolyForm
from .outcome import Doubt, Known, Outcome, Refusal, Refused, Unknown


def assemble(parts: Sequence[Dim | Run | Outcome[Dim] | Outcome[Shape]]) -> Outcome[Shape]:
    """Join sizes and answers, in order, into one answer for the shape.

    A plain size, or a run, stands for itself. An answer about one size gives one
    axis, an answer about a shape gives its axes. One refusal refuses the
    whole; one doubt makes the whole an `Unknown`, whose likely reading
    joins the likely readings of its parts when each has one.

    Args:
        parts: The sizes and answers, in axis order.

    Returns:
        The answer for the shape.
    """
    dims: list[Dim | Run] = []
    reasons: list[str] = []
    likely_refusal: Refused | None = None
    no_likely = False
    doubts: list[Doubt] = []
    # The result with a Doubt at each undecided axis; None once a part
    # is unknown for a reason that names no axis.
    partial: list[Any] | None = []
    for part in parts:
        if isinstance(part, Refused):
            return part
        if isinstance(part, Unknown):
            reasons.append(part.reason)
            doubts.extend(part.doubts)
            if part.partial is None:
                partial = None
            elif partial is not None:
                partial.extend(part.partial)
            if isinstance(part.likely, Refused):
                likely_refusal = likely_refusal or part.likely
            elif part.likely is None:
                no_likely = True
            else:
                _extend(dims, part.likely.value)
        elif isinstance(part, Known):
            _extend(dims, part.value)
            if partial is not None:
                _extend(partial, part.value)
        else:
            dims.append(part)
            if partial is not None:
                partial.append(part)
    if not reasons:
        return Known(tuple(dims))
    reason = "; ".join(dict.fromkeys(reasons))
    shown = None if partial is None else tuple(partial)
    if likely_refusal is not None:
        return Unknown(reason, likely_refusal, tuple(doubts), shown)
    if no_likely:
        return Unknown(reason, None, tuple(doubts), shown)
    return Unknown(reason, Known(tuple(dims)), tuple(doubts), shown)


def checked_first(check: Outcome[Shape], answer: Outcome[Shape], apart: Refused | None) -> Outcome[Shape]:
    """`answer`, after a check of sizes that NumPy makes before it and that may refuse.

    A refusal of the check comes first. Where the check may refuse and
    `answer` refuses at every assignment, which refusal NumPy raises
    depends on the sizes: the answer is `Unknown`, likely the check's
    refusal, `apart`, which NumPy raises wherever the sizes in doubt
    differ, at every value but one. Otherwise the two are assembled, the
    check's axes, if any, first; where `answer` is likely refused, so is
    the call, and its likely reading is `apart` all the same.

    Args:
        check: The check NumPy makes first.
        answer: What follows where the check passes.
        apart: The check's refusal where the sizes in doubt differ; None
            where there is none to name, and `answer` is the likely one.

    Returns:
        The answer.
    """
    if isinstance(check, Refused) or not isinstance(answer, Refused) or not isinstance(check, Unknown):
        both = assemble([check, answer])
        if (
            isinstance(both, Unknown) and isinstance(check, Unknown) and isinstance(answer, Unknown)
            and isinstance(answer.likely, Refused) and not isinstance(check.likely, Refused) and apart is not None
        ):
            # The call is likely refused for the later check, and NumPy makes the check first, which refuses
            # wherever its sizes differ.
            return Unknown(both.reason, apart, both.doubts, both.partial)
        return both
    likely = check.likely if isinstance(check.likely, Refused) else apart or answer
    return Unknown(f"{check.reason}, and where that holds: {answer.refusal.message}", likely)


def first_doubt(answer: Outcome[Any], message: Callable[[int | None], str]) -> Refused | None:
    """The refusal of the first place `answer` is in doubt, where its sizes differ.

    For `checked_first`. `message` writes its message from the axis of
    the place. None where `answer` names no place in doubt.
    """
    if not isinstance(answer, Unknown) or not answer.doubts:
        return None
    doubt = answer.doubts[0]
    return Refused(Refusal(doubt.kind, message(doubt.axis), axis=doubt.axis, sizes=doubt.sizes[:2]))


def _extend(dims: list[Any], value: object) -> None:
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        dims.extend(value)
    else:
        dims.append(value)


def check_only(answer: Outcome[Dim]) -> Outcome[Shape]:
    """Keep an answer's verdict and drop its size.

    For a check whose size does not appear in the result, such as the
    inner sizes of a matrix product.

    Args:
        answer: The answer about one size.

    Returns:
        The same verdict about the empty shape.
    """
    if isinstance(answer, Refused):
        return answer
    if isinstance(answer, Known):
        return Known(())
    likely = answer.likely
    if isinstance(likely, Known):
        return Unknown(answer.reason, Known(()), answer.doubts, ())
    return Unknown(answer.reason, likely, answer.doubts, ())


def _doubtful(
    reason: str, likely: Known[Dim] | Refused | None, refusal: Refusal, sizes: Sequence[Dim]
) -> Unknown[Dim]:
    """An undecided size, with the one doubt it stands for in its place."""
    doubt = Doubt(refusal.kind, tuple(sizes), refusal.axis, likely)
    return Unknown(reason, likely, (doubt,), (doubt,))


def between(refusal: Refusal, a: Dim, b: Dim) -> Refused:
    """The refusal, naming the two sizes that never fit."""
    return Refused(replace(refusal, sizes=(a, b)))


def meet(dims: Sequence[Dim], refusal: Refusal, what: str) -> Outcome[Dim]:
    """The one size several sizes must all equal.

    Args:
        dims: The sizes that must agree, at least one.
        refusal: The refusal to answer with when two of them never agree.
        what: What the sizes are, for the reason of an `Unknown`.

    Returns:
        `Known` when they are provably one size, `Refused` when two of
        them provably differ, else `Unknown`. The likely size is the
        integer among them, else the one formula, else `ANY`; with two
        different formulas there is none. Where two of them are equal
        only when a name is 0 or 1, `0` and `n`, the likely reading is
        the refusal.
    """
    distinct = _distinct(dims)
    if len(distinct) == 1:
        return Known(distinct[0])
    for i, a in enumerate(distinct):
        for b in distinct[i + 1:]:
            if unequal(a, b):
                return between(refusal, a, b)
    reason = f"{what} must be equal: {_listing(distinct)}"
    apart = _apart_when_large(distinct)
    if apart is not None:
        # Equal only where a name is 0 or 1, `0` and `n`: the likely reading is the refusal.
        return _doubtful(reason, between(refusal, *apart), refusal, distinct)
    return _doubtful(reason, _likely_one(distinct), refusal, distinct)


def stretch(dims: Sequence[Dim], refusal: Refusal, what: str) -> Outcome[Dim]:
    """The size several sizes broadcast to.

    NumPy's rule for one axis: the sizes that are not 1 must all be equal,
    and that size is the result; all 1 gives 1. Under the facts of the
    rule a size they fix to 1 is a 1, and a size they leave only 1 or the
    value they fix another size to fits that size.

    Args:
        dims: The sizes of one axis across the operands, at least one.
        refusal: The refusal to answer with when they never broadcast.
        what: What the sizes are, for the reason of an `Unknown`.

    Returns:
        `Known` when the result is the same for every assignment,
        `Refused` when no assignment broadcasts, else `Unknown`: likely
        the refusal where two sizes are never equal, or fit only where a
        name is 0 or 1.
    """
    facts = ACTIVE.get()
    if facts is not None and facts._fixed:
        rest = [d for d in dims if not is_one(d)]
    else:
        rest = [d for d in dims if not (isinstance(d, int) and d == 1)]
    if not rest:
        return Known(1)
    distinct = _distinct(rest)
    if len(distinct) == 1:
        return Known(distinct[0])
    fitting = None if facts is None else _one_or_pinned(distinct, facts)
    if fitting is not None:
        return Known(fitting)
    never: tuple[Dim, Dim] | None = None
    for i, a in enumerate(distinct):
        for b in distinct[i + 1:]:
            if not unequal(a, b):
                continue
            never = never or (a, b)
            # Two sizes that are never equal broadcast only when one is 1.
            if not can_be(a, 1) and not can_be(b, 1):
                return between(refusal, a, b)
    if never is None:
        # Sizes that fit only where a name is 0 or 1, `0` and `n`: the likely reading is the refusal.
        never = _apart_when_large(distinct, ones=True)
    reason = f"{what} must be equal or 1: {_listing(distinct)}"
    if never is not None:
        return _doubtful(reason, between(refusal, *never), refusal, distinct)
    return _doubtful(reason, _likely_one(distinct), refusal, distinct)


def is_one(size: object) -> bool:
    """Whether a size is 1: the integer, or a size the facts of the rule pin to 1.

    With `n == 1` a size `n` stretches as a 1 does, wherever it stands.
    """
    if isinstance(size, int):
        return size == 1
    if not isinstance(size, PolyForm):
        return False
    facts = ACTIVE.get()
    return facts is not None and _pinned(size, facts) == 1


def fits_pinned(size: Dim, fixed: Dim) -> bool:
    """Whether the facts of the rule leave a size only 1 or the one value they fix `fixed` to.

    With `n == 0` and `m <= 1`, `m` is 0 or 1: it stretches to `n` at
    every assignment, though it is neither `n` nor 1.
    """
    facts = ACTIVE.get()
    if facts is None or isinstance(size, AnyDim) or isinstance(fixed, AnyDim):
        return False
    value = _pinned(fixed, facts)
    return value is not None and _only_one_or(size, value, facts)


def _pinned(size: Dim, facts: Facts) -> int | None:
    """The one value the facts leave a size, when they fix each of its names to an integer; else None.

    A name the facts leave one value is fixed to it, so this misses only a
    formula whose names each have several values, such as `n // 2` with `2
    <= n <= 3`; it asks for no bounds, which cost more than many a rule.
    """
    if isinstance(size, int):
        return size
    if not facts._fixed or not isinstance(size, PolyForm):
        return None
    value = facts.simplify(size)
    return value if isinstance(value, int) else None


def _one_or(bounds: tuple[int | None, int | None], value: int) -> bool:
    """Whether every integer within the bounds is 1 or `value`."""
    low, high = bounds
    return low is not None and high is not None and high - low <= 1 and {low, high} <= {1, value}


def _one_or_pinned(distinct: Sequence[Dim], facts: Facts) -> Dim | None:
    """The size each other one is 1 or equal to, at every assignment the facts allow, when the bounds show it.

    The facts pin that size to one value `c`, and leave each other size
    only 1 or `c`: `n == 0` with `m <= 1`, or `2` with `1 <= m <= 2`.
    """
    pinned = [(d, value) for d in distinct if (value := _pinned(d, facts)) is not None]
    if len(pinned) != 1:
        return None
    size, value = pinned[0]
    if all(d is size or _only_one_or(d, value, facts) for d in distinct):
        return size
    return None


def _only_one_or(size: Dim, value: int, facts: Facts) -> bool:
    """Whether the facts leave a size only 1 or `value`, from its bounds where each of its names has a greatest size."""
    if isinstance(size, int):
        return size in (1, value)
    if isinstance(size, AnyDim) or any(name not in facts._high for name in forms.names(size)):
        return False
    return _one_or(facts.bounds(size), value)


def stretch_split(dims: Sequence[Dim], refusal: Refusal, *, keep: bool = True) -> Split | Known[Sizes] | Refused | None:
    """The cases of one axis of a broadcast, where `stretch` answers `Unknown`.

    With an integer `c` other than 1 among the sizes, the axis is `c` when
    every other size is `c` or 1. Otherwise the result is the first size
    that is not 1, when every later size is 1 or equal to it. With
    `keep=False` the matched size is dropped, for a summed axis of a
    product under a library where a 1 broadcasts.

    Args:
        dims: The sizes of the axis across the operands.
        refusal: The refusal for sizes that do not broadcast.
        keep: Whether the broadcast size appears in the result.

    Returns:
        The cases of the axis, or None when a size is `ANY`.
    """
    rest = list(dict.fromkeys(d for d in dims if not (isinstance(d, int) and d == 1)))
    if any(isinstance(d, AnyDim) for d in rest):
        return None
    if not rest:
        return Known((1,)) if keep else Known(())
    refusal = replace(refusal, sizes=tuple(rest))
    ints = [d for d in rest if isinstance(d, int)]
    if ints:
        fits = all_of(*(any_of(compare(d, "==", ints[0]), compare(d, "==", 1)) for d in rest))
        then = Known((ints[0],)) if keep else Known(())
        return split([Case(fits, then), Case(negate(fits), Refused(refusal))])
    cases: list[Case[Sizes]] = []
    refusals: list[Condition] = []
    for i, d in enumerate(rest):
        before = [compare(e, "==", 1) for e in rest[:i]]
        after = rest[i + 1:]
        if not after:
            # Every size before it is 1: this one is the result, 1 or not.
            cases.append(Case(all_of(*before), Known((d,)) if keep else Known(())))
            break
        first = [*before, compare(d, "!=", 1)]
        fits_after = [any_of(compare(e, "==", 1), compare(e, "==", d)) for e in after]
        cases.append(Case(all_of(*first, *fits_after), Known((d,)) if keep else Known(())))
        refusals.append(all_of(*first, any_of(*(negate(fit) for fit in fits_after))))
    if not keep:
        bad = any_of(*refusals)
        return split([Case(negate(bad), Known(())), Case(bad, Refused(refusal))])
    cases.append(Case(any_of(*refusals), Refused(refusal)))
    return split(cases)


def meet_split(dims: Sequence[Dim], refusal: Refusal, *, keep: bool = True) -> Split | Known[Sizes] | Refused | None:
    """The cases of one axis whose sizes must all be equal, where `meet` answers `Unknown`.

    With an integer `c` among the sizes, every other size must equal `c`,
    and the axis is `c`; otherwise every size must equal the first, and
    that size is the axis. With `keep=False` the matched size is dropped,
    for a summed axis of a product.

    Args:
        dims: The sizes that must agree, at least one.
        refusal: The refusal when two of them differ.
        keep: Whether the matched size appears in the result.

    Returns:
        The cases of the axis, or None when a size is `ANY`.
    """
    rest = list(dict.fromkeys(dims))
    if any(isinstance(d, AnyDim) for d in rest):
        return None
    ints = [d for d in rest if isinstance(d, int)]
    chosen = ints[0] if ints else rest[0]
    then = Known((chosen,)) if keep else Known(())
    if len(rest) == 1:
        return then
    refusal = replace(refusal, sizes=tuple(rest))
    fits = all_of(*(compare(chosen, "==", d) for d in rest if d != chosen))
    return split([Case(fits, then), Case(negate(fits), Refused(refusal))])


def stretch_to_split(have: Dim, want: Dim, refusal: Refusal) -> Split | Known[Sizes] | Refused | None:
    """The cases of one axis of `broadcast_to`, where `_stretch_to` answers `Unknown`.

    Only the array's size stretches: the axis is `want` when `have` is
    `want` or 1, and refused otherwise.

    Args:
        have: The array's size at the axis.
        want: The target's size at the axis.
        refusal: The refusal when the array's size does not stretch.

    Returns:
        The cases of the axis, or None when either size is `ANY`.
    """
    if isinstance(have, AnyDim) or isinstance(want, AnyDim):
        return None
    fits = any_of(compare(have, "==", want), compare(have, "==", 1))
    return split([Case(fits, Known((want,))), Case(negate(fits), Refused(refusal))])


def nonempty_split(
    dims: Sequence[Dim], full: Known[Sizes] | Refused, empty: Known[Sizes] | Refused
) -> Split | Known[Sizes] | Refused | None:
    """The cases of a check that every size of `dims` is at least 1.

    Args:
        dims: The sizes that must all be non-zero for `full` to hold.
        full: The answer where every size is at least 1.
        empty: The answer where some size is 0.

    Returns:
        The cases, or None when a size in `dims` is `ANY`.
    """
    if any(isinstance(d, AnyDim) for d in dims):
        return None
    fits = all_of(*(compare(d, ">=", 1) for d in dims))
    return split([Case(fits, full), Case(negate(fits), empty)])


def _distinct(dims: Sequence[Dim]) -> list[Dim]:
    out: list[Dim] = []
    for d in dims:
        for i, seen in enumerate(out):
            if equal(d, seen):
                if d != seen:
                    out[i] = _plainer(seen, d)
                break
        else:
            out.append(d)
    return out


def _plainer(a: Dim, b: Dim) -> Dim:
    """Of two sizes the facts prove equal, the one written without a name they fix.

    With `n == 1`, `n*m` and `m` are one size, and the answer says `m`.
    When both hold such a name the first stays: the answer is written in
    the sizes given, never in a name none of them has.
    """
    facts = ACTIVE.get()
    if facts is None or facts.simplify(a) == a or facts.simplify(b) != b:
        return a
    return b


def _under_facts(*sizes: Dim) -> tuple[Dim, ...] | None:
    """The sizes as the likely reading takes them under the facts of the rule, or None where it cannot.

    A name the facts fix is written as its value. The likely reading takes
    no name to be 0 or 1, so a name the facts hold below 2 cannot be read
    so, and the sizes prove nothing: None.
    """
    facts = ACTIVE.get()
    if facts is None:
        return sizes
    sizes = tuple(facts.simplify(size) for size in sizes)
    for size in sizes:
        for name in forms.names(size):
            high = facts.high(forms.atom(name))
            if high is not None and high < 2:
                return None
    return sizes


def apart_when_large(a: Dim, b: Dim) -> bool:
    """Whether two sizes differ wherever no name is 0 or 1, at every assignment the facts of the rule allow.

    The likely reading of an `Unknown` takes no name to be 0 or 1, so a
    check that holds only where one is, `n` against 0 or `n*n` against
    `n`, is likely refused. Each name is read as 2 more than a name that
    may be 0, and the two sizes must then differ at every assignment.
    """
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return False
    read = _under_facts(a, b)
    if read is None:
        return False
    a, b = read
    if isinstance(a, int) and isinstance(b, int):
        return a != b
    if forms.provably_ne(large(a), large(b)):
        return True
    if isinstance(a, int):
        a, b = b, a
    # A product of names against an integer it is no product of: `n*m` is never 7 where neither is 1.
    return isinstance(b, int) and isinstance(a, PolyForm) and _never_a_product(a, b)


def below_when_large(size: Dim, bound: int) -> bool:
    """Whether a size is below `bound` wherever no name is 0 or 1, at every assignment the facts of the rule allow.

    An axis of size `2 - m` is empty wherever it is a size and `m` is
    neither 0 nor 1, at `m = 2`: a check that it holds an element is
    likely refused, as `squeeze` of it is.
    """
    if isinstance(size, AnyDim):
        return False
    read = _under_facts(size)
    if read is None:
        return False
    (size,) = read
    if isinstance(size, PolyForm) and all(c > 0 for m, c in size.terms if m):
        # Every term grows with its names, shifted or not, as `n` and `n*m` do: no bound above.
        return False
    shifted = large(size)
    if isinstance(shifted, int):
        return shifted < bound
    high = forms.upper_bound(shifted) if isinstance(shifted, PolyForm) else None
    return high is not None and high < bound


def at_least_when_large(size: Dim, bound: int) -> bool:
    """Whether a size is at least `bound` wherever no name is 0 or 1, at every assignment the facts of the rule allow.

    `k` is at least 2 there, and `k - 2` and `k//3` at least 0; `2 - k`
    is at most 0. `size` may be a difference of sizes.
    """
    if isinstance(size, AnyDim):
        return False
    read = _under_facts(size)
    if read is None:
        return False
    shifted = large(read[0])
    if isinstance(shifted, int):
        return shifted >= bound
    low = forms.lower_bound(shifted) if isinstance(shifted, PolyForm) else None
    return low is not None and low >= bound


def guarded(
    shape: Sequence[Dim | Run],
    refusal: Outcome[Shape],
    answer: Outcome[Shape],
    reason: str | Callable[[str], str],
    refused_when: Literal["empty", "nonempty"] = "empty",
) -> Outcome[Shape]:
    """A check that refuses an empty array of `shape`, or, with `refused_when="nonempty"`, one with an element.

    A reduction with no identity is refused where its axes hold no
    element; a negative count of `repeat` is refused unless its axis is
    empty. The facts of the rule decide it where they prove the array
    empty or not, and otherwise the answer is `doubted_empty`'s.

    Args:
        shape: The shape of the array, runs and all.
        refusal: The answer where the check fails, a `Refused` or an
            `Unknown` whose likely reading is the refusal.
        answer: The answer where it passes.
        reason: The reason of an `Unknown`, or a function that makes it
            from the sizes that may be 0.
        refused_when: Whether the check fails for an empty array or for
            one with an element.

    Returns:
        The answer, the refusal, or an `Unknown` between them.
    """
    sizes = [d for d in shape if not isinstance(d, Run)]
    empty, full = (refusal, answer) if refused_when == "empty" else (answer, refusal)
    if len(sizes) == len(shape) and all(at_least(d, 1) for d in sizes):
        return full
    if at_most(prod(sizes), 0):
        return empty
    return doubted_empty(shape, refusal, answer, reason, refused_when)


def doubted_empty(
    shape: Sequence[Dim | Run],
    refusal: Outcome[Shape],
    answer: Outcome[Shape],
    reason: str | Callable[[str], str],
    refused_when: Literal["empty", "nonempty"] = "empty",
) -> Unknown[Shape]:
    """The `Unknown` of `guarded`, where the facts prove the array neither empty nor holding an element.

    The likely reading takes the array to be empty where one of its sizes
    is below 1 wherever no name is 0 or 1, as `2 - m` is, and to hold an
    element otherwise, as `n` and a run do. Where that reading is an empty
    array that the check refuses, it is the refusal only in place of a
    `Known`: another refusal the answer is likely to be stays. A `reason`
    that is a function is given the sizes that may be 0, `the sizes of
    *B` for a run. The arguments are `guarded`'s.
    """
    sizes = [d for d in shape if not isinstance(d, Run)]
    empty, full = (refusal, answer) if refused_when == "empty" else (answer, refusal)
    likely = full.likely if isinstance(full, Unknown) else full
    if any(below_when_large(d, 1) for d in sizes):
        # Empty wherever no name is 0 or 1, as an axis of `2 - m` is.
        held = empty.likely if isinstance(empty, Unknown) else empty
        if refused_when == "nonempty" or isinstance(likely, Known):
            likely = held
    if isinstance(reason, str):
        return Unknown(reason, likely)
    listing = ", ".join(
        f"the sizes of {fmt(d)}" if isinstance(d, Run) else fmt(d)
        for d in shape
        if isinstance(d, Run) or not at_least(d, 1)
    )
    return Unknown(reason(listing), likely)


_MOST_FACTORED = 1 << 20
"""The largest integer `_never_a_product` factors: past it, a product of names proves nothing."""


def _never_a_product(form: PolyForm, value: int) -> bool:
    """Whether `c * x*y*...` is never `value` where each name `x`, `y`, ... is 2 or more: `n*m` is never 7."""
    if len(form.terms) != 1:
        return False
    ((mono, c),) = form.terms
    if not mono or c <= 0 or not all(isinstance(a, str) for a in mono):
        return False
    if value % c != 0:
        return True
    left = value // c
    if left > _MOST_FACTORED:
        return False
    powers = [mono.count(a) for a in sorted(set(mono), key=str)]
    divisors = [d for d in range(2, isqrt(left) + 1) if left % d == 0] if left > 0 else []
    divisors = sorted({*divisors, *(left // d for d in divisors), *([left] if left >= 2 else [])})
    return not _factors(left, powers, divisors)


def _factors(value: int, powers: Sequence[int], divisors: Sequence[int]) -> bool:
    """Whether `value` is `y1**p1 * y2**p2 * ...` for integers `y` of 2 or more, one for each power.

    `divisors` holds every divisor of the first value asked, past 1.
    """
    if not powers:
        return value == 1
    first, rest = powers[0], powers[1:]
    for d in divisors:
        if d > value:
            break
        if value % d == 0 and forms.is_power(d, first) and _factors(value // d, rest, divisors):
            return True
    return False


def large(size: Dim) -> Dim:
    """A size with each name written as 2 more than itself: the size where no name is 0 or 1, over names from 0 up.

    `ANY` past `forms.MAX_TERMS` terms, as a product of 7 names is: it is
    not written out, which would take a time that doubles with each name.
    """
    if not isinstance(size, PolyForm):
        return size
    shifted = forms.shifted(size, dict.fromkeys(forms.names(size), 2))
    return ANY if shifted is None else normalize(shifted)


def _apart_when_large(distinct: Sequence[Dim], ones: bool = False) -> tuple[Dim, Dim] | None:
    """Two of the sizes that differ wherever no name is 0 or 1, with `ones` each of them not 1 there either."""
    for i, a in enumerate(distinct):
        if ones and not apart_when_large(a, 1):
            continue
        for b in distinct[i + 1:]:
            if (not ones or apart_when_large(b, 1)) and apart_when_large(a, b):
                return a, b
    return None


def _likely_one(distinct: Sequence[Dim]) -> Known[Dim] | None:
    ints = [d for d in distinct if isinstance(d, int)]
    if ints:
        return Known(ints[0])
    named = [d for d in distinct if not isinstance(d, AnyDim)]
    if len(named) == 1:
        return Known(named[0])
    if not named:
        return Known(ANY)
    return None


def _listing(dims: Sequence[Dim]) -> str:
    return " and ".join(fmt(d) for d in dims)


def forced(
    equations: Sequence[tuple[int, int, Dim, Dim]], sizes: Sequence[Dim] = (), *, linear: bool = True
) -> dict[str, int] | None:
    """The values the equations force, and so on until no more are found.

    An equation forces a value where its two sides differ by a multiple of
    one name: `n + 1` against 2 makes `n` 1, and `2*n` against `m`, once
    `m` is 4, makes `n` 2.

    Args:
        equations: The pairs of sizes that must be equal, each after two
            labels, such as the axes it is at, which are not read.
        sizes: Other sizes that must not be negative, as no shape has one.
        linear: Whether a formula forces a value, or only a name alone
            against an integer.

    Returns:
        The values, or None when they make a size negative: the equations
        are then left alone.
    """
    values: dict[str, int] = {}
    grown = True
    while grown:
        grown = False
        for _, _, a, b in equations:
            try:
                found = solved(substitute(a, values), substitute(b, values), linear)
            except ValueError:
                return None
            if found is not None:
                values[found[0]] = found[1]
                grown = True
    try:
        for size in [*sizes, *(d for _, _, a, b in equations for d in (a, b))]:
            substitute(size, values)
    except ValueError:
        return None
    return values


def solved(a: Dim, b: Dim, linear: bool = True) -> tuple[str, int] | None:
    """The one name and its value that make two sizes equal, where they differ by a multiple of that name.

    None for any other difference, and where no size makes them equal:
    a value that is negative or not a whole number. Unless `linear`, only
    a name alone against an integer.
    """
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return None
    if not linear and not any(isinstance(x, int) and forms.as_name(y) is not None for x, y in ((a, b), (b, a))):
        return None
    found = forms.as_linear(sub(a, b))
    if found is None:
        return None
    name, coefficient, constant = found
    if constant % coefficient or -constant // coefficient < 0:
        return None
    return name, -constant // coefficient


def joint_unsat(
    constraints: Sequence[tuple[str, Dim, Dim]],
    *,
    sizes: Sequence[Dim] = (),
    facts: Facts | None = None,
    assume_large: bool = False,
) -> bool:
    """Whether `constraints` have no non-negative integer solution under `facts`.

    Skips Z3 when no variable is shared across constraints (and `facts`
    has no coupled names).
    """
    if not constraints:
        return False
    size_tuple = tuple(s for s in sizes if not isinstance(s, (int, AnyDim)))
    has_complex = facts is not None and bool(facts._complex_names)
    if len(constraints) < 2 and not has_complex:
        # Allow a single constraint through when a size with negative terms shares a variable with it
        # (for example `n - 5 >= 0` constraining `n == 4`).
        c_vars: set[str] = set()
        for _, a, b in constraints:
            for side in (a, b):
                if isinstance(side, PolyForm):
                    c_vars.update(forms.names(side))
        has_neg_size = any(
            isinstance(s, PolyForm)
            and any(coeff < 0 for _, coeff in s.terms)
            and bool(c_vars & set(forms.names(s)))
            for s in size_tuple
        )
        if not has_neg_size:
            return False
    elif not has_complex:
        seen: set[str] = set()
        shared = False
        for _, a, b in constraints:
            part: set[str] = set()
            for side in (a, b):
                if isinstance(side, PolyForm):
                    part.update(forms.names(side))
            if seen & part:
                shared = True
                break
            seen.update(part)
        if not shared:
            return False
    fixed_low: frozenset[str] = (
        frozenset(name for name, high in facts._high.items() if high < 2)
        if (assume_large and facts is not None and facts._high)
        else frozenset()
    )
    from . import _smt

    return _smt.joint_unsat(
        tuple(constraints),
        sizes=size_tuple,
        stated=facts._stated if facts is not None else (),
        assume_large=assume_large,
        fixed_low_names=fixed_low,
    )


def broadcast_constraints(column: Sequence[Dim], kind: str = "broadcast") -> list[tuple[str, Dim, Dim]]:
    """Pairwise broadcast constraints for the non-`ANY` distinct sizes of one axis."""
    named = [d for d in dict.fromkeys(column) if not isinstance(d, AnyDim)]
    if len(named) < 2:
        return []
    return [(kind, named[i], named[j]) for i in range(len(named)) for j in range(i + 1, len(named))]


AxisConstraints = tuple[int, Sequence[tuple[str, Dim, Dim]]]
"""An axis, and the constraints its sizes put on the names."""


def joint_conflict(
    axes: Sequence[AxisConstraints],
    *,
    sizes: Sequence[Dim] = (),
    facts: Facts | None = None,
    assume_large: bool = False,
) -> tuple[int, ...] | None:
    """The axes whose constraints no sizes fit at once, or None where some may.

    An axis that fails on its own is given alone, the last such axis first.
    Otherwise an axis is given only where the others alone are not known
    to conflict: with `a+b` against 10, `a-b` against 3 and `k` against
    `m`, the first two axes and not the third.
    """
    held = [(axis, constraints) for axis, constraints in axes if constraints]

    def conflict(some: Sequence[AxisConstraints]) -> bool:
        return joint_unsat([c for _, cs in some for c in cs], sizes=sizes, facts=facts, assume_large=assume_large)

    if not conflict(held):
        return None
    for entry in reversed(held):
        if conflict([entry]):
            return (entry[0],)
    for entry in tuple(held):
        others = [other for other in held if other is not entry]
        if others and conflict(others):
            held = others
    return tuple(axis for axis, _ in held)


def at_once(axes: Sequence[int]) -> str:
    """`axes -2 and -1`, for the message of a refusal that no one axis is to blame for."""
    return f"axes {', '.join(str(a) for a in axes[:-1])} and {axes[-1]}"


def batch_constraints(a: Sequence[Dim | Run], b: Sequence[Dim | Run]) -> list[AxisConstraints]:
    """Broadcast constraints over two leading-axis tuples without runs, by axis counted from the end."""
    rank = max(len(a), len(b))
    out: list[AxisConstraints] = []
    for axis in range(rank):
        back = rank - axis
        column = [cast(Dim, s[len(s) - back]) for s in (a, b) if len(s) >= back]
        if len(column) >= 2 and not any(is_one(d) for d in column) and not equal(column[0], column[1]):
            added = broadcast_constraints(column)
            if added:
                out.append((axis - rank, added))
    return out


def batch_refusal(name: str, left: Shape, right: Shape, axes: Sequence[int]) -> Refusal:
    """The refusal of `matmul` or `vecdot` whose leading axes `axes` do not broadcast."""
    shapes = f"{name}: the leading axes of {fmt_shape(left)} and {fmt_shape(right)} do not broadcast"
    if len(axes) == 1:
        return Refusal(f"{name}-batch", shapes, axis=axes[0])
    return Refusal(f"{name}-batch", f"{shapes}: no sizes fit {at_once(axes)} at once")
