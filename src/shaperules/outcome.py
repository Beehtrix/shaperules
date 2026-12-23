"""The three answers a rule can give.

Every rule answers with one of:

- `Known(value)`: the result, for every assignment of the names involved.
- `Refused(refusal)`: NumPy raises, for every assignment.
- `Unknown(reason, likely)`: it depends on sizes the rule was not told.

`Known` and `Refused` are proofs. A caller that must agree with NumPy
exactly acts on those two and treats `Unknown` as "ask NumPy".

`Unknown.likely` is for a caller that wants a best reading all the same, a
type checker for one. It is what holds once the doubt is set aside: the
call is assumed to be valid, and no name is assumed to be 0 or 1 or equal
to another name. It is a `Known`, a `Refused`, or None when there is no
single best reading.

`Unknown.cases` is for a caller that wants the whole story: for which
sizes the call works and what it returns then, as conditions it can
print, check against facts, or put in a guard. See `shaperules.cases`.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, TypeAlias, TypeVar

if TYPE_CHECKING:
    from .cases import Cases

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)


@dataclass(frozen=True, slots=True)
class Refusal:
    """Why NumPy refuses a call.

    Attributes:
        kind: A stable identifier of the check that failed, such as
            `"broadcast"`, `"matmul-core"`, `"axis-out-of-range"`.
            Listed in the reference; safe to branch on.
        message: The reason in words. These are this library's words, not
            NumPy's: to show NumPy's own message, make the call.
        raises: The name of the exception NumPy raises: `"ValueError"`,
            `"IndexError"`, `"AxisError"`, `"TypeError"`. `AxisError` is
            `numpy.exceptions.AxisError`, a `ValueError` and an `IndexError` both.
            Under another library, the class that library raises, or the
            narrowest class all it raises there derive from, down to
            `"Exception"`. The `match-` kinds of `match_shapes` are
            shaperules' own, raised by no library, and name `"ValueError"`.
        axis: The axis at fault, for a refusal about one axis, else None.
            For `"axis-out-of-range"` and `"axis-repeated"` it is the
            axis as the caller wrote it (`-5`, not a normalised index).
            For `"squeeze-size"` it is the index of the axis whose size
            is not 1. For `"broadcast"`, `"matmul-batch"`,
            `"join-mismatch"` and `"stack-mismatch"` it is the axis where
            the sizes disagree: counted from the end (-1 is the last) for
            the two that broadcast, an index into the shapes for the two
            joins. It is None for those four where each axis fits on its own
            and no sizes fit them all at once, as the message says. For
            `"kth-out-of-bounds"` it is the axis as written, or
            None for `axis=None`. For `"index-mask-shape"` it is the axis
            the mask does not fit. For `"index-out-of-bounds"` it is the
            axis as the message counts it: from the front, or from the
            back (-1 is the last) for an item after `...` on a shape with
            a run of axes. For `"match-size"`, `"match-name"`,
            `"match-divisible"` and `"match-negative"` it is the axis of
            the concrete shape, counted from the front; the operand is
            named at the start of the message. A caller that writes its
            own message reads it here.
        sizes: The sizes that disagree, for a refusal about sizes that met
            and never fit, else empty. For `"kth-out-of-bounds"` it is the
            size of the axis, or of the flattened array, and then the index
            of `kth` outside it, as written: the first, in the order
            written, that is outside it at every size the refusal covers.
            With known sizes that is the one NumPy's message names; with a
            named size, NumPy may name an earlier one at some sizes. For
            `"index-mask-shape"` it is the mask's size, then the axis's.
            For `"index-out-of-bounds"` it is the size of the axis, then
            the integer as written; for an array of positions on an axis
            of size 0, whose values are not known, the size alone. For
            the `match-` kinds about one axis it is the size the pattern
            expects, then the size found: an integer where the pattern's
            formula is evaluated, the formula with its bound names
            written as their sizes where it is solved. For `"match-rank"`
            it is the pattern's number of axes, or its fewest with a run,
            then the shape's; for `"match-run"` the run's two tuples.
        measured: True when `raises` was read from the library's measured
            answer for these element types, a cell of its generated
            tables, rather than given by the rule. Left out of the repr
            and of equality: it says where the name came from, not what
            the refusal is.
    """

    kind: str
    message: str
    raises: str = "ValueError"
    axis: int | None = None
    sizes: tuple[Any, ...] = ()
    measured: bool = field(default=False, repr=False, compare=False, kw_only=True)

    def __str__(self) -> str:
        return self.message


class UnsupportedArgument(TypeError):
    """An argument given to a rule in a form shaperules does not support: a `TypeError`, not a `Refused`.

    Every rule checks each argument against the forms its kind takes, by
    exact type, before it reads any of them: an axis is an `int`, a NumPy
    integer or a 0-d integer array, a shape a tuple, a list or a text, and
    so on (`docs/reference/arguments.md`). Any other form raises this,
    whatever the library would do with it: the error is about the call to
    shaperules, not a claim that the library raises. The message names the
    rule, the argument, the forms it takes and the type given.

    Attributes:
        rule: The rule called, as `"repeat"`.
        argument: The name of the argument, as `"repeats"`.
    """

    def __init__(self, rule: str, argument: str, message: str) -> None:
        super().__init__(message)
        self.rule = rule
        self.argument = argument

    def __reduce__(self) -> tuple[type[UnsupportedArgument], tuple[str, str, str]]:
        # Pickled and copied with the rule and the argument, not from `args` alone.
        return (type(self), (self.rule, self.argument, str(self)))


class RuleError(Exception):
    """Base of the two exceptions `unwrap` raises."""


class ShapeRefused(RuleError):
    """Raised by `unwrap` on a `Refused` answer.

    Attributes:
        refusal: Why NumPy refuses the call.
    """

    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal.message)
        self.refusal = refusal

    def __reduce__(self) -> tuple[type[ShapeRefused], tuple[Refusal], dict[str, object]]:
        # An exception is pickled and copied by its `args`, here the message: rebuilt from the refusal instead.
        return (type(self), (self.refusal,), self.__dict__)


class ShapeUnknown(RuleError):
    """Raised by `unwrap` on an `Unknown` answer.

    Attributes:
        reason: What the answer depends on.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Known(Generic[T_co]):
    """The result of a call, proven for every assignment of the names.

    Attributes:
        value: The result: a shape, a size, or a dtype name, by the rule.
    """

    value: T_co

    def unwrap(self) -> T_co:
        """The result.

        Returns:
            `value`.
        """
        return self.value

    def best(self) -> T_co | None:
        """The result.

        Returns:
            `value`.
        """
        return self.value


@dataclass(frozen=True, slots=True)
class Refused:
    """NumPy raises, for every assignment of the names.

    Attributes:
        refusal: Why.
    """

    refusal: Refusal

    def unwrap(self) -> None:
        """Raise the refusal.

        Raises:
            ShapeRefused: Always.
        """
        raise ShapeRefused(self.refusal)

    def best(self) -> None:
        """No result.

        Returns:
            None.
        """
        return None


@dataclass(frozen=True, slots=True)
class Doubt:
    """One place where sizes met and the rule could not say whether they fit.

    A rule that answers `Unknown` because of sizes that met lists each
    such place. A caller with a policy of its own for an undecided axis
    (a type checker that reports two different names, or keeps the named
    side) reads the doubts in place of the one likely reading.

    Attributes:
        kind: The check in doubt, named as the refusal it would be if
            the sizes turned out not to fit: `"broadcast"`,
            `"matmul-core"`, `"matmul-batch"`, `"join-mismatch"`,
            `"stack-mismatch"`, `"mismatch"`, `"broadcast-to"`,
            `"index-mask-shape"`, `"index-broadcast"`. For
            `"index-broadcast"` the axis is one of the shape the index
            arrays broadcast to, counted from the end.
        sizes: The different sizes that met, in the order of the operands.
        axis: Where they met, as `Refusal.axis` counts it for this kind.
            None for a check that is not about one axis of the operands
            (the inner sizes of a matrix product, a pair of sizes), or
            for sizes before a run, where an axis counted from the back
            depends on the run's length.
        likely: The best reading of this one place: the size of the
            result there; a refusal where the sizes fit only where one
            of them is 1, as `n` and `n - 1` do, or only where a name is
            0 or 1, as `0` and `n` do; or None when there is none.
    """

    kind: str
    sizes: tuple[Any, ...]
    axis: int | None = None
    likely: Known[Any] | Refused | None = None


@dataclass(frozen=True, slots=True)
class Unknown(Generic[T_co]):
    """The answer depends on sizes the rule was not told.

    Attributes:
        reason: What it depends on, in words.
        likely: The best reading once the doubt is set aside, or None. Not
            a proof: see the module's description.
        doubts: Each place where sizes met and the rule could not decide.
            Empty when the doubt is of another sort (a size that may be 0,
            a rank that depends on a size).
        partial: The shape of the result with a `Doubt` at each axis that
            is undecided and the proven size at every other axis. None
            when the rule gives no such shape. A check that leaves no
            axis in the result (the inner sizes of a matrix product) is
            in `doubts` and not here.
        cases: What the answer is, by cases: at each place that depends
            on the sizes, a condition on the names and the answer under
            it (see `shaperules.cases`). None when the rule does not
            write them: outside the trial (`broadcast`, `index` with
            integers and slices, `squeeze`, `reshape`), or where a size
            is `ANY` or a shape holds a run of axes. Written the first
            time it is read, and left out of `==`, so an answer compares
            as it did before cases were written.
    """

    reason: str
    likely: Known[T_co] | Refused | None = None
    # Left out of the repr, which stays the reason and the likely reading.
    doubts: tuple[Doubt, ...] = field(default=(), repr=False)
    partial: tuple[Any, ...] | None = field(default=None, repr=False)
    # The cases, or what writes them on first read: most callers never read
    # them, and writing them can cost far more than the rule itself.
    _cases: Cases | Callable[[], Cases | None] | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def cases(self) -> Cases | None:
        """What the answer is, by cases, or None: see the class's attributes."""
        held = self._cases
        if callable(held):
            held = held()
            object.__setattr__(self, "_cases", held)
        return held

    def __getstate__(self) -> list[Any]:
        # A pickle holds the cases, not the function that writes them.
        return [self.reason, self.likely, self.doubts, self.partial, self.cases]

    def unwrap(self) -> None:
        """Raise, since nothing is proven.

        Raises:
            ShapeUnknown: Always.
        """
        raise ShapeUnknown(self.reason)

    def best(self) -> T_co | None:
        """The likely result, when there is one.

        Returns:
            The value of `likely` when it is a `Known`, else None.
        """
        return self.likely.value if isinstance(self.likely, Known) else None


Outcome: TypeAlias = Known[T] | Refused | Unknown[T]
"""What a rule returns."""


def refused(
    kind: str, message: str, raises: str = "ValueError", *, axis: int | None = None, sizes: tuple[Any, ...] = ()
) -> Refused:
    """Build a `Refused` answer.

    Args:
        kind: The identifier of the check that failed.
        message: The reason in words.
        raises: The name of the exception NumPy raises.
        axis: The axis at fault, for a refusal about one axis.
        sizes: The sizes that disagree, for a refusal about sizes that met.

    Returns:
        The answer.
    """
    return Refused(Refusal(kind, message, raises, axis, sizes))
