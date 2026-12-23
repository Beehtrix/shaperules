"""The cases of an `Unknown`: conditions on the sizes, and the answer under each.

An `Unknown` says in words what its answer depends on. Its `cases` say it
as data: at each place in the result that depends on the sizes, a list of
cases, each a `Condition` on the names and the answer where it holds.
Exactly one case of each place holds at every assignment of the names.

    >>> import shaperules as sr
    >>> answer = sr.broadcast(("n",), (3,))
    >>> for case in answer.cases.expanded():
    ...     print(case.when, "->", case.then)
    n == 3 or n == 1 -> Known(value=(3,))
    n != 1 and n != 3 -> Refused(refusal=Refusal(kind='broadcast', ...))
    >>> print(answer.cases.valid)
    n == 3 or n == 1

A condition prints as a Python expression over the names, so a client can
put it in a guard, and evaluates itself at an assignment with `holds`:

    >>> guard = answer.cases.valid
    >>> [n for n in range(5) if guard.holds({"n": n})]
    [1, 3]
    >>> [n for n in range(5) if eval(str(guard), {}, {"n": n})]
    [1, 3]

The places are joined by "and" and not multiplied out: a broadcast with
five axes in doubt has five places of two or three cases each.
`Cases.expanded` multiplies them out for a caller that wants one list.

The cases are a trial. `broadcast` (and `where`, `clip` and
`broadcast_arrays`), `broadcast_to`, `matmul`, `dot`, `inner`, `vecdot`,
`tensordot`, `concatenate`, `stack`, `hstack`, `vstack`, `column_stack`,
`dstack`, the reductions that need an element (`reduce`, `arg_reduce`,
`reduce_shape`), `diff`, `tile`, `repeat`, `pad`, `index` with integers
and slices, `squeeze`, `reshape`, and `partition` and `argpartition`
write them. Every other rule, and these where a size is `ANY` or a run
of axes is involved, leave `cases` as None.
"""
from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import gcd
from typing import Any, Generic, TypeVar, cast

from . import forms
from ._read import integer
from .dims import (
    AnyDim,
    Dim,
    DimLike,
    Sizes,
    _difference,
    _integers,
    _readable,
    can_be,
    dim_or_int,
    equal,
    fmt,
    names,
    substitute,
    unequal,
)
from .facts import Contradiction, Facts, _solve_unit
from .forms import PolyForm
from .outcome import Known, Refused

T_co = TypeVar("T_co", covariant=True)

_NO_FACTS = Facts()
_OPS = ("==", "!=", "<=", ">=")


class Condition:
    """A condition on the sizes: comparisons and divisibility, joined by "and" and "or".

    The kinds are `Compare`, `Divides`, `AllOf` ("and") and `AnyOf`
    ("or"). `TRUE` and `FALSE` are the empty `AllOf` and `AnyOf`.
    Conditions combine with `&`, `|` and `~`, which keep them simplified.
    """

    __slots__ = ()

    def holds(self, sizes: Mapping[str, int] | Mapping[DimLike, int]) -> bool:
        """Whether the condition holds at an assignment.

        Args:
            sizes: A size for every name the condition mentions, as
                `shaperules.dims.substitute` takes them: an integer, not
                negative.

        Returns:
            True when it holds.

        Raises:
            KeyError: When a name has no size.
            TypeError: When a size is not an integer, a bool among them.
            ValueError: When a size is negative.
        """
        return self._holds(_integers(sizes))

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        raise NotImplementedError

    def under(self, facts: Facts | None = None) -> bool | None:
        """Whether facts settle the condition.

        Args:
            facts: The facts. None states none: the condition is then
                settled only when it holds, or fails, for every assignment.

        Returns:
            True when it holds at every assignment the facts allow, False
            when it holds at none, None when the facts do not say.

        Raises:
            TypeError: When `facts` is neither a `Facts` nor None.
        """
        raise NotImplementedError

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        """The condition as facts, for the branch of code it guards.

        A condition becomes facts when it is a bound (`n >= 1`, `n <= 4`,
        `k <= n`), an equality of a name with an integer, another name or a
        formula (`n == 3`, `n == m`, `b == 2*c`), a name unequal to an
        integer or another name (`n != 1`, `n != m`), divisibility of a
        name (`a % 4 == 0`), or several of those joined by "and".

        Args:
            facts: Facts to add the condition to. None starts from none.

        Returns:
            The facts and the condition, or None when facts cannot express
            it: `n == 1 or n == 3`, `n % 2 != 0`, `n + 1 != 2*m`.

        Raises:
            ValueError: When the condition contradicts the facts given.
            TypeError: When `facts` is neither a `Facts` nor None.
        """
        raise NotImplementedError

    def facts_part(self, facts: Facts | None = None) -> Facts:
        """The facts of the parts of the condition that `as_facts` understands, the rest left out.

        Where `as_facts` returns None for the whole condition when one part
        of an "and" cannot become a fact (such as an "or" or `% c != 0`),
        this adds every part that can and leaves the rest out.

        Args:
            facts: Facts to add those parts to. None starts from none.

        Returns:
            The facts and each part of the condition that can become one.

        Raises:
            ValueError: When those parts contradict each other or the facts
                given.
            TypeError: When `facts` is neither a `Facts` nor None.
        """
        return self._facts_part(_given(facts))

    def _facts_part(self, facts: Facts) -> Facts:
        found = self.as_facts(facts)
        return facts if found is None else found

    def pins(self) -> dict[str, int]:
        """The names the condition fixes to one integer: `n == 3`, or one among parts joined by "and".

        Returns:
            Each pinned name and its integer value.
        """
        out: dict[str, int] = {}
        self._pins(out)
        return out

    def _pins(self, out: dict[str, int]) -> None:
        pass

    def substitute(self, sizes: Mapping[str, int] | Mapping[DimLike, int]) -> Condition:
        """The condition with integers put in for some or all of its names, simplified.

        Each comparison and divisibility check is rebuilt after putting the
        integers in, so `k == n - 1` with `n` 2 is `k == 1` and `b == 2*c`
        with `b` 1 is `FALSE`. Unlike `shaperules.dims.substitute`, a side
        that falls below 0 is allowed, as `n//2 - 1` is at `n` 0.

        Args:
            sizes: A size for some or all of the names, as
                `shaperules.dims.substitute` takes them: an integer, not
                negative.

        Returns:
            The simplified condition: `TRUE` or `FALSE` once every name it
            mentions has a value.

        Raises:
            TypeError: When `sizes` is not a mapping, a size is not an
                integer (a bool among them), or a name is not text or a
                name's size.
            ValueError: When a size is negative, a name's size is not one
                name, or two spellings of one name are given two sizes.
        """
        values = _integers(sizes)
        if not values:
            return self
        return self._substitute(values)

    def _substitute(self, sizes: Mapping[str, int]) -> Condition:
        raise NotImplementedError

    def names(self) -> tuple[str, ...]:
        """The names the condition mentions, each once, sorted.

        Returns:
            The names.
        """
        found: set[str] = set()
        self._collect(found)
        return tuple(sorted(found))

    def _collect(self, found: set[str]) -> None:
        raise NotImplementedError

    def text(self, display: Callable[[str], str] | None = None) -> str:
        """The condition as a Python expression: `n == 1 or n == 3`, `n % 2 == 0`.

        Args:
            display: Maps a name to the text shown for it. None shows
                names as they are.

        Returns:
            The text. Evaluated as Python with a value for each name, it
            gives `holds`. A name Python does not read as one, such as a
            name `fresh` made, a keyword or `__debug__`, which Python
            reads as a constant, is written between backticks,
            `` `k#1` == 3 ``, which Python refuses rather than misreads:
            `#` would begin a comment.
        """
        raise NotImplementedError

    def __str__(self) -> str:
        return self.text()

    def __and__(self, other: Condition) -> Condition:
        return all_of(self, other)

    def __or__(self, other: Condition) -> Condition:
        return any_of(self, other)

    def __invert__(self) -> Condition:
        return negate(self)


@dataclass(frozen=True, slots=True)
class Compare(Condition):
    """Two sizes compared: `left op right`.

    Attributes:
        left: A size, or a formula over the names.
        op: One of `"=="`, `"!="`, `"<="`, `">="`.
        right: A size, or a formula over the names.
    """

    left: Dim | int
    op: str
    right: Dim | int

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        a, b = _value(self.left, sizes), _value(self.right, sizes)
        if self.op == "==":
            return a == b
        if self.op == "!=":
            return a != b
        if self.op == "<=":
            return a <= b
        return a >= b

    def under(self, facts: Facts | None = None) -> bool | None:
        known = _given(facts)
        a, b = self.left, self.right
        if isinstance(b, int) and (name := forms.as_name(a)) is not None:
            # The most common comparison, `n op c`, from the bounds of `n` alone.
            verdict = _against(known.bounds(a), self.op, b)
            if verdict is not None:
                return verdict
            if self.op in ("==", "!="):
                if known._excluded and b in known._excluded.get(name, ()):
                    return self.op != "=="
                if known._divisors and b % known._divisors.get(name, 1) != 0:
                    return self.op != "=="
                if known._fixed and name in known._fixed and not can_be(a, b, known):
                    return self.op != "=="
            return None
        if self.op in ("==", "!="):
            same = True if equal(a, b, known) else False if unequal(a, b, known) else None
            return same if same is None or self.op == "==" else not same
        diff = _difference(a, b) if self.op == ">=" else _difference(b, a)
        low, high = known.bounds(diff)
        if low is not None and low >= 0:
            return True
        if high is not None and high < 0:
            return False
        if _needs_smt(diff, known):
            from . import _smt

            if _smt.prove_poly(known._stated, diff, ">=", 0) is True:
                return True
            if _smt.prove_poly(known._stated, diff, "<", 0) is True:
                return False
        return None

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        out = _given(facts)
        left, right = forms.as_name(self.left), forms.as_name(self.right)
        if self.op == "!=":
            if left is not None and isinstance(self.right, int):
                return out.not_equal(self.left, self.right)
            if right is not None and isinstance(self.left, int):
                return out.not_equal(self.right, self.left)
            if left is not None and right is not None:
                return out.not_equal(self.left, self.right)
            return None
        # The facts are given the sizes, not the text of their names, which `parse` refuses for `k#1` or `if`.
        if left is not None and isinstance(self.right, int):
            if self.op in ("==", ">="):
                out = out.at_least(self.left, self.right)
            if self.op in ("==", "<="):
                out = out.at_most(self.left, self.right)
            return out
        if right is not None and isinstance(self.left, int):
            if self.op in ("==", "<="):
                out = out.at_least(self.right, self.left)
            if self.op in ("==", ">="):
                out = out.at_most(self.right, self.left)
            return out
        if self.op == "==":
            if left is not None and right is not None:
                return out.equal(self.left, self.right)
            if left is not None and not isinstance(self.right, AnyDim) and left not in names(self.right):
                if not isinstance(self.right, PolyForm) or (
                    len(self.right.terms) <= forms.MAX_TERMS and forms.within(self.right)
                ):
                    return out.equal(self.left, self.right)
            if right is not None and not isinstance(self.left, AnyDim) and right not in names(self.left):
                if not isinstance(self.left, PolyForm) or (
                    len(self.left.terms) <= forms.MAX_TERMS and forms.within(self.left)
                ):
                    return out.equal(self.right, self.left)
            if not isinstance(self.left, AnyDim) and not isinstance(self.right, AnyDim):
                diff = _difference(self.left, self.right)
                if isinstance(diff, PolyForm):
                    solved = _solve_unit(diff)
                    if (
                        solved is not None
                        and len(solved[1].terms) <= forms.MAX_TERMS
                        and forms.within(solved[1])
                    ):
                        return out.equal(forms.atom(solved[0]), solved[1])
            return None
        small, large = (self.left, self.right) if self.op == "<=" else (self.right, self.left)
        name = forms.as_name(small)
        if (
            name is not None
            and not isinstance(large, AnyDim)
            and not (isinstance(large, PolyForm) and len(large.terms) > forms.MAX_TERMS)
            and name not in names(large)
        ):
            return out.at_most(small, large)
        return None

    def _pins(self, out: dict[str, int]) -> None:
        bound = _bound(self)
        if bound is not None and bound[1] == "==":
            out[bound[0]] = bound[2]

    def _substitute(self, sizes: Mapping[str, int]) -> Condition:
        left, right = _sub_dim(self.left, sizes), _sub_dim(self.right, sizes)
        if left is self.left and right is self.right:
            return self
        return _compare(left, self.op, right)

    def _collect(self, found: set[str]) -> None:
        for side in (self.left, self.right):
            if isinstance(side, PolyForm):
                found.update(forms.names(side))

    def text(self, display: Callable[[str], str] | None = None) -> str:
        show = display or _python_name
        return f"{fmt(self.left, show)} {self.op} {fmt(self.right, show)}"


@dataclass(frozen=True, slots=True)
class Divides(Condition):
    """An integer divides a size: `size % divisor == 0`, or `!= 0` when negated.

    Attributes:
        divisor: An integer above 1.
        size: A size, or a formula over the names.
        negated: True for "does not divide".
    """

    divisor: int
    size: Dim | int
    negated: bool = False

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        return (_value(self.size, sizes) % self.divisor == 0) != self.negated

    def under(self, facts: Facts | None = None) -> bool | None:
        verdict = _divides(self.size, self.divisor, _given(facts))
        return verdict if verdict is None else verdict != self.negated

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        out = _given(facts)
        if self.negated:
            return None
        if forms.as_name(self.size) is not None:
            return out.multiple_of(self.size, self.divisor)
        linear = forms.as_linear(self.size)
        if linear is not None and linear[2] == 0:
            who, a, _ = linear
            need = self.divisor // gcd(abs(a), self.divisor)
            return out.multiple_of(forms.atom(who), need) if need > 1 else out
        return None

    def _substitute(self, sizes: Mapping[str, int]) -> Condition:
        size = _sub_dim(self.size, sizes)
        if size is self.size:
            return self
        return _divides_condition(size, self.divisor, self.negated)

    def _collect(self, found: set[str]) -> None:
        if isinstance(self.size, PolyForm):
            found.update(forms.names(self.size))

    def text(self, display: Callable[[str], str] | None = None) -> str:
        shown = fmt(self.size, display or _python_name)
        if not (isinstance(self.size, int) or forms.as_name(self.size) is not None):
            shown = f"({shown})"
        return f"{shown} % {self.divisor} {'!=' if self.negated else '=='} 0"


@dataclass(frozen=True, slots=True)
class AllOf(Condition):
    """Every part holds: the parts joined by "and". With no parts it is `TRUE`.

    Attributes:
        parts: The conditions.
    """

    parts: tuple[Condition, ...]
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((self.parts,)))

    def __hash__(self) -> int:
        # Made once, from the parts' own: a condition nested thousands deep hashes without recursion.
        return self._hash

    def __eq__(self, other: object) -> bool:
        return _same(self, other) if other.__class__ is self.__class__ else NotImplemented

    def __reduce__(self) -> tuple[type[AllOf], tuple[tuple[Condition, ...]]]:
        # Made again from the parts: the hash of a name differs from one process to the next.
        return (AllOf, (self.parts,))

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        return all(part._holds(sizes) for part in self.parts)

    def under(self, facts: Facts | None = None) -> bool | None:
        return _settled(self, _given(facts))

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        out: Facts | None = _given(facts)
        for part in self.parts:
            out = part.as_facts(out)
            if out is None:
                return None
        return out

    def _facts_part(self, facts: Facts) -> Facts:
        for part in self.parts:
            facts = part._facts_part(facts)
        return facts

    def _pins(self, out: dict[str, int]) -> None:
        for part in self.parts:
            part._pins(out)

    def _substitute(self, sizes: Mapping[str, int]) -> Condition:
        parts: list[Condition] = []
        changed = False
        for part in self.parts:
            new = part._substitute(sizes)
            if new == FALSE:
                return FALSE
            if new is not part:
                changed = True
            parts.append(new)
        return all_of(*parts) if changed else self

    def _collect(self, found: set[str]) -> None:
        for part in self.parts:
            part._collect(found)

    def text(self, display: Callable[[str], str] | None = None) -> str:
        return _text(self, display or _python_name)


@dataclass(frozen=True, slots=True)
class AnyOf(Condition):
    """Some part holds: the parts joined by "or". With no parts it is `FALSE`.

    Attributes:
        parts: The conditions.
    """

    parts: tuple[Condition, ...]
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((self.parts,)))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return _same(self, other) if other.__class__ is self.__class__ else NotImplemented

    def __reduce__(self) -> tuple[type[AnyOf], tuple[tuple[Condition, ...]]]:
        return (AnyOf, (self.parts,))

    def _holds(self, sizes: Mapping[str, int]) -> bool:
        return any(part._holds(sizes) for part in self.parts)

    def under(self, facts: Facts | None = None) -> bool | None:
        return _settled(self, _given(facts))

    def as_facts(self, facts: Facts | None = None) -> Facts | None:
        _given(facts)
        return self.parts[0].as_facts(facts) if len(self.parts) == 1 else None

    def _facts_part(self, facts: Facts) -> Facts:
        return self.parts[0]._facts_part(facts) if len(self.parts) == 1 else facts

    def _pins(self, out: dict[str, int]) -> None:
        if len(self.parts) == 1:
            self.parts[0]._pins(out)

    def _substitute(self, sizes: Mapping[str, int]) -> Condition:
        parts: list[Condition] = []
        changed = False
        for part in self.parts:
            new = part._substitute(sizes)
            if new == TRUE:
                return TRUE
            if new is not part:
                changed = True
            parts.append(new)
        return any_of(*parts) if changed else self

    def _collect(self, found: set[str]) -> None:
        for part in self.parts:
            part._collect(found)

    def text(self, display: Callable[[str], str] | None = None) -> str:
        return _text(self, display or _python_name)


def _same(a: AllOf | AnyOf, b: object) -> bool:
    """Whether two conditions joined by "and" or "or" are equal, part by part in a loop: they nest thousands deep."""
    stack: list[tuple[object, object]] = [(a, b)]
    while stack:
        x, y = stack.pop()
        if x is y:
            continue
        if x.__class__ is not y.__class__:
            return False
        if isinstance(x, (AllOf, AnyOf)):
            assert isinstance(y, (AllOf, AnyOf))
            if x._hash != y._hash or len(x.parts) != len(y.parts):
                return False
            stack.extend(zip(x.parts, y.parts, strict=True))
        elif x != y:
            return False
    return True


TRUE = AllOf(())
"""The condition that always holds."""

FALSE = AnyOf(())
"""The condition that never holds."""


@dataclass(frozen=True, slots=True)
class Case(Generic[T_co]):
    """One case: a condition on the sizes, and the answer where it holds.

    Attributes:
        when: The condition.
        then: The answer under it: a `Known` or a `Refused`.
    """

    when: Condition
    then: Known[T_co] | Refused


@dataclass(frozen=True, slots=True)
class Split:
    """A place in a result whose sizes depend on the names, and its cases.

    Exactly one case holds at every assignment of the names. The answer of
    a case is the sizes at this place, as a shape: none (`a[0]` removes
    its axis), one, or several. Or it is a refusal, when NumPy raises
    under that case whatever the rest of the result is.

    Attributes:
        cases: The cases.
    """

    cases: tuple[Case[Any], ...]

    @property
    def valid(self) -> Condition:
        """Where this place gives sizes and not a refusal."""
        refusals = [case.when for case in self.cases if isinstance(case.then, Refused)]
        if not refusals:
            return TRUE
        answers = [case.when for case in self.cases if isinstance(case.then, Known)]
        one, other = negate(any_of(*refusals)), any_of(*answers)
        return one if len(str(one)) < len(str(other)) else other


@dataclass(frozen=True, slots=True)
class Cases:
    """The cases of an `Unknown` shape: its sizes, with a `Split` where they depend on the names.

    The answer at an assignment is the shape `parts` spell once each
    `Split` is replaced by the sizes of its case that holds. When that
    case is a refusal, NumPy raises: the answer is the refusal of the
    first such place.

    Attributes:
        parts: In axis order, a size for each axis that does not depend on
            the names, and a `Split` for each place that does.
    """

    parts: tuple[Dim | Split, ...]

    @property
    def splits(self) -> tuple[Split, ...]:
        """The places that depend on the names, in axis order."""
        return tuple(part for part in self.parts if isinstance(part, Split))

    @property
    def valid(self) -> Condition:
        """Where NumPy gives a result and does not raise: every place valid, joined by "and"."""
        return all_of(*(split.valid for split in self.splits))

    def at(self, sizes: Mapping[str, int] | Mapping[DimLike, int]) -> Known[Any] | Refused:
        """The answer at one assignment.

        Args:
            sizes: A size for every name, as `shaperules.dims.substitute`
                takes them.

        Returns:
            The answer, with the sizes put in, or the refusal.

        Raises:
            ValueError: When not exactly one case of a place holds, which
                happens only where a size of the operands is negative, or
                a size given is negative.
            TypeError: When a size given is not an integer.
        """
        sizes = _integers(sizes)
        if _is_value_cases(self.parts):
            split = self.parts[0]
            assert isinstance(split, Split)
            holding = [case for case in split.cases if case.when._holds(sizes)]
            if len(holding) != 1:
                raise ValueError(f"{len(holding)} cases hold at {dict(sizes)}, not one")
            then = holding[0].then
            return then if isinstance(then, Refused) else Known(_substitute_value(then.value, sizes))
        shape: list[Dim] = []
        refusal: Refused | None = None
        for part in self.parts:
            if not isinstance(part, Split):
                shape.append(substitute(part, sizes))
                continue
            holding = [case for case in part.cases if case.when._holds(sizes)]
            if len(holding) != 1:
                raise ValueError(f"{len(holding)} cases hold at {dict(sizes)}, not one")
            then = holding[0].then
            if isinstance(then, Refused):
                refusal = refusal or then
            else:
                shape.extend(substitute(d, sizes) for d in then.value)
        return refusal if refusal is not None else Known(tuple(shape))

    def under(self, facts: Facts) -> Known[Any] | Refused | Cases:
        """The cases left once the facts are known.

        A case whose condition the facts rule out is dropped, and what the
        facts settle in a condition is taken out of it. A place with one
        case left is that case.

        Args:
            facts: The facts.

        Returns:
            The answer, when the facts leave one case at every place or a
            refusal at one, else the cases left.

        Raises:
            TypeError: When `facts` is not a `Facts`.
        """
        if not isinstance(facts, Facts):
            raise TypeError(f"facts must be a Facts object, not {facts!r}")
        if _is_value_cases(self.parts):
            split = self.parts[0]
            assert isinstance(split, Split)
            left = [Case(when, case.then) for case in split.cases if (when := _reduce(case.when, facts)) != FALSE]
            if not left:
                left = list(split.cases)
            tidied = _tidy_values(left)
            if len(tidied) == 1:
                return tidied[0].then
            return Cases((Split(tuple(tidied)),))
        parts: list[Dim | Split] = []
        for part in self.parts:
            if not isinstance(part, Split):
                parts.append(part)
                continue
            left = [Case(when, case.then) for case in part.cases if (when := _reduce(case.when, facts)) != FALSE]
            if not left:
                # The facts allow no assignment here; nothing is decided.
                left = list(part.cases)
            common = _common(left, facts) if len(left) > 1 else left[0].then
            if common is None:
                parts.append(Split(tuple(left)))
                continue
            then = common
            if isinstance(then, Refused):
                if any(
                    isinstance(case.then, Refused) and case.then.refusal.kind != then.refusal.kind
                    for earlier in parts if isinstance(earlier, Split) for case in earlier.cases
                ):
                    parts.append(Split((Case(TRUE, then),)))
                    break
                return then
            parts.extend(then.value)
        if not any(isinstance(part, Split) for part in parts):
            return Known(cast(Sizes, tuple(parts)))
        return Cases(tuple(parts))

    def expanded(self) -> tuple[Case[Any], ...]:
        """Every case of the whole answer: the places multiplied out.

        A case is a choice of one answer at each place, its condition the
        conditions of those answers joined by "and". The refusal of a
        place is one case, under the condition that the places before it
        are valid. Cases with the same answer are joined by "or". Exactly
        one case holds at every assignment.

        Returns:
            The cases, those with a `Known` answer first. There are as many
            as the product of the number of shapes at each place, and a few
            more.
        """
        if _is_value_cases(self.parts):
            split = self.parts[0]
            assert isinstance(split, Split)
            known = [case for case in split.cases if isinstance(case.then, Known)]
            refused = [case for case in split.cases if isinstance(case.then, Refused)]
            return tuple(_tidy_values([*known, *refused]))
        splits = self.splits
        choices = [[case for case in split.cases if isinstance(case.then, Known)] for split in splits]
        out: list[Case[Sizes]] = []
        for combo in itertools.product(*choices):
            picked = iter(combo)
            shape: list[Dim] = []
            for part in self.parts:
                if isinstance(part, Split):
                    then = next(picked).then
                    assert isinstance(then, Known)
                    shape.extend(then.value)
                else:
                    shape.append(part)
            out.append(Case(all_of(*(case.when for case in combo)), Known(tuple(shape))))
        for i, split in enumerate(splits):
            before = [earlier.valid for earlier in splits[:i]]
            for case in split.cases:
                if isinstance(case.then, Refused):
                    out.append(Case(all_of(*before, case.when), case.then))
        return tuple(_tidy(out))


def _given(facts: Facts | None) -> Facts:
    """The facts a condition is read under: those given, or none."""
    if facts is None:
        return _NO_FACTS
    if not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    return facts


def _python_name(name: str) -> str:
    """A name as a condition prints it: as it is where Python reads it as one, else between backticks.

    Besides the keywords, Python reads `__debug__` as a constant, whatever
    value is given for it: `__debug__ == 1` would be True at every size.
    It is the one such name among Python's builtins; the others, `True`,
    `False` and `None`, are keywords.
    """
    return name if _readable(name) and name.split(".", 1)[0] != "__debug__" else f"`{name}`"


def _text(condition: AllOf | AnyOf, display: Callable[[str], str]) -> str:
    """The text of parts joined by "and" or "or", each part of the other kind of more than one part in parentheses.

    Built in a loop over a stack, not by recursion: conditions joined by
    `&` and `|` in turn nest as deep as they were joined.
    """
    out: list[str] = []
    stack: list[Condition | str] = [condition]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, (AllOf, AnyOf)):
            if not item.parts:
                out.append("True" if isinstance(item, AllOf) else "False")
                continue
            joiner, other = (" and ", AnyOf) if isinstance(item, AllOf) else (" or ", AllOf)
            pieces: list[Condition | str] = []
            for i, part in enumerate(item.parts):
                if i:
                    pieces.append(joiner)
                if isinstance(part, other) and len(part.parts) > 1:
                    pieces.extend(("(", part, ")"))
                else:
                    pieces.append(part)
            stack.extend(reversed(pieces))
        else:
            out.append(item.text(display))
    return "".join(out)


def _value(value: Dim | int, sizes: Mapping[str, int]) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, AnyDim):
        raise ValueError("ANY has no value")
    return forms.evaluate(value, sizes)


def _sub_dim(value: Dim | int, sizes: Mapping[str, int]) -> Dim | int:
    """Replace names by integers in one side of a condition, a negative result allowed."""
    if isinstance(value, (int, AnyDim)):
        return value
    out = forms.substitute(value, sizes)
    if out is value:
        return value
    const = forms.as_constant(out)
    return out if const is None else const


def _against(bounds: tuple[int | None, int | None], op: str, c: int) -> bool | None:
    """Whether a value within the bounds is `op c` for every value (True), for none (False), or neither."""
    low, high = bounds
    if op in ("==", "!="):
        if low is not None and low == high:
            same: bool | None = low == c
        elif (low is not None and c < low) or (high is not None and c > high):
            same = False
        else:
            same = None
        return same if same is None or op == "==" else not same
    if op == "<=":
        low, high, c = -high if high is not None else None, -low if low is not None else None, -c
    # value >= c
    if low is not None and low >= c:
        return True
    if high is not None and high < c:
        return False
    return None


def _divides(size: Dim | int, divisor: int, facts: Facts) -> bool | None:
    """Whether `divisor` divides `size` at every assignment (True), at none (False), or neither."""
    if facts._fixed and isinstance(size, PolyForm):
        size = facts.simplify(size)
    if isinstance(size, int):
        return size % divisor == 0
    if isinstance(size, AnyDim):
        return None
    step = facts._step(size) if facts._divisors else _plain_step(size)
    const = forms.constant(size)
    if step % divisor == 0:
        return const % divisor == 0
    shared = gcd(step, divisor)
    if shared > 1 and const % shared != 0:
        return False
    low, high = facts.bounds(size)
    if low is not None and low == high:
        return low % divisor == 0
    if _needs_smt(size, facts):
        from . import _smt

        return _smt.prove_divides(facts._stated, size, divisor)
    return None


def _needs_smt(expr: Dim | int, facts: Facts) -> bool:
    if not isinstance(expr, PolyForm):
        return False
    for mono, _ in expr.terms:
        if len(mono) > 1 or any(isinstance(a, forms.Floor) for a in mono):
            return True
    return bool(facts._complex_names) and any(n in facts._complex_names for n in forms.names(expr))


_SMALL = 32
"""A part of a condition is put to Z3 by itself up to this many comparisons; the whole condition always is."""


def _is_small(condition: Condition) -> bool:
    """Whether `condition` joins at most `_SMALL` comparisons, counted no further than that."""
    stack, found = [condition], 0
    while stack:
        item = stack.pop()
        if isinstance(item, (AllOf, AnyOf)):
            stack.extend(item.parts)
        else:
            found += 1
        if found + len(stack) > _SMALL:
            return False
    return True


def _settled(condition: Condition, facts: Facts, inner: bool = False) -> bool | None:
    """`Condition.under`, for one joined by "and" or "or": from its parts, then for the whole of it."""
    if not isinstance(condition, (AllOf, AnyOf)):
        return condition.under(facts)
    # One verdict of a part settles the whole: False for "and", True for "or".
    settles = isinstance(condition, AnyOf)
    verdicts = [_settled(part, facts, True) for part in condition.parts]
    if settles in verdicts:
        return settles
    if None not in verdicts:
        return not settles
    if len(condition.parts) < 2:
        return None
    if facts._high:
        parts = tuple(negate(part) for part in condition.parts) if settles else condition.parts
        if _range_empty(parts, facts):
            return settles
    # Asked at every level of a deep condition, the whole subtree each time, the work would be quadratic.
    if (not inner or _is_small(condition)) and _cond_needs_smt(condition, facts):
        from . import _smt

        return _smt.prove_condition(facts._stated, condition)
    return None


def _cond_needs_smt(condition: Condition, facts: Facts) -> bool:
    stack: list[Condition] = [condition]
    seen_vars: set[str] = set()
    shared = False
    while stack:
        item = stack.pop()
        if isinstance(item, (AllOf, AnyOf)):
            stack.extend(item.parts)
        elif isinstance(item, Divides):
            if _needs_smt(item.size, facts):
                return True
            if isinstance(item.size, PolyForm):
                for n in forms.names(item.size):
                    if n in seen_vars:
                        shared = True
                    seen_vars.add(n)
        elif isinstance(item, Compare):
            if _needs_smt(item.left, facts) or _needs_smt(item.right, facts):
                return True
            part_vars: set[str] = set()
            for side in (item.left, item.right):
                if isinstance(side, PolyForm):
                    part_vars.update(forms.names(side))
            if seen_vars & part_vars:
                shared = True
            seen_vars.update(part_vars)
    return shared and (bool(facts._stated) or isinstance(condition, (AllOf, AnyOf)))


def _plain_step(size: PolyForm) -> int:
    """The gcd of the coefficients of `size`'s non-constant terms."""
    step = 0
    for m, c in size.terms:
        if m:
            step = gcd(step, c)
    return step


# Building conditions. Each builder returns a simplified condition: what is
# decided for every assignment is TRUE or FALSE, and a comparison of one
# name with an integer is spelled `n op c`.


def compare(left: DimLike | int, op: str, right: DimLike | int) -> Condition:
    """The comparison `left op right`, simplified.

    `2*n + 1 >= 3` is `n >= 1`, `n <= 0` is `n == 0`, `n + 1 == 0` is
    `FALSE`: a name is never negative.

    Args:
        left: A size or a formula.
        op: One of `"=="`, `"!="`, `"<="`, `">="`.
        right: A size or a formula.

    Returns:
        The condition.

    Raises:
        ValueError: When either side is `ANY`, or `op` is not a comparison.
    """
    if op not in _OPS:
        raise ValueError(f"not a comparison: {op!r}")
    left, right = dim_or_int(left), dim_or_int(right)
    if isinstance(left, AnyDim) or isinstance(right, AnyDim):
        raise ValueError("a condition cannot mention ANY")
    return _compare(left, op, right)


def _compare(left: Dim | int, op: str, right: Dim | int) -> Condition:
    """`compare` of two sides already read, neither `ANY`: a side may hold more than `forms.MAX_TERMS` terms.

    The negation of `n <= x0 + ... + x63` is `n >= x0 + ... + x63 + 1`,
    whose right side `compare` would read as `ANY`, as `dim` reads any
    size of 65 terms. A condition holds it whole.
    """
    if isinstance(right, int):
        name = forms.as_name(left)
        if name is not None:
            return _on_one_name(name, 1, -right, op)
    elif left != right and forms.as_name(left) is not None and forms.as_name(right) is not None:
        # Two names: nothing about either decides it. The cases of a broadcast hold many.
        return Compare(left, op, right)
    difference = _difference(left, right)
    if isinstance(difference, int):
        return TRUE if Compare(difference, op, 0)._holds({}) else FALSE
    linear = forms.as_linear(difference)
    if linear is not None:
        return _on_one_name(*linear, op)
    if op in ("<=", ">="):
        # `n*m <= 0` is `n*m == 0`, since `n*m` is never below 0.
        low = forms.lower_bound(difference if op == "<=" else forms.neg(difference))
        if low == 0:
            op = "=="
    out = Compare(left, op, right)
    verdict = out.under(_NO_FACTS)
    return out if verdict is None else TRUE if verdict else FALSE


def divides(size: DimLike | int, divisor: int) -> Condition:
    """The condition that `divisor` divides `size`, simplified.

    Args:
        size: A size or a formula.
        divisor: A positive integer.

    Returns:
        The condition.

    Raises:
        ValueError: When the divisor is not positive, or the size is `ANY`.
        TypeError: When the divisor is not an integer, or the size not a size.
    """
    divisor = integer(divisor, "the divisor")
    if divisor <= 0:
        raise ValueError(f"the divisor must be positive: {divisor}")
    size = dim_or_int(size)
    if isinstance(size, AnyDim):
        raise ValueError("a condition cannot mention ANY")
    return _divides_condition(size, divisor)


def _divides_condition(size: Dim | int, divisor: int, negated: bool = False) -> Condition:
    verdict = _divides(size, divisor, _NO_FACTS)
    if verdict is not None:
        return TRUE if verdict != negated else FALSE
    return Divides(divisor, size, negated)


def negate(condition: Condition) -> Condition:
    """The opposite of a condition: "or" and "and" swapped, each comparison turned.

    Args:
        condition: The condition.

    Returns:
        A condition that holds exactly where this one does not.
    """
    return _negated(condition)


@functools.lru_cache(maxsize=1 << 14)
def _negated(condition: Condition) -> Condition:
    # Kept: `any_of` turns every part it is given, and the parts of the
    # cases of one call recur across their conditions.
    if isinstance(condition, Compare):
        left, right = condition.left, condition.right
        if condition.op == "==":
            return _compare(left, "!=", right)
        if condition.op == "!=":
            return _compare(left, "==", right)
        if condition.op == "<=":
            return _compare(left, ">=", _plus(right, 1))
        return _compare(left, "<=", _plus(right, -1))
    if isinstance(condition, Divides):
        return replace(condition, negated=not condition.negated)
    if isinstance(condition, AllOf):
        # Each part is the opposite of its negation: `any_of` is told, so that it does not negate the negation again,
        # which for parts joined by "and" and "or" in turn goes as deep as they nest.
        opposites = {negate(part): part for part in condition.parts}
        return _any_of(tuple(opposites), opposites)
    if isinstance(condition, AnyOf):
        return all_of(*(negate(part) for part in condition.parts))
    raise TypeError(f"not a condition: {condition!r}")


def all_of(*conditions: Condition) -> Condition:
    """The conditions joined by "and", simplified.

    Comparisons of one name with integers are merged into the fewest that
    say the same: `n != 0 and n != 1` is `n >= 2`.

    Args:
        *conditions: The conditions.

    Returns:
        The condition: `TRUE` for none.

    Raises:
        TypeError: When a value given is not a `Condition`.
    """
    # A dict keeps the first of equal parts, in order, and finds one in constant time.
    flat: dict[Condition, None] = {}
    for condition in conditions:
        if not isinstance(condition, Condition):
            raise TypeError(f"not a condition: {condition!r}")
        for part in condition.parts if isinstance(condition, AllOf) else (condition,):
            if part == FALSE:
                return FALSE
            flat[part] = None
    # A name's comparisons are merged, and spelled where the first of them stood.
    out: list[Condition | str] = []
    ranges: dict[str, _Range] = {}
    for part in flat:
        bound = _bound(part)
        if bound is None:
            out.append(part)
            continue
        name, op, value = bound
        if name not in ranges:
            ranges[name] = _Range()
            out.append(name)
        if not ranges[name].add(op, value):
            return FALSE
    merged: list[Condition] = []
    for item in out:
        if isinstance(item, str):
            merged.extend(part for part in ranges[item].spelled(item) if part != TRUE)
        else:
            merged.append(item)
    if not merged:
        return TRUE
    return merged[0] if len(merged) == 1 else AllOf(tuple(merged))


def any_of(*conditions: Condition) -> Condition:
    """The conditions joined by "or", simplified.

    Args:
        *conditions: The conditions.

    Returns:
        The condition: `FALSE` for none, `TRUE` when a condition and its
        opposite are both among them.

    Raises:
        TypeError: When a value given is not a `Condition`.
    """
    return _any_of(conditions, {})


def _any_of(conditions: Sequence[Condition], opposites: Mapping[Condition, Condition]) -> Condition:
    """`any_of`, told the opposite of some of the conditions, which it then need not make."""
    flat: dict[Condition, None] = {}
    for condition in conditions:
        if not isinstance(condition, Condition):
            raise TypeError(f"not a condition: {condition!r}")
        for part in condition.parts if isinstance(condition, AnyOf) else (condition,):
            if part == TRUE:
                return TRUE
            flat[part] = None
    if any((negate(part) if (known := opposites.get(part)) is None else known) in flat for part in flat):
        return TRUE
    parts = tuple(flat)
    return parts[0] if len(parts) == 1 else AnyOf(parts)


def _plus(value: Dim | int, c: int) -> Dim | int:
    return value + c if isinstance(value, int) else _difference(value, -c)


def _on_one_name(name: str, a: int, c: int, op: str) -> Condition:
    """`a*name + c op 0` as a comparison of the name with an integer."""
    n = forms.atom(name)
    if op in ("==", "!="):
        if c % a == 0 and -c // a >= 0:
            return Compare(n, op, -c // a)
        return FALSE if op == "==" else TRUE
    if op == "<=":
        a, c = -a, -c
    # a*n + c >= 0
    if a > 0:
        least = -(c // a)
        return TRUE if least <= 0 else Compare(n, ">=", least)
    most = c // -a
    if most < 0:
        return FALSE
    return Compare(n, "==", 0) if most == 0 else Compare(n, "<=", most)


def _bound(condition: Condition) -> tuple[str, str, int] | None:
    """`(name, op, value)` for a comparison of one name with an integer."""
    if isinstance(condition, Compare) and isinstance(condition.right, int):
        name = forms.as_name(condition.left)
        if name is not None:
            return name, condition.op, condition.right
    return None


class _Range:
    """The values one name may take: an interval of integers less some of them."""

    def __init__(self) -> None:
        self.low = 0
        self.high: int | None = None
        self.out: set[int] = set()

    def add(self, op: str, value: int) -> bool:
        if op in ("==", ">="):
            self.low = max(self.low, value)
        if op in ("==", "<="):
            self.high = value if self.high is None else min(self.high, value)
        if op == "!=":
            self.out.add(value)
        while self.low in self.out:
            self.low += 1
        while self.high is not None and self.high in self.out:
            self.high -= 1
        return self.high is None or self.low <= self.high

    def spelled(self, name: str) -> list[Condition]:
        n = forms.atom(name)
        if self.high is not None and self.low == self.high:
            return [Compare(n, "==", self.low)]
        out: list[Condition] = []
        if self.low > 0:
            out.append(Compare(n, ">=", self.low))
        if self.high is not None:
            out.append(Compare(n, "==", 0) if self.high == 0 else Compare(n, "<=", self.high))
        out.extend(
            Compare(n, "!=", v) for v in sorted(self.out) if self.low < v and (self.high is None or v < self.high)
        )
        return out or [TRUE]


def _common(cases: Sequence[Case[Sizes]], facts: Facts) -> Known[Sizes] | None:
    """One answer for all the cases left, when each case's own facts make its answer equal to it.

    `a[3:]` on an axis of size `m + 2` is `m - 1` where `m >= 1` and 0
    where `m == 0`. With the fact `m <= 1`, neither case is ruled out, and
    each gives 0 where it holds.
    """
    if not all(isinstance(case.then, Known) for case in cases):
        return None
    regions: list[tuple[Facts, Sizes]] = []
    for case in cases:
        assert isinstance(case.then, Known)
        try:
            region = case.when.as_facts(facts)
        except Contradiction:
            # The case contradicts the facts: it never holds under them.
            continue
        except ValueError:
            # Any other refusal is no proof that the case never holds: nothing is decided.
            return None
        if region is None:
            return None
        regions.append((region, case.then.value))
    for _, candidate in regions:
        if all(
            len(shape) == len(candidate) and all(equal(a, b, region) for a, b in zip(candidate, shape, strict=True))
            for region, shape in regions
        ):
            return Known(candidate)
    return None


def _reduce(condition: Condition, facts: Facts, inner: bool = False) -> Condition:
    """The condition with what the facts settle taken out."""
    # From the parts up, so that each comparison is asked once: "and" is
    # decided where its parts are, as `AllOf.under` decides it, and "or" too.
    # A condition the facts leave as it was is kept, not built again.
    if isinstance(condition, (AllOf, AnyOf)):
        parts = [_reduce(part, facts, True) for part in condition.parts]
        same = all(new is old for new, old in zip(parts, condition.parts, strict=True))
        reduced = condition if same else (all_of(*parts) if isinstance(condition, AllOf) else any_of(*parts))
        if facts._high:
            if isinstance(reduced, AllOf) and len(reduced.parts) > 1 and _range_empty(reduced.parts, facts):
                return FALSE
            if (
                isinstance(reduced, AnyOf)
                and len(reduced.parts) > 1
                and _range_empty(tuple(negate(p) for p in reduced.parts), facts)
            ):
                return TRUE
        if (
            isinstance(reduced, (AllOf, AnyOf))
            and len(reduced.parts) > 1
            and (not inner or _is_small(reduced))
            and _cond_needs_smt(reduced, facts)
        ):
            from . import _smt

            verdict = _smt.prove_condition(facts._stated, reduced)
            if verdict is not None:
                return TRUE if verdict else FALSE
        return reduced
    verdict = condition.under(facts)
    if verdict is not None:
        return TRUE if verdict else FALSE
    return condition


def _range_empty(parts: Sequence[Condition], facts: Facts) -> bool:
    """Whether single-name comparisons among `parts` exhaust some bounded name's allowed values under `facts`."""
    grouped: dict[str, list[tuple[str, int]]] = {}
    for part in parts:
        bound = _bound(part)
        if bound is not None and bound[0] in facts._high:
            grouped.setdefault(bound[0], []).append((bound[1], bound[2]))
    for name, checks in grouped.items():
        span = _Range()
        span.low = facts._low.get(name, 0)
        span.high = facts._high[name]
        if facts._excluded and name in facts._excluded:
            span.out.update(facts._excluded[name])
        d = facts._divisors.get(name, 1) if facts._divisors else 1
        for op, value in checks:
            if not span.add(op, value):
                return True
        if d > 1:
            assert span.high is not None
            if span.low % d != 0:
                span.low += d - (span.low % d)
            while span.low <= span.high and span.low in span.out:
                span.low += d
            if span.low > span.high:
                return True
    return False


def _is_value_cases(parts: tuple[Dim | Split, ...]) -> bool:
    """Whether `Cases.parts` holds a single `Split` of non-shape answers (`Layout`, `Reshaped`, `bool`)."""
    return (
        len(parts) == 1
        and isinstance(parts[0], Split)
        and any(isinstance(c.then, Known) and not isinstance(c.then.value, tuple) for c in parts[0].cases)
    )


def _substitute_value(value: Any, sizes: Mapping[str, int]) -> Any:
    """Substitute integer sizes into a case answer (`Sizes`, `bool`, `Layout`, `Reshaped`)."""
    if isinstance(value, tuple):
        return tuple(substitute(d, sizes) for d in value)
    if hasattr(value, "_substitute"):
        return value._substitute(sizes)
    return value


def _tidy_values(cases: Iterable[Case[Any]]) -> list[Case[Any]]:
    """Simplify value cases: drop `FALSE`, put pins into each answer, and join equal answers by "or"."""
    whens: dict[Known[Any] | Refused, list[Condition]] = {}
    for case in cases:
        if case.when == FALSE:
            continue
        then = case.then
        fixed = case.when.pins()
        if fixed and isinstance(then, Known):
            try:
                then = Known(_substitute_value(then.value, fixed))
            except ValueError:
                continue
        whens.setdefault(then, []).append(case.when)
    return [
        Case(conditions[0] if len(conditions) == 1 else any_of(*conditions), then)
        for then, conditions in whens.items()
    ]


def _tidy(cases: Iterable[Case[Sizes]]) -> list[Case[Sizes]]:
    """Cases in their simplest spelling.

    A name the condition fixes is put into the answer (`n == 3` makes `n`
    the size 3), cases that never hold are dropped, and cases with the
    same answer are joined by "or".
    """
    # The conditions of each answer, in the order the answers first come;
    # each answer's are joined once, at the end, so the join is linear.
    whens: dict[Known[Sizes] | Refused, list[Condition]] = {}
    for case in cases:
        if case.when == FALSE:
            continue
        then = case.then
        fixed = case.when.pins()
        if fixed and isinstance(then, Known):
            try:
                then = Known(tuple(substitute(d, fixed) for d in then.value))
            except ValueError:
                # A size below 0: the case holds only where the operands are not sizes.
                continue
        whens.setdefault(then, []).append(case.when)
    return [
        Case(conditions[0] if len(conditions) == 1 else any_of(*conditions), then)
        for then, conditions in whens.items()
    ]
