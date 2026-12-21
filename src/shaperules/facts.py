"""Facts about names: bounds a client states once and every rule uses.

A name stands for any size, 0 included, so `a[0]` on an axis of size `n`
is not a proof. A client often knows more: an axis is never empty, a batch
has at most 64 rows, a mask selects at most the elements of its axis.
`Facts` holds that knowledge, and a rule given `facts=` proves its answer
for every assignment the facts allow:

    >>> import shaperules as sr
    >>> f = sr.Facts().at_least("n", 1)
    >>> sr.index(("n", 4), 0)
    Unknown(reason='index 0 needs n to be at least 1', likely=Known(value=(4,)))
    >>> sr.index(("n", 4), 0, facts=f)
    Known(value=(4,))

Without facts every rule answers as before. With them a `Known` or a
`Refused` holds only where the facts do: an assignment that breaks them is
not the rule's concern.

A run of axes can be empty as a name can be 0, and a fact says it is not:

    >>> sr.broadcast(("*B",), (1,)).likely
    Known(value=(Run('B'),))
    >>> sr.broadcast(("*B",), (1,), facts=sr.Facts().rank_at_least("B", 1))
    Known(value=(Run('B'),))
"""
from __future__ import annotations

import functools
from collections.abc import Callable, Iterator, Mapping, Sequence
from math import gcd, lcm
from typing import ParamSpec, TypeVar, cast

from . import forms
from ._context import ACTIVE
from ._read import as_integer
from .dims import (
    AnyDim,
    Dim,
    DimLike,
    Run,
    RunNotModelled,
    _integers,
    _run_sizes,
    dim,
    fmt,
    fmt_shape,
    names,
    normalize,
    sym,
)
from .forms import Floor, PolyForm
from .outcome import Unknown

# How many times the derived bounds are tightened before the facts are
# judged to contradict each other. A consistent set settles in about as
# many rounds as it has names.
_ROUNDS = 200
_OPERATORS = frozenset("+-*/() ")

P = ParamSpec("P")
R = TypeVar("R")


class Contradiction(ValueError):
    """Facts that contradict each other: no assignment of the names keeps to them all.

    A `ValueError`, as `Facts` documents it, of its own kind so that a
    caller who asks whether facts can hold together tells it from an
    argument the facts refuse.
    """


class Facts:
    """Facts about names, which every rule given them uses. Immutable.

    Build one by chaining; each method returns a new object:

        >>> import shaperules as sr
        >>> sr.Facts().at_least("n", 1).at_most("k", "n")
        Facts(n >= 1, k <= n)

    Seven kinds of fact are kept:

    - `name >= c`, for an integer `c`;
    - `name <= c`, for an integer `c`;
    - `name <= size`, for a size over other names, such as the number of
      elements a mask selects from an axis;
    - `name != value`, for an integer or another name;
    - `c` divides `name` (`name % c == 0`), for a positive integer `c`;
    - `name == size`, for an integer, another name, or a formula over other
      names, such as `b == 2*c`;
    - a run has at least `c` axes, for an integer `c`.

    A name whose least and greatest size meet is fixed to that value, two
    names each at most the other are fixed to one another, and a name equal
    to a formula over other names is fixed to that formula; `equal` states
    any of the three. The proofs write a fixed name as its value, as
    `simplify` does, so with `n == 1` the size `n*m` is `m`, and with
    `b == 2*c` the size `b` is `2*c`.

    The bounds the facts imply are worked out when they are stated:
    `k >= 3` and `k <= n` give `n >= 3`, `n != 0` gives `n >= 1`, and
    `n >= 1` with `4` dividing `n` gives `n >= 4`. Facts that contradict
    each other raise `ValueError` then, so a rule is never given an empty
    set of assignments to prove things about.

    A name with no fact may be any size, as without facts.
    """

    __slots__ = (
        "_stated",
        "_low",
        "_high",
        "_within",
        "_rank",
        "_fixed",
        "_excluded",
        "_neq",
        "_divisors",
        "_complex_names",
    )

    _stated: tuple[tuple[str, str, Dim], ...]
    _low: dict[str, int]
    _high: dict[str, int]
    _within: tuple[tuple[str, Dim], ...]
    _rank: dict[str, int]
    _fixed: dict[str, int | PolyForm]
    _excluded: dict[str, frozenset[int]]
    _neq: frozenset[tuple[str, str]]
    _divisors: dict[str, int]
    _complex_names: frozenset[str]

    def __init__(self) -> None:
        self._set(())

    def _set(self, stated: tuple[tuple[str, str, Dim], ...]) -> None:
        sizes = tuple(fact for fact in stated if fact[1] != _RANK)
        low, high, within, excluded, divisors, equations, neq_pairs = _derive(sizes)
        fixed = _fixed(low, high, within, equations, excluded, divisors)
        if equations or neq_pairs:
            # Two equations can pin a name that neither pinned alone, e.g. `a == b + 1` and `a == 2*b`.
            # Re-derive with any newly pinned integer bounds so bounds, exclusions, pairs and divisors stay in sync.
            extra: list[tuple[str, str, Dim]] = []
            for who, val in fixed.items():
                if isinstance(val, int) and (low.get(who, 0) != val or high.get(who) != val):
                    extra.append((who, ">=", val))
                    extra.append((who, "<=", val))
            if extra:
                low, high, within, excluded, divisors, equations, neq_pairs = _derive((*sizes, *extra))
                fixed = _fixed(low, high, within, equations, excluded, divisors)
        if fixed:
            _check_fixed(within, fixed, low, high, excluded, divisors, neq_pairs)
            within = _rewritten(within, fixed)
        pruned_neq: set[tuple[str, str]] = set()
        for a, b in neq_pairs:
            sa = fixed.get(a, forms.atom(a))
            sb = fixed.get(b, forms.atom(b))
            if isinstance(sa, int) and (nb := forms.as_name(sb)) is not None:
                excluded.setdefault(nb, set()).add(sa)
            elif isinstance(sb, int) and (na := forms.as_name(sa)) is not None:
                excluded.setdefault(na, set()).add(sb)
            elif (na := forms.as_name(sa)) is not None and (nb := forms.as_name(sb)) is not None:
                if na == nb:
                    raise Contradiction(f"the facts contradict each other: {a} cannot differ from {b}")
                high_a, high_b = high.get(na), high.get(nb)
                if not (
                    (high_a is not None and high_a < low.get(nb, 0))
                    or (high_b is not None and high_b < low.get(na, 0))
                ):
                    pruned_neq.add((na, nb) if na < nb else (nb, na))
        pruned_excluded: dict[str, frozenset[int]] = {}
        if excluded:
            for who, out in excluded.items():
                lower = low.get(who, 0)
                upper = high.get(who)
                d = divisors.get(who, 1)
                kept = frozenset(v for v in out if lower < v and (upper is None or v < upper) and v % d == 0)
                if kept:
                    pruned_excluded[who] = kept
        pruned_divisors = {who: d for who, d in divisors.items() if d > 1}
        complex_names = _complex_names(sizes, within, equations, pruned_excluded, pruned_divisors, pruned_neq)
        rank: dict[str, int] = {}
        for who, relation, bound in stated:
            if relation == _RANK:
                assert isinstance(bound, int)
                rank[who] = max(rank.get(who, 0), bound)
        object.__setattr__(self, "_stated", stated)
        object.__setattr__(self, "_low", low)
        object.__setattr__(self, "_high", high)
        object.__setattr__(self, "_within", within)
        object.__setattr__(self, "_rank", rank)
        object.__setattr__(self, "_fixed", fixed)
        object.__setattr__(self, "_excluded", pruned_excluded)
        object.__setattr__(self, "_neq", frozenset(pruned_neq))
        object.__setattr__(self, "_divisors", pruned_divisors)
        object.__setattr__(self, "_complex_names", complex_names)
        for who in dict.fromkeys(who for who, _ in within) if fixed else ():
            # `_derive` found each name's bounds as the rules read them, but over the facts as stated:
            # once the fixed names are written as their values, a bound may cancel further.
            least, most = self.bounds(who)
            if least is not None and most is not None and most < least:
                raise Contradiction(
                    f"the facts contradict each other: {who} would be at least {least} and at most {most}"
                )

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Facts are immutable: at_least and at_most return a new object")

    def __reduce__(self) -> tuple[Callable[[tuple[tuple[str, str, Dim], ...]], Facts], tuple[object, ...]]:
        # Pickled as the facts stated; what they imply is worked out again.
        return (_stated, (self._stated,))

    def __copy__(self) -> Facts:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> Facts:
        return self

    def _with(self, fact: tuple[str, str, Dim]) -> Facts:
        out = object.__new__(Facts)
        out._set((*self._stated, fact))
        return out

    def at_least(self, name: DimLike, bound: int) -> Facts:
        """These facts and `name >= bound`.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            bound: An integer.

        Returns:
            A new `Facts`.

        Raises:
            ValueError: When `name` is not one name, or the facts contradict
                each other.
        """
        bound = as_integer(bound)  # type: ignore[assignment]
        if type(bound) is not int:
            raise TypeError(f"a lower bound is an integer, not {bound!r}")
        return self._with((_name(name), ">=", bound))

    def at_most(self, name: DimLike, bound: DimLike) -> Facts:
        """These facts and `name <= bound`.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            bound: An integer, or a size over other names: `"n"`, `"2*n"`,
                the length of another mask.

        Returns:
            A new `Facts`.

        Raises:
            ValueError: When `name` is not one name, when `bound` mentions
                `name` or `ANY`, or when the facts contradict each other.
        """
        who = _name(name)
        bound = as_integer(bound)  # type: ignore[assignment]
        size = _size(bound) if type(bound) is not int else bound
        if isinstance(size, AnyDim):
            raise ValueError("a bound cannot be ANY")
        if isinstance(size, PolyForm) and who in names(size):
            raise ValueError(f"a fact cannot bound {who} by itself: {who} <= {fmt(size)}")
        return self._with((who, "<=", size))

    def equal(self, name: DimLike, value: DimLike) -> Facts:
        """These facts and `name == value`.

        A name fixed to an integer is `at_least` and `at_most` it, a name
        fixed to another name is `at_most` it both ways, and a name fixed
        to a formula over other names is written as that formula in every
        proof, as `simplify` writes it: with `n == 1`, `n*m` is `m`, with
        `n == m`, `n - m` is 0, and with `b == 2*c`, `b` is `2*c`.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            value: An integer, another name, or a formula over other names.

        Returns:
            A new `Facts`.

        Raises:
            TypeError: When `value` is not an integer or a formula, a bool
                among them.
            ValueError: When `name` is not one name, when `value` is `ANY`
                or mentions `name` inside a formula, or when the facts
                contradict each other.
        """
        who = _name(name)
        value = as_integer(value)  # type: ignore[assignment]
        if type(value) is str or type(value) is PolyForm:
            # Text is read as `dim` reads it: `"3"` is the integer 3, not a name.
            value = _size(value)
        if isinstance(value, AnyDim):
            raise ValueError("a fact cannot fix a name to ANY")
        if type(value) is int:
            mine = forms.atom(who)
            return self.at_least(mine, value).at_most(mine, value)
        if type(value) is not PolyForm:
            raise TypeError(f"a size is an integer or a formula, not {type(value).__name__}")
        other = forms.as_name(value)
        if other is not None:
            if who == other:
                return self
            # Each name passed on as a size, not as its text, which `parse` refuses for `k#1` or `if`.
            mine, theirs = forms.atom(who), forms.atom(other)
            return self.at_most(mine, theirs).at_most(theirs, mine)
        if who in forms.names(value):
            raise ValueError(f"a fact cannot fix {who} in terms of itself: {who} == {fmt(value)}")
        return self._with((who, "==", value))

    def not_equal(self, name: DimLike, value: DimLike) -> Facts:
        """These facts and `name != value`.

        For an integer `value`, `name != 0` is stored as the bound
        `name >= 1`, since a name is never negative, and a negative `value`
        changes nothing. With bounds that meet an excluded value, the bound
        tightens past it: `n >= 1` and `n != 1` give `n >= 2`.

        For another name, the pair is stored in alphabetical order so
        `not_equal("n", "m")` and `not_equal("m", "n")` are equal.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            value: An integer or another name.

        Returns:
            A new `Facts`.

        Raises:
            TypeError: When `value` is not an integer or a name, a bool
                among them.
            ValueError: When `name` is not one name, when `value` is `ANY`
                or a compound formula, or when the facts contradict each
                other (`n != n` raises `Contradiction`).
        """
        who = _name(name)
        value = as_integer(value)  # type: ignore[assignment]
        if type(value) is str or type(value) is PolyForm:
            value = _size(value)
        if isinstance(value, AnyDim):
            raise ValueError("a fact cannot compare a name with ANY")
        if type(value) is int:
            if value < 0:
                return self
            if value == 0:
                return self._with((who, ">=", 1))
            return self._with((who, "!=", value))
        if type(value) is not PolyForm:
            raise TypeError(f"an excluded value is an integer or one name, not {value!r}")
        other = forms.as_name(value)
        if other is None:
            raise ValueError(f"not_equal takes an integer or one name, not {fmt(value)}")
        if who == other:
            raise Contradiction(f"the facts contradict each other: {who} cannot differ from itself")
        a, b = (who, other) if who < other else (other, who)
        return self._with((a, "!=", forms.atom(b)))

    def multiple_of(self, name: DimLike, divisor: int) -> Facts:
        """These facts and "`divisor` divides `name`", `name % divisor == 0`.

        Args:
            name: A name, as text or as the size `sym` or `fresh` returns.
            divisor: A positive integer.

        Returns:
            A new `Facts`.

        Raises:
            TypeError: When `divisor` is not an integer, a bool among them.
            ValueError: When `name` is not one name, `divisor` is not
                positive, or the facts contradict each other.
        """
        who = _name(name)
        divisor = as_integer(divisor)  # type: ignore[assignment]
        if type(divisor) is not int:
            raise TypeError(f"a divisor is an integer, not {divisor!r}")
        if divisor <= 0:
            raise ValueError(f"the divisor must be positive: {divisor}")
        if divisor == 1:
            return self
        return self._with((who, _DIVIDES, divisor))

    def simplify(self, size: DimLike) -> Dim:
        """A size with each name the facts fix written as its value.

        A name is fixed to an integer when its least and greatest size are
        that integer, `at_least(n, 1).at_most(n, 1)`, and to another name
        when each is at most the other. Names fixed to one another are all
        written as the first of them in alphabetical order.

            >>> import shaperules as sr
            >>> sr.fmt(sr.Facts().equal("n", 1).simplify("n*m + n"))
            'm+1'
            >>> sr.fmt(sr.Facts().equal("n", "m").simplify("n - m + k"))
            'k'

        Args:
            size: A size or a formula.

        Returns:
            The size, an integer once no name is left.
        """
        value = dim(size) if not isinstance(size, int) or isinstance(size, bool) else size
        if not self._fixed or not isinstance(value, PolyForm):
            return value
        return normalize(forms.substitute(value, self._fixed))

    def rank_at_least(self, run: str | Run, bound: int) -> Facts:
        """These facts and "the run has at least `bound` axes".

        A run can be empty, as a name can be 0, so `broadcast(("*B",),
        (1,))` is `(*B,)` only when `B` has an axis. This fact makes it a
        proof.

        Args:
            run: The run: its name, `"B"` or `"*B"`, or a named `Run`.
            bound: A non-negative integer.

        Returns:
            A new `Facts`.

        Raises:
            ValueError: When `run` is not one named run, or `bound` is negative.
        """
        bound = as_integer(bound)  # type: ignore[assignment]
        if type(bound) is not int:
            raise TypeError(f"a rank is an integer, not {bound!r}")
        if bound < 0:
            raise ValueError(f"a rank is not negative: {bound}")
        return self._with((_run_name(run), _RANK, bound))

    def rank_low(self, run: str | Run) -> int:
        """The fewest axes the facts allow a run.

        Args:
            run: The run, as `rank_at_least` takes it.

        Returns:
            The bound, 0 for a run with no fact.
        """
        return self._rank.get(_run_name(run), 0)

    def low(self, name: DimLike) -> int:
        """The least size the facts allow a name.

        Args:
            name: A name.

        Returns:
            The bound, 0 for a name with no fact.
        """
        return self._low.get(_name(name), 0)

    def high(self, name: DimLike) -> int | None:
        """The greatest size the facts allow a name.

        Args:
            name: A name.

        Returns:
            The bound, or None when the facts give none.
        """
        return self._high.get(_name(name))

    def bounds(self, size: DimLike) -> tuple[int | None, int | None]:
        """The least and greatest value a size takes under the facts.

        `size` may also be a difference of sizes, such as `n - k`, which
        can be negative. A form is read as it is, however many terms it
        holds: the difference of two sizes may hold more than
        `forms.MAX_TERMS`, past which a size is `ANY`.

        Args:
            size: A size or a formula.

        Returns:
            `(least, greatest)`, either None where the facts give no bound.
            A bound holds for every assignment the facts allow; it need not
            be reached.
        """
        if type(size) is PolyForm or (isinstance(size, int) and not isinstance(size, bool)):
            value: Dim | int = size
        else:
            value = dim(size)
        original = value
        if self._fixed and isinstance(value, PolyForm):
            # The names the facts fix are written as their values first:
            # with n == 1 an interval cannot see that n*m - m is 0.
            value = forms.substitute(value, self._fixed)
        low, high, divided = _interval(value, self._low, self._high)
        if original is not value:
            # A formula substitution such as `n == m - 1` can bring in negative terms
            # that loosen the interval of `n*k` or `n*n`: keep the tighter of both,
            # whether or not the substituted one has an end (#224: `k*n + 1` with
            # `n == k - 1` and `1 <= k <= 2` is `k*k - k + 1`, at least 0, where
            # the original is at least 1).
            orig_low, orig_high, _ = _interval(original, self._low, self._high)
            if orig_low is not None and (low is None or orig_low > low):
                low = orig_low
            if orig_high is not None and (high is None or orig_high < high):
                high = orig_high
        if isinstance(value, PolyForm) and self._within:
            for swapped in _swaps(value, self._within, lower=True):
                found, _, _ = _interval(swapped, self._low, self._high)
                if found is not None and (low is None or found > low):
                    low = found
            for swapped in _swaps(value, self._within, lower=False):
                _, found, _ = _interval(swapped, self._low, self._high)
                if found is not None and (high is None or found < high):
                    high = found
        if divided and (low is None or high is None) and isinstance(value, PolyForm) and _mixed(value, self._within):
            # The interval bounds a division by itself, and finds no bound
            # for `n - n//2`, where `n` and `n//2` each grow: with the
            # division relaxed to its range it is at least `(2*n - n)/2`.
            if low is None and (relaxed := forms.relaxed(value, upper=False)) is not None:
                looser, times = relaxed
                least = self.bounds(looser)[0]
                low = None if least is None else -(-least // times)
            if high is None and (relaxed := forms.relaxed(value, upper=True)) is not None:
                looser, times = relaxed
                most = self.bounds(looser)[1]
                high = None if most is None else most // times
        return low, high

    def holds(
        self, sizes: Mapping[str, int] | Mapping[DimLike, int], runs: Mapping[str, Sequence[object]] | None = None
    ) -> bool:
        """Whether an assignment of sizes satisfies the facts.

        Each name given must keep to the bounds the facts imply for it, and
        each fact whose names are all given must hold. A fact about a name
        the assignment leaves out is not checked.

        Args:
            sizes: A size for each name, as `shaperules.dims.substitute`
                takes them: an integer, not negative.
            runs: The sizes of each run, by name, whose number of axes is
                checked against the facts about it. None checks none.

        Returns:
            True when no fact is broken.

        Raises:
            TypeError: When `sizes` or `runs` is not a mapping, or a size
                is not an integer, a bool among them.
            ValueError: When a size is negative.
        """
        sizes = _integers(sizes)
        if runs is not None and not isinstance(runs, Mapping):
            raise TypeError(f"runs is a mapping from names to sizes, not {type(runs).__name__}")
        for who, axes in _run_sizes(runs or {}).items():
            if len(axes) < self._rank.get(who, 0):
                return False
        for who, value in sizes.items():
            high = self._high.get(who)
            if value < self._low.get(who, 0) or (high is not None and value > high):
                return False
            if self._excluded and value in self._excluded.get(who, ()):
                return False
            if self._divisors and value % self._divisors.get(who, 1) != 0:
                return False
        if self._neq:
            rep_vals: dict[str, int] = {}
            for who, value in sizes.items():
                mapped = self._fixed.get(who)
                if mapped is None:
                    rep: str | None = who
                elif isinstance(mapped, PolyForm):
                    rep = forms.as_name(mapped)
                else:
                    rep = None
                if rep is not None:
                    if rep in rep_vals and rep_vals[rep] != value:
                        return False
                    rep_vals[rep] = value
            for a, b in self._neq:
                if a in rep_vals and b in rep_vals and rep_vals[a] == rep_vals[b]:
                    return False
        for who, relation, bound in self._stated:
            if relation == _RANK or who not in sizes:
                continue
            if relation == _DIVIDES:
                assert isinstance(bound, int)
                if sizes[who] % bound != 0:
                    return False
                continue
            if relation == "!=":
                if isinstance(bound, int):
                    if sizes[who] == bound:
                        return False
                else:
                    other = forms.as_name(bound)
                    if other is not None and other in sizes and sizes[who] == sizes[other]:
                        return False
                continue
            if isinstance(bound, int):
                value = bound
            elif isinstance(bound, AnyDim) or any(n not in sizes for n in names(bound)):
                continue
            else:
                value = forms.evaluate(bound, sizes)
            if (
                (relation == ">=" and sizes[who] < value)
                or (relation == "<=" and sizes[who] > value)
                or (relation == "==" and sizes[who] != value)
            ):
                return False
        return True

    def _step(self, form: PolyForm) -> int:
        """The gcd of the guaranteed multiples of `form`'s non-constant terms under `_divisors`."""
        return _form_divisor(form, self._divisors)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Facts) and set(self._stated) == set(other._stated)

    def __hash__(self) -> int:
        return hash(frozenset(self._stated))

    def __repr__(self) -> str:
        listing = ", ".join(
            f"len(*{who}) >= {fmt(bound)}"
            if relation == _RANK
            else f"{who} % {bound} == 0"
            if relation == _DIVIDES
            else f"{who} {relation} {fmt(bound)}"
            for who, relation, bound in self._stated
        )
        return f"Facts({listing})"


def _stated(stated: tuple[tuple[str, str, Dim], ...]) -> Facts:
    """The facts that state these, as a pickled `Facts` is read back."""
    out = object.__new__(Facts)
    out._set(stated)
    return out


def uses_facts(function: Callable[P, R]) -> Callable[P, R]:
    """Make a rule's `facts=` keyword the facts its size checks read, for the call.

    For a client that writes a rule of its own on the checks of
    `shaperules.dims`: give the function a keyword `facts: Facts | None =
    None` and decorate it. Rules it calls get the same facts.

    A rule that reads its shapes with `dims.ranked` answers `Unknown` for a
    shape with a run of axes, in place of the `RunNotModelled` raised.
    """

    @functools.wraps(function)
    def rule(*args: P.args, **kwargs: P.kwargs) -> R:
        facts = kwargs.get("facts")
        try:
            if facts is None:
                return function(*args, **kwargs)
            if not isinstance(facts, Facts):
                raise TypeError(f"facts must be a Facts object, not {facts!r}")
            token = ACTIVE.set(facts)
            try:
                return function(*args, **kwargs)
            finally:
                ACTIVE.reset(token)
        except RunNotModelled as met:
            return cast(R, _not_yet(function.__name__, met))

    return rule


def _given(facts: Facts | None, function: Callable[..., R], *args: object) -> R:
    """Call a function with the facts set, for a rule that is not decorated."""
    try:
        if facts is None:
            return function(*args)
        if not isinstance(facts, Facts):
            raise TypeError(f"facts must be a Facts object, not {facts!r}")
        token = ACTIVE.set(facts)
        try:
            return function(*args)
        finally:
            ACTIVE.reset(token)
    except RunNotModelled as met:
        return cast(R, _not_yet(function.__name__.removeprefix("general_"), met))


def _not_yet(rule: str, met: RunNotModelled) -> Unknown[object]:
    """The answer of a rule that has not learned runs, for a shape with one."""
    return Unknown(f"{rule} does not take a run of axes yet: {fmt_shape(met.shape)}")


_RANK = "rank>="
_DIVIDES = "%"


def _run_name(value: str | Run) -> str:
    """The one named run a fact is about."""
    if isinstance(value, Run):
        if value.name is None:
            raise ValueError("a fact is about a named run, not ANY_RUN")
        return value.name
    if isinstance(value, str):
        text = value.strip().removeprefix("*").strip()
        if text and text != "?" and not any(ch.isspace() for ch in text):
            # In NFKC form, as `Run` reads a name: `µ` is `μ`.
            return cast(str, Run(text).name)
    raise ValueError(f"a fact is about one named run, not {value!r}")


def _size(value: DimLike) -> Dim:
    """A size as a fact reads it: as `dim` does, and a fresh name's text `k#1` as that name."""
    if type(value) is str:
        try:
            return dim(value)
        except ValueError:
            text = value.strip()
            if "#" in text:
                prefix, suffix = text.split("#", 1)
                if suffix.isdigit() and sym(prefix):
                    return forms.atom(f"{forms.as_name(sym(prefix))}#{suffix}")
            raise
    return dim(value)


def _name(value: DimLike) -> str:
    """The one name a fact is about."""
    found = _size(value) if isinstance(value, (str, PolyForm)) else value
    single = forms.as_name(found)
    if single is not None:
        return single
    raise ValueError(f"a fact is about one name, not {value!r}")


def _derive(
    stated: tuple[tuple[str, str, Dim], ...],
) -> tuple[
    dict[str, int],
    dict[str, int],
    tuple[tuple[str, Dim], ...],
    dict[str, set[int]],
    dict[str, int],
    tuple[tuple[str, PolyForm], ...],
    set[tuple[str, str]],
]:
    """The least and greatest size of each name, `name <= size`, exclusions, divisors, equations and `!=` pairs."""
    low: dict[str, int] = {}
    high: dict[str, int] = {}
    within: list[tuple[str, Dim]] = []
    excluded: dict[str, set[int]] = {}
    neq_pairs: set[tuple[str, str]] = set()
    divisors: dict[str, int] = {}
    raw_equations: list[tuple[str, PolyForm]] = []
    max_bits = 64
    for who, relation, bound in stated:
        if isinstance(bound, int):
            max_bits = max(max_bits, bound.bit_length())
        if relation == ">=":
            assert isinstance(bound, int)
            low[who] = max(low.get(who, 0), bound)
        elif relation == "!=":
            if isinstance(bound, int):
                if bound >= 0:
                    excluded.setdefault(who, set()).add(bound)
            else:
                other = forms.as_name(bound)
                assert other is not None
                if who == other:
                    raise Contradiction(f"the facts contradict each other: {who} cannot differ from itself")
                neq_pairs.add((who, other) if who < other else (other, who))
        elif relation == _DIVIDES:
            assert isinstance(bound, int)
            divisors[who] = lcm(divisors.get(who, 1), bound)
        elif relation == "==":
            assert isinstance(bound, PolyForm)
            raw_equations.append((who, bound))
        elif isinstance(bound, int):
            high[who] = min(high.get(who, bound), bound)
        else:
            within.append((who, bound))
    plain = {(who, target) for who, bound in within if (target := forms.as_name(bound)) is not None}
    plain_eq = tuple(sorted((a, b) for a, b in plain if a < b and (b, a) in plain))
    equations: list[tuple[str, PolyForm]] = []
    unsolved: list[PolyForm] = []
    if raw_equations:
        # Resolve formula equalities into an idempotent (acyclic) substitution first so cyclic
        # systems such as `k == 2*m, m == 2*k` or `k == n+1, m == n+1, n == k*m` settle at once.
        sub, unsolved = _reduce_equations(raw_equations, plain_eq)
        for who, val in sub.items():
            if isinstance(val, int):
                low[who] = max(low.get(who, 0), val)
                high[who] = min(high.get(who, val), val)
            elif forms.as_name(val) is not None:
                mine, theirs = forms.atom(who), val
                other = forms.as_name(val)
                assert other is not None
                if (who, theirs) not in within:
                    within.append((who, theirs))
                if (other, mine) not in within:
                    within.append((other, mine))
            else:
                equations.append((who, val))
                if (who, val) not in within:
                    within.append((who, val))
                for other, rest in _negated_linear_bounds(val):
                    if isinstance(rest, int):
                        high[other] = min(high.get(other, rest), rest)
                    elif (other, rest) not in within:
                        within.append((other, rest))
        plain = {(who, target) for who, bound in within if (target := forms.as_name(bound)) is not None}
        plain_eq = tuple(sorted((a, b) for a, b in plain if a < b and (b, a) in plain))
    if excluded or divisors:
        _tighten_discrete(low, high, excluded, divisors)
    _check(low, high)
    # Caps guard against divergent non-linear cycles growing unboundedly during bound propagation.
    low_cap = max_bits + 256
    div_cap = max((d.bit_length() for d in divisors.values()), default=0) + 128
    # The bounds made of each bound with a name replaced by a size it is at most, made once.
    falling = {who for who, bound in within if _falls(bound)}
    tried = [(who, bound, _tried(bound, tuple(within), falling) if falling else ()) for who, bound in within]
    for _ in range(_ROUNDS):
        changed = False
        for who, bound, forms_tried in tried:
            most = _most(who, bound, forms_tried, low, high) if forms_tried else _interval(bound, low, high)[1]
            if most is not None and (who not in high or most < high[who]):
                high[who] = most
                changed = True
            single = forms.as_linear(bound)
            if single is not None:
                other, a, c = single
                if a > 0:
                    # who <= a * other + c, so other >= (who - c) / a, rounded up.
                    need = -((c - low.get(who, 0)) // a)
                    if need > low.get(other, 0) and (other in high or need.bit_length() <= low_cap):
                        low[other] = need
                        changed = True
                else:
                    # who <= a * other + c with a < 0, so (-a) * other <= c - who.
                    other_most = (c - low.get(who, 0)) // -a
                    if other not in high or other_most < high[other]:
                        high[other] = other_most
                        changed = True
        if equations and _propagate_equations(equations, low, high, excluded, divisors, low_cap, div_cap):
            changed = True
        if neq_pairs and _propagate_neq(neq_pairs, plain, low, high, excluded, low_cap):
            changed = True
        if (excluded or divisors) and plain_eq and _sync_plain_eq(plain_eq, excluded, divisors, div_cap):
            changed = True
        if (excluded or divisors) and _tighten_discrete(low, high, excluded, divisors):
            changed = True
        _check(low, high)
        if not changed:
            break
    else:
        raise Contradiction("the facts contradict each other: the bounds they imply never settle")
    for diff in unsolved:
        _check_zero(diff, low, high, divisors)
    has_non_int_within = any(isinstance(b, PolyForm) for _, b in within)
    needs_smt_check = (
        bool(unsolved)
        or len(equations) >= 2
        or (
            bool(equations)
            and (
                bool(divisors)
                or bool(excluded)
                or any(forms.as_name(b) is None for _, b in within if isinstance(b, PolyForm))
            )
        )
        or (
            has_non_int_within
            and (
                len(within) >= 3
                or bool(excluded)
                or bool(divisors)
                or any(_has_floor(b) for _, b in within if isinstance(b, PolyForm))
            )
        )
        or (
            bool(raw_equations)
            and any(_has_floor(b) or any(len(m) > 1 for m, _ in b.terms) for _, b in raw_equations)
        )
        or (bool(neq_pairs) and (bool(high) or bool(equations) or bool(raw_equations) or bool(within)))
    )
    if needs_smt_check:
        from . import _smt

        candidates: set[str] = set()
        for diff in unsolved:
            candidates.update(forms.names(diff))
        for who, expr in equations:
            candidates.add(who)
            candidates.update(forms.names(expr))
        for who, expr in raw_equations:
            candidates.add(who)
            candidates.update(forms.names(expr))
        if has_non_int_within and (len(within) >= 3 or bool(excluded) or bool(divisors)):
            for who, bound in within:
                if isinstance(bound, PolyForm):
                    candidates.add(who)
                    candidates.update(forms.names(bound))
        if neq_pairs:
            for left_name, right_name in neq_pairs:
                candidates.add(left_name)
                candidates.add(right_name)
        open_candidates = [n for n in candidates if low.get(n, 0) != high.get(n)]
        if open_candidates:
            verdict, pinned = _smt.unique_from_stated(stated, open_candidates)
            if verdict == "unsat":
                raise Contradiction("the facts contradict each other")
            if pinned:
                for who, val in pinned.items():
                    low[who] = max(low.get(who, 0), val)
                    high[who] = min(high.get(who, val), val)
                if neq_pairs:
                    _propagate_neq(neq_pairs, plain, low, high, excluded, low_cap)
                if excluded or divisors:
                    _tighten_discrete(low, high, excluded, divisors)
                _check(low, high)
        elif _smt.check_stated_sat(stated) is False:
            raise Contradiction("the facts contradict each other")
    return low, high, tuple(within), excluded, divisors, tuple(equations), neq_pairs


def _propagate_neq(
    neq_pairs: set[tuple[str, str]],
    plain: set[tuple[str, str]],
    low: dict[str, int],
    high: dict[str, int],
    excluded: dict[str, set[int]],
    low_cap: int,
) -> bool:
    """Propagate pinned exclusions and strict-inequality bounds across pairwise `a != b` facts."""
    changed = False
    for a, b in neq_pairs:
        if (a, b) in plain and (b, a) in plain:
            raise Contradiction(f"the facts contradict each other: {a} cannot equal and differ from {b}")
        if a in high and low.get(a, 0) == high[a]:
            val = high[a]
            if val not in excluded.get(b, ()):
                excluded.setdefault(b, set()).add(val)
                changed = True
        if b in high and low.get(b, 0) == high[b]:
            val = high[b]
            if val not in excluded.get(a, ()):
                excluded.setdefault(a, set()).add(val)
                changed = True
        if (a, b) in plain:
            need = low.get(a, 0) + 1
            if need > low.get(b, 0) and (b in high or need.bit_length() <= low_cap):
                low[b] = need
                changed = True
            if b in high:
                most = high[b] - 1
                if a not in high or most < high[a]:
                    high[a] = most
                    changed = True
        if (b, a) in plain:
            need = low.get(b, 0) + 1
            if need > low.get(a, 0) and (a in high or need.bit_length() <= low_cap):
                low[a] = need
                changed = True
            if a in high:
                most = high[a] - 1
                if b not in high or most < high[b]:
                    high[b] = most
                    changed = True
    return changed


def _complex_names(
    sizes: tuple[tuple[str, str, Dim], ...],
    within: tuple[tuple[str, Dim], ...],
    equations: tuple[tuple[str, PolyForm], ...],
    excluded: Mapping[str, frozenset[int]],
    divisors: Mapping[str, int],
    neq_pairs: set[tuple[str, str]],
) -> frozenset[str]:
    """Names coupled through equations, non-int inequalities, exclusions, divisors, or `!=` pairs."""
    seeds: set[str] = set(excluded) | set(divisors)
    adj: dict[str, set[str]] = {}
    for a, b in neq_pairs:
        seeds.add(a)
        seeds.add(b)
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    for who, relation, bound in sizes:
        if relation == "==" and isinstance(bound, PolyForm):
            group = [who, *forms.names(bound)]
            seeds.update(group)
            for a in group:
                adj.setdefault(a, set()).update(group)
        elif relation == "<=" and isinstance(bound, PolyForm):
            group = [who, *forms.names(bound)]
            seeds.update(group)
            for a in group:
                adj.setdefault(a, set()).update(group)
    for who, expr in equations:
        group = [who, *forms.names(expr)]
        seeds.update(group)
        for a in group:
            adj.setdefault(a, set()).update(group)
    for who, bound in within:
        if isinstance(bound, PolyForm):
            group = [who, *forms.names(bound)]
            seeds.update(group)
            for a in group:
                adj.setdefault(a, set()).update(group)
    if not seeds:
        return frozenset()
    visited = set(seeds)
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return frozenset(visited)


def _reduce_equations(
    raw_equations: Sequence[tuple[str, PolyForm]], plain_eq: Sequence[tuple[str, str]]
) -> tuple[dict[str, int | PolyForm], list[PolyForm]]:
    """Reduce formula equalities into an idempotent substitution map plus any unsolved zero-differences."""
    sub: dict[str, int | PolyForm] = {}
    parent: dict[str, str] = {}

    def root(who: str) -> str:
        while parent.get(who, who) != who:
            who = parent[who]
        return who

    for a, b in plain_eq:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    for who in list(parent):
        first = root(who)
        if first != who:
            sub[who] = forms.atom(first)
    unsolved: list[PolyForm] = []
    for who, expr in raw_equations:
        left = forms.substitute(forms.atom(who), sub)
        right = forms.substitute(expr, sub)
        diff = forms.sub(left, right)
        if not diff.terms:
            continue
        if forms.as_constant(diff) is not None or forms.provably_ne(left, right):
            raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        linear = forms.as_linear(diff)
        if linear is not None:
            name, coeff, const = linear
            if const % coeff != 0 or -const // coeff < 0:
                raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
            _add_fixed(sub, name, -const // coeff)
            continue
        left_name = forms.as_name(left)
        if left_name is not None and left_name not in sub and left_name not in forms.names(right):
            _add_fixed(sub, left_name, right)
            continue
        solved = _solve_unit(diff)
        if solved is not None:
            _add_fixed(sub, solved[0], solved[1])
            continue
        unsolved.append(diff)
    return sub, unsolved


def _check_zero(
    diff: PolyForm, low: Mapping[str, int], high: Mapping[str, int], divisors: Mapping[str, int]
) -> None:
    """Raise `Contradiction` when an unsolved equation `diff == 0` can never hold under the derived bounds."""
    d_low, d_high, _ = _interval(diff, low, high)
    if (d_low is not None and d_low > 0) or (d_high is not None and d_high < 0):
        raise Contradiction(f"the facts contradict each other: {fmt(diff)} cannot be 0")
    if divisors:
        step = _form_divisor(diff, divisors)
        if step > 1 and forms.constant(diff) % step != 0:
            raise Contradiction(f"the facts contradict each other: {fmt(diff)} cannot be 0")
    shifts = {x: least for x in forms.names(diff) if (least := low.get(x, 0)) > 0}
    if shifts and not _has_floor(diff):
        moved = forms.shifted(diff, shifts)
        if moved is not None:
            m_low, m_high = forms.lower_bound(moved), forms.upper_bound(moved)
            if (m_low is not None and m_low > 0) or (m_high is not None and m_high < 0):
                raise Contradiction(f"the facts contradict each other: {fmt(diff)} cannot be 0")


def _negated_linear_bounds(expr: PolyForm) -> list[tuple[str, Dim | int]]:
    """Bounds `other <= rest` implied by `expr >= 0` when `expr` has `-other + rest` with `other` alone."""
    out: list[tuple[str, Dim | int]] = []
    for mono, c in expr.terms:
        if c != -1 or len(mono) != 1 or not isinstance(mono[0], str):
            continue
        other = mono[0]
        if sum(1 for m, _ in expr.terms if other in m) != 1 or _inside_floor(expr, other):
            continue
        rest = PolyForm(tuple(term for term in expr.terms if term[0] != (other,)))
        const = forms.as_constant(rest)
        out.append((other, rest if const is None else const))
    return out


def _propagate_equations(
    equations: Sequence[tuple[str, PolyForm]],
    low: dict[str, int],
    high: dict[str, int],
    excluded: dict[str, set[int]],
    divisors: dict[str, int],
    low_cap: int,
    div_cap: int,
) -> bool:
    """Propagate bounds, exclusions and divisors across `who == expr` equalities."""
    changed = False
    for who, expr in equations:
        least = _interval(expr, low, high)[0]
        if least is not None and least > low.get(who, 0) and (who in high or least.bit_length() <= low_cap):
            low[who] = least
            changed = True
        if forms.constant(expr) == 0:
            step = _form_divisor(expr, divisors)
            if step > 1:
                new_d = lcm(divisors.get(who, 1), step)
                if new_d != divisors.get(who, 1) and new_d.bit_length() <= div_cap:
                    divisors[who] = new_d
                    changed = True
        single = forms.as_linear(expr)
        if single is not None:
            other, a, c = single
            if who in high:
                if a > 0:
                    most = (high[who] - c) // a
                    if other not in high or most < high[other]:
                        high[other] = most
                        changed = True
                else:
                    need = -((high[who] - c) // -a)
                    if need > low.get(other, 0) and (other in high or need.bit_length() <= low_cap):
                        low[other] = need
                        changed = True
            if who in excluded:
                for v in tuple(excluded[who]):
                    if (v - c) % a == 0:
                        ov = (v - c) // a
                        if ov >= 0 and ov not in excluded.get(other, ()):
                            excluded.setdefault(other, set()).add(ov)
                            changed = True
            if other in excluded:
                for ov in tuple(excluded[other]):
                    v = a * ov + c
                    if v >= 0 and v not in excluded.get(who, ()):
                        excluded.setdefault(who, set()).add(v)
                        changed = True
            d = divisors.get(who, 1)
            if d > 1:
                g = gcd(abs(a), d)
                if c % g != 0:
                    raise Contradiction(
                        f"the facts contradict each other: {who} is {fmt(expr)}, which is never a multiple of {d}"
                    )
                if c % d == 0:
                    need_d = d // g
                    if need_d > 1:
                        new_d = lcm(divisors.get(other, 1), need_d)
                        if new_d != divisors.get(other, 1) and new_d.bit_length() <= div_cap:
                            divisors[other] = new_d
                            changed = True
        elif (
            who in high
            and len(expr.terms) > 1
            and all(c > 0 for m, c in expr.terms if m)
            and not _has_floor(expr)
        ):
            expr_low = _interval(expr, low, high)[0]
            if expr_low is not None:
                for m, c in expr.terms:
                    if len(m) == 1 and isinstance(m[0], str):
                        other = m[0]
                        other_most = (high[who] - (expr_low - c * low.get(other, 0))) // c
                        if other not in high or other_most < high[other]:
                            high[other] = other_most
                            changed = True
    return changed


def _sync_plain_eq(
    plain_eq: Sequence[tuple[str, str]], excluded: dict[str, set[int]], divisors: dict[str, int], div_cap: int
) -> bool:
    """Share exclusions and divisors across pairs of names fixed equal to one another."""
    changed = False
    for a, b in plain_eq:
        if a in excluded or b in excluded:
            ea, eb = excluded.get(a, set()), excluded.get(b, set())
            if ea != eb:
                joined = ea | eb
                excluded[a] = set(joined)
                excluded[b] = set(joined)
                changed = True
        if a in divisors or b in divisors:
            da, db = divisors.get(a, 1), divisors.get(b, 1)
            if da != db:
                d = lcm(da, db)
                if d.bit_length() <= div_cap:
                    divisors[a] = d
                    divisors[b] = d
                    changed = True
    return changed


def _tighten_discrete(
    low: dict[str, int], high: dict[str, int], excluded: Mapping[str, set[int]], divisors: Mapping[str, int]
) -> bool:
    """Tighten `low` and `high` past excluded integers and onto multiples of each name's divisor."""
    changed = False
    for who, out in excluded.items():
        least = low.get(who, 0)
        if least in out:
            while least in out:
                least += 1
            low[who] = least
            changed = True
        if who in high:
            most = high[who]
            if most in out:
                while most in out:
                    most -= 1
                high[who] = most
                changed = True
    for who, d in divisors.items():
        if d <= 1:
            continue
        least = low.get(who, 0)
        upper = high.get(who)
        if upper is not None and upper == least and least % d != 0:
            raise Contradiction(
                f"the facts contradict each other: {who} would be {least}, which is not a multiple of {d}"
            )
        if least % d != 0:
            low[who] = least + (d - least % d)
            changed = True
        if upper is not None and upper % d != 0:
            high[who] = upper - (upper % d)
            changed = True
    return changed


def _form_divisor(form: PolyForm, divisors: Mapping[str, int], *, include_constant: bool = False) -> int:
    """The gcd of every term's guaranteed factor under `divisors`, 0 when no term qualifies."""
    step = 0
    for m, c in form.terms:
        if not m:
            if include_constant:
                step = gcd(step, c)
            continue
        factor = abs(c)
        for a in m:
            if isinstance(a, str):
                factor *= divisors.get(a, 1)
            else:
                inner = _form_divisor(a.inner, divisors, include_constant=True)
                if inner and inner % a.div == 0:
                    factor *= inner // a.div
        step = gcd(step, factor)
    return step


def _has_floor(form: PolyForm) -> bool:
    return any(isinstance(a, Floor) for mono, _ in form.terms for a in mono)


def _tried(bound: Dim, within: tuple[tuple[str, Dim], ...], falling: set[str]) -> tuple[PolyForm, ...]:
    """The bounds made of a bound with a name replaced by a size it is at most, as `bounds` tries them.

    So `n <= m - k` and `m <= k` give `n <= k - k`, which is 0. None are
    made where neither the bound nor the bounds of its names, and of
    theirs, has a negative coefficient: there each swap gives no less than
    the bounds of the names give already, and the swaps of many facts
    would cost far more than the rest.

    Args:
        bound: The size a name is at most.
        within: The facts `name <= size`.
        falling: The names at most a size with a negative coefficient.

    Returns:
        The bounds made, the bound itself left out; none for an integer.
    """
    if not isinstance(bound, PolyForm):
        return ()
    if not _falls(bound):
        near = set(forms.names(bound))
        near.update(name for who, size in within if who in near for name in names(size))
        if not near & falling:
            return ()
    return tuple(dict.fromkeys(form for form in _swaps(bound, within, lower=False) if form != bound))


def _falls(bound: Dim) -> bool:
    """Whether a size has a negative coefficient or constant, so that a swap in it may cancel or come back to a name."""
    return isinstance(bound, PolyForm) and any(c < 0 for _, c in bound.terms)


def _most(
    who: str, bound: Dim, tried: tuple[PolyForm, ...], low: Mapping[str, int], high: Mapping[str, int]
) -> int | None:
    """The greatest size `who <= bound` allows `who`, each name of the bound kept to its own facts.

    Args:
        who: The name.
        bound: The size it is at most, which does not hold `who`.
        tried: The bounds `_tried` makes of it.
        low: The least size of each name found so far.
        high: The greatest size of each name found so far.

    Raises:
        ValueError: When a bound comes back to `who` and leaves it no size:
            `k <= n - 1` and `n <= k` give `k <= k - 1`.
    """
    most = _interval(bound, low, high)[1]
    for form in tried:
        found = _greatest(who, form, low, high)
        if found is not None and (most is None or found < most):
            most = found
    return most


def _greatest(who: str, form: PolyForm, low: Mapping[str, int], high: Mapping[str, int]) -> int | None:
    """The greatest size `who <= form` allows `who`, where `form` may hold `who` itself.

    `who <= a*who + rest` is `(1 - a)*who <= rest`: for `a` below 1 a bound
    on `who`, and for `a` of 1 a contradiction when `rest` is always negative.
    """
    own = [(mono, c) for mono, c in form.terms if who in mono]
    if len(own) != 1 or own[0][0] != (who,) or _inside_floor(form, who):
        return _interval(form, low, high)[1]
    a = own[0][1]
    _, top, _ = _interval(PolyForm(tuple(term for term in form.terms if term[0] != (who,))), low, high)
    if top is None or a > 1:
        return _interval(form, low, high)[1]
    if a == 1:
        if top < 0:
            raise Contradiction(f"the facts contradict each other: {who} would be at most {fmt(form)}")
        return high.get(who)
    return top // (1 - a)


def _fixed(
    low: Mapping[str, int],
    high: Mapping[str, int],
    within: tuple[tuple[str, Dim], ...],
    equations: tuple[tuple[str, PolyForm], ...],
    excluded: Mapping[str, set[int]],
    divisors: Mapping[str, int],
) -> dict[str, int | PolyForm]:
    """The value of each name the facts fix: an integer, another name, or a formula over other names.

    A name is fixed to an integer when its bounds meet, to another name
    when each is at most the other (`n <= m` and `m <= n`), and to a
    formula when `equal` sets `name == formula`. The map is kept
    idempotent: no key appears in any value.
    """
    fixed: dict[str, int | PolyForm] = {who: least for who, least in low.items() if high.get(who) == least}
    for who, most in high.items():
        if most == 0:
            fixed[who] = 0
    plain = {(who, target) for who, bound in within if (target := forms.as_name(bound)) is not None}
    parent: dict[str, str] = {}

    def root(who: str) -> str:
        while parent.get(who, who) != who:
            who = parent[who]
        return who

    for who, other in sorted(plain):
        if (other, who) in plain and who not in fixed and other not in fixed:
            a, b = root(who), root(other)
            if a != b:
                parent[max(a, b)] = min(a, b)
    for who in list(parent):
        first = root(who)
        if first != who:
            fixed[who] = forms.atom(first)
    for who, expr in equations:
        left = forms.substitute(forms.atom(who), fixed)
        right = forms.substitute(expr, fixed)
        diff = forms.sub(left, right)
        if not diff.terms:
            continue
        const_val = forms.as_constant(diff)
        if const_val is not None:
            raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        if forms.provably_ne(left, right):
            raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        d_low, d_high, _ = _interval(diff, low, high)
        if (d_low is not None and d_low > 0) or (d_high is not None and d_high < 0):
            raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        if divisors:
            step = _form_divisor(diff, divisors)
            if step > 1 and forms.constant(diff) % step != 0:
                raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
        linear = forms.as_linear(diff)
        if linear is not None:
            name, coeff, const = linear
            if const % coeff != 0 or -const // coeff < 0:
                raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
            val = -const // coeff
            if (
                val < low.get(name, 0)
                or (name in high and val > high[name])
                or val in excluded.get(name, ())
                or val % divisors.get(name, 1) != 0
            ):
                raise Contradiction(f"the facts contradict each other: {who} cannot equal {fmt(expr)}")
            _add_fixed(fixed, name, val)
            continue
        left_name = forms.as_name(left)
        if left_name is not None and left_name not in fixed and left_name not in forms.names(right):
            _add_fixed(fixed, left_name, right)
            continue
        solved = _solve_unit(diff)
        if solved is not None:
            _add_fixed(fixed, solved[0], solved[1])
    return fixed


def _add_fixed(fixed: dict[str, int | PolyForm], name: str, value: int | PolyForm) -> None:
    """Record `name -> value` in `fixed` and substitute it into existing values, keeping the map idempotent."""
    if isinstance(value, PolyForm):
        const = forms.as_constant(value)
        if const is not None:
            value = const
        elif len(value.terms) > forms.MAX_TERMS or not forms.within(value):
            return
    updates: dict[str, int | PolyForm] = {}
    for k, existing in fixed.items():
        if isinstance(existing, PolyForm) and name in forms.names(existing):
            updated = forms.substitute(existing, {name: value})
            const = forms.as_constant(updated)
            if const is not None:
                updates[k] = const
            elif len(updated.terms) > forms.MAX_TERMS or not forms.within(updated):
                return
            else:
                updates[k] = updated
    fixed.update(updates)
    fixed[name] = value


def _solve_unit(diff: PolyForm) -> tuple[str, PolyForm] | None:
    """Solve `diff == 0` for a name whose reduced coefficient is 1 or -1 and that appears nowhere else in `diff`."""
    g = gcd(*(c for _, c in diff.terms))
    if g > 1:
        diff = PolyForm(tuple((m, c // g) for m, c in diff.terms))
    candidates: list[tuple[str, int]] = []
    for mono, c in diff.terms:
        if abs(c) != 1 or len(mono) != 1 or not isinstance(mono[0], str):
            continue
        name = mono[0]
        if sum(1 for m, _ in diff.terms if name in m) == 1 and not _inside_floor(diff, name):
            candidates.append((name, c))
    if not candidates:
        return None
    name, coeff = max(candidates, key=lambda pair: pair[0])
    rest = PolyForm(tuple(term for term in diff.terms if term[0] != (name,)))
    return name, forms.neg(rest) if coeff == 1 else rest


def _check_fixed(
    within: tuple[tuple[str, Dim], ...],
    fixed: Mapping[str, int | PolyForm],
    low: Mapping[str, int],
    high: Mapping[str, int],
    excluded: Mapping[str, set[int]],
    divisors: Mapping[str, int],
    neq_pairs: set[tuple[str, str]],
) -> None:
    """Check inequalities, exclusions, `!=` pairs and divisors once fixed names are written as their values."""
    for a, b in neq_pairs:
        sa = forms.substitute(forms.atom(a), fixed)
        sb = forms.substitute(forms.atom(b), fixed)
        if sa == sb:
            raise Contradiction(f"the facts contradict each other: {a} cannot differ from {b}")
    for who, bound in within:
        if isinstance(bound, AnyDim):
            continue
        sub_who = forms.substitute(forms.atom(who), fixed)
        sub_bound = forms.const(bound) if isinstance(bound, int) else forms.substitute(bound, fixed)
        diff = forms.sub(sub_bound, sub_who)
        _, top, _ = _interval(diff, low, high)
        if top is not None and top < 0:
            raise Contradiction(f"the facts contradict each other: {who} cannot be at most {fmt(bound)}")
    for who, val in fixed.items():
        if isinstance(val, int):
            if val in excluded.get(who, ()):
                raise Contradiction(f"the facts contradict each other: {who} cannot be {val}")
            d = divisors.get(who, 1)
            if d > 1 and val % d != 0:
                raise Contradiction(
                    f"the facts contradict each other: {who} would be {val}, which is not a multiple of {d}"
                )
        else:
            d = divisors.get(who, 1)
            if d > 1:
                step = _form_divisor(val, divisors)
                shared = gcd(step, d)
                if shared > 1 and forms.constant(val) % shared != 0:
                    raise Contradiction(
                        f"the facts contradict each other: {who} is {fmt(val)}, which is never a multiple of {d}"
                    )


def _rewritten(
    within: tuple[tuple[str, Dim], ...], fixed: Mapping[str, int | PolyForm]
) -> tuple[tuple[str, Dim], ...]:
    """The facts `name <= size` over the names left once the fixed ones are written as their values."""
    out: list[tuple[str, Dim]] = []
    for who, bound in within:
        value = fixed.get(who)
        if isinstance(value, int):
            continue
        if isinstance(bound, PolyForm):
            bound = forms.substitute(bound, fixed)
        if value is not None:
            single = forms.as_name(value)
            if single is not None:
                who = single
            else:
                linear = forms.as_linear(value)
                if linear is None or linear[1] != 1 or isinstance(bound, AnyDim):
                    continue
                who = linear[0]
                if linear[2]:
                    bound = (
                        bound - linear[2]
                        if isinstance(bound, int)
                        else forms.sub(bound, forms.const(linear[2]))
                    )
        if isinstance(bound, PolyForm):
            const = forms.as_constant(bound)
            if const is not None:
                bound = const
            elif who in forms.names(bound):
                continue
        if (who, bound) not in out:
            out.append((who, bound))
    return tuple(out)


def _check(low: Mapping[str, int], high: Mapping[str, int]) -> None:
    for who, most in high.items():
        least = low.get(who, 0)
        if most < least:
            raise Contradiction(f"the facts contradict each other: {who} would be at least {least} and at most {most}")


def _interval(
    value: Dim, low: Mapping[str, int], high: Mapping[str, int]
) -> tuple[int | None, int | None, bool]:
    """The least and greatest value of a formula when each name keeps to its bounds, and whether it holds a division.

    Every atom is at least 0, so a product of atoms runs from the product
    of their least values to the product of their greatest. A division is
    bounded by itself, which `Facts.bounds` relaxes where that finds no
    bound; it is told here, where every atom is read anyway.
    """
    if isinstance(value, int):
        return value, value, False
    if isinstance(value, AnyDim):
        return None, None, False
    least: int | None = 0
    most: int | None = 0
    divided = False
    for mono, c in value.terms:
        small: int = 1
        large: int | None = 1
        for atom in mono:
            if isinstance(atom, str):
                a, b = low.get(atom, 0), high.get(atom)
            else:
                divided = True
                a, b = _atom_interval(atom, low, high)
            small *= a
            large = 0 if b == 0 or large == 0 else None if large is None or b is None else large * b
        if c > 0:
            least = None if least is None else least + c * small
            most = None if most is None or large is None else most + c * large
        else:
            least = None if least is None or large is None else least + c * large
            most = None if most is None else most + c * small
    return least, most, divided


def _mixed(value: PolyForm, within: tuple[tuple[str, Dim], ...]) -> bool:
    """Whether relaxing the divisions of a form may bound it where its interval did not.

    A relaxed term keeps its sign, so a form whose terms over names all
    have one sign stays unbounded on the side its interval was: the
    unbounded name is still in a term of that sign. A fact `name <= size`
    is tried in place of a name, which may be inside a division only
    before it is relaxed, so with such facts the relaxation is tried.
    """
    if within:
        return True
    signs = {c > 0 for m, c in value.terms if m}
    return len(signs) == 2


def _atom_interval(atom: str | Floor, low: Mapping[str, int], high: Mapping[str, int]) -> tuple[int, int | None]:
    if isinstance(atom, str):
        return low.get(atom, 0), high.get(atom)
    least, most, _ = _interval(atom.inner, low, high)
    return (
        0 if least is None else max(0, least // atom.div),
        None if most is None else most // atom.div,
    )


def _swaps(value: PolyForm, within: tuple[tuple[str, Dim], ...], lower: bool, depth: int = 2) -> Iterator[PolyForm]:
    """The formula with a name replaced by a size it is at most, where that gives a bound.

    For a lower bound a name whose terms all have a negative coefficient is
    replaced, for an upper bound one whose terms all have a positive one:
    `n - k` with `k <= n` is at least `n - n`, which is 0. Every other
    atom of such a term is at least 0, so the term only moves one way as
    the name grows. A name inside a division is left alone.
    """
    if depth == 0:
        return
    for who, bound in within:
        if isinstance(bound, AnyDim):
            continue
        signs = {c < 0 for mono, c in value.terms if who in mono}
        if signs != {lower} or _inside_floor(value, who):
            continue
        swapped = forms.substitute(value, {who: bound})
        yield swapped
        yield from _swaps(swapped, within, lower, depth - 1)


def _inside_floor(value: PolyForm, who: str) -> bool:
    return any(isinstance(a, Floor) and who in forms.names(a.inner) for mono, _ in value.terms for a in mono)
