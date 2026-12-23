"""Sizes: plain integers, formulas over names, and the size nothing is known about.

A `Dim` is the size of one axis:

- an `int` when it is known;
- a canonical form (`shaperules.forms.PolyForm`) when it is a formula over
  names, `n`, `2*n + 1`, `(n + 1) // 2`, `h*w + 1`;
- `ANY` when nothing is known about it.

A name stands for one non-negative integer, the same one wherever it
appears. So `n` equals `n`, and `n + 1` never equals `n`. `ANY` is the
opposite: two `ANY` sizes are not known to be equal, even to each other.

Arithmetic keeps sizes canonical, so a constant is always an `int` and two
formulas that are equal as polynomials compare equal with `==`. A result
with more than `forms.MAX_TERMS` terms is `ANY`, and so is a division
nested more than `forms.MAX_DEPTH` deep or holding more than
`forms.MAX_ATOMS` atoms written out: no formula is ever approximated.

A shape is a tuple of sizes, and it may hold one `Run` among them: some
axes, of any number, zero included. `("*B", "n", 3)` is some axes, then
`n`, then 3. A run's name stands for one tuple of sizes, the same wherever
it appears, as a size's name stands for one integer.
"""
from __future__ import annotations

import ast
import itertools
import keyword
import sys
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final, TypeAlias, TypeVar, cast

from . import forms
from ._context import ACTIVE
from ._read import as_integer, integer, is_bool, is_scalar_int
from .forms import PolyForm

if TYPE_CHECKING:
    from .facts import Facts


class AnyDim:
    """The size nothing is known about. Use the one instance, `ANY`."""

    __slots__ = ()
    _instance: AnyDim | None = None

    def __new__(cls) -> AnyDim:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "ANY"

    def __reduce__(self) -> tuple[type[AnyDim], tuple[()]]:
        return (AnyDim, ())


ANY: Final = AnyDim()
"""A size nothing is known about, not even that it equals itself."""

Dim: TypeAlias = int | PolyForm | AnyDim
"""The size of one axis: an integer, a formula over names, or `ANY`."""

DimLike: TypeAlias = int | str | PolyForm | AnyDim
"""What the functions of this library accept for a size.

A string is a formula, read by `parse`: `"n"`, `"2*n+1"`, `"(n+1)//2"`,
`"h*w + 1"`, and `"?"` for `ANY`.
"""

@dataclass(frozen=True, slots=True)
class Run:
    """A run of axes in a shape: a tuple of sizes of any length, zero included.

    Written `*B` in a shape, as `("*B", "n", 3)` or `"*B, n, 3"`. A run's
    name stands for one tuple, the same wherever the name appears, so
    `(*B, n)` and `(*B, 1)` line up axis by axis. A shape holds at most one
    run.

    Attributes:
        name: The name of the run. None for `ANY_RUN`, the run nothing is
            known about: two of them are not known to be one tuple, even
            when they are the same object. A name is read in Unicode's
            NFKC form, as `sym` reads a size's name: `Run("µ")`, with the
            micro sign, is `Run("μ")`, with the Greek letter.
    """

    name: str | None

    def __post_init__(self) -> None:
        if self.name is not None and type(self.name) is not str:
            raise TypeError(f"a run's name is text or None, not {type(self.name).__name__}")
        if self.name is not None and not self.name.isascii():
            # Read in NFKC form, as `sym` reads a size's name: `*µ` is the run `*μ`.
            object.__setattr__(self, "name", unicodedata.normalize("NFKC", self.name))
        if self.name is not None and not _readable(self.name):
            raise ValueError(f"not a run name: {self.name!r}; the run *B is Run('B')")

    def __repr__(self) -> str:
        return "ANY_RUN" if self.name is None else f"Run({self.name!r})"


ANY_RUN: Final = Run(None)
"""A run of axes nothing is known about, not even that it equals itself."""

Sizes: TypeAlias = tuple[Dim, ...]
"""A shape with no run: one size per axis, so its rank is known."""

Shape: TypeAlias = tuple[Dim | Run, ...]
"""The shape of an array: one size per axis, and at most one `Run` among them."""

ShapeLike: TypeAlias = Sequence[DimLike | Run]
"""What the functions of this library accept for a shape: a `tuple` or a `list` of sizes. A text `"*B"` is a run.

The rules take exactly a `tuple` or a `list` (docs/reference/arguments.md): a `range`, a namedtuple or `bytes`,
which the type admits, raise `UnsupportedArgument`, as does a generator or a set, which it does not.
"""


class RunNotModelled(ValueError):
    """A run of axes met by a rule or a type that does not take one yet.

    `ranked` raises it. A rule decorated with `shaperules.facts.uses_facts`
    answers `Unknown` in its place, so a rule that has not learned runs is
    never wrong about one. Elsewhere, as in `Layout(...)`, it is the
    `ValueError` the caller sees.

    Attributes:
        shape: The shape with the run.
    """

    def __init__(self, shape: Shape) -> None:
        super().__init__(f"a run of axes is not modelled here yet: {fmt_shape(shape)}")
        self.shape = shape


_fresh_ids = itertools.count(1)


def normalize(value: PolyForm | int | AnyDim) -> Dim:
    """Bring a size to its one spelling.

    A form is taken to be canonical, as every function of
    `shaperules.forms` returns it.

    Args:
        value: An integer, a form, or `ANY`.

    Returns:
        An `int` for a constant, `ANY` for a form of more than
        `forms.MAX_TERMS` terms, else the form itself. The depth and the
        atoms of its divisions are checked where they are made, by
        `floordiv`.
    """
    if isinstance(value, PolyForm):
        terms = value.terms
        if len(terms) > 1:
            return ANY if len(terms) > forms.MAX_TERMS else value
        if not terms:
            return 0
        if not terms[0][0]:
            return terms[0][1]
    return value


def sym(name: str) -> Dim:
    """A named size: one non-negative integer, the same wherever the name appears.

    Args:
        name: The name. Any non-empty text without spaces; a dotted name
            (`pkg.mod.N`) is fine. It is read in Unicode's NFKC form, as
            Python and `parse` read a name: the micro sign `µ` is the Greek
            letter `μ`.

    Returns:
        The size `name`.

    Raises:
        ValueError: When the name is empty or holds whitespace.
        TypeError: When the name is not text.
    """
    if type(name) is not str:
        raise TypeError(f"a size's name is text, not {type(name).__name__}")
    if not name.isascii():
        name = unicodedata.normalize("NFKC", name)
    if not _readable(name):
        raise ValueError(f"not a size name: {name!r}")
    return forms.atom(name)


def _readable(name: str) -> bool:
    """Whether `parse` reads a name back as written: Python identifiers that are not keywords, joined by dots.

    Args:
        name: The name, as `sym` keeps it.

    Returns:
        True for `n`, `n_1` and `pkg.mod.N`; False for a name from `fresh`
        (`k#1`), for `if` and `None`, and for `n.if`.
    """
    return all(part.isidentifier() and not keyword.iskeyword(part) for part in name.split("."))


def fresh(label: str = "d") -> Dim:
    """A named size no other call returns.

    For a length that is fixed but not known yet, such as how many elements
    a mask selects: it equals itself and is not known to equal anything
    else.

    Args:
        label: A prefix for the generated name, to make it readable.

    Returns:
        A new named size, `label#1`, `label#2`, and so on.
    """
    if type(label) is not str:
        raise TypeError(f"a size's label is text, not {type(label).__name__}")
    if not label.isascii():
        label = unicodedata.normalize("NFKC", label)
    if not _readable(label):
        raise ValueError(f"not a size label: {label!r}")
    return forms.atom(f"{label}#{next(_fresh_ids)}")


def dim(value: DimLike) -> Dim:
    """Read a size from what a caller wrote.

    Args:
        value: An integer, a formula as text, a form, or `ANY`.

    Returns:
        The size, in its one spelling.

    Raises:
        ValueError: When an integer is negative or a text is not a formula.
        TypeError: When the value is none of the accepted kinds.
    """
    if type(value) is PolyForm:
        # The common case first: a form that is no constant and not too large.
        terms = value.terms
        if (len(terms) > 1 or (terms and terms[0][0])) and len(terms) <= forms.MAX_TERMS:
            return value
    if is_bool(value):
        raise TypeError("a size is an integer, a formula or ANY, not a bool")
    if type(value) is int:
        if value < 0:
            raise ValueError(f"a size is not negative: {value}")
        return value
    if type(value) is str:
        return parse(value)
    if type(value) is PolyForm or type(value) is AnyDim:
        out = normalize(value)
        if isinstance(out, int) and out < 0:
            raise ValueError(f"a size is not negative: {out}")
        return out
    if is_scalar_int(value):
        whole = int(cast(Any, value))
        if whole < 0:
            raise ValueError(f"a size is not negative: {whole}")
        return whole
    if isinstance(value, Run):
        raise TypeError(f"a run of axes is not a size: {fmt(value)} is written in a shape")
    raise TypeError(f"a size is an integer, a formula or ANY, not {type(value).__name__}")


def shape(*dims: DimLike | Run) -> Shape:
    """Build a shape from its sizes.

    Args:
        *dims: The size of each axis, as `dim` reads it, and at most one
            run, as a `Run` or a text `"*B"`.

    Returns:
        The shape.
    """
    return as_shape(dims)


def as_shape(value: ShapeLike | str) -> Shape:
    """Read a shape from what a caller wrote.

    Args:
        value: The sizes, in order, or one text that lists them:
            `"batch, n, 3"` is `("batch", "n", 3)`. A run is a `Run` or a
            text `"*B"`, and `"*?"` is `ANY_RUN`: `"*B, n, 3"` is
            `(Run("B"), "n", 3)`.

    Returns:
        The shape.

    Raises:
        ValueError: When a size is not one, or the shape holds two runs.
        TypeError: When the value is not a sequence or a text, or a size
            is not of a kind `dim` reads.
    """
    items: Sequence[DimLike | Run]
    kind = type(value)
    if kind is str:
        items = listed(cast(str, value))
    elif kind is tuple or kind is list:
        items = value
    else:
        torch = sys.modules.get("torch")
        if torch is not None and kind is getattr(torch, "Size", None):
            items = tuple(value)
        else:
            raise TypeError(f"a shape is a tuple, a list or a text, not {kind.__name__}")
    try:
        # Most shapes hold sizes only. `dim` refuses a run, and the loop below reads it.
        return tuple(map(dim, items))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        pass
    out: list[Dim | Run] = []
    for d in items:
        if isinstance(d, Run) or (isinstance(d, str) and d.lstrip().startswith("*")):
            out.append(_run(d))
        else:
            out.append(dim(d))
    shape = tuple(out)
    if sum(isinstance(d, Run) for d in shape) > 1:
        raise ValueError(f"a shape holds at most one run of axes: {fmt_shape(shape)}")
    return shape


def listed(text: str) -> list[str]:
    """The items of a shape written as text: `"(n, (m+1)//2)"` is `["n", "(m+1)//2"]`.

    Args:
        text: The sizes separated by commas, in parentheses or not.

    Returns:
        The text of each item.

    Raises:
        ValueError: When an item is empty, as in `"(n,,3)"`. One comma
            after the last item is read, as in `"(n,)"`.
        TypeError: When the value is not text.
    """
    if not isinstance(text, str):
        raise TypeError(f"listed reads a shape written as text, not {type(text).__name__}: {text!r}")
    body = text.strip()
    if body.startswith("(") and body.endswith(")"):
        depth = 0
        for i, ch in enumerate(body):
            depth += (ch == "(") - (ch == ")")
            if depth == 0:
                if i == len(body) - 1:
                    body = body[1:-1]
                break
    parts = [part.strip() for part in body.split(",")]
    if parts[-1] == "":
        parts.pop()
    if "" in parts:
        raise ValueError(f"a shape has an empty item: {text!r}")
    return parts


def _run(value: Run | str) -> Run:
    if isinstance(value, Run):
        return value
    name = value.strip()[1:].strip()
    return ANY_RUN if name == "?" else Run(name)


def ranked(value: ShapeLike | str) -> Sizes:
    """Read a shape that must have no run, for a rule that does not take one yet.

    Args:
        value: The shape, as `as_shape` reads it.

    Returns:
        The shape, one size per axis.

    Raises:
        RunNotModelled: When the shape holds a run. A rule decorated with
            `uses_facts` answers `Unknown` in its place.
    """
    out = as_shape(value)
    if any(isinstance(d, Run) for d in out):
        raise RunNotModelled(out)
    return cast(Sizes, out)


def run_at(value: Shape) -> int | None:
    """Where a shape's run is.

    Args:
        value: The shape.

    Returns:
        The index of the run among the entries, or None for a shape
        without one.
    """
    kinds = list(map(type, value))
    return kinds.index(Run) if Run in kinds else None


def any_run(shapes: Iterable[Shape]) -> bool:
    """Whether any of the shapes holds a run.

    Args:
        shapes: The shapes.

    Returns:
        True when one of them holds a run.
    """
    return Run in map(type, itertools.chain.from_iterable(shapes))


def run_names(value: Shape) -> tuple[str, ...]:
    """The names of the runs a shape holds: none, or one.

    Args:
        value: The shape.

    Returns:
        The name of its run, unless it has none or holds `ANY_RUN`.
    """
    return tuple(d.name for d in value if isinstance(d, Run) and d.name is not None)


def _as_run(value: Run | str) -> Run:
    """A run, given as a `Run` or as its name: `"B"`, `"*B"`, and `"*?"` for `ANY_RUN`."""
    if isinstance(value, Run):
        return value
    if isinstance(value, str):
        name = value.strip().removeprefix("*").strip()
        return ANY_RUN if name == "?" else Run(name)
    raise TypeError(f"a run is a Run or its name as text, not {type(value).__name__}")


def _known_facts(facts: Facts | None) -> Facts | None:
    """The facts a size check reads: those given, else those of the rule being answered, if any.

    Args:
        facts: The facts given, or None.

    Returns:
        The facts, or None when there are none.

    Raises:
        TypeError: When `facts` is neither a `Facts` nor None.
    """
    if facts is None:
        return ACTIVE.get()
    from .facts import Facts

    if not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    return facts


def rank_low(run: Run | str, facts: Facts | None = None) -> int:
    """The fewest axes a run can have.

    Args:
        run: The run, as a `Run` or as its name, `"B"` or `"*B"`.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        0, unless the facts state more with `Facts.rank_at_least`.

    Raises:
        TypeError: When `run` is neither a `Run` nor text, or `facts` is
            neither a `Facts` nor None.
        ValueError: When a text is not a run's name.
    """
    run = _as_run(run)
    known = _known_facts(facts)
    if run.name is None:
        return 0
    return 0 if known is None else known.rank_low(run.name)


def same_run(a: Run | str, b: Run | str) -> bool:
    """Whether two runs are provably one tuple of sizes.

    Args:
        a: One run, as a `Run` or as its name, `"B"` or `"*B"`.
        b: The other.

    Returns:
        True for two runs of one name. `ANY_RUN` is not known to be any
        run, itself included.

    Raises:
        TypeError: When a run is neither a `Run` nor text.
        ValueError: When a text is not a run's name.
    """
    a, b = _as_run(a), _as_run(b)
    return a.name is not None and a.name == b.name


def is_known(value: DimLike) -> bool:
    """Whether a size is a plain integer.

    Args:
        value: The size, as `dim` reads it: `"3"` is known, `"n"` is not.

    Returns:
        True for an `int`.

    Raises:
        TypeError: When the value is not a size, a bool among them.
        ValueError: When it is a negative integer, or a text that is not a formula.
    """
    return isinstance(dim(value), int)


def names(value: DimLike | ShapeLike) -> tuple[str, ...]:
    """The names of sizes a size or a shape mentions, each once, sorted.

    Args:
        value: A size, as `dim` reads it (`"n+m"` is a size), or a shape,
            a tuple or a list of sizes and at most one run.

    Returns:
        The names. A run's name is not among them: `run_names` gives it.

    Raises:
        TypeError: When the value is neither a size nor a shape.
        ValueError: When a text is not a formula.
    """
    if type(value) is PolyForm:
        return forms.names(value)
    if isinstance(value, (tuple, list)) and not isinstance(value, (PolyForm, forms.Floor)):
        found: set[str] = set()
        for d in value:
            if type(d) is PolyForm:
                found.update(forms.names(d))
            elif isinstance(d, str) and d.lstrip().startswith("*"):
                _run(d)
            elif not isinstance(d, (Run, int, AnyDim)):
                found.update(forms.names(dim(d)))
        return tuple(sorted(found))
    if isinstance(value, str) and value.lstrip().startswith("*"):
        _run(value)
        return ()
    return forms.names(dim(value))  # type: ignore[arg-type]


def _poly(value: Dim | int) -> PolyForm:
    assert not isinstance(value, AnyDim)
    return forms.const(value) if isinstance(value, int) else value


def add(a: DimLike, b: DimLike) -> Dim:
    """The sum of two sizes.

    Args:
        a: The first size.
        b: The second size.

    Returns:
        The sum, or `ANY` when either is `ANY`.
    """
    x, y = dim_or_int(a), dim_or_int(b)
    if isinstance(x, AnyDim) or isinstance(y, AnyDim):
        return ANY
    if isinstance(x, int) and isinstance(y, int):
        return x + y
    return normalize(forms.add(_poly(x), _poly(y)))


def neg(a: DimLike) -> Dim | int:
    """The negation of a size, for use inside a sum.

    Args:
        a: The size.

    Returns:
        The negated formula (not a size by itself), or `ANY`.
    """
    x = dim_or_int(a)
    if isinstance(x, int):
        return -x
    if isinstance(x, AnyDim):
        return ANY
    return forms.neg(x)


def sub(a: DimLike, b: DimLike) -> Dim:
    """The difference of two sizes.

    The result is a formula: `sub("n", 1)` is `n - 1`, which is -1 when `n`
    is 0. A rule that subtracts checks the bounds itself.

    Args:
        a: The size to subtract from.
        b: The size to subtract.

    Returns:
        The difference, or `ANY` when either is `ANY`.
    """
    x, y = dim_or_int(a), dim_or_int(b)
    if isinstance(x, AnyDim) or isinstance(y, AnyDim):
        return ANY
    if isinstance(x, int) and isinstance(y, int):
        return x - y
    return normalize(forms.sub(_poly(x), _poly(y)))


def _difference(a: Dim | int, b: Dim | int) -> int | PolyForm:
    """`a - b` of two sizes that are not `ANY`, kept whole: never `ANY`, however many terms it holds.

    `sub` reads a difference of more than `forms.MAX_TERMS` terms as `ANY`,
    as it does any size. A comparison and its bounds read the difference
    itself: `n <= x0 + ... + x63` holds 64 terms on the right, and both
    its negation, `n >= x0 + ... + x63 + 1`, and the difference of its
    sides hold 65.
    """
    if isinstance(a, int) and isinstance(b, int):
        return a - b
    difference = forms.sub(_poly(a), _poly(b))
    value = forms.as_constant(difference)
    return difference if value is None else value


def mul(a: DimLike, b: DimLike) -> Dim:
    """The product of two sizes, expanded: `(n + 1)*m` is `m*n + m`.

    Args:
        a: The first size.
        b: The second size.

    Returns:
        The product, or `ANY` when either is `ANY` or the product has more
        than `forms.MAX_TERMS` terms. A product with a known 0 is 0
        whatever the other size is.
    """
    x, y = dim_or_int(a), dim_or_int(b)
    if (isinstance(x, int) and x == 0) or (isinstance(y, int) and y == 0):
        return 0
    if isinstance(x, AnyDim) or isinstance(y, AnyDim):
        return ANY
    if isinstance(x, int) and isinstance(y, int):
        return x * y
    if isinstance(x, int):
        x, y = y, x
    if isinstance(y, int):
        return x if y == 1 else forms.scale(_poly(x), y)
    return normalize(forms.mul(_poly(x), y))


def prod(dims: Iterable[DimLike]) -> Dim:
    """The product of sizes: the number of elements of a shape.

    Args:
        dims: The sizes.

    Returns:
        The product, 1 for no sizes, `ANY` when a size is `ANY` (and none
        is 0) or the product has too many terms.
    """
    out: Dim = 1
    for d in dims:
        out = mul(out, d)
    return out


def floordiv(a: DimLike, b: int) -> Dim:
    """A size divided by a positive integer, rounded down.

    Args:
        a: The size.
        b: The divisor.

    Returns:
        The quotient: exact where every term divides (`4*n // 2` is `2*n`),
        else a formula with a division in it (`(n + 1) // 2`), `ANY` for
        `ANY`, and `ANY` where the divisions would nest more than
        `forms.MAX_DEPTH` deep or the formula hold more than
        `forms.MAX_ATOMS` atoms written out.

    Raises:
        ValueError: When the divisor is not positive.
    """
    b = integer(b, "the divisor")
    if b <= 0:
        raise ValueError(f"the divisor must be positive: {b}")
    x = dim_or_int(a)
    if isinstance(x, AnyDim):
        return ANY
    if isinstance(x, int):
        return x // b
    out = normalize(forms.floor_div(x, b))
    if isinstance(out, PolyForm) and not forms.within(out):
        return ANY
    return out


def exact_div(a: DimLike, b: DimLike) -> Dim | None:
    """A size divided by another when the division leaves no remainder.

    The quotient holds wherever the divisor is not 0: `n*k / n` is `k`, and
    at `n = 0` there is no quotient to speak of. A caller that needs the
    division to exist checks the divisor with `at_least(b, 1)`.

    Args:
        a: The dividend.
        b: The divisor.

    Returns:
        The quotient: a formula `q` with `q * b == a` as polynomials. None
        when no such formula was found, the divisor is a known 0, or either
        side is `ANY`.
    """
    x, y = dim_or_int(a), dim_or_int(b)
    if isinstance(x, AnyDim) or isinstance(y, AnyDim):
        return None
    if isinstance(y, int) and y == 0:
        return None
    if isinstance(x, int) and isinstance(y, int):
        return x // y if x % y == 0 else None
    quotient = forms.exact_div(_poly(x), _poly(y))
    return None if quotient is None else normalize(quotient)


def dim_or_int(value: DimLike | int) -> Dim | int:
    """Like `dim`, but a negative integer is let through.

    For the terms of a sum, where `-1` is a legal operand.

    Args:
        value: An integer of either sign, a formula as text, a form, or `ANY`.

    Returns:
        The integer or the size.
    """
    if type(value) is int:
        return value
    value = as_integer(value)  # type: ignore[assignment]
    return value if type(value) is int else dim(value)


def _read(value: DimLike | int) -> Dim | int:
    """A size or a formula as the helpers below take it: what `dim_or_int` reads, the common kinds first."""
    kind = type(value)
    if kind is int or kind is PolyForm or kind is AnyDim:
        return cast("Dim | int", value)
    return dim_or_int(value)


def _has_floor(form: PolyForm) -> bool:
    return any(isinstance(a, forms.Floor) for mono, _ in form.terms for a in mono)


def _needs_smt(expr: Dim | int, known: Facts | None, *, check_frobenius: bool = False) -> bool:
    if not isinstance(expr, PolyForm):
        return False
    for mono, _ in expr.terms:
        if len(mono) > 1 or any(isinstance(a, forms.Floor) for a in mono):
            return True
    if known is not None and known._complex_names and any(n in known._complex_names for n in forms.names(expr)):
        return True
    if check_frobenius:
        from . import _smt

        return _smt.frobenius_candidate(expr)
    return False


def equal(a: DimLike, b: DimLike, facts: Facts | None = None) -> bool:
    """Whether two sizes are equal for every assignment of their names.

    Args:
        a: The first size, as `dim` reads it: `"n+m"` is a size.
        b: The second size.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when they are provably equal. False means "not proven": `n`
        and `m` may be equal, and `ANY` is not known to equal anything.

    Raises:
        TypeError: When `facts` is neither a `Facts` nor None.
    """
    a, b = _read(a), _read(b)
    known = _known_facts(facts)
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return False
    if a == b:
        return True
    diff = _difference(a, b)
    if known is None:
        if isinstance(diff, PolyForm) and _has_floor(diff):
            from . import _smt

            return _smt.prove_poly((), diff, "==", 0) is True
        return False
    if known.bounds(diff) == (0, 0):
        return True
    # The bounds of a difference can be looser than those of each side:
    # the facts pin both to one value.
    low, high = known.bounds(a)
    if low is not None and low == high and known.bounds(b) == (low, high):
        return True
    if _needs_smt(diff, known):
        from . import _smt

        return _smt.prove_poly(known._stated, diff, "==", 0) is True
    return False


def _neq_pair(diff: PolyForm) -> tuple[str, str] | None:
    """Return `(min(x, y), max(x, y))` when `diff` is `c*x - c*y` for two names `x`, `y`."""
    if len(diff.terms) != 2:
        return None
    (m1, c1), (m2, c2) = diff.terms
    if c1 != -c2 or len(m1) != 1 or len(m2) != 1:
        return None
    a, b = m1[0], m2[0]
    if not isinstance(a, str) or not isinstance(b, str):
        return None
    return (a, b) if a < b else (b, a)


def unequal(a: DimLike, b: DimLike, facts: Facts | None = None) -> bool:
    """Whether two sizes differ for every assignment of their names.

    Args:
        a: The first size, as `dim` reads it.
        b: The second size.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when no assignment makes them equal: `3` and `4`, `n` and
        `n + 1`, `2*n` and `2*n + 1`. False means "not proven".

    Raises:
        TypeError: When `facts` is neither a `Facts` nor None.
    """
    a, b = _read(a), _read(b)
    known = _known_facts(facts)
    if isinstance(a, AnyDim) or isinstance(b, AnyDim):
        return False
    if isinstance(a, int) and isinstance(b, int):
        return a != b
    if isinstance(a, int):
        return not can_be(b, a, known)
    if isinstance(b, int):
        return not can_be(a, b, known)
    if forms.provably_ne(a, b):
        return True
    if known is None:
        diff = _difference(a, b)
        if not _needs_smt(diff, None, check_frobenius=True):
            return False
        from . import _smt

        return _smt.prove_poly((), diff, "!=", 0) is True
    if known._fixed:
        sa, sb = known.simplify(a), known.simplify(b)
        if isinstance(sa, int):
            return not can_be(sb, sa, known)
        if isinstance(sb, int):
            return not can_be(sa, sb, known)
        if not isinstance(sa, AnyDim) and not isinstance(sb, AnyDim):
            if forms.provably_ne(sa, sb):
                return True
            a, b = sa, sb
    diff = _difference(a, b)
    if known._neq and isinstance(diff, PolyForm):
        pair = _neq_pair(diff)
        if pair is not None and pair in known._neq:
            return True
    low, high = known.bounds(diff)
    if (low is not None and low > 0) or (high is not None and high < 0):
        return True
    if isinstance(diff, PolyForm):
        if known._divisors:
            step = known._step(diff)
            if step > 1 and forms.constant(diff) % step != 0:
                return True
        if known._excluded:
            linear = forms.as_linear(diff)
            if linear is not None:
                name, coeff, const = linear
                if const % coeff == 0 and -const // coeff in known._excluded.get(name, ()):
                    return True
    (low_a, high_a), (low_b, high_b) = known.bounds(a), known.bounds(b)
    if (high_a is not None and low_b is not None and high_a < low_b) or (
        high_b is not None and low_a is not None and high_b < low_a
    ):
        return True
    if _needs_smt(diff, known, check_frobenius=True):
        from . import _smt

        return _smt.prove_poly(known._stated, diff, "!=", 0) is True
    return False


def can_be(value: DimLike, target: int, facts: Facts | None = None) -> bool:
    """Whether a size may equal an integer for some assignment of its names.

    Args:
        value: The size, as `dim` reads it.
        target: The integer.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        False only when the size provably never has this value. `ANY` may
        be anything.

    Raises:
        TypeError: When `target` is not an integer, a bool or a float among
            them, or `facts` is neither a `Facts` nor None.
    """
    value = _read(value)
    target = integer(target, "a value")
    known = _known_facts(facts)
    if isinstance(value, AnyDim):
        return target >= 0
    if isinstance(value, int):
        return value == target
    if not forms.can_equal(value, target):
        return False
    if known is not None:
        low, high = known.bounds(value)
        if (low is not None and target < low) or (high is not None and target > high):
            return False
        fixed = known.simplify(value)
        if isinstance(fixed, int):
            return fixed == target
        if isinstance(fixed, PolyForm):
            value = fixed
            if not forms.can_equal(value, target):
                return False
        if known._excluded:
            linear = forms.as_linear(value)
            if linear is not None:
                name, a, c = linear
                if (target - c) % a == 0 and (target - c) // a in known._excluded.get(name, ()):
                    return False
        if known._divisors:
            step = known._step(value)
            if step > 1 and (target - forms.constant(value)) % step != 0:
                return False
    diff = _difference(value, target)
    if _needs_smt(diff, known, check_frobenius=True):
        from . import _smt

        if _smt.prove_poly(known._stated if known is not None else (), diff, "!=", 0) is True:
            return False
    return True


def at_least(value: DimLike, bound: int, facts: Facts | None = None) -> bool:
    """Whether a size is provably no smaller than an integer.

    Every size is at least 0. Beyond that, the proof is the form's own
    lower bound: `n + 2` is at least 2, `n` is not known to be at least 1,
    unless the facts say so.

    Args:
        value: The size, as `dim` reads it.
        bound: The integer to compare with.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when the size is at least `bound` for every assignment.

    Raises:
        TypeError: When `bound` is not an integer, a bool or a float among
            them, or `facts` is neither a `Facts` nor None.
    """
    value = _read(value)
    bound = integer(bound, "a bound")
    known = _known_facts(facts)
    if bound <= 0:
        return True
    if isinstance(value, AnyDim):
        return False
    if isinstance(value, int):
        return value >= bound
    low = bounds(value, known)[0]
    if low is not None and low >= bound:
        return True
    if _needs_smt(value, known):
        from . import _smt

        return _smt.prove_poly(known._stated if known is not None else (), value, ">=", bound) is True
    return False


def at_most(value: DimLike, bound: int, facts: Facts | None = None) -> bool:
    """Whether a size is provably no larger than an integer.

    Args:
        value: The size, as `dim` reads it.
        bound: The integer to compare with.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when the size is at most `bound` for every assignment.

    Raises:
        TypeError: When `bound` is not an integer, a bool or a float among
            them, or `facts` is neither a `Facts` nor None.
    """
    value = _read(value)
    bound = integer(bound, "a bound")
    known = _known_facts(facts)
    if isinstance(value, AnyDim):
        return False
    if isinstance(value, int):
        return value <= bound
    high = bounds(value, known)[1]
    if high is not None and high <= bound:
        return True
    if _needs_smt(value, known):
        from . import _smt

        return _smt.prove_poly(known._stated if known is not None else (), value, "<=", bound) is True
    return False


def never_negative(value: DimLike | int, facts: Facts | None = None) -> bool:
    """Whether a difference of sizes is at least 0 for every assignment.

    `at_least(value, 0)` holds for every size, which is never negative.
    This reads `value` as a difference, which may be: `n - 1` is not
    proven, `n - n//2` is, and `ANY` proves nothing, as its sign is not
    known. A caller for which `ANY` is a size, and so not negative, says
    so itself.

    Past `bounds`, which adds up the least value of each term and finds
    none for `m*n - 2*m + 1`, since `-2*m` alone has none, each name is
    written as its least size under the facts plus a new name: for
    `n >= 2` it is `m*q + 1`, with `q` standing for `n - 2`, at least 1.
    A term of `d` names so written becomes `2**d` terms, and past
    `forms.MAX_TERMS` this gives up. A form with a floored division is left
    to `bounds`.

    Args:
        value: A size or a formula of either sign, as `dim` reads it, or an
            integer.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when the value is at least 0 for every assignment the facts
        allow. False means "not proven".

    Raises:
        TypeError: When `facts` is neither a `Facts` nor None.
    """
    value = _read(value)
    known = _known_facts(facts)
    if isinstance(value, AnyDim):
        return False
    if isinstance(value, int):
        return value >= 0
    low = bounds(value, known)[0]
    if (low is not None and low >= 0) or _never_negative_shifted(value, known):
        return True
    if _needs_smt(value, known):
        from . import _smt

        return _smt.prove_poly(known._stated if known is not None else (), value, ">=", 0) is True
    return False


def never_positive(value: DimLike | int, facts: Facts | None = None) -> bool:
    """Whether a difference of sizes is at most 0 for every assignment.

    The mirror of `never_negative`: `-n` and `n//2 - n` are never positive,
    `ANY` is not known to be.

    Args:
        value: A size or a formula of either sign, as `dim` reads it, or an
            integer.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        True when the value is at most 0 for every assignment the facts
        allow. False means "not proven".

    Raises:
        TypeError: When `facts` is neither a `Facts` nor None.
    """
    value = _read(value)
    known = _known_facts(facts)
    if isinstance(value, AnyDim):
        return False
    if isinstance(value, int):
        return value <= 0
    high = bounds(value, known)[1]
    if (high is not None and high <= 0) or _never_negative_shifted(forms.neg(value), known):
        return True
    if _needs_smt(value, known):
        from . import _smt

        return _smt.prove_poly(known._stated if known is not None else (), value, "<=", 0) is True
    return False


def _never_negative_shifted(value: PolyForm, known: Facts | None) -> bool:
    """Whether a form is at least 0 with each name written as its least size under the facts plus a new name."""
    if known is None or any(isinstance(a, forms.Floor) for m, _ in value.terms for a in m):
        return False
    moved = forms.shifted(value, {x: low for x in forms.names(value) if (low := known.low(forms.atom(x)))})
    least = None if moved is None else forms.lower_bound(moved)
    return least is not None and least >= 0


def bounds(value: DimLike, facts: Facts | None = None) -> tuple[int | None, int | None]:
    """The least and greatest value of a size, or of a difference of sizes.

    Without facts every name is at least 0 and has no upper bound, so `n`
    is `(0, None)` and `n - 1` is `(None, None)`.

    Args:
        value: The size or formula, as `dim` reads it, or a negative
            integer.
        facts: Facts about the names. None reads the facts of the rule
            being answered, if any.

    Returns:
        `(least, greatest)`, either None where there is no bound.

    Raises:
        TypeError: When `facts` is neither a `Facts` nor None.
    """
    value = _read(value)
    known = _known_facts(facts)
    if isinstance(value, int):
        return value, value
    if isinstance(value, AnyDim):
        return None, None
    if known is not None:
        return known.bounds(value)
    return forms.lower_bound(value), forms.upper_bound(value)


def substitute(value: DimLike, sizes: Mapping[str, int] | Mapping[DimLike, int]) -> Dim:
    """Replace names by integers.

    Args:
        value: The size, as `dim` reads it.
        sizes: A size for some or all of the names: an integer, not
            negative. A name is given as text or as the size `sym` or
            `fresh` returns.

    Returns:
        The size with those names replaced: an `int` once every name has a
        value, a smaller formula otherwise. `ANY` stays `ANY`.

    Raises:
        ValueError: When the names given make the size negative, or never
            a size whatever the names left are (`c - a - 4` with `c` 3), a
            size given is negative, or a name is given a size twice.
        TypeError: When a size given is not an integer, or a name is not
            text or a name's size.
    """
    return _substitute(_read(value), _integers(sizes))


def _integers(sizes: Mapping[str, int] | Mapping[DimLike, int]) -> Mapping[str, int]:
    """The sizes given for names, each checked to be an integer that is not negative.

    Args:
        sizes: A size for each of some names. A name is text, read in NFKC
            form as `sym` reads it, or the size `sym` or `fresh` returns.

    Returns:
        The sizes by name, each an `int`.

    Raises:
        TypeError: When `sizes` is not a mapping, a size is not an integer
            (a bool among them), or a name is not text or a name's size.
        ValueError: When a size is negative, a name's size is not one
            name, or two spellings of one name are given two sizes.
    """
    if not isinstance(sizes, Mapping):
        raise TypeError(f"the sizes are a mapping from names to integers, not {type(sizes).__name__}")
    for name, size in sizes.items():
        if type(size) is not int or size < 0 or type(name) is not str or not name.isascii():
            break
    else:
        return cast("Mapping[str, int]", sizes)
    out: dict[str, int] = {}
    for name, size in sizes.items():
        who = _size_name(name)
        if type(size) is not int:
            if not is_scalar_int(size):
                raise TypeError(f"the size of {who} is an integer, not {type(size).__name__}: {size!r}")
            size = int(cast(Any, size))
        if size < 0:
            raise ValueError(f"the size of {who} is not negative: {size}")
        if out.setdefault(who, size) != size:
            raise ValueError(f"{who} is given two sizes: {out[who]} and {size}")
    return out


def _size_name(name: object) -> str:
    """The name a size is given for: text, as `sym` reads it, or the size of one name."""
    if isinstance(name, str):
        return name if name.isascii() else unicodedata.normalize("NFKC", name)
    if isinstance(name, PolyForm):
        single = forms.as_name(name)
        if single is None:
            raise ValueError(f"a size is given for one name, not for {fmt(name)}")
        return single
    raise TypeError(f"a name is text or the size sym returns, not {type(name).__name__}: {name!r}")


def _substitute(value: Dim, sizes: Mapping[str, int]) -> Dim:
    if isinstance(value, (int, AnyDim)):
        return value
    if all(name in sizes for name in forms.names(value)):
        result = forms.evaluate(value, sizes)
        if result < 0:
            raise ValueError(f"{fmt(value)} is negative for these sizes")
        return result
    out = normalize(forms.substitute(value, sizes))
    if (isinstance(out, int) and out < 0) or (isinstance(out, PolyForm) and forms.never_size(out)):
        raise ValueError(f"{fmt(value)} is negative for these sizes, whatever the other names are")
    return out


def substitute_shape(
    value: Shape,
    sizes: Mapping[str, int] | Mapping[DimLike, int],
    runs: Mapping[str, Sequence[DimLike]] | None = None,
) -> Shape:
    """Replace names by integers in every size of a shape, and runs by their sizes.

    Args:
        value: The shape.
        sizes: A size for some or all of the names, as `substitute` takes them.
        runs: The sizes of some or all of the runs, by name: `{"B": (2, 3)}`
            makes `(*B, n)` the shape `(2, 3, n)`. Their sizes are replaced
            too.

    Returns:
        The shape with those names and runs replaced.

    Raises:
        ValueError: When the names given make a size negative, or never a
            size whatever the names left are, or a size given is negative.
        TypeError: When a size given is not an integer, or a name is not
            text or a name's size.
    """
    sizes = _integers(sizes)
    named = {} if runs is None else _run_sizes(runs)
    out: list[Dim | Run] = []
    for d in value:
        if not isinstance(d, Run):
            out.append(_substitute(_read(d), sizes))
        elif d.name is not None and d.name in named:
            out.extend(_substitute(dim(x), sizes) for x in named[d.name])
        else:
            out.append(d)
    return tuple(out)


_V = TypeVar("_V")


def _run_sizes(runs: Mapping[str, _V]) -> Mapping[str, _V]:
    """The sizes of runs by name, each name read in NFKC form as `Run` reads it."""
    if all(not isinstance(name, str) or name.isascii() for name in runs):
        return runs
    return {unicodedata.normalize("NFKC", name) if isinstance(name, str) else name: v for name, v in runs.items()}


def fmt(value: DimLike | Run, display: Callable[[str], str] | None = None) -> str:
    """A size as text: `3`, `n`, `2*n+1`, `(n+1)//2`, `h*w`, `?`. A run is `*B`, or `*?`.

    Args:
        value: The size, as `dim` reads it, or a run, as a `Run` or a
            text `"*B"`.
        display: Maps a name to the text shown for it. None shows names as
            they are.

    Returns:
        The text. `parse` reads it back to the same size when every name
        is Python identifiers that are not keywords, joined by dots, and
        `display` is None. `sym` takes other names, `if` or `k#1`, which
        `parse` refuses; a name from `fresh` is deliberately one of them.

    Raises:
        TypeError: When the value is not a size or a run. A bool is not
            a size, as `dim` says.
        ValueError: When a text is not a formula or a run.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if type(value) is PolyForm:
        return forms.format_form(value, display)
    if isinstance(value, AnyDim):
        return "?"
    if isinstance(value, Run):
        if value.name is None:
            return "*?"
        return "*" + (value.name if display is None else display(value.name))
    if isinstance(value, PolyForm):
        return forms.format_form(value, display)
    if isinstance(value, str) and value.lstrip().startswith("*"):
        return fmt(_run(value), display)
    return fmt(dim(value), display)


def fmt_shape(value: ShapeLike | str, display: Callable[[str], str] | None = None) -> str:
    """A shape as text, the way NumPy prints one: `(3, n, 2*n+1)`, `(n,)`, `()`, `(*B, n)`.

    Args:
        value: The shape, as `as_shape` reads it: `("n", 3)` is a shape.
        display: Maps a name to the text shown for it, a run's name too.

    Returns:
        The text. `as_shape` reads it back to the same shape when every
        name is one `parse` reads back, as `fmt` says, and `display` is
        None.

    Raises:
        TypeError: When a size is not one.
        ValueError: When a text is not a formula or a run.
    """
    if isinstance(value, str):
        value = as_shape(value)
    elif type(value) is not tuple:
        value = tuple(value)
    if len(value) == 1:
        return f"({fmt(value[0], display)},)"
    return "(" + ", ".join(fmt(d, display) for d in value) + ")"


@lru_cache(maxsize=1024)
def parse(text: str) -> Dim:
    """Read a size from a formula.

    The formula is integers, names, `+`, `-`, `*`, `//` by a positive
    integer, and parentheses. `?` alone is `ANY`. A name is a Python
    identifier that is not a keyword, optionally dotted, read in NFKC form
    as Python reads it.

    Args:
        text: The formula, such as `"n"`, `"2*n+1"`, `"(n+1)//2"`, `"h*w"`.

    Returns:
        The size. A formula of more than `forms.MAX_TERMS` terms, once
        multiplied out, is `ANY`, and so is a division too large to keep,
        as `floordiv` says.

    Raises:
        ValueError: When the text is not such a formula (a `#`, which
            Python reads as a comment, among them), or is negative
            whatever its names are (`"-3"`, `"-n-1"`).
        TypeError: When the value is not text: `dim` reads an integer.
    """
    value = _formula(text)
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"a size is not negative: {text!r}")
        return value
    if isinstance(value, PolyForm) and forms.never_size(value):
        raise ValueError(f"a size is not negative, and this formula always is: {text!r}")
    return value


@lru_cache(maxsize=1024)
def _formula(text: str) -> Dim:
    """A formula read as `parse` reads it, of either sign: `"-m-1"` is the form `-m-1`, `"-2"` the integer -2.

    A stride written as text is read this way. It raises as `parse` does,
    but never for the formula's sign.
    """
    if not isinstance(text, str):
        raise TypeError(f"a formula is text, not {type(text).__name__}: dim reads a size of any kind")
    source = text.strip()
    if source == "?":
        return ANY
    if source.startswith("*"):
        raise ValueError(f"{text!r} is a run of axes, not a size: it is written in a shape, as ('{source}', 'n')")
    if "#" in source:
        # Python reads the rest as a comment: `k#1`, a name `fresh` made, would be `k`.
        raise ValueError(f"not a size formula: {text!r}; # is not part of one")
    try:
        tree = ast.parse(source, mode="eval")
        value = _fold(tree.body, text)
    except SyntaxError as error:
        raise ValueError(f"not a size formula: {text!r}") from error
    except RecursionError:
        raise ValueError(f"a size formula is nested too deeply: {text[:40]!r}...") from None
    return value


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        head = _dotted(node.value)
        return None if head is None else f"{head}.{node.attr}"
    return None


# How deep a formula's parts may nest. A fixed bound, not Python's recursion
# limit, which a caller (mypy, for one) may raise: the same text is read the
# same way in every program.
_MAX_NESTING: Final = 500


def _fold(node: ast.AST, text: str, depth: int = 0) -> Dim | int:
    if depth > _MAX_NESTING:
        raise RecursionError
    if type(node) is ast.Constant and type(node.value) is int:
        return node.value
    name = _dotted(node)
    if name is not None:
        return sym(name)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _fold(node.operand, text, depth + 1)
        return operand if isinstance(node.op, ast.UAdd) else neg(operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _ORDER:
        # `n + n + ... + n` and `n//2//2...//2` are trees as deep as they have
        # terms, left-nested: read the chain of operators of one precedence in
        # a loop, not by recursion.
        level = _ORDER[type(node.op)]
        chain: list[tuple[ast.operator, ast.expr]] = []
        head: ast.expr = node
        while isinstance(head, ast.BinOp) and _ORDER.get(type(head.op)) == level:
            chain.append((head.op, head.right))
            head = head.left
        total = _fold(head, text, depth + 1)
        for op, item in reversed(chain):
            part = _fold(item, text, depth + 1)
            if isinstance(op, ast.Mult):
                total = _signed_mul(total, part)
            elif isinstance(op, ast.FloorDiv):
                if not isinstance(part, int) or part <= 0:
                    raise ValueError(f"a size is divided by a positive integer only: {text!r}")
                total = total // part if isinstance(total, int) else floordiv(total, part)
            else:
                total = _signed_add(total, neg(part) if isinstance(op, ast.Sub) else part)
        return total
    raise ValueError(f"not a size formula: {text!r}")


# The operators of a formula, by precedence: a chain of one level is read in a loop.
_ORDER: Final[dict[type, int]] = {ast.Add: 0, ast.Sub: 0, ast.Mult: 1, ast.FloorDiv: 1}


def _signed_add(a: Dim | int, b: Dim | int) -> Dim | int:
    if isinstance(a, int) and isinstance(b, int):
        return a + b
    return add(a, b)


def _signed_mul(a: Dim | int, b: Dim | int) -> Dim | int:
    if isinstance(a, int) and isinstance(b, int):
        return a * b
    return mul(a, b)
