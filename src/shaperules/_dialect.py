"""The rules of one library, as one object: `sr.library(name)`.

The module functions answer for NumPy. `library("numpy")` and
`library("jax")` (JAX's 32-bit mode, its default; `x64=True` for its
64-bit mode) return a `Dialect`, an object whose attributes are the same rules under the same
names and signatures, each answering for the library it was made for: it
sets `_context.LIBRARY` to that library's profile for the length of the
call. A client that checks code for several libraries keeps one `Dialect`
for each and calls it as it calls the module.

A rule the library's profile does not hold answers `Unknown`, with a
reason that names the library, rather than raising `AttributeError`:
numty runs inside mypy, which an exception would stop. The rules that
return a plain value rather than an answer cannot answer `Unknown`, so a
profile must hold them.

See `docs/internals/other-libraries-design.md`, Part 4.
"""
from __future__ import annotations

import functools
import inspect
import operator
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any, ParamSpec, TypeVar, cast

from . import axes, elementwise, functions, indexing, products, reshaping
from . import dtypes as _dtypes
from ._context import ACTIVE, LIBRARY
from ._gate import gate_of
from ._libraries import NUMPY, Library
from ._libraries.array_api_strict import ARRAY_API_STRICT
from ._libraries.elements import Dtypes
from ._libraries.jax import JAX32, JAX64
from ._libraries.mlx import MLX
from ._libraries.torch import TORCH
from ._raises import relabel
from ._read import is_bool
from .adapters import Adapter
from .adapters import _synthesize_adapter_bound as _synthesize_adapter_bound
from .adapters import synthesize_adapter as _synthesize_adapter
from .chains import Precondition
from .chains import _requires_bound as _requires_bound
from .chains import requires as _requires
from .dims import AnyDim, Dim, Run, as_shape, at_least, bounds, fmt, fmt_shape, never_negative
from .facts import Facts
from .graph import GraphRepair
from .graph import _repair_graph_bound as _repair_graph_bound
from .graph import repair_graph as _repair_graph
from .indexing import Mask
from .outcome import Known, Outcome, Refusal, Refused, Unknown, refused
from .repairs import Repair
from .repairs import _rule_name as _repaired_rule
from .repairs import repairs as _repairs

P = ParamSpec("P")
R = TypeVar("R")

Call = Mapping[str, Any]
"""A call of a rule, bound once to the rule's signature: each parameter by its name, its default where not given.

A rule's `*operands` are one tuple under their name, as `inspect.BoundArguments.arguments` has them.
"""

Bug = Callable[[Call, Any], "str | None"]
"""What finds the calls of a rule where a library has a bug, from the call and the rule's answer: the reason, or None.

A library's bug gets no decision in its profile. The rule is held for
the library, and the narrow input the bug breaks answers `Unknown`. The
facade asks the rule first, so that a call it raises for raises under
every library, and then the finder, with the call bound once (`Call`)
and the rule's answer, before the limits and the library's exceptions
are put on it. Both are asked with the library set (`_context.LIBRARY`),
so that one finder serves both of JAX's modes where the bug depends on
the mode. A finder reads the answer for what the rule refuses, rather
than asking the rule again.
"""


class LibraryDtypes:
    """One library's element types under the names `shaperules.dtypes` gives NumPy's, read-only.

    `DTYPE_INFO`, `DTYPES`, `NAME_OF_KIND_SIZE` and `WEAK_DEFAULT` are as
    in `shaperules.dtypes`, and so are `canonical`, `kind_bits_name`,
    `promote`, `promote_all` and `promote_weak`, for this library. A
    promotion the library refuses (torch's `uint16` with `int8`) is None,
    as a type it does not have is. Nothing here can be set or changed:
    the rules read the same tables.
    """

    __slots__ = (
        "DTYPE_INFO",
        "DTYPES",
        "NAME_OF_KIND_SIZE",
        "WEAK_DEFAULT",
        "canonical",
        "kind_bits_name",
        "promote",
        "promote_all",
        "promote_weak",
    )

    DTYPE_INFO: Mapping[str, tuple[str, int]]
    DTYPES: tuple[str, ...]
    NAME_OF_KIND_SIZE: Mapping[tuple[str, int], str]
    WEAK_DEFAULT: Mapping[type, str]
    canonical: Callable[[object], str | type | None]
    kind_bits_name: Callable[[str, int], str | None]
    promote: Callable[[str, str], str | None]
    promote_all: Callable[[Iterable[str]], str | None]
    promote_weak: Callable[[type, str], str | None]

    def __init__(self, dtypes: Dtypes) -> None:
        for name in self.__slots__:
            object.__setattr__(self, name, getattr(dtypes, name))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"the element types of a library cannot be changed: {name}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"the element types of a library cannot be changed: {name}")

    def __repr__(self) -> str:
        return f"<element types: {len(self.DTYPES)}>"


class Dialect:
    """Every public rule, answering for one library: get one with `shaperules.library`.

    Each rule is NumPy's, under NumPy's name and with NumPy's arguments:
    `concatenate`, not `cat`, and `axis=`, not `dim=`. The answer is the
    library's. Translating a library's own spelling to NumPy's is the
    caller's work.

    A rule not in `held` answers `Unknown`, with a reason that names the
    library and says why. A rule is held once its answers are checked
    against the library itself. A call where the library has a bug, which
    `bugs` finds, answers `Unknown` too, with a reason that names the
    library and the bug, in place of the rule's answer. Every rule that returns a plain value, such as
    `normalize_axis`, is held by every library. Each refusal names the
    exception the library raises, not NumPy's.

    The functions of `shaperules.dtypes` whose answer is the library's are
    here too: those exported at the top level, such as `result_type`, and
    `ufunc_names`, `ufunc_arity`, `ufunc_method_dtype`, `reduction_names`
    and `product_names`. The library's element types and their promotion
    are `dtypes`, which cannot be changed. The size helpers (`shape`,
    `sym`, `fmt` and the rest), the functions of `shaperules.layout` and
    the registry of ufuncs outside NumPy (`shaperules.dtypes.ufunc_table`,
    `register_ufunc`, `unregister_ufunc`), which is one for the process,
    are not here: read them from the module. On the class itself each attribute is NumPy's rule; an
    object made by `library` holds its own.

    Attributes:
        name: The library, as `library` was given it.
        held: The names of the rules that answer for this library.
        max_axes: The most axes a result may have, or None for no limit:
            a `Known` shape past it is refused, `too-many-axes`.
        max_size: The largest size of an axis and product of the sizes
            other than 0 a result may have, or None for no limit: a
            `Known` shape or size past it is refused, `size-too-large`.
        bugs: For each rule held where the library has a bug, what finds
            the calls it answers `Unknown` for: given the call, bound to
            the rule's signature, and the rule's answer, the bug in
            words, or None (`Bug`).
        dtypes: The library's element types under the names
            `shaperules.dtypes` gives NumPy's: `DTYPE_INFO`, `DTYPES`,
            `NAME_OF_KIND_SIZE`, `WEAK_DEFAULT`, `canonical`,
            `kind_bits_name`, `promote`, `promote_all` and `promote_weak`.
    """

    name: str
    held: frozenset[str]
    bugs: Mapping[str, Bug]
    dtypes: LibraryDtypes
    max_axes: int | None
    max_size: int | None

    # Axes.
    arg_reduce = staticmethod(axes.arg_reduce)
    cumulative = staticmethod(axes.cumulative)
    expand_dims = staticmethod(axes.expand_dims)
    moveaxis = staticmethod(axes.moveaxis)
    normalize_axes = staticmethod(axes.normalize_axes)
    normalize_axis = staticmethod(axes.normalize_axis)
    reduce = staticmethod(axes.reduce)
    reduce_shape = staticmethod(axes.reduce_shape)
    reduce_shape_names = staticmethod(axes.reduce_shape_names)
    squeeze = staticmethod(axes.squeeze)
    swapaxes = staticmethod(axes.swapaxes)
    transpose = staticmethod(axes.transpose)
    # Broadcasting and the matrix product.
    broadcast = staticmethod(elementwise.broadcast)
    broadcast_arrays = staticmethod(elementwise.broadcast_arrays)
    broadcast_pair = staticmethod(elementwise.broadcast_pair)
    broadcast_to = staticmethod(elementwise.broadcast_to)
    clip = staticmethod(elementwise.clip)
    match_pair = staticmethod(elementwise.match_pair)
    matmul = staticmethod(elementwise.matmul)
    where = staticmethod(elementwise.where)
    # Other products.
    dot = staticmethod(products.dot)
    inner = staticmethod(products.inner)
    outer = staticmethod(products.outer)
    tensordot = staticmethod(products.tensordot)
    vecdot = staticmethod(products.vecdot)
    # Reshaping and joining.
    column_stack = staticmethod(reshaping.column_stack)
    concatenate = staticmethod(reshaping.concatenate)
    dstack = staticmethod(reshaping.dstack)
    hstack = staticmethod(reshaping.hstack)
    reshape = staticmethod(reshaping.reshape)
    stack = staticmethod(reshaping.stack)
    vstack = staticmethod(reshaping.vstack)
    # Other functions.
    argpartition = staticmethod(functions.argpartition)
    diff = staticmethod(functions.diff)
    function_shape = staticmethod(functions.function_shape)
    like = staticmethod(functions.like)
    pad = staticmethod(functions.pad)
    partition = staticmethod(functions.partition)
    repeat = staticmethod(functions.repeat)
    searchsorted = staticmethod(functions.searchsorted)
    tile = staticmethod(functions.tile)
    # Indexing.
    argwhere = staticmethod(indexing.argwhere)
    flatnonzero = staticmethod(indexing.flatnonzero)
    index = staticmethod(indexing.index)
    nonzero = staticmethod(indexing.nonzero)
    slice_length = staticmethod(indexing.slice_length)
    # Repairs and chains.
    repairs = staticmethod(_repairs)
    repair_graph = staticmethod(_repair_graph)
    requires = staticmethod(_requires)
    synthesize_adapter = staticmethod(_synthesize_adapter)
    # Element types.
    can_cast = staticmethod(_dtypes.can_cast)
    product_dtype = staticmethod(_dtypes.product_dtype)
    reduce_dtype = staticmethod(_dtypes.reduce_dtype)
    result_type = staticmethod(_dtypes.result_type)
    ufunc_dtype = staticmethod(_dtypes.ufunc_dtype)
    ufunc_dtypes = staticmethod(_dtypes.ufunc_dtypes)
    ufunc_method_dtype = staticmethod(_dtypes.ufunc_method_dtype)
    ufunc_names = staticmethod(_dtypes.ufunc_names)
    ufunc_arity = staticmethod(_dtypes.ufunc_arity)
    reduction_names = staticmethod(_dtypes.reduction_names)
    product_names = staticmethod(_dtypes.product_names)

    def __init__(
        self,
        profile: Library,
        held: Iterable[str],
        bugs: Mapping[str, Bug] | None = None,
        *,
        why_not: Mapping[str, str] | None = None,
        settings: Mapping[str, Any] | None = None,
        max_axes: int | None = None,
        max_size: int | None = None,
    ) -> None:
        """Answer for `profile`, holding the rules named in `held`; `library` makes these.

        `bugs` names, for a rule held, what finds the calls where the
        library has a bug: those answer `Unknown`, with its reason.
        `why_not` says, for a rule not held, why it is not: its `Unknown`
        says so. `settings` are those `library` was given, for the repr,
        the limits apart. `max_axes` and `max_size` are the limits a
        `Known` result is held to, None for none: see `library`.
        """
        kept = frozenset(held)
        bugs = dict(bugs or {})
        if unknown := kept - RULES:
            raise ValueError(f"{profile.name}: no rule named {', '.join(sorted(unknown))}")
        if stray := set(bugs) - (RULES - PLAIN):
            raise ValueError(f"{profile.name}: a bug is kept only from a rule that answers: {', '.join(sorted(stray))}")
        if missing := PLAIN - kept:
            raise ValueError(
                f"{profile.name}: {', '.join(sorted(missing))} return a value, not an answer, so they must be held"
            )
        self.name = profile.name
        self.held = kept
        self.bugs = MappingProxyType(bugs)
        self.max_axes, self.max_size = _limit("max_axes", max_axes), _limit("max_size", max_size)
        limits = {"max_axes": self.max_axes, "max_size": self.max_size}
        self._settings = dict(settings or {}) | {key: value for key, value in limits.items() if value is not None}
        why_not = dict(why_not or {})
        self.dtypes = LibraryDtypes(profile.dtypes)
        # An object's own attributes come before the class's static methods.
        self.__dict__.update(
            {
                rule: _dialect_requires(self, profile)
                if rule == "requires"
                else _dialect_repair_graph(self, profile)
                if rule == "repair_graph"
                else _dialect_synthesize_adapter(self, profile)
                if rule == "synthesize_adapter"
                else _answering(rule, _RULE_FUNCTIONS[rule], profile, bugs.get(rule), (self.max_axes, self.max_size))
                if rule in kept
                else _not_held(rule, _RULE_FUNCTIONS[rule], profile, why_not.get(rule))
                for rule in RULES
            }
        )

    def __repr__(self) -> str:
        settings = "".join(f", {key}={value!r}" for key, value in sorted(self._settings.items()))
        return f"shaperules.library({self.name!r}{settings})"

    def __reduce__(self) -> tuple[Callable[[str, dict[str, Any]], Dialect], tuple[str, dict[str, Any]]]:
        # Pickled as the call to `library` that gives it, which returns the same object.
        return (_library_of, (self.name, dict(self._settings)))


_RULE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    name: value.__func__ for name, value in vars(Dialect).items() if isinstance(value, staticmethod)
}

RULES: frozenset[str] = frozenset(_RULE_FUNCTIONS)
"""The names of every rule a `Dialect` holds."""

PLAIN: frozenset[str] = frozenset({
    "normalize_axis",
    "normalize_axes",
    "reduce_shape_names",
    "repairs",
    "repair_graph",
    "requires",
    "synthesize_adapter",
    "ufunc_names",
    "ufunc_arity",
    "reduction_names",
    "product_names",
})
"""The rules that return a plain value, which cannot answer `Unknown`: every profile holds them."""


_RELABEL: Callable[[Outcome[Any], Library, str], Outcome[Any]] = relabel
"""What names each refusal's exception as a library raises it, by the rule's name: `_raises.relabel`.

It gives NumPy's answers back as they are, since the rules' names are
NumPy's own.
"""


def _relabel(answer: R, profile: Library, rule: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> R:
    """The answer of `rule` with each refusal naming the exception `profile`'s library raises.

    With the limits (`_within`), which come first, the one place a
    `Dialect` changes an answer after the rule returns. A `Known` names no
    exception, nor do the values of the rules in `PLAIN` that are not a
    `Refused`, so they pass as they are. A reduction is
    named by its own name, the call's first argument: `reduce_shape:sum`.
    """
    if not isinstance(answer, Refused | Unknown):
        return answer
    outcome: Outcome[Any] = answer
    if rule == "reduce_shape":
        rule = f"reduce_shape:{args[0] if args else kwargs['name']}"
    elif rule == "product_dtype" and isinstance(outcome, Refused) and outcome.refusal.kind in _SCALAR_PRODUCTS:
        if outcome.refusal.measured:
            # Read from the library's own cell for an operand with no axes: the class is the one it raised.
            return answer
        # A value with no axes beside matmul or vecdot: the library raises what the product itself raises for it.
        rule = _SCALAR_PRODUCTS[outcome.refusal.kind]
    return cast(R, _RELABEL(outcome, profile, rule))


_SCALAR_PRODUCTS = {"matmul-scalar": "matmul", "vecdot-scalar": "vecdot"}
"""The refusals of `product_dtype` named by the product's own entry in a library's map: a value with no axes."""


def _dialect_requires(dialect: Dialect, profile: Library) -> Callable[..., Precondition]:
    """`requires`, asking each step through `dialect`'s own rules (with its held set, bug guards and limits)."""
    gate = gate_of(_requires)
    set_library, reset = LIBRARY.set, LIBRARY.reset

    @functools.wraps(_requires)
    def answer(*args: Any, **kwargs: Any) -> Precondition:
        if gate is not None:
            gate(args, kwargs, profile)
        token = set_library(profile)
        try:
            return _requires_bound(dialect, *args, **kwargs)
        finally:
            reset(token)

    return answer


def _dialect_repair_graph(dialect: Dialect, profile: Library) -> Callable[..., tuple[GraphRepair, ...]]:
    """`repair_graph`, verifying every step through `dialect`'s own rules."""
    gate = gate_of(_repair_graph)
    set_library, reset = LIBRARY.set, LIBRARY.reset

    @functools.wraps(_repair_graph)
    def answer(*args: Any, **kwargs: Any) -> tuple[GraphRepair, ...]:
        if gate is not None:
            gate(args, kwargs, profile)
        token = set_library(profile)
        try:
            return _repair_graph_bound(dialect, *args, **kwargs)
        finally:
            reset(token)

    return answer


def _dialect_synthesize_adapter(dialect: Dialect, profile: Library) -> Callable[..., tuple[Adapter, ...]]:
    """`synthesize_adapter`, verifying every shape step through `dialect`'s own rules."""
    gate = gate_of(_synthesize_adapter)
    set_library, reset = LIBRARY.set, LIBRARY.reset

    @functools.wraps(_synthesize_adapter)
    def answer(*args: Any, **kwargs: Any) -> tuple[Adapter, ...]:
        if gate is not None:
            gate(args, kwargs, profile)
        token = set_library(profile)
        try:
            return _synthesize_adapter_bound(dialect, *args, **kwargs)
        finally:
            reset(token)

    return answer


def _answering(
    name: str,
    rule: Callable[P, R],
    profile: Library,
    bug: Bug | None = None,
    limits: tuple[int | None, int | None] = (None, None),
) -> Callable[P, R]:
    """`rule`, answering for `profile`'s library: the library is set for the call alone.

    The cases of an `Unknown` are written after the call returns, with the
    library no longer set; each rule binds what it needs into them. A call
    `bug` finds answers `Unknown`, with the reason it gives, in place of
    the rule's answer: `bug` is asked after the rule, with the library
    set, as the rule is (`Bug`). `limits` are the most axes and the
    largest size a `Known` result may have (`_within`), None for no limit.
    """
    set_library, reset = LIBRARY.set, LIBRARY.reset
    if limits != (None, None) and name == "repairs":
        max_axes, max_size = limits

        @functools.wraps(rule)
        def repaired(*args: P.args, **kwargs: P.kwargs) -> R:
            token = set_library(profile)
            try:
                found = cast("tuple[Repair, ...]", rule(*args, **kwargs))
                # A repair is a call this `Dialect` proves: its result is held to the limits, as the rule's is,
                # and its operands to the library's limit on them.
                asked = _repaired_rule(cast(Any, args[0] if args else kwargs["rule"]))
                most = profile.operand_axes.get(asked) if max_axes is not None else None
                facts = kwargs.get("facts")
                stated = facts if isinstance(facts, Facts) else None
                kept = tuple(
                    repair for repair in found
                    if isinstance(_within(Known(repair.result), asked, max_axes, max_size, stated), Known)
                    and (
                        most is None
                        or _operands_within(asked, Known(repair.result), repair.operands, {}, most, max_axes) is None
                    )
                )
            finally:
                reset(token)
            return cast(R, kept)

        return repaired

    held = limits != (None, None) and (name in SHAPED or name in SIZED)
    max_axes, max_size = limits
    # The library's limit on the axes of an operand of this rule, held with the limit on a result's.
    most = profile.operand_axes.get(name) if held and max_axes is not None else None
    asked = None if bug is None else _bug_asker(rule, bug)

    @functools.wraps(rule)
    def answer(*args: P.args, **kwargs: P.kwargs) -> R:
        token = set_library(profile)
        try:
            got = rule(*args, **kwargs)
            if asked is not None:
                reason = asked(args, kwargs, got)
                if reason is not None:
                    return cast(R, Unknown(f"{profile.name} {reason}"))
            past = None if most is None else _operands_within(name, got, args, kwargs, most, max_axes)
        finally:
            reset(token)
        if held:
            if isinstance(got, Known):
                facts = kwargs.get("facts")
                got = cast(R, _within(got, name, max_axes, max_size, facts if isinstance(facts, Facts) else None))
                # A result past the limits is refused first, as NumPy makes the result before it iterates.
                if isinstance(got, Known) and past is not None:
                    got = cast(R, past)
            elif past is not None:
                got = cast(R, past)
        return _relabel(got, profile, name, args, kwargs)

    return answer


def _bug_asker(rule: Callable[..., Any], bug: Bug) -> Callable[[tuple[Any, ...], dict[str, Any], Any], str | None]:
    """What asks `bug` of one call of `rule` and its answer, binding the call once to the rule's signature."""
    signature = inspect.signature(rule)

    def asked(args: tuple[Any, ...], kwargs: dict[str, Any], answer: Any) -> str | None:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return bug(MappingProxyType(bound.arguments), answer)

    return asked


def kept(profile: Library, name: str, bug: Bug, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str | None:
    """The reason `bug` keeps a call of rule `name` from it under `profile`'s library, or None.

    Asked as the facade asks it: the rule first, with the library set, then
    `bug` with the call bound and the answer. What the rule raises, it
    raises here. For the tools and the tests that count the calls a guard
    keeps.
    """
    rule = _RULE_FUNCTIONS[name]
    token = LIBRARY.set(profile)
    try:
        return _bug_asker(rule, bug)(args, kwargs, rule(*args, **kwargs))
    finally:
        LIBRARY.reset(token)


SHAPED: frozenset[str] = frozenset({
    "arg_reduce", "argpartition", "argwhere", "broadcast", "broadcast_arrays", "broadcast_to", "clip",
    "column_stack", "concatenate", "cumulative", "diff", "dot", "dstack", "expand_dims", "flatnonzero", "hstack",
    "index", "inner", "like", "matmul", "moveaxis", "nonzero", "outer", "pad", "partition", "reduce", "reduce_shape",
    "repeat", "reshape", "searchsorted", "squeeze", "stack", "swapaxes", "tensordot", "tile", "transpose", "vecdot",
    "vstack", "where",
})
"""The rules whose `Known` answer is a shape: a `Dialect`'s `max_axes` and `max_size` hold it."""

SIZED: frozenset[str] = frozenset({"broadcast_pair", "match_pair", "slice_length"})
"""The rules whose `Known` answer is one size: a `Dialect`'s `max_size` holds it."""

_INDEXING_AXES = frozenset({"index", "stack"})
"""The rules for which NumPy raises `IndexError` for too many axes, as indexing does; the rest raise `ValueError`."""


def _operands_within(
    rule: str, answer: object, args: tuple[Any, ...], kwargs: dict[str, Any], most: int, max_axes: int | None
) -> Refused | None:
    """The refusal of an operand with more axes than the library's `rule` takes, `most`, or None.

    NumPy's `dot`, `inner`, `broadcast_shapes` and `broadcast_arrays` take
    32 axes an operand (`Library.operand_axes`), and raise `RuntimeError`
    past them. `dot` and `inner` compare the sizes they sum first, and
    multiply by an operand with no axes, so only a `Known` answer of
    operands that each have an axis is refused. `broadcast` counts the
    axes before it compares the sizes, so its `Known`, `Unknown` and
    `broadcast` refusal are all refused. A run of axes counts as none, and
    an operand with more axes than `max_axes`, which the library cannot
    make, is left to the rule. Asked with the library set.
    """
    if rule in ("dot", "inner"):
        if not isinstance(answer, Known):
            return None
        written = [*args[:2], *(kwargs[key] for key in ("a", "b") if key in kwargs)]
        operands = [as_shape(shape) for shape in written]
        if any(not shape for shape in operands):
            return None
    else:
        if isinstance(answer, Refused) and answer.refusal.kind != "broadcast":
            return None
        operands = [as_shape(elementwise._one_axis(shape)) for shape in args]  # type: ignore[arg-type]
    counts = [sum(1 for size in shape if not isinstance(size, Run)) for shape in operands]
    over = next((count for count in counts if count > most), None)
    if over is None or max_axes is not None and max(counts) > max_axes:
        return None
    message = f"{rule}: this function supports up to {most} dimensions an operand, but an operand has {over}"
    return refused("too-many-axes", message, "RuntimeError")


def _limit(setting: str, value: object) -> int | None:
    """A limit as `library` takes it: None, or an integer that is not negative and not a bool, as a Python int."""
    if value is None:
        return None
    try:
        if isinstance(value, bool):
            raise TypeError
        limit = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{setting} is an integer or None, not {value!r}") from None
    if limit < 0:
        raise ValueError(f"{setting} cannot be negative: {limit}")
    return limit


def _within(
    answer: Known[Any], rule: str, max_axes: int | None, max_size: int | None, facts: Facts | None = None
) -> Outcome[Any]:
    """`answer`, or the refusal of a result past the limits: too many axes, or a size or element count too large.

    The refusals name NumPy's exceptions, as every rule's do before the
    facade relabels them: `IndexError` for too many axes from `index` and
    `stack`, `ValueError` from the rest. A size that is a formula is held
    to `max_size` by its least value under `facts`, so `n + 11` passes 10
    at every `n`. The element count is the product of the sizes other than
    0, as NumPy counts it: a result with no element is refused too where
    the rest pass the limit. A size that may be 0 counts as 1 there, and a
    run of axes as none. A run of axes counts as no axis for `max_axes`
    either: a shape with one is refused only where its other axes are
    already too many, and is answered as if the run were short enough.
    """
    value = answer.value
    if rule in SIZED:
        if max_size is not None and _least(value, facts) > max_size:
            message = f"{rule}: the size {_written(value, facts)} is larger than the maximum, {max_size}"
            return refused("size-too-large", message)
        return answer
    sizes = [size for size in value if not isinstance(size, Run)]
    if max_axes is not None and len(sizes) > max_axes:
        found = f"at least {len(sizes)}" if len(sizes) < len(value) else f"{len(sizes)}"
        message = f"{rule}: maximum supported dimension for an ndarray is {max_axes}, found {found}"
        return refused("too-many-axes", message, "IndexError" if rule in _INDEXING_AXES else "ValueError")
    if max_size is None:
        return answer
    least = [_least(size, facts) for size in sizes]
    for size, low in zip(sizes, least, strict=True):
        if low > max_size:
            written = _written(size, facts)
            message = f"{rule}: array is too big: a size of {written} is larger than the maximum, {max_size}"
            return refused("size-too-large", message)
    count = 1
    for low in least:
        count *= max(low, 1)
    if count > max_size:
        if len(sizes) == len(value) and all(isinstance(size, int) and size > 0 for size in sizes):
            message = f"{rule}: array is too big: {count} elements are more than the maximum, {max_size}"
        else:
            message = (
                f"{rule}: array is too big: the sizes of {fmt_shape(value)} other than 0 multiply to "
                f"{'at least ' if any(not isinstance(size, int) for size in sizes) else ''}{count}, "
                f"more than the maximum, {max_size}"
            )
        return refused("size-too-large", message)
    return answer


def _least(size: object, facts: Facts | None) -> int:
    """The least value of a size of a result: itself, or a formula's least under `facts`; 0 where none is known."""
    if isinstance(size, int):
        return size
    if isinstance(size, AnyDim) or size is None:
        return 0
    low = bounds(cast(Dim, size), facts)[0]
    return 0 if low is None else max(low, 0)


def _written(size: object, facts: Facts | None) -> str:
    """A size of a result for a message: an integer as it is, a formula with its least value."""
    if isinstance(size, int):
        return str(size)
    return f"{fmt(cast(Dim, size))}, at least {_least(size, facts)},"


def _not_held(name: str, rule: Callable[P, Any], profile: Library, why: str | None = None) -> Callable[P, Any]:
    """`Unknown` for every call, naming the library: `rule` is not checked against it, or `why` it does not answer."""
    if why is None:
        reason = f"{name} is not checked against {profile.name} yet"
    else:
        reason = f"{name} does not answer for {profile.name}: {why}"
    gate = gate_of(rule)

    @functools.wraps(rule)
    def answer(*args: P.args, **kwargs: P.kwargs) -> Unknown[Any]:
        if gate is not None:
            # An argument of a form the library's rules do not take raises, held or not.
            gate(args, kwargs, profile)
        return Unknown(reason)

    return answer


def _boolean_scalar_key(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `index`: a key with a boolean scalar and `None`.

    JAX places the boolean's axis wrongly there: `x[None, False]` of `(2,)`
    is `(1, 0, 1)`, where NumPy gives `(1, 0, 2)`, and it refuses
    `x[None, True]` of an array with no axes. Beside integers and index
    arrays alone, a boolean scalar is answered: JAX's integers there are
    positions (`IntRole.POSITION`). A key the rule refuses for itself,
    wherever the boolean's axis goes (`_KEY_REFUSALS`), such as one with
    two `...`, a slice of step 0 or more indices than axes, is refused by
    JAX too, and is answered. A bool array with no axes is a boolean
    scalar too.
    """
    key = call["key"]
    # By identity: an item may be a NumPy array, whose == is elementwise.
    if not isinstance(key, tuple) or not any(item is None for item in key):
        return None
    if not any(type(item) is bool or (type(item) is Mask and item.shape == ()) or is_bool(item) for item in key):
        return None
    if isinstance(answer, Refused) and answer.refusal.kind in _KEY_REFUSALS:
        # Refused for the key alone, wherever the boolean's axis goes.
        return None
    return "places a boolean scalar in a key with None wrongly"


_KEY_REFUSALS = frozenset({
    "index-ellipsis", "index-too-many", "slice-step-zero", "index-mask-shape", "index-broadcast", "index-float-list",
    "argument-overflow", "argument-type",
})
"""The refusals of `index` JAX makes wherever a boolean scalar's axis goes, beside `None` or not.

A boolean scalar takes no axis of the array and broadcasts with any
index array: a mask that does not fit its axes, index arrays that do not
broadcast, a list of empty lists, an integer past the default integer and
a `range` are refused before its place matters.
"""


_STATISTICS = frozenset({"maximum", "minimum", "mean", "median", "linear_ramp"})


def _pads_nothing(call: Call, answer: Outcome[Any], modes: frozenset[str]) -> bool:
    """Whether `pad` of the call is in one of `modes` and of an array that may hold no element, refused or not.

    Widths refused in every mode, such as a negative one, are refused before
    the array is read: the call is asked once more in mode `"constant"`, and
    where that is refused alike, the answer stands.
    """
    if call["mode"] not in modes:
        return False
    facts = call["facts"]
    sizes = as_shape(call["shape"])
    if all(not isinstance(size, Run) and at_least(size, 1, facts) for size in sizes):
        return False
    if isinstance(answer, Refused):
        anyway = functions.pad(sizes, call["pad_width"], "constant", facts=facts)
        if isinstance(anyway, Refused) and anyway.refusal.kind == answer.refusal.kind:
            # Refused for the widths, in every mode, before the array is read.
            return False
    return True


def _statistic_of_nothing(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `pad`: a mode that reads a statistic of the axis, on an array that may hold no element.

    JAX computes the statistic even where nothing is padded: `pad` of
    `(0, 3)` by 0 in mode `"maximum"` raises `ValueError`, where NumPy
    returns the array, and mode `"mean"` pads an empty axis with NaN, where
    NumPy refuses to extend it. Widths refused in every mode, such as a
    negative one, are refused before any statistic is read, and are
    answered: the call is asked once more in mode `"constant"`.
    """
    if not _pads_nothing(call, answer, _STATISTICS):
        return None
    return f"pads in mode {call['mode']!r} an array that may hold no element by a statistic of nothing"


def _negative_counts(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `repeat`: counts, one per element, with a negative one.

    JAX checks only their total: `repeat` of `(2,)` by `array([3, -1])`
    gives `(2,)`, whatever the axis, where NumPy refuses the negative
    count. One count alone is checked. JAX refuses a Python list of counts
    as such; the rules read a list as the counts, as for every library. A
    count that is a size, such as `k - 1`, may be the negative one. Every
    other refusal stands: the rule looks for a negative count last, so a
    refusal of another kind, an axis out of range, or as many counts as
    the axis has not elements, which JAX checks, is answered. Where the
    rule is not sure, the call is asked once more with the counts that may
    be negative made 0, and the guard fires where that is not refused.
    """
    if isinstance(answer, Known) or (isinstance(answer, Refused) and answer.refusal.kind != "negative-size"):
        return None
    repeats = call["repeats"]
    if functions._one_count(repeats):
        # One count (a size is a tuple, but one count).
        return None
    facts = call["facts"]
    token = ACTIVE.set(facts)
    try:
        counts = functions._counts(repeats)
        # Not negative under the facts, so that `k - 1` with `k >= 1` stated is not in doubt.
        kept = [count if isinstance(count, AnyDim) or never_negative(count) else 0 for count in counts]
    finally:
        ACTIVE.reset(token)
    if all(count is given for count, given in zip(kept, counts, strict=True)):
        return None
    if isinstance(answer, Unknown) and isinstance(
        functions.repeat(call["shape"], kept, call["axis"], facts=facts), Refused
    ):
        # Refused for the number of counts or the axis, whatever the counts are.
        return None
    return "checks only the total of several counts, not each one"


def _repeated_destination(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `moveaxis`: a destination that names one axis twice.

    JAX never looks for it: `moveaxis` of `(1, 2)` from `(0, 1)` to
    `(0, 0)` gives `(2, 1)`, and of `(2, 3, 4)` from `(0, 1)` to `(1, 1)`
    gives `(4, 3, 2)`, where NumPy refuses the axis named twice. The rule
    looks at the source before the destination, and refuses an axis named
    twice, `axis-repeated`, before it compares their numbers, which JAX
    compares first: the guard fires where the rule refuses an axis named
    twice, or is not sure, and the source moved onto itself is not
    refused for one, and the two name as many axes. Where the rank is not
    known, two axes of the destination may be one when they are of
    opposite signs.
    """
    if isinstance(answer, Known):
        # Moved at every rank: no axis of the destination is named twice.
        return None
    if isinstance(answer, Refused) and answer.refusal.kind != "axis-repeated":
        return None
    refusal = answer.refusal if isinstance(answer, Refused) else _likely_refusal(answer)
    source, destination = call["source"], call["destination"]
    if not isinstance(source, (tuple, list)) or not isinstance(destination, (tuple, list)):
        return None
    if len(source) != len(destination):
        return None
    if refusal is None or refusal.kind != "axis-repeated":
        # Not sure, at a rank the run leaves open: two axes of opposite signs may be one.
        places = [operator.index(axis) for axis in destination]
        if not any(axis < 0 for axis in places) or not any(axis >= 0 for axis in places):
            return None
    alone = axes.moveaxis(call["shape"], source, source, facts=call["facts"])
    if isinstance(alone, Refused) or _likely_refusal(alone) is not None:
        # The source is refused for itself, as JAX refuses it.
        return None
    return "does not look for an axis named twice in the destination"


def _likely_refusal(answer: Outcome[Any]) -> Refusal | None:
    """The refusal an `Unknown` is likely to be, or None."""
    if isinstance(answer, Unknown) and isinstance(answer.likely, Refused):
        return answer.likely.refusal
    return None


_CACHED = frozenset({"isfinite", "isinf"})


def _int_past_the_default(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bug in `isfinite` and `isinf`: a Python int outside its default integer's range.

    Traced, and in a new process, `jnp.isfinite(2**40)` raises
    `OverflowError` in 32-bit mode, as every function of JAX does for an
    int outside its default integer. But JAX keeps the program it compiled
    for an int that fits, and where it has one, after `jnp.isfinite(5)`,
    the same call answers `bool`. So does `isinf`, in both modes, each
    outside its own default integer: `int32`, or `int64` in 64-bit mode.
    The tables hold the traced answer; the answer here is `Unknown`, so
    that none depends on what ran before. The mode is read from the
    library the facade set.
    """
    name, operands = call["name"], call["operands"]
    if name not in _CACHED or len(operands) != 1 or type(operands[0]) is not int:
        return None
    dtypes = LIBRARY.get().dtypes
    bound = 1 << (8 * dtypes.DTYPE_INFO[dtypes.WEAK_DEFAULT[int]][1] - 1)
    if -bound <= operands[0] < bound:
        return None
    return (f"answers {name} of a Python int outside its default integer by what ran before: "
            "OverflowError, or bool where it has compiled the call for an int that fits")


def _integer_exponent_with_no_axes(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's `power` with an exponent that is an integer array with no axes: the answer depends on tracing.

    Called eagerly, `jnp.power` reads such an exponent's value and raises
    the base to it by repeated multiplication (`lax.integer_pow`), keeping
    the base's type: `jnp.power(uint8_array, jnp.int8(2))` is `uint8`, and
    a `bool` base gives the default integer. Traced under `jit`, the
    exponent has no value to read, and the two promote as arrays: `int16`.
    The operator `**` is the same call. The tables hold the traced answer;
    the answer here is `Unknown`, so that none depends on whether the call
    is traced. An exponent of `bool` or of a float is promoted as an array
    either way.
    """
    name, operands = call["name"], call["operands"]
    if name not in _dtypes._POWER_OPERATOR or len(operands) != 2 or not isinstance(operands[1], _dtypes.ZeroD):
        return None
    dtypes = LIBRARY.get().dtypes
    found = dtypes.canonical(operands[1].dtype)
    if not isinstance(found, str) or dtypes.DTYPE_INFO[found][0] not in "iu":
        return None
    return (f"answers {name} with an integer exponent that has no axes by whether the call is traced: "
            "the base's own type where the exponent's value is read, the promoted type under jit")


def _ufunc_bugs(call: Call, answer: Outcome[Any]) -> str | None:
    """JAX's bugs in the ufuncs: each of the two finders in turn."""
    return _int_past_the_default(call, answer) or _integer_exponent_with_no_axes(call, answer)


JAX_BUGS: dict[str, Bug] = {
    "index": _boolean_scalar_key,
    "moveaxis": _repeated_destination,
    "pad": _statistic_of_nothing,
    "repeat": _negative_counts,
    "ufunc_dtype": _ufunc_bugs,
    "ufunc_dtypes": _ufunc_bugs,
}
"""The calls where JAX has a bug: they answer `Unknown` under JAX, in both modes."""

JAX_HELD: frozenset[str] = PLAIN | frozenset({
    # Their property tests pass with JAX as the oracle, in both modes.
    "arg_reduce", "argwhere", "broadcast", "broadcast_arrays", "broadcast_to", "clip", "column_stack",
    "concatenate", "cumulative", "diff", "dot", "dstack", "expand_dims", "flatnonzero", "hstack", "index", "inner",
    "like", "matmul", "moveaxis", "nonzero", "outer", "pad", "reduce", "reduce_shape", "repeat", "reshape",
    "searchsorted", "squeeze", "stack", "swapaxes", "tensordot", "tile", "transpose", "vecdot", "vstack", "where",
    # JAX's generated tables, asked of JAX again in CI (`tools/generate_tables.py --check`).
    "can_cast", "product_dtype", "reduce_dtype", "result_type", "ufunc_dtype", "ufunc_dtypes", "ufunc_method_dtype",
})
"""The rules that answer for JAX, in both modes: `sr.library("jax")` and `sr.library("jax", x64=True)`.

The plain helpers, those whose property tests pass with JAX as the oracle,
and the element types. Not `partition` and `argpartition`, which JAX reads
otherwise (`kth` must be one integer and `axis` not `None`), nor the rules
no property test checks against JAX: `broadcast_pair`, `match_pair`,
`slice_length` and `function_shape`.
"""

TORCH_BUGS: dict[str, Bug] = {}
"""The calls where torch has a bug: they answer `Unknown` under torch."""

TORCH_HELD: frozenset[str] = PLAIN | frozenset({
    # Their property tests pass with torch as the oracle.
    "arg_reduce", "argwhere", "broadcast", "broadcast_arrays", "broadcast_to", "clip", "column_stack",
    "concatenate", "cumulative", "diff", "dot", "dstack", "expand_dims", "hstack", "index", "inner",
    "like", "matmul", "moveaxis", "outer", "pad", "reduce", "reduce_shape", "repeat", "reshape",
    "searchsorted", "squeeze", "stack", "swapaxes", "tensordot", "tile", "transpose", "vecdot", "vstack", "where",
    # torch's generated tables, asked of torch again in CI (`tools/generate_tables.py --check`).
    "can_cast", "product_dtype", "reduce_dtype", "result_type", "ufunc_dtype", "ufunc_dtypes", "ufunc_method_dtype",
})
"""The rules that answer for torch: `sr.library("torch")`.

The plain helpers, those whose property tests pass with torch as the
oracle, and the element types. Not the rules of functions torch does not
have (`partition`, `argpartition`, `flatnonzero`, and `nonzero`, whose
torch function is NumPy's `argwhere`), nor the rules no property test
checks against torch: `broadcast_pair`, `match_pair`, `slice_length` and
`function_shape`.
"""

TORCH_NOT_HELD: dict[str, str] = {
    "partition": "torch has no partition",
    "argpartition": "torch has no argpartition",
    "flatnonzero": "torch has no flatnonzero",
    "nonzero": "torch's nonzero is NumPy's argwhere, and its nonzero(as_tuple=True) takes an array with no axes",
}
"""Why torch does not answer for a rule it does not hold, where there is more to say than that it is not checked."""

def _ranks_apart(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `vecdot`: operands of different ranks.

    MLX does not move the axis to the end of each operand. It brings a
    negative axis into range by the larger rank, needs it in range of both,
    compares the two sizes at that place counted from the front of each,
    and then broadcasts the operands as they are and sums over the axis:
    `vecdot(a(0,), a(0, 1), axis=0)` is `(0,)` where NumPy gives `(1,)`, and
    `vecdot(a(0,), a(0, 0), axis=-1)` is refused where NumPy gives `(0,)`.
    With the ranks equal it answers as NumPy. A call the rule refuses for
    the operands or the axis alone, an operand with no axes or an axis
    that is not one integer, MLX refuses too, and is answered. A run of
    axes leaves the ranks open.
    """
    if isinstance(answer, Refused) and answer.refusal.kind in ("vecdot-scalar", "axis-not-integer"):
        return None
    a, b = as_shape(call["a"]), as_shape(call["b"])
    if not any(isinstance(size, Run) for size in (*a, *b)) and len(a) == len(b):
        return None
    return "reads the axis of operands of different ranks from the front of each, then broadcasts them as they are"


def _lone_operand(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `concatenate`: one operand, which it returns as it is.

    `concatenate([a()], axis=0)` is `()` and `concatenate([a(2,)], axis=3)`
    is `(2,)`, where NumPy, and MLX itself beside a second operand, refuse
    the array with no axes and the axis out of range. Where the rule
    answers, the result is the operand, as MLX's is; `axis=None` flattens
    it, as NumPy does.
    """
    if len(call["shapes"]) != 1 or call["axis"] is None or isinstance(answer, Known):
        return None
    return "returns one operand as it is, reading neither the axis nor the operand's axes"


def _edge_of_nothing(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `pad`: mode `"edge"` of an array that may hold no element.

    MLX pads an empty axis by its edge, which is not there, where both sides
    are padded, and refuses it where one side alone is: `(0,)` padded by 1
    is `(2,)` and by `(0, 1)` refused, `ValueError`, where NumPy refuses
    both. Widths refused in every mode are answered.
    """
    if not _pads_nothing(call, answer, frozenset({"edge"})):
        return None
    return "pads in mode 'edge' an axis that may hold no element, by an edge it does not have"


def _median_of_no_axes(call: Call, answer: Outcome[Any]) -> str | None:
    """MLX's bug in `median`: `axis=()` on an array with axes.

    MLX flattens the axes given to one before it takes the median, and
    refuses to flatten none, `ValueError`: `median(a(2, 3), axis=())` is
    refused where NumPy gives `(2, 3)`. An array with no axes is answered.
    """
    axis = call["axis"]
    if call["name"] != "median" or not isinstance(axis, (tuple, list)) or len(axis) or not as_shape(call["shape"]):
        return None
    return "refuses median over no axes, axis=(), of an array with axes"


MLX_BUGS: dict[str, Bug] = {
    "concatenate": _lone_operand,
    "pad": _edge_of_nothing,
    "reduce_shape": _median_of_no_axes,
    "vecdot": _ranks_apart,
}
"""The calls where MLX has a bug: they answer `Unknown` under MLX."""

MLX_HELD: frozenset[str] = PLAIN | frozenset({
    # Their property tests pass with MLX as the oracle.
    "arg_reduce", "broadcast", "broadcast_arrays", "broadcast_to", "clip", "concatenate", "cumulative", "diff",
    "expand_dims", "index", "inner", "like", "matmul", "moveaxis", "outer", "pad", "reduce", "reduce_shape",
    "repeat", "reshape", "searchsorted", "squeeze", "stack", "swapaxes", "tensordot", "tile", "transpose", "vecdot",
    "where",
    # MLX's generated tables, asked of MLX again in CI (`tools/generate_tables.py --check`).
    "can_cast", "product_dtype", "reduce_dtype", "result_type", "ufunc_dtype", "ufunc_dtypes", "ufunc_method_dtype",
})
"""The rules that answer for MLX.

The plain helpers, those whose property tests pass with MLX as the
oracle, and the element types. Not the rules of functions MLX does not
have (`dot`, `hstack`, `vstack`, `dstack`, `column_stack`, `argwhere`,
`nonzero` and `flatnonzero`), nor `partition` and `argpartition`, whose
`kth` MLX reads otherwise (`MLX_NOT_HELD`), nor the four rules no property
test checks against any library: `broadcast_pair`, `match_pair`, `slice_length`
and `function_shape`.
"""

MLX_NOT_HELD: dict[str, str] = {
    "dot": "MLX has no dot",
    "hstack": "MLX has no hstack",
    "vstack": "MLX has no vstack",
    "dstack": "MLX has no dstack",
    "column_stack": "MLX has no column_stack",
    "argwhere": "MLX has no argwhere: a result whose shape is read from the values is not in MLX",
    "nonzero": "MLX has no nonzero: a result whose shape is read from the values is not in MLX",
    "flatnonzero": "MLX has no flatnonzero: a result whose shape is read from the values is not in MLX",
    "partition": "MLX's partition takes one kth only, and checks it against the axis even of an empty array",
    "argpartition": "MLX's argpartition takes one kth only, and checks it against the axis even of an empty array",
}
"""Why MLX does not answer for a rule it does not hold, where there is more to say than that it is not checked."""

ARRAY_API_STRICT_BUGS: dict[str, Bug] = {}
"""The calls where array-api-strict has a bug: they answer `Unknown` under it."""

ARRAY_API_STRICT_HELD: frozenset[str] = PLAIN | frozenset({
    # Their property tests pass with array-api-strict as the oracle.
    "arg_reduce", "broadcast", "broadcast_arrays", "broadcast_to", "clip", "concatenate", "cumulative", "diff",
    "expand_dims", "index", "like", "matmul", "moveaxis", "outer", "reduce", "reduce_shape", "repeat", "reshape",
    "searchsorted", "squeeze", "stack", "tensordot", "tile", "transpose", "vecdot", "where",
    # array-api-strict's generated tables, asked of it again in CI (`tools/generate_tables.py --check`).
    "can_cast", "product_dtype", "reduce_dtype", "result_type", "ufunc_dtype", "ufunc_dtypes", "ufunc_method_dtype",
})
"""The rules that answer for array-api-strict, the Array API standard and nothing more.

The plain helpers, those whose property tests pass with array-api-strict
as the oracle, and the element types. Not the rules of functions the
standard does not have (`ARRAY_API_STRICT_NOT_HELD`), nor the four rules no
property test checks against any library: `broadcast_pair`, `match_pair`,
`slice_length` and `function_shape`, nor `nonzero`, which no property test
checks against array-api-strict.
"""

ARRAY_API_STRICT_NOT_HELD: dict[str, str] = {
    name: f"the Array API has no {name}"
    for name in (
        "dot", "inner", "swapaxes", "hstack", "vstack", "dstack", "column_stack", "pad", "partition", "argpartition",
        "argwhere", "flatnonzero",
    )
}
"""Why array-api-strict does not answer for a rule it does not hold: the standard has no such function."""

MEASURED: dict[str, tuple[Library, Mapping[str, Bug], frozenset[str]]] = {
    "jax32": (JAX32, JAX_BUGS, JAX_HELD),
    "jax64": (JAX64, JAX_BUGS, JAX_HELD),
    "torch": (TORCH, TORCH_BUGS, TORCH_HELD),
    "mlx": (MLX, MLX_BUGS, MLX_HELD),
    "array-api-strict": (ARRAY_API_STRICT, ARRAY_API_STRICT_BUGS, ARRAY_API_STRICT_HELD),
}
"""Each profile, its bugs and its rules held, by the name the measurement gives the library (`tools/libraries.py`)."""


@functools.cache
def _numpy_limited(max_axes: int | None, max_size: int | None) -> Dialect:
    return Dialect(NUMPY, RULES, max_axes=max_axes, max_size=max_size)


def _numpy(*, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """NumPy's rules, with the limits a result is held to: none by default."""
    return _numpy_limited(_limit("max_axes", max_axes), _limit("max_size", max_size))


JAX_NOT_HELD: dict[str, str] = {
    "partition": "JAX's kth must be one integer and its axis not None, which NumPy's rule does not ask",
    "argpartition": "JAX's kth must be one integer and its axis not None, which NumPy's rule does not ask",
}
"""Why JAX does not answer for a rule it does not hold, where there is more to say than that it is not checked."""


@functools.cache
def _jax_mode(x64: bool, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    profile = JAX64 if x64 else JAX32
    return Dialect(
        profile,
        JAX_HELD,
        JAX_BUGS,
        why_not=JAX_NOT_HELD,
        settings={"x64": True} if x64 else None,
        max_axes=max_axes,
        max_size=max_size,
    )


def _jax(*, x64: bool = False, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """JAX's rules: its 32-bit mode, JAX's default, or with `x64=True` its 64-bit mode (`jax_enable_x64`)."""
    if type(x64) is not bool:
        raise TypeError(f"library('jax') takes x64=True or x64=False, not {x64!r}")
    return _jax_mode(x64, _limit("max_axes", max_axes), _limit("max_size", max_size))


@functools.cache
def _torch_limited(max_axes: int | None, max_size: int | None) -> Dialect:
    return Dialect(TORCH, TORCH_HELD, TORCH_BUGS, why_not=TORCH_NOT_HELD, max_axes=max_axes, max_size=max_size)


def _torch(*, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """torch's rules. torch takes no setting of its own the rules read, only the limits."""
    return _torch_limited(_limit("max_axes", max_axes), _limit("max_size", max_size))


@functools.cache
def _mlx_limited(max_axes: int | None, max_size: int | None) -> Dialect:
    return Dialect(MLX, MLX_HELD, MLX_BUGS, why_not=MLX_NOT_HELD, max_axes=max_axes, max_size=max_size)


def _mlx(*, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """MLX's rules, on its CPU device, where it was measured: no setting of its own, only the limits."""
    return _mlx_limited(_limit("max_axes", max_axes), _limit("max_size", max_size))


@functools.cache
def _array_api_strict_limited(max_axes: int | None, max_size: int | None) -> Dialect:
    return Dialect(
        ARRAY_API_STRICT,
        ARRAY_API_STRICT_HELD,
        ARRAY_API_STRICT_BUGS,
        why_not=ARRAY_API_STRICT_NOT_HELD,
        max_axes=max_axes,
        max_size=max_size,
    )


def _array_api_strict(*, max_axes: int | None = None, max_size: int | None = None) -> Dialect:
    """array-api-strict's rules, at the standard's version it was measured on, 2025.12: only the limits."""
    return _array_api_strict_limited(_limit("max_axes", max_axes), _limit("max_size", max_size))


_PROFILES: dict[str, Callable[..., Dialect]] = {
    "numpy": _numpy, "jax": _jax, "torch": _torch, "mlx": _mlx, "array-api-strict": _array_api_strict,
}
"""What makes each library's `Dialect`, by name, from its settings as keywords.

A library is added here once its profile and its `held` set are checked
against it: JAX in both modes (#55), torch (#56), MLX (#244),
array-api-strict (#243). Tests add their own.
"""


def _library_of(name: str, settings: dict[str, Any]) -> Dialect:
    """`library(name, **settings)`, as a pickled `Dialect` is read back."""
    return library(name, **settings)


def library(name: str, **settings: Any) -> Dialect:
    """The rules answering for library `name`, under NumPy's names and signatures.

    Each call with the same name and settings returns the same object, so a
    client can keep one per library or ask again. `"numpy"` takes no
    setting of its own; with no limits its rules give exactly the module
    functions' answers. `"jax"` answers for JAX's 32-bit mode, its
    default, and `x64=True` for its 64-bit mode, where JAX runs with
    `jax_enable_x64`. `"torch"` takes no setting of its own, and `"mlx"`
    none either: it answers for MLX on its CPU device, where it was
    measured. `"array-api-strict"` answers for array-api-strict, the
    Array API standard and nothing more, at the standard's version it was
    measured on, 2025.12, and takes no setting of its own either. No
    library need be installed: the rules read what was measured of it.

    Every library takes two limits, off by default: by default a result
    past the library's limits is answered, as the rules prove it.
    `max_axes` is the most axes a result may have, and `max_size` the
    largest size of an axis and the largest product of the sizes other
    than 0, as NumPy counts the elements. A rule held to them that
    answers `Known` with more is refused instead: `too-many-axes` or
    `size-too-large`, each a `ValueError` (from `index` and `stack`, too
    many axes is an `IndexError`), named under torch, JAX, MLX and
    array-api-strict as `Exception`, which they were not measured for. A size that is a
    formula is held by its least value, and an `Unknown`'s likely reading
    is not held; `repairs` returns only the repairs whose result passes.
    NumPy's own limits are `max_axes=64` and, on a 64-bit platform,
    `max_size=2**63 - 1`; an array it allocates is held to its bytes too,
    the product times the item size, which the rules do not see.

        >>> import shaperules as sr
        >>> np_rules = sr.library("numpy")
        >>> np_rules.matmul((32, "n", 64), (64, 10)) == sr.matmul((32, "n", 64), (64, 10))
        True
        >>> "index" in np_rules.held
        True
        >>> sr.library("jax").result_type("int64", "float64")
        Known(value='float32')
        >>> sr.library("jax", x64=True).result_type("int64", "float64")
        Known(value='float64')
        >>> sr.library("torch").index((2, 3), (slice(None, None, -1),)).refusal.kind
        'index-negative-step'
        >>> sr.library("mlx").index((2,), sr.Mask((2,))).refusal.kind
        'index-boolean'
        >>> sr.library("array-api-strict").index((2, 3), (0,)).refusal.kind
        'index-every-axis'
        >>> sr.library("numpy", max_axes=64).expand_dims((1,) * 64, 0).refusal.kind
        'too-many-axes'

    Args:
        name: The library, as its module is imported: `"numpy"`, `"jax"`,
            `"torch"`, `"mlx"`, or `"array-api-strict"` as it is installed.
        **settings: The library's settings. Every library takes
            `max_axes` and `max_size`, each a non-negative integer or None,
            the default, for no limit. JAX has `x64` too, False by
            default, as `jax_enable_x64` is.

    Raises:
        ValueError: `name` is not a library the rules answer for, or a
            limit is negative.
        TypeError: a setting the library does not take, or a limit that
            is not an integer or None.
    """
    try:
        make = _PROFILES[name]
    except KeyError:
        known = ", ".join(repr(n) for n in sorted(_PROFILES))
        raise ValueError(f"the rules do not answer for {name!r}; they answer for {known}") from None
    try:
        inspect.signature(make).bind(**settings)
    except TypeError:
        raise TypeError(f"library({name!r}) does not take the settings given: {', '.join(sorted(settings))}") from None
    return make(**settings)
