"""Tensor-adapter synthesis: the shortest proven view pipeline from one shape to another.

A caller frequently knows the symbolic shape it has, such as `(B, H, T, D)`,
and the shape a later operation wants, such as `(B, T, H*D)`, but not the
sequence of NumPy calls between them. `synthesize_adapter` builds candidate
pipelines from `transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`
and `reshape`, proves every shape step for every assignment of the names the
facts allow, and follows each pipeline through `shaperules.layout`: a
pipeline whose every `reshape` is a view is a proven zero-copy adapter.

The adapter's `view` is `Known(True)` where it keeps its buffer for every
assignment, `Known(False)` where a reshape is proven to copy, and `Unknown`
where the answer depends on sizes, with `guard` stating exactly where the
pipeline runs and stays a view.

    >>> import shaperules as sr
    >>> found = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H", "D"))
    >>> found[0].view
    Known(value=True)
    >>> print(found[0])
    np.swapaxes(x, 1, 2)
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from operator import itemgetter
from typing import Any, TypeAlias, cast

from . import layout as _layout
from .axes import expand_dims, moveaxis, squeeze, swapaxes, transpose
from .cases import FALSE, TRUE, Condition
from .chains import Chain, Ref, Step, requires
from .dims import (
    AnyDim,
    Shape,
    ShapeLike,
    Sizes,
    as_shape,
    equal,
    fmt_shape,
    names,
    prod,
    run_at,
)
from .facts import Facts
from .layout import Layout, Reshaped
from .outcome import Known, Outcome, Unknown
from .reshaping import reshape

_MAX_PARTITION_RANK = 8
"""The largest rank whose source axes are partitioned exhaustively by bitmask."""

_MAX_PARTITIONS = 512
"""The most axis partitions followed for one pair of shapes; past it the search stops."""

StepKey: TypeAlias = tuple["AdapterOp", tuple[Any, ...]]
"""One step's identity for de-duplication: its operation and arguments."""

Pipeline: TypeAlias = tuple["AdapterStep", ...]
"""A sequence of adapter steps, empty for the identity."""

PipelineKey: TypeAlias = tuple[StepKey, ...]
"""A pipeline's identity for de-duplication: one `StepKey` per step."""

AdapterOrder: TypeAlias = tuple[int, int, bool, int, tuple[tuple[str, str], ...]]
"""The sort key of an adapter: view class, step count, names, reshapes and canonical steps."""


class AdapterOp(StrEnum):
    """The NumPy view operations an adapter step can call.

    A member is also its NumPy name, so `AdapterOp.RESHAPE == "reshape"` and
    `str(AdapterOp.RESHAPE) == "reshape"`. Each takes the array as its first
    argument, followed by the arguments in `AdapterStep.args`.
    """

    TRANSPOSE = "transpose"
    """`numpy.transpose(a, axes)`."""

    SWAPAXES = "swapaxes"
    """`numpy.swapaxes(a, axis1, axis2)`."""

    MOVEAXIS = "moveaxis"
    """`numpy.moveaxis(a, source, destination)`."""

    SQUEEZE = "squeeze"
    """`numpy.squeeze(a, axis)`."""

    EXPAND_DIMS = "expand_dims"
    """`numpy.expand_dims(a, axis)`."""

    RESHAPE = "reshape"
    """`numpy.reshape(a, newshape)`."""


@dataclass(frozen=True, slots=True, init=False)
class AdapterStep:
    """One NumPy view call in an adapter; the array is its implicit first argument.

    The arguments are data rather than references to a graph: a `reshape`
    holds the symbolic `Shape` it asks for, and the other operations hold the
    axis integers NumPy takes. Substituting concrete sizes for the names of
    the input shape makes every step directly runnable with the NumPy
    function named by `op`.

    Attributes:
        op: The NumPy function, an `AdapterOp` or its name as text. It is
            stored as an `AdapterOp`.
        args: The arguments after the array, exactly as the NumPy function
            takes them. Empty for operations that take only the array.
    """

    op: AdapterOp
    args: tuple[Any, ...] = ()

    def __init__(self, op: AdapterOp | str, args: Sequence[Any] = ()) -> None:
        """Normalize `op` to an `AdapterOp` and `args` to a tuple.

        Raises:
            ValueError: When `op` is not one of the adapter operations.
        """
        try:
            normalized = AdapterOp(op)
        except ValueError as error:
            allowed = ", ".join(member.value for member in AdapterOp)
            raise ValueError(f"AdapterStep op must be one of {allowed}, not {op!r}") from error
        object.__setattr__(self, "op", normalized)
        object.__setattr__(self, "args", tuple(args))

    def __str__(self) -> str:
        """The step as a NumPy call on `x`, with a shape's symbolic dims formatted as a shape."""
        if not self.args:
            return f"np.{self.op.value}(x)"
        shown = ", ".join(_show_arg(arg) for arg in self.args)
        return f"np.{self.op.value}(x, {shown})"


@dataclass(frozen=True, slots=True)
class Adapter:
    """A proven pipeline of NumPy view operations, and whether it keeps the buffer.

    Attributes:
        steps: The calls in order; empty when the input shape already equals
            the target under the facts.
        result: The target shape, proven equal to the pipeline's last shape
            for every assignment the facts allow.
        view: `Known(True)` when every step keeps its operand's buffer for
            every assignment the facts allow; `Known(False)` when a
            `reshape` is proven to copy; `Unknown` when whether it copies
            depends on the sizes, with `guard` saying where it stays a view.
        guard: The `Condition` under which the pipeline runs and is a view:
            `TRUE` for a proven unconditional view, `FALSE` for a proven
            copy, and the exact guard for an `Unknown` view.
    """

    steps: Pipeline
    result: Shape
    view: Outcome[bool]
    guard: Condition = field(default=TRUE)

    @property
    def zero_copy(self) -> bool | None:
        """Whether the pipeline is proven to keep the buffer.

        Returns:
            True for `Known(True)`, False for `Known(False)`, and None
            when `view` is `Unknown` and a `guard` decides the answer.
        """
        return self.view.value if isinstance(self.view, Known) else None

    def __str__(self) -> str:
        """The pipeline as a sequence of NumPy calls, or `no steps` for the identity."""
        return "; ".join(str(step) for step in self.steps) or "no steps"


def synthesize_adapter(
    source: ShapeLike | str,
    expect: ShapeLike | str,
    *,
    facts: Facts | None = None,
    layout: Layout | None = None,
    zero_copy: bool = False,
) -> tuple[Adapter, ...]:
    """The shortest proven view pipelines from one symbolic shape to another.

    Each target axis is matched to a product of source axes, the source axes
    are partitioned and ordered to give the target axes, and the partition is
    emitted as a short sequence of axis moves, singleton changes and `reshape`
    calls. A target whose axes do not partition the source, such as splitting
    one concrete axis into two, is tried as a single `reshape` instead. Every
    step is then proved with its shape rule for every assignment `facts`
    allows, and its memory behavior is followed through `shaperules.layout`;
    where a `reshape` is in doubt, `sr.requires(..., no_copy=True)` gives the
    exact `guard` under which the pipeline stays a view.

    Candidates are ordered by:

    1. proven zero-copy views (`Known(True)`), then guarded views
       (`Unknown`), then proven copies (`Known(False)`);
    2. fewer steps;
    3. keeping every name of `source` in the target;
    4. fewer explicit `reshape` calls;
    5. the canonical step sequence.

    When `zero_copy=True`, pipelines proven to copy are dropped; guarded
    pipelines whose `guard` depends on sizes are returned with that guard.
    When no candidate is a view, `zero_copy=True` returns an empty tuple, and
    asking with `zero_copy=False` shows the copying pipelines and their
    `Known(False)` answers.

    Args:
        source: The input shape, without a run of axes. An integer or a text
            shape is read as `sr.as_shape` reads it.
        expect: The target shape, without a run of axes.
        facts: Facts about the names, which the shape and layout proofs use.
            None states none.
        layout: The input's layout. None takes the input in C order.
        zero_copy: When True, drop pipelines proven to copy and keep only
            proven and guarded views.

    Returns:
        The adapters, best first. Empty when no proven pipeline between the
        shapes exists.

    Raises:
        TypeError: When `facts` is neither a `Facts` nor None, or `layout` is
            neither a `Layout` nor None.
        ValueError: When either shape holds a run of axes, or `layout`'s
            shape does not match `source`.

    Example:
        >>> import shaperules as sr
        >>> adapter = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H", "D"))[0]
        >>> print(adapter)
        np.swapaxes(x, 1, 2)
        >>> adapter.zero_copy
        True
    """
    if facts is not None and not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    if layout is not None and not isinstance(layout, Layout):
        raise TypeError(f"layout must be a Layout object or None, not {layout!r}")
    raw_source = as_shape(source)
    raw_target = as_shape(expect)
    if run_at(raw_source) is not None or run_at(raw_target) is not None:
        raise ValueError("synthesize_adapter does not support a run of axes")
    source_shape = cast(Sizes, raw_source)
    target = cast(Sizes, raw_target)
    if layout is not None and layout.shape != source_shape:
        raise ValueError(f"layout has shape {fmt_shape(layout.shape)}, expected {fmt_shape(source_shape)}")
    initial_layout = _layout.c_order(source_shape) if layout is None else layout

    candidates: list[Pipeline] = []
    seen: set[PipelineKey] = set()

    if _shapes_equal(source_shape, target, facts):
        _add_candidate(candidates, seen, [])
    partitioned: list[Pipeline] = []
    if len(source_shape) <= _MAX_PARTITION_RANK:
        partitioned = _partition_pipelines(source_shape, target, facts)
        for pipeline in partitioned:
            _add_candidate(candidates, seen, list(pipeline))
    if not partitioned:
        # Splitting an axis or flattening across axes is a reshape whose
        # source axes do not partition into the target axes. Try it when
        # the shape rule proves it; the layout proof still decides view or copy.
        _add_candidate(candidates, seen, [AdapterStep(AdapterOp.RESHAPE, (target,))])

    adapters: list[Adapter] = []
    for steps in candidates:
        adapter = _prove(steps, source_shape, target, initial_layout, facts)
        if adapter is None:
            continue
        if zero_copy and isinstance(adapter.view, Known) and adapter.view.value is False:
            continue
        adapters.append(adapter)

    source_names = {name for dim in source_shape for name in names(dim)}
    target_names = {name for dim in target for name in names(dim)}
    kept = source_names <= target_names
    ranked = [(_adapter_order(adapter, kept), adapter) for adapter in adapters]
    ranked.sort(key=itemgetter(0))
    return tuple(adapter for _, adapter in ranked)


def _add_candidate(candidates: list[Pipeline], seen: set[PipelineKey], steps: Sequence[AdapterStep]) -> None:
    """Add one pipeline to the candidate list unless its step sequence was already seen."""
    pipeline = tuple(steps)
    key: PipelineKey = tuple((step.op, step.args) for step in pipeline)
    if key not in seen:
        seen.add(key)
        candidates.append(pipeline)


def _adapter_order(adapter: Adapter, kept: bool) -> AdapterOrder:
    """The sort key of one adapter, with proven views before guarded views before copies."""
    if isinstance(adapter.view, Known):
        view_rank = 0 if adapter.view.value else 2
    else:
        view_rank = 1
    reshapes = sum(1 for step in adapter.steps if step.op is AdapterOp.RESHAPE)
    canonical = tuple((step.op.value, repr(step.args)) for step in adapter.steps)
    return view_rank, len(adapter.steps), not kept, reshapes, canonical


def _partition_pipelines(source: Sizes, target: Sizes, facts: Facts | None) -> list[Pipeline]:
    """Pipelines for every partition of the source axes into products matching each target axis.

    A source axis is a bit in a mask; an output axis may consume any disjoint
    subset whose product the rules prove equal to the target size under the
    facts. Any source axis left unused must itself be proven equal to 1 (and
    is squeezed away). Each complete partition yields one or more candidate
    pipelines from `_pipelines_for_partition`.
    """
    rank = len(source)
    if rank == 0:
        return []
    full = (1 << rank) - 1
    choices: list[list[int]] = []
    for want in target:
        found: list[int] = []
        for mask in range(1 << rank):
            if mask == 0:
                product: Any = 1
            else:
                product = prod(tuple(source[i] for i in range(rank) if mask & (1 << i)))
            if equal(product, want, facts):
                found.append(mask)
        choices.append(found)

    partitions: list[tuple[int, ...]] = []
    _collect_partitions(0, 0, [], choices, source, facts, full, partitions)

    pipelines: list[Pipeline] = []
    for partition in partitions:
        pipelines.extend(_pipelines_for_partition(source, target, partition, facts, rank))
    return pipelines


def _collect_partitions(
    index: int,
    used: int,
    groups: list[int],
    choices: list[list[int]],
    source: Sizes,
    facts: Facts | None,
    full: int,
    partitions: list[tuple[int, ...]],
) -> bool:
    """Collect disjoint axis masks for the target axes, returning True once the limit is hit.

    Args:
        index: The target axis currently being assigned.
        used: The bitmask of source axes already assigned.
        groups: The masks chosen so far, one per assigned target axis.
        choices: For each target axis, every source-axis mask whose product fits.
        source: The source sizes, to check any leftover axes are proven 1.
        facts: Facts about the names, used by `equal`.
        full: The mask of all source axes.
        partitions: The accumulator of complete masks.

    Returns:
        True when `_MAX_PARTITIONS` was reached, so the caller stops searching.
    """
    if index == len(choices):
        leftover = full & ~used
        if any(not equal(source[i], 1, facts) for i in range(len(source)) if leftover & (1 << i)):
            return False
        partitions.append(tuple(groups))
        return len(partitions) >= _MAX_PARTITIONS
    for mask in choices[index]:
        if mask & used:
            continue
        groups.append(mask)
        hit_limit = _collect_partitions(index + 1, used | mask, groups, choices, source, facts, full, partitions)
        groups.pop()
        if hit_limit:
            return True
    return False


def _pipelines_for_partition(
    source: Sizes,
    target: Sizes,
    partition: tuple[int, ...],
    facts: Facts | None,
    rank: int,
) -> list[Pipeline]:
    """Translate one axis partition into candidate view pipelines.

    The canonical pipeline squeezes any dropped axes, moves the retained axes
    into target-group order and finishes with one `reshape` when grouping or
    singleton insertion remains. When no group merges axes, an alternative
    uses `expand_dims` for target singletons; when axes were dropped, two
    alternatives keep them through the permutation so a single final reshape
    removes them instead of a separate squeeze.
    """
    used = 0
    for mask in partition:
        used |= mask
    dropped = [i for i in range(rank) if not (used & (1 << i))]
    groups = [tuple(i for i in range(rank) if mask & (1 << i)) for mask in partition]
    order = [i for group in groups for i in group]
    retained = [i for i in range(rank) if i not in dropped]

    out: list[Pipeline] = []

    # Squeeze dropped singletons, then move retained axes into target order, then regroup.
    steps: list[AdapterStep] = []
    if dropped:
        axis: Any = tuple(dropped) if len(dropped) > 1 else dropped[0]
        steps.append(AdapterStep(AdapterOp.SQUEEZE, (axis,)))
    if retained:
        perm = tuple(retained.index(i) for i in order)
        move = _permute_step(perm, len(retained))
        if move is not None:
            steps.append(move)
    current = tuple(source[i] for i in order)
    if not _shapes_equal(current, target, facts):
        steps.append(AdapterStep(AdapterOp.RESHAPE, (target,)))
    out.append(tuple(steps))

    # When no target axis merges source axes, explicit expand_dims can add
    # the target's singleton axes instead of a final reshape.
    if all(len(group) <= 1 for group in groups):
        expand_steps: list[AdapterStep] = []
        if dropped:
            axis = tuple(dropped) if len(dropped) > 1 else dropped[0]
            expand_steps.append(AdapterStep(AdapterOp.SQUEEZE, (axis,)))
        if retained:
            perm = tuple(retained.index(i) for i in order)
            move = _permute_step(perm, len(retained))
            if move is not None:
                expand_steps.append(move)
        holes = tuple(j for j, group in enumerate(groups) if not group)
        if holes:
            hole_axis: Any = holes if len(holes) > 1 else holes[0]
            expand_steps.append(AdapterStep(AdapterOp.EXPAND_DIMS, (hole_axis,)))
        out.append(tuple(expand_steps))

    # Alternative: keep dropped axes in the transpose and let one reshape remove them.
    if dropped:
        for order_all in (tuple(dropped) + tuple(order), tuple(order) + tuple(dropped)):
            alt_steps: list[AdapterStep] = []
            if order_all != tuple(range(rank)):
                move_alt = _permute_step(order_all, rank)
                if move_alt is not None:
                    alt_steps.append(move_alt)
            current_alt = tuple(source[i] for i in order_all)
            if not _shapes_equal(current_alt, target, facts):
                alt_steps.append(AdapterStep(AdapterOp.RESHAPE, (target,)))
            out.append(tuple(alt_steps))
    return out


def _permute_step(perm: tuple[int, ...], rank: int) -> AdapterStep | None:
    """The shortest single step for an axis permutation, or None when it is the identity.

    A two-axis exchange becomes `swapaxes`, a single axis insertion becomes
    `moveaxis`, and every other permutation is one `transpose`.
    """
    identity = tuple(range(rank))
    if perm == identity:
        return None
    for i in range(rank):
        for j in range(i + 1, rank):
            swapped = list(identity)
            swapped[i], swapped[j] = swapped[j], swapped[i]
            if tuple(swapped) == perm:
                return AdapterStep(AdapterOp.SWAPAXES, (i, j))
    for source in range(rank):
        for destination in range(rank):
            if _moveaxis_perm(rank, source, destination) == perm:
                return AdapterStep(AdapterOp.MOVEAXIS, (source, destination))
    return AdapterStep(AdapterOp.TRANSPOSE, (perm,))


def _moveaxis_perm(rank: int, source: int, destination: int) -> tuple[int, ...]:
    """The transpose axes tuple NumPy's `moveaxis(a, source, destination)` gives.

    Args:
        rank: The number of axes.
        source: The original index of the axis being moved.
        destination: Its index in the result.
    """
    order = [i for i in range(rank) if i != source]
    order.insert(destination, source)
    return tuple(order)


def _shapes_equal(a: Shape, b: Shape, facts: Facts | None) -> bool:
    """Whether two same-rank shapes have equal sizes at every axis under `facts`."""
    if len(a) != len(b):
        return False
    return all(equal(cast(Any, x), cast(Any, y), facts) for x, y in zip(a, b, strict=True))


def _prove(
    steps: Pipeline,
    source: Sizes,
    target: Sizes,
    initial_layout: Layout,
    facts: Facts | None,
) -> Adapter | None:
    """Prove one candidate pipeline's shapes and classify its memory behavior.

    The shape walk must answer `Known` at every step and end equal to `target`
    under `facts`. The layout walk follows each step from `initial_layout`
    through `shaperules.layout`; a `Reshaped(view=False)` settles a proven
    copy, and an `Unknown` layout falls back to `requires(..., no_copy=True)`
    for the exact condition under which the pipeline keeps its buffer.
    """
    shape: Shape = source
    for step in steps:
        rule = _shape_rule(step.op)
        outcome = rule(shape, *step.args, facts=facts)
        if not isinstance(outcome, Known):
            return None
        shape = outcome.value
    if not _shapes_equal(shape, target, facts):
        return None

    if not steps:
        return Adapter((), target, Known(True), TRUE)

    current_layout: Any = initial_layout
    view: bool | None = True
    unknown_reason: str | None = None
    likely_view: bool | None = None
    for step in steps:
        if unknown_reason is not None:
            break
        outcome = _layout_rule(step.op, current_layout, *step.args, facts=facts)
        if isinstance(outcome, Known):
            if isinstance(outcome.value, Reshaped):
                current_layout = outcome.value.layout
                if not outcome.value.view:
                    view = False
            else:
                current_layout = outcome.value
        elif isinstance(outcome, Unknown):
            unknown_reason = outcome.reason
            view = None
            if isinstance(outcome.likely, Known) and isinstance(outcome.likely.value, Reshaped):
                likely_view = outcome.likely.value.view
        else:
            return None

    if view is True:
        return Adapter(steps, target, Known(True), TRUE)
    if view is False:
        return Adapter(steps, target, Known(False), FALSE)

    # The layout rule was unsure: ask the chain engine for the exact guard.
    chain = _adapter_chain(steps, source, initial_layout)
    pre = requires(chain, facts=facts, expect=target, no_copy=True)
    guard = pre.guard
    verdict = guard.under(facts)
    if verdict is True:
        return Adapter(steps, target, Known(True), TRUE)
    if verdict is False:
        return Adapter(steps, target, Known(False), FALSE)
    if not pre.paths:
        reason = pre.open[0].reason if pre.open else (unknown_reason or "no path keeps the buffer")
        if guard == FALSE:
            return Adapter(steps, target, Known(False), FALSE)
        return Adapter(steps, target, Unknown(reason, None), guard)
    reason = unknown_reason or "whether the reshape keeps the buffer depends on the sizes"
    likely = None if likely_view is None else Known(likely_view)
    return Adapter(steps, target, Unknown(reason, likely), guard)


def _adapter_chain(steps: Pipeline, source: Sizes, initial_layout: Layout) -> Chain:
    """Build the `shaperules.chains.Chain` for an adapter under input name `"x"`.

    Steps have no references of their own; this threads each one to the
    previous step's result so `requires(..., no_copy=True)` can follow them.
    """
    chain_steps: list[Step] = []
    for index, step in enumerate(steps):
        previous: Ref = Ref("x") if index == 0 else Ref(index - 1)
        chain_steps.append(Step(step.op.value, previous, *step.args))
    return Chain({"x": source}, chain_steps, layouts={"x": initial_layout})


def _shape_rule(op: AdapterOp) -> Callable[..., Outcome[Shape]]:
    """The shape rule for one adapter operation."""
    rules: dict[AdapterOp, Callable[..., Outcome[Shape]]] = {
        AdapterOp.TRANSPOSE: transpose,
        AdapterOp.SWAPAXES: swapaxes,
        AdapterOp.MOVEAXIS: moveaxis,
        AdapterOp.SQUEEZE: squeeze,
        AdapterOp.EXPAND_DIMS: expand_dims,
        AdapterOp.RESHAPE: reshape,
    }
    return rules[op]


def _layout_rule(op: AdapterOp, current: Any, *args: Any, facts: Facts | None) -> Outcome[Any]:
    """Follow one adapter operation through `shaperules.layout` from `current`."""
    rules: dict[AdapterOp, Callable[..., Outcome[Any]]] = {
        AdapterOp.TRANSPOSE: _layout.transpose,
        AdapterOp.SWAPAXES: _layout.swapaxes,
        AdapterOp.MOVEAXIS: _layout.moveaxis,
        AdapterOp.SQUEEZE: _layout.squeeze,
        AdapterOp.EXPAND_DIMS: _layout.expand_dims,
        AdapterOp.RESHAPE: _layout.reshape,
    }
    return rules[op](current, *args, facts=facts)


def _show_arg(arg: Any) -> str:
    """Render one step argument for `AdapterStep.__str__`.

    A tuple of sizes is printed as a parenthesized shape; other values use
    their Python representation, which keeps axis integers and tuples clear.
    """
    if (
        isinstance(arg, tuple)
        and arg
        and all(isinstance(dim, int) or hasattr(dim, "terms") or isinstance(dim, AnyDim) for dim in arg)
    ):
        return fmt_shape(arg)
    return repr(arg)
