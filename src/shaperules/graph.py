"""Whole-DAG shape repair: one small edit at an earlier node, proven at the sink.

`sr.repairs` answers for one call. A shape that is wrong at the sink of a
chain of calls often comes from an earlier node: a reduction that dropped an
axis it should have kept, an axis moved the wrong way, or a `None` dropped
from an index. `repair_graph` edits one node's arguments, propagates shapes
forward through the rest of the chain, and keeps every edit after which every
node has a `Known` shape and the sink has the expected shape.

The graph is a `shaperules.chains.Chain`: named inputs, and `Step`s that call
any shape rule with `Ref`s to inputs or earlier steps. This is the same
computation graph the annotation stack lowers functions into, so a client
can hand its chain directly to the repair search.

    >>> import shaperules as sr
    >>> from shaperules.chains import Chain, Ref, Step
    >>> chain = Chain(
    ...     inputs={"x": ("n", "k")},
    ...     steps=[Step("transpose", Ref("x"), (0,))],
    ... )
    >>> found = sr.repair_graph(chain, expect=("n", "k"))
    >>> print(found[0])
    node 0 (transpose): axes (0,) -> (0, 1)
"""
from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter
from types import MappingProxyType
from typing import Any, TypeAlias

from .chains import _SHAPE_RULES, Chain, Step, _resolve
from .dims import AnyDim, Run, Shape, ShapeLike, as_shape, names, run_names
from .facts import Facts
from .outcome import Known, Outcome, Unknown

_MAX_PERMUTATION_RANK = 5
"""Up to this rank `transpose` tries every axis permutation; above it, swaps and moves of the written axes."""

FieldUpdate: TypeAlias = tuple[str, Any]
"""One argument of a `Step` replaced by a value, as `_replace_fields` takes it."""

RepairOrder: TypeAlias = tuple[int, bool, int, int, bool, int, str]
"""The sort key of a repair: minimality, names, node disturbance, singleton axes and position."""

_OutcomeList: TypeAlias = tuple[Outcome[Shape], ...]
"""The answer of every step of a chain, in topological order."""

_ShapeTail: TypeAlias = tuple[Shape, ...]
"""The proven output shape of every step of a chain, in topological order."""


@dataclass(frozen=True, slots=True)
class StepEdit:
    """One edit to one node of a graph.

    A `StepEdit` records both sides of the change so a client can render its
    own diagnostic, apply the edit to source code, or inspect what the search
    replaced. The edit makes `after` in place of `before` at `step` in the
    graph's `Chain.steps`; all references remain valid because no node is
    added or removed and arguments carrying `Ref`s are preserved.

    Attributes:
        step: The 0-based index of the edited node in `chain.steps`.
        before: The node as written in the original graph.
        after: The node with the edit.
    """

    step: int
    before: Step
    after: Step

    def __str__(self) -> str:
        """The edit in words: the node, its rule and the changed arguments."""
        return f"node {self.step} ({self.before.rule}): {_describe(self.before, self.after)}"


@dataclass(frozen=True, slots=True)
class GraphRepair:
    """One edit of a graph after which every node is proven and the sink has its shape.

    A repair is a proof in the same sense as `Known`: every node's rule
    answers `Known` on the edited graph under the facts, and the last node's
    shape matches the requested expectation. The `chain` is ready to inspect
    or run through `sr.requires` again.

    Attributes:
        edits: The edits, at most one in this release. Empty when the graph
            as written is already proven and has the expected shape.
        chain: The edited graph, a `shaperules.chains.Chain`.
        shapes: The proven shape of every input and every node, keyed by input
            name or 0-based step index, read-only.
        result: The proven shape of the last node.
    """

    edits: tuple[StepEdit, ...]
    chain: Chain
    shapes: Mapping[str | int, Shape]
    result: Shape

    def __str__(self) -> str:
        """The edits in words, or `no edit` when the graph needed none."""
        return "; ".join(str(edit) for edit in self.edits) or "no edit"


def repair_graph(
    chain: Chain,
    *,
    expect: ShapeLike | str | None = None,
    facts: Facts | None = None,
    max_edits: int = 1,
) -> tuple[GraphRepair, ...]:
    """The single-node edits after which a whole chain is proven and has the expected result.

    The search visits nodes in topological order, stopping after the first
    node whose original answer is not `Known` because no later edit can make
    that earlier node proven. At each visited node it generates argument-only
    edits for the rule:

    - `reduce` and `reduce_shape`: toggle `keepdims`, try every reduction
      axis, axis tuple and `None`;
    - `transpose`: try `axes=None`, every permutation, and for long ranks the
      written order, its reverse, swaps and single moves;
    - `swapaxes` and `moveaxis`: try every pair of axes / source and
      destination;
    - `squeeze` and `expand_dims`: try `None`, single axes and axis tuples;
    - `reshape`: try the sink expectation at the sink, each `-1` position and
      a flat `(-1,)`;
    - `index`: add, remove and move `None` axes in the key;
    - `concatenate` and `stack`: try every axis; `broadcast_to`: try the sink
      expectation at the sink; `matmul`: exchange the two operands.

    Every candidate is re-propagated forward from its node through the shape
    rules with `facts`. A repair is kept only when every node has a `Known`
    shape and the last shape matches `expect` (where `ANY` is any size and
    `ANY_RUN` any run, as in `sr.repairs`).

    A graph already proven and matching `expect` returns one repair with no
    edits. A graph whose prefix is not proven cannot be repaired by editing a
    later node, since every node must be proven.

    Repairs are ordered by:

    1. number of edits, with no edit first;
    2. the result keeping every name of the inputs;
    3. the edited node losing fewer names of its input and changing rank less;
    4. the result having no more axes of size 1 than the inputs and `expect`;
    5. the earliest edited node (upstream first), then canonical step order.

    Two repairs that leave every node with the same shapes are returned once.

    Args:
        chain: The computation graph, a `shaperules.chains.Chain`.
        expect: The shape the sink should have. `ANY` matches any size and
            `ANY_RUN` any run. None asks only that every node is proven.
        facts: Facts about the names, which the rules and edits use. None
            states none.
        max_edits: How many nodes may be edited. This release supports one.

    Returns:
        The repairs, best first. Empty when no single-node edit gives a
        proof.

    Raises:
        TypeError: When `chain` is not a `Chain`, or `facts` is neither a
            `Facts` nor None.
        ValueError: When `max_edits` is not 1, or `expect` is not a shape.

    Example:
        >>> import shaperules as sr
        >>> from shaperules.chains import Chain, Ref, Step
        >>> broken = Chain(
        ...     inputs={"x": ("B", "H", "T", "D"), "bias": ("T",)},
        ...     steps=[
        ...         Step("reduce", Ref("x"), axis=-1, keepdims=False),
        ...         Step("broadcast", Ref(0), Ref("bias")),
        ...         Step("reduce", Ref(1), axis=-1, keepdims=True),
        ...     ],
        ... )
        >>> found = sr.repair_graph(broken, expect=("B", "H", "T", 1))
        >>> print(found[0])
        node 0 (reduce): keepdims False -> True
    """
    if not isinstance(chain, Chain):
        raise TypeError(f"repair_graph asks for a Chain, not {type(chain).__name__}")
    if facts is not None and not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    if max_edits != 1:
        raise ValueError(f"repair_graph supports one edited node, not {max_edits}")
    wanted = None if expect is None else as_shape(expect)

    original_outcomes = _walk(chain, facts)
    original_known = all(isinstance(outcome, Known) for outcome in original_outcomes)
    found: list[tuple[RepairOrder, GraphRepair]] = []
    seen_shapes: set[_ShapeTail] = set()

    if original_known:
        shapes = tuple(outcome.value for outcome in original_outcomes if isinstance(outcome, Known))
        assert len(shapes) == len(chain.steps)
        if wanted is None or _matches(shapes[-1], wanted):
            return (_repair((), chain, chain.inputs, shapes),)

    prefix: list[Shape] = []
    prefix_values: dict[str | int, Shape] = {}
    for name, shape in chain.inputs.items():
        prefix_values[name] = shape
    input_names = {name for shape in chain.inputs.values() for name in (*names(shape), *run_names(shape))}
    expect_ones = max((_ones(s) for s in (*chain.inputs.values(), *(() if wanted is None else (wanted,)))), default=0)

    for index, step in enumerate(chain.steps):
        # A node can only repair a chain whose prefix before it is already proven.
        if len(prefix) != index:
            break
        input_shape = _first_shape(step, prefix_values)
        sink = wanted if index == len(chain.steps) - 1 else None
        options = _step_edits(step, input_shape, prefix_values, facts, sink)
        for candidate in options:
            if candidate == step:
                continue
            outputs = _evaluate_edit(chain, index, candidate, prefix, prefix_values, facts)
            if outputs is None:
                continue
            if wanted is not None and not _matches(outputs[-1], wanted):
                continue
            if outputs in seen_shapes:
                continue
            seen_shapes.add(outputs)
            edited = _with_step(chain, index, candidate)
            repair = _repair((StepEdit(index, step, candidate),), edited, chain.inputs, outputs)
            order = _repair_order(repair, index, candidate, outputs[index], input_shape, input_names, expect_ones)
            found.append((order, repair))
        outcome = _walk_step(chain, index, prefix_values, facts)
        if isinstance(outcome, Known):
            prefix.append(outcome.value)
            prefix_values[index] = outcome.value
        else:
            break

    found.sort(key=itemgetter(0))
    return tuple(repair for _, repair in found)


def _repair_order(
    repair: GraphRepair,
    index: int,
    candidate: Step,
    node_shape: Shape,
    input_shape: Shape | None,
    input_names: set[str],
    expect_ones: int,
) -> RepairOrder:
    """The deterministic sort key of a one-edit repair.

    Args:
        repair: The candidate repair whose sink result is ranked.
        index: The edited node's step index.
        candidate: The edited step, used as the final tiebreak.
        node_shape: The proven shape of the edited node after the edit.
        input_shape: The edited node's input shape, or None when unknown.
        input_names: Every symbolic name occurring in the graph inputs.
        expect_ones: The largest number of size-1 axes in any input or `expect`.
    """
    kept = input_names <= {*names(repair.result), *run_names(repair.result)}
    extra_ones = _ones(repair.result) > expect_ones
    node_names = set(_shape_names(node_shape))
    input_node_names = set(_shape_names(input_shape or ()))
    lost = len(input_node_names - node_names)
    rank_change = abs(len(node_shape) - len(input_shape or ()))
    return (1, not kept, lost, rank_change, extra_ones, index, _step_text(candidate))


def _repair(
    edits: tuple[StepEdit, ...],
    chain: Chain,
    inputs: Mapping[str, Shape],
    outputs: _ShapeTail,
) -> GraphRepair:
    """Assemble a `GraphRepair` with every input and step output keyed for lookup."""
    shapes: dict[str | int, Shape] = {}
    for name, shape in inputs.items():
        shapes[name] = shape
    for index, shape in enumerate(outputs):
        shapes[index] = shape
    return GraphRepair(edits, chain, MappingProxyType(shapes), outputs[-1])


def _with_step(chain: Chain, index: int, step: Step) -> Chain:
    """A copy of `chain` with the step at `index` replaced by `step`."""
    steps = list(chain.steps)
    steps[index] = step
    return Chain(dict(chain.inputs), steps, layouts=dict(chain.layouts) if chain.layouts else None)


def _walk(chain: Chain, facts: Facts | None) -> _OutcomeList:
    """Ask every step of `chain` in order, carrying forward each `Known` result.

    Steps after a non-`Known` answer cannot resolve their references; `_ask`
    records them as `Unknown` so the returned tuple still has one entry per
    step. This is also what tells the repair search where the proven prefix
    ends.
    """
    values: dict[str | int, Shape] = {}
    for name, shape in chain.inputs.items():
        values[name] = shape
    outcomes: list[Outcome[Shape]] = []
    for index in range(len(chain.steps)):
        outcome = _walk_step(chain, index, values, facts)
        outcomes.append(outcome)
        if isinstance(outcome, Known):
            values[index] = outcome.value
    return tuple(outcomes)


def _walk_step(chain: Chain, index: int, values: Mapping[str | int, Shape], facts: Facts | None) -> Outcome[Shape]:
    """Ask the one step at `index` of `chain` with the values proven so far."""
    step = chain.steps[index]
    answer = _ask(step, values, facts)
    return answer


def _ask(step: Step, values: Mapping[str | int, Shape], facts: Facts | None) -> Outcome[Shape]:
    """Resolve a step's `Ref`s against `values` and ask its shape rule.

    A `KeyError` means an operand refers to a step whose answer was not
    `Known`, so its shape is unavailable; the result is `Unknown` with a
    reason that names the missing proof.
    """
    rule = _SHAPE_RULES[step.rule]
    try:
        args = tuple(_resolve(arg, values) for arg in step.args)
        kwargs = {key: _resolve(value, values) for key, value in step.kwargs.items()}
    except KeyError:
        return Unknown("an operand of this step is not proven")
    kwargs["facts"] = facts
    return rule(*args, **kwargs)


def _evaluate_edit(
    chain: Chain,
    index: int,
    candidate: Step,
    prefix: Sequence[Shape],
    inputs: Mapping[str | int, Shape],
    facts: Facts | None,
) -> _ShapeTail | None:
    """Evaluate one candidate edit at `index` and its downstream suffix.

    The first `index` steps keep their original proven `prefix` shapes; the
    candidate replaces step `index`, and the remaining original steps run on
    the new values. Returns every step's output shape, or None as soon as a
    step refuses, raises, or answers anything but `Known`.
    """
    values: dict[str | int, Shape] = {}
    for key, shape in inputs.items():
        values[key] = shape
    outputs: list[Shape] = []
    for i, shape in enumerate(prefix):
        values[i] = shape
        outputs.append(shape)
    try:
        outcome = _ask(candidate, values, facts)
    except (TypeError, ValueError):
        return None
    if not isinstance(outcome, Known):
        return None
    values[index] = outcome.value
    outputs.append(outcome.value)
    for i in range(index + 1, len(chain.steps)):
        try:
            outcome = _ask(chain.steps[i], values, facts)
        except (TypeError, ValueError):
            return None
        if not isinstance(outcome, Known):
            return None
        values[i] = outcome.value
        outputs.append(outcome.value)
    return tuple(outputs)


def _first_shape(step: Step, values: Mapping[str | int, Shape]) -> Shape | None:
    """The shape of a step's first operand, where the prefix has already proven it.

    `reduce_shape` names the reduction before its shape operand, and joins
    take a list of operands, so their first array operand is found at the
    rule's first shape argument. None means the shape is not yet available
    and rank-dependent edits cannot be generated for this step.
    """
    args = step.args
    if not args:
        return None
    if step.rule == "reduce_shape":
        if len(args) < 2:
            return None
        first = args[1]
    else:
        first = args[0]
    if step.rule in ("concatenate", "stack"):
        try:
            listed = _resolve(first, values)
        except KeyError:
            return None
        if not isinstance(listed, Sequence) or isinstance(listed, (str, bytes)) or not listed:
            return None
        first = listed[0]
    try:
        resolved = _resolve(first, values)
    except KeyError:
        return None
    try:
        return as_shape(resolved)
    except (TypeError, ValueError):
        return None


def _has_field(step: Step, name: str) -> bool:
    """Whether `step` writes the named field, positionally or as a keyword."""
    if name in step.kwargs:
        return True
    order = _FIELD_ORDER.get(step.rule, ())
    return name in order and order.index(name) < len(step.args)


def _argument(step: Step, name: str, default: Any = None) -> Any:
    """Read the named argument of `step`, or `default` when it was not written."""
    if name in step.kwargs:
        return step.kwargs[name]
    order = _FIELD_ORDER.get(step.rule, ())
    if name in order:
        index = order.index(name)
        if index < len(step.args):
            return step.args[index]
    return default


def _replace_fields(step: Step, *updates: FieldUpdate) -> Step:
    """A copy of `step` with fields replaced in the style they were written.

    A keyword stays a keyword, a positional argument keeps its position, and
    a field that was omitted (taking its default) is added as a keyword. This
    keeps an edit equal to the original spelling a client would write.
    """
    args = list(step.args)
    kwargs = dict(step.kwargs)
    order = _FIELD_ORDER.get(step.rule, ())
    for name, value in updates:
        if name in kwargs:
            kwargs[name] = value
        elif name in order and order.index(name) < len(args):
            args[order.index(name)] = value
        else:
            kwargs[name] = value
    return Step(step.rule, *args, **kwargs)


def _step_edits(
    step: Step,
    input_shape: Shape | None,
    values: Mapping[str | int, Shape],
    facts: Facts | None,
    sink_expect: Shape | None,
) -> list[Step]:
    """Every argument candidate for one node, dispatched to its rule's generator.

    Args:
        step: The original node.
        input_shape: The proven shape of its first operand, where available.
        values: Every proven value in the prefix, for resolving join operands.
        facts: Facts about the names, used by the rules and axis filtering.
        sink_expect: The expected sink shape when this node is the last step,
            allowing a sink reshape or broadcast target to be rewritten to it.

    Returns:
        Distinct candidate steps, not necessarily different from `step`; the
        caller skips no-op candidates and re-proves each one forward.
    """
    if not step.args:
        return []
    rule = step.rule
    if rule in ("reduce", "reduce_shape"):
        return _reduce_edits(step, input_shape, facts)
    if rule == "transpose":
        return _transpose_edits(step, input_shape)
    if rule == "swapaxes":
        return _swapaxes_edits(step, input_shape)
    if rule == "moveaxis":
        return _moveaxis_edits(step, input_shape)
    if rule == "squeeze":
        return _squeeze_edits(step, input_shape)
    if rule == "expand_dims":
        return _expand_dims_edits(step, input_shape)
    if rule == "reshape":
        return _reshape_edits(step, sink_expect)
    if rule == "index":
        return _index_edits(step)
    if rule in ("concatenate", "stack"):
        return _join_edits(step, values)
    if rule == "broadcast_to":
        return _broadcast_to_edits(step, sink_expect)
    if rule == "matmul":
        return _matmul_edits(step)
    return []


def _reduce_edits(step: Step, input_shape: Shape | None, facts: Facts | None) -> list[Step]:
    """Toggle `keepdims` and try every axis, axis tuple and `None` for a reduction.

    `facts` is carried through for symmetry with the other generators; the
    axis candidates themselves do not depend on it, since invalid axes are
    refused and dropped by the forward proof.
    """
    del facts
    if step.rule == "reduce_shape" and len(step.args) < 2:
        return []
    keepdims = bool(_argument(step, "keepdims", False))
    had_keepdims = _has_field(step, "keepdims")
    edits: list[Step] = []
    if had_keepdims or keepdims is False:
        edits.append(_replace_fields(step, ("keepdims", not keepdims)))
    else:  # pragma: no cover - `keepdims` false is the default whether named or not
        edits.append(_replace_fields(step, ("keepdims", True)))
    operand_rank = None if input_shape is None else len(input_shape)
    for new_axis in _axis_options(operand_rank):
        edits.append(_replace_fields(step, ("axis", new_axis)))
    return _unique(edits)


def _transpose_edits(step: Step, input_shape: Shape | None) -> list[Step]:
    """Try `axes=None`, every permutation of small ranks and local moves of long ranks."""
    axes = _argument(step, "axes")
    edits = [_replace_fields(step, ("axes", None))]
    axes_rank = None if input_shape is None else len(input_shape)
    if axes_rank is None:
        return _unique(edits)
    perms: Iterable[tuple[int, ...]]
    if axes_rank <= _MAX_PERMUTATION_RANK:
        perms = itertools.permutations(range(axes_rank))
    else:
        base = _written_axes(axes, axes_rank)
        variants = {tuple(base), tuple(reversed(base))}
        for i in range(axes_rank):
            for j in range(i + 1, axes_rank):
                swapped = list(base)
                swapped[i], swapped[j] = swapped[j], swapped[i]
                variants.add(tuple(swapped))
        for i in range(axes_rank):
            for j in range(axes_rank):
                rest = [x for x in base if x != i]
                rest.insert(j, i)
                variants.add(tuple(rest))
        perms = iter(variants)
    for perm in perms:
        edits.append(_replace_fields(step, ("axes", tuple(perm))))
    return _unique(edits)


def _swapaxes_edits(step: Step, input_shape: Shape | None) -> list[Step]:
    """Try every distinct pair of axes as the two axes of a swap."""
    swap_rank = None if input_shape is None else len(input_shape)
    if swap_rank is None:
        return []
    swap_edits = []
    for i in range(swap_rank):
        for j in range(i + 1, swap_rank):
            swap_edits.append(_replace_fields(step, ("axis1", i), ("axis2", j)))
    return _unique(swap_edits)


def _moveaxis_edits(step: Step, input_shape: Shape | None) -> list[Step]:
    """Try every source and destination axis for a single-axis move."""
    move_rank = None if input_shape is None else len(input_shape)
    if move_rank is None:
        return []
    move_edits = []
    for source in range(move_rank):
        for destination in range(move_rank):
            move_edits.append(_replace_fields(step, ("source", source), ("destination", destination)))
    return _unique(move_edits)


def _squeeze_edits(step: Step, input_shape: Shape | None) -> list[Step]:
    """Try `axis=None`, every single axis and small-rank axis tuples for a squeeze."""
    rank = None if input_shape is None else len(input_shape)
    squeeze_edits = [_replace_fields(step, ("axis", None))]
    if rank is not None:
        for i in range(rank):
            squeeze_edits.append(_replace_fields(step, ("axis", i)))
        if rank <= 4:
            for size in range(2, rank + 1):
                for combo in itertools.combinations(range(rank), size):
                    squeeze_edits.append(_replace_fields(step, ("axis", combo)))
    return _unique(squeeze_edits)


def _expand_dims_edits(step: Step, input_shape: Shape | None) -> list[Step]:
    """Try every insertion position of a single new axis, or combinations for a tuple axis."""
    if not _has_field(step, "axis"):
        return []
    axis = _argument(step, "axis")
    rank = None if input_shape is None else len(input_shape)
    if rank is None:
        return []
    count = len(axis) if isinstance(axis, (tuple, list)) else 1
    new_rank = rank + count
    expand_edits = []
    if count == 1:
        for i in range(-new_rank, new_rank):
            expand_edits.append(_replace_fields(step, ("axis", i)))
    elif new_rank <= 6:
        for combo in itertools.combinations(range(new_rank), count):
            expand_edits.append(_replace_fields(step, ("axis", combo)))
    return _unique(expand_edits)


def _reshape_edits(step: Step, sink_expect: Shape | None) -> list[Step]:
    """Try the expected sink shape, each `-1` position and a flat `(-1,)` for a reshape."""
    if not _has_field(step, "newshape"):
        return []
    newshape = _argument(step, "newshape")
    reshape_edits: list[Step] = []
    if sink_expect is not None:
        reshape_edits.append(_replace_fields(step, ("newshape", sink_expect)))
    if isinstance(newshape, Sequence) and not isinstance(newshape, (str, bytes)):
        dims = list(newshape)
        if -1 not in dims and "-1" not in dims:
            for i in range(len(dims)):
                changed = list(dims)
                changed[i] = -1
                reshape_edits.append(_replace_fields(step, ("newshape", tuple(changed))))
    reshape_edits.append(_replace_fields(step, ("newshape", (-1,))))
    return _unique(reshape_edits)


def _index_edits(step: Step) -> list[Step]:
    """Try variants of a basic index key that add, remove or move `None` axes."""
    if not _has_field(step, "key"):
        return []
    key = _argument(step, "key")
    key_edits = []
    for variant in _key_variants(key):
        key_edits.append(_replace_fields(step, ("key", variant)))
    return _unique(key_edits)


def _join_edits(step: Step, values: Mapping[str | int, Shape]) -> list[Step]:
    """Try every valid axis for a `concatenate` or `stack` node."""
    operands = step.args[0]
    join_rank: int | None = None
    try:
        resolved = _resolve(operands, values)
        if isinstance(resolved, Sequence) and not isinstance(resolved, (str, bytes)) and resolved:
            first = as_shape(resolved[0])
            join_rank = len(first) + (1 if step.rule == "stack" else 0)
    except (KeyError, TypeError, ValueError):
        join_rank = None
    join_edits = []
    if join_rank is not None:
        for new_axis in range(-join_rank, join_rank):
            join_edits.append(_replace_fields(step, ("axis", new_axis)))
    return _unique(join_edits)


def _broadcast_to_edits(step: Step, sink_expect: Shape | None) -> list[Step]:
    """Try the expected sink shape as a `broadcast_to` target when the node is the sink."""
    if not _has_field(step, "target"):
        return []
    cast_edits = []
    if sink_expect is not None:
        cast_edits.append(_replace_fields(step, ("target", sink_expect)))
    return _unique(cast_edits)


def _matmul_edits(step: Step) -> list[Step]:
    """Exchange the two operands of a `matmul` node."""
    if len(step.args) != 2:
        return []
    return [Step(step.rule, step.args[1], step.args[0], **dict(step.kwargs))]


def _axis_options(rank: int | None) -> list[object]:
    """Every reduction axis candidate for a rank: `None`, integers and small tuples.

    Positive and negative spellings of each single axis are included, and for
    ranks up to 4 every tuple of two or more axes, so a wrong reduction axis
    or a dropped tuple is reachable in one edit.
    """
    if rank is None:
        return []
    out: list[object] = [None]
    for i in range(rank):
        out.append(i)
        if i:
            out.append(i - rank)
    if rank <= 4:
        for size in range(2, rank + 1):
            for combo in itertools.combinations(range(rank), size):
                out.append(combo)
    return out


def _written_axes(axes: object, rank: int) -> list[int]:
    """The written transpose order as positive indices, or the identity when it is malformed."""
    if isinstance(axes, Sequence) and not isinstance(axes, (str, bytes)):
        listed = [int(a) % rank for a in axes]
        if len(listed) == rank and sorted(listed) == list(range(rank)):
            return listed
    return list(range(rank))


def _key_variants(key: object) -> list[object]:
    """Basic index keys one `None` away from `key`, deduplicated by their spelling.

    Removes each existing `None`, inserts a `None` at every position, and
    moves each non-`None` item to every position with a `None` beside it.
    """
    items: list[Any] = list(key) if isinstance(key, tuple) else [key]
    out: list[object] = []
    seen: set[str] = set()
    _append_variant(out, seen, tuple(items))
    for i, item in enumerate(items):
        if item is None:
            rest = [x for j, x in enumerate(items) if j != i]
            _append_variant(out, seen, tuple(rest) if len(rest) != 1 else rest[0])
    for pos in range(len(items) + 1):
        _append_variant(out, seen, tuple([*items[:pos], None, *items[pos:]]))
    for i, item in enumerate(items):
        if item is not None:
            rest = [x for j, x in enumerate(items) if j != i]
            for pos in range(len(rest) + 1):
                _append_variant(out, seen, tuple([*rest[:pos], item, None, *rest[pos:]]))
                _append_variant(out, seen, tuple([*rest[:pos], None, item, *rest[pos:]]))
    _append_variant(out, seen, tuple(x for x in items if x is not None))
    return out


def _append_variant(out: list[object], seen: set[str], variant: object) -> None:
    """Append an index key variant unless an identical repr is already present."""
    text = repr(variant)
    if text not in seen:
        seen.add(text)
        out.append(variant)


def _unique(steps: Sequence[Step]) -> list[Step]:
    """The candidate steps with duplicate rule/arguments/kwargs removed, in order."""
    out: list[Step] = []
    seen: set[tuple[str, str, str]] = set()
    for step in steps:
        key = (step.rule, repr(step.args), repr(sorted(step.kwargs.items())))
        if key not in seen:
            seen.add(key)
            out.append(step)
    return out


def _matches(result: Shape, wanted: Shape) -> bool:
    """Whether `result` matches `wanted`, with `ANY` any size and `ANY_RUN` any run."""
    if len(result) != len(wanted):
        return False
    for got, want in zip(result, wanted, strict=True):
        if isinstance(want, Run):
            if not isinstance(got, Run) or (want.name is not None and got != want):
                return False
        elif isinstance(got, Run) or (not isinstance(want, AnyDim) and (isinstance(got, AnyDim) or got != want)):
            return False
    return True


def _ones(shape: Shape) -> int:
    """The number of literal size-1 axes in `shape`."""
    return sum(1 for dim in shape if isinstance(dim, int) and dim == 1)


def _shape_names(shape: Shape) -> tuple[str, ...]:
    """Every symbolic name in `shape`, including named runs of axes."""
    found: list[str] = []
    for dim in shape:
        found.extend(run_names((dim,)) if isinstance(dim, Run) else names(dim))
    return tuple(found)


def _describe(before: Step, after: Step) -> str:
    """A short human-readable account of how `after` changes `before`."""
    if before.rule != after.rule:
        return f"{before.rule} -> {after.rule}"
    changed: list[str] = []
    for field in ("keepdims", "axis", "axes", "source", "destination", "axis1", "axis2", "newshape", "target"):
        old_value = _argument(before, field)
        new_value = _argument(after, field)
        if field == "keepdims" and bool(old_value) == bool(new_value):
            continue
        if old_value != new_value:
            changed.append(f"{field} {old_value!r} -> {new_value!r}")
    if changed:
        return ", ".join(changed)
    if before.args != after.args:
        return f"args {before.args!r} -> {after.args!r}"
    return "edit"


def _step_text(step: Step) -> str:
    """A deterministic textual tiebreak for a candidate step."""
    return f"{step.rule}({step.args!r}, {dict(step.kwargs)!r})"


_FIELD_ORDER: dict[str, tuple[str, ...]] = {
    "reduce": ("shape", "axis", "keepdims"),
    "reduce_shape": ("name", "shape", "axis", "keepdims"),
    "transpose": ("shape", "axes"),
    "swapaxes": ("shape", "axis1", "axis2"),
    "moveaxis": ("shape", "source", "destination"),
    "squeeze": ("shape", "axis"),
    "expand_dims": ("shape", "axis"),
    "reshape": ("shape", "newshape"),
    "index": ("shape", "key"),
    "concatenate": ("arrays", "axis"),
    "stack": ("arrays", "axis"),
    "broadcast_to": ("shape", "target"),
}
