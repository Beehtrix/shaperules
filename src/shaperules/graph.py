"""Bidirectional whole-DAG shape repair over `shaperules.chains.Chain`.

`sr.repairs` answers for one call. A failure at the sink of a computation graph
often originates earlier—for example, a missing `keepdims=True` in a reduction,
a wrong non-sink `reshape` target, or a missing `swapaxes` before a `matmul`.

`repair_graph` runs bidirectional abstract interpretation over the bounded
shape-demand meet-semilattice in `shaperules._demand`:

1. A forward pass computes `Known` shapes on valid prefixes and branches.
2. A reverse topological pass propagates shape demands backward, meeting
   constraints at fan-outs and relaxing self-interfering diamond nodes.
3. Local algebraic solvers generate in-place `StepEdit`s, while
   `synthesize_adapter` generates structural `EdgeEdit`s on blamed edges.
4. Every candidate is verified forward through the active `Dialect`'s rules
   (or `sr.requires` when `allow_guarded=True`).
"""
from __future__ import annotations

import heapq
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from operator import itemgetter
from types import MappingProxyType
from typing import Any, TypeAlias, cast

from ._demand import (
    TOP_DEMAND,
    ArgLoc,
    ShapeDemand,
    _argument,
    _operand_refs,
    backward_demands,
    demand_accepts,
    demand_from_shape,
    instantiate_targets,
    meet_demand,
    solve_step_edits,
)
from ._gate import gated
from .adapters import Adapter, _synthesize_adapter_bound
from .cases import FALSE, TRUE, Condition
from .chains import _SHAPE_RULES, Chain, Ref, Step, _requires_bound, _resolve, requires
from .dims import AnyDim, Dim, Run, Shape, ShapeLike, as_shape, equal, fmt_shape, names, run_at, run_names
from .facts import Facts
from .outcome import Known, Outcome, Unknown

_MAX_STATES = 512
"""Maximum number of search states expanded during multi-edit repair."""

_MAX_LOCAL_SOLUTIONS = 32
"""Maximum number of local parameter edits explored per node."""

_MAX_TARGETS_PER_EDGE = 12
"""Maximum number of target shapes instantiated for one blamed edge."""

Edit: TypeAlias = "StepEdit | EdgeEdit"
"""One repair edit: an in-place argument change or an edge-adapter insertion."""

RepairOrder: TypeAlias = tuple[int, int, int, bool, int, int, bool, int, str]
"""Deterministic sort key for a `GraphRepair`."""

ShapeList: TypeAlias = tuple[Shape, ...]
"""Proven output shape of every step in topological order."""

SearchItem: TypeAlias = tuple[int, int, Chain, tuple[Edit, ...], tuple[int | None, ...]]
"""Priority-queue item `(cost, serial, chain, edits, mapping)` for multi-edit search.

`mapping` maps each current step index to its index in the user's chain, or
None for an adapter step inserted by an earlier `EdgeEdit`.
"""


@dataclass(frozen=True, slots=True)
class StepEdit:
    """One in-place edit replacing the step at `step` in `chain.steps`.

    Attributes:
        step: The 0-based index of the edited step.
        before: The original step.
        after: The edited step.
    """

    step: int
    before: Step
    after: Step

    def __str__(self) -> str:
        """Describe this step edit concisely."""
        return f"node {self.step} ({self.before.rule}): {_describe_step(self.before, self.after)}"


@dataclass(frozen=True, slots=True)
class EdgeEdit:
    """One structural edit inserting an `Adapter` along an operand edge.

    Attributes:
        consumer: The 0-based index of the consumer step receiving the adapter.
        arg_index: Operand location in `consumer.args`, either position `i` or
            `(i, j)` for joins taking a list of operands.
        source_ref: The original producer `Ref` adapted by `adapter`.
        adapter: The proven view pipeline inserted on this edge.
    """

    consumer: int
    arg_index: ArgLoc
    source_ref: Ref
    adapter: Adapter

    def __str__(self) -> str:
        """Describe this edge-adapter insertion concisely."""
        return f"edge {self.source_ref.to} -> node {self.consumer}[{self.arg_index}]: {self.adapter}"


@dataclass(frozen=True, slots=True)
class GraphRepair:
    """One proven repair of a `Chain`, with all intermediate shapes and optional guard.

    Attributes:
        edits: The edits applied, empty when the original graph already passed.
        chain: The repaired `Chain`.
        shapes: Read-only mapping from input names and 0-based step indices to
            their proven `Shape`s.
        result: The proven shape of the sink step.
        guard: `TRUE` for unconditional `Known` proofs, or the exact `Condition`
            under which a guarded repair (`allow_guarded=True`) runs.
    """

    edits: tuple[Edit, ...]
    chain: Chain
    shapes: Mapping[str | int, Shape]
    result: Shape
    guard: Condition = field(default=TRUE)

    def __str__(self) -> str:
        """Format all edits separated by semicolons, or `no edit`."""
        return "; ".join(str(edit) for edit in self.edits) or "no edit"


@gated
def repair_graph(
    chain: Chain,
    *,
    expect: ShapeLike | str | None = None,
    facts: Facts | None = None,
    max_edits: int = 1,
    allow_insert: bool = True,
    allow_guarded: bool = False,
    max_candidates: int = 64,
) -> tuple[GraphRepair, ...]:
    """Find minimal proven repairs for a `Chain` using bidirectional shape demands.

    Propagates shape demands backward from `expect` and failing nodes over a
    bounded meet-semilattice, synthesizes in-place `StepEdit`s and optional
    `EdgeEdit` adapter insertions, and verifies every candidate forward through
    the shape rules (or `sr.requires` when `allow_guarded=True`).

    Args:
        chain: The computation graph to repair.
        expect: Optional target shape for the sink (`ANY` and `ANY_RUN` match
            any size/run). None requires only that every step is proven.
        facts: Facts restricting admissible dimension assignments, or None.
        max_edits: Maximum number of edits in one repair (must be >= 1).
        allow_insert: When True, also propose `EdgeEdit` adapter insertions.
        allow_guarded: When True, also return conditional repairs verified via
            `sr.requires` with their exact `Condition` guard.
        max_candidates: Maximum number of ranked repairs returned.

    Returns:
        Repairs sorted by: fewer edits, `StepEdit` before `EdgeEdit`, adapter
        view class (`Known(True)` before `Unknown` before `Known(False)`),
        input-name preservation, minimal node disturbance, no extra size-1 axes,
        earliest edited step index, and canonical edit text.

    Raises:
        TypeError: When `chain` is not a `Chain`, or `facts` is neither `Facts`
            nor None.
        ValueError: When `max_edits < 1`, `max_candidates < 1`, or `expect` is
            not a valid shape.

    Example:
        >>> import shaperules as sr
        >>> from shaperules.chains import Chain, Ref, Step
        >>> broken = Chain(
        ...     inputs={"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
        ...     steps=[
        ...         Step("reduce", Ref("x"), axis=-1, keepdims=False),
        ...         Step("broadcast", Ref(0), Ref("x")),
        ...         Step("matmul", Ref(1), Ref("w")),
        ...     ],
        ... )
        >>> found = sr.repair_graph(broken, expect=("B", "H", "T", "K"))
        >>> str(found[0])
        'node 0 (reduce): keepdims False -> True'
    """
    return _repair_graph_bound(
        None,
        chain,
        expect=expect,
        facts=facts,
        max_edits=max_edits,
        allow_insert=allow_insert,
        allow_guarded=allow_guarded,
        max_candidates=max_candidates,
    )


def _repair_graph_bound(
    dialect: Any | None,
    chain: Chain,
    *,
    expect: ShapeLike | str | None = None,
    facts: Facts | None = None,
    max_edits: int = 1,
    allow_insert: bool = True,
    allow_guarded: bool = False,
    max_candidates: int = 64,
) -> tuple[GraphRepair, ...]:
    """Run `repair_graph` verifying steps through `dialect` when provided."""
    if not isinstance(chain, Chain):
        raise TypeError(f"repair_graph asks for a Chain, not {type(chain).__name__}")
    if facts is not None and not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    if isinstance(max_edits, bool) or type(max_edits) is not int or max_edits < 1:
        raise ValueError(f"max_edits must be a positive int, not {max_edits!r}")
    if isinstance(max_candidates, bool) or type(max_candidates) is not int or max_candidates < 1:
        raise ValueError(f"max_candidates must be a positive int, not {max_candidates!r}")

    wanted = None if expect is None else as_shape(expect)
    input_names = {n for shape in chain.inputs.values() for n in (*names(shape), *run_names(shape))}
    expect_ones = max((_ones(s) for s in (*chain.inputs.values(), *(() if wanted is None else (wanted,)))), default=0)

    # Check if the original graph is already proven and matches `expect`.
    orig_shapes, first_fail = _forward_pass(chain, facts, dialect)
    if first_fail == len(chain.steps):
        if wanted is None or _matches(orig_shapes[-1], wanted, facts):
            return (_build_repair((), chain, orig_shapes, TRUE),)

    # Single-edit pass uses exact bidirectional demands.
    if max_edits == 1:
        results = _search_single_edit(
            chain, wanted, facts, dialect, allow_insert, allow_guarded, input_names, expect_ones
        )
        results.sort(key=itemgetter(0))
        return tuple(repair for _, repair in results[:max_candidates])

    # Multi-edit bounded best-first search over residual demands.
    return _search_multi_edit(
        chain, wanted, facts, dialect, max_edits, allow_insert, allow_guarded,
        max_candidates, input_names, expect_ones,
    )


def _search_single_edit(
    chain: Chain,
    wanted: Shape | None,
    facts: Facts | None,
    dialect: Any | None,
    allow_insert: bool,
    allow_guarded: bool,
    input_names: set[str],
    expect_ones: int,
) -> list[tuple[RepairOrder, GraphRepair]]:
    """Find all valid single-edit (`StepEdit` or `EdgeEdit`) repairs for `chain`."""
    known_shapes, first_fail = _forward_pass(chain, facts, dialect)
    known_map = _known_map(chain, known_shapes)
    reach = _forward_reachability(chain)
    limit_node = min(first_fail, len(chain.steps) - 1)
    shared_demands, shared_edges = _backward_pass(chain, wanted, known_map, facts, blame_node=None, reach=reach)

    found: list[tuple[RepairOrder, GraphRepair]] = []
    seen_chains: set[str] = set()

    for node_idx in range(limit_node + 1):
        # Stop past the proven prefix; no later edit can fix an earlier unproven node.
        if node_idx > first_fail:
            break
        step = chain.steps[node_idx]
        if _has_self_interference(chain, node_idx, reach):
            node_demands, edge_demands = _backward_pass(
                chain, wanted, known_map, facts, blame_node=node_idx, reach=reach
            )
        else:
            node_demands, edge_demands = shared_demands, shared_edges

        out_demand = node_demands[node_idx]
        if out_demand.is_bot():
            continue

        # 1. In-place parameter edits (`StepEdit`).
        for candidate in solve_step_edits(step, out_demand, known_map, facts=facts, max_solutions=_MAX_LOCAL_SOLUTIONS):
            if candidate == step:
                continue
            edited = _with_step(chain, node_idx, candidate)
            chain_key = _chain_key(edited)
            if chain_key in seen_chains:
                continue
            repair = _verify_candidate(
                (StepEdit(node_idx, step, candidate),), edited, wanted, facts, dialect, allow_guarded
            )
            if repair is None:
                continue
            seen_chains.add(chain_key)
            order = _repair_order(repair, node_idx, known_map, input_names, expect_ones)
            found.append((order, repair))

        # 2. Structural edge-adapter insertions (`EdgeEdit`).
        if allow_insert:
            for loc, ref in _operand_refs(step):
                src_shape = known_map.get(ref.to)
                if src_shape is None or run_at(src_shape) is not None:
                    continue
                edge_demand = edge_demands.get((node_idx, loc), TOP_DEMAND)
                if edge_demand.is_bot():
                    continue
                if demand_accepts(edge_demand, src_shape, facts) and node_idx < first_fail:
                    continue
                src_layout = chain.layouts.get(ref.to) if isinstance(ref.to, str) else None
                for target in _edge_targets(edge_demand, src_shape, facts):
                    if run_at(target) is not None:
                        continue
                    adapters = _synthesize_adapter_bound(
                        dialect, src_shape, target, facts=facts, layout=src_layout, max_candidates=4
                    )
                    for adapter in adapters:
                        if not adapter.steps:
                            continue
                        edited = _splice_adapter(chain, node_idx, loc, ref, adapter)
                        chain_key = _chain_key(edited)
                        if chain_key in seen_chains:
                            continue
                        edit = EdgeEdit(node_idx, loc, ref, adapter)
                        repair = _verify_candidate((edit,), edited, wanted, facts, dialect, allow_guarded)
                        if repair is None:
                            continue
                        seen_chains.add(chain_key)
                        order = _repair_order(repair, node_idx, known_map, input_names, expect_ones)
                        found.append((order, repair))
    return found


def _search_multi_edit(
    chain: Chain,
    wanted: Shape | None,
    facts: Facts | None,
    dialect: Any | None,
    max_edits: int,
    allow_insert: bool,
    allow_guarded: bool,
    max_candidates: int,
    input_names: set[str],
    expect_ones: int,
) -> tuple[GraphRepair, ...]:
    """Bounded best-first search for repairs of up to `max_edits` edits."""
    start_mapping: tuple[int | None, ...] = tuple(range(len(chain.steps)))
    heap: list[SearchItem] = [(0, 0, chain, (), start_mapping)]
    serial = 1
    visited_states: set[str] = {_chain_key(chain)}
    found: list[tuple[RepairOrder, GraphRepair]] = []
    seen_repairs: set[str] = set()
    expanded = 0

    while heap and expanded < _MAX_STATES:
        cost, _, current_chain, edits, mapping = heapq.heappop(heap)
        expanded += 1

        if edits:
            repair = _verify_candidate(edits, current_chain, wanted, facts, dialect, allow_guarded)
            if repair is not None:
                key = _chain_key(current_chain)
                if key not in seen_repairs:
                    seen_repairs.add(key)
                    known_map = _known_map(chain, ())
                    order = _repair_order(repair, _first_edit_step(edits), known_map, input_names, expect_ones)
                    found.append((order, repair))
                continue

        if cost >= max_edits:
            continue

        # Generate next single-edit transitions from `current_chain`.
        cur_shapes, cur_fail = _forward_pass(current_chain, facts, dialect)
        cur_known = _known_map(current_chain, cur_shapes)
        cur_reach = _forward_reachability(current_chain)
        shared_d, shared_e = _backward_pass(current_chain, wanted, cur_known, facts, blame_node=None, reach=cur_reach)
        limit_node = min(cur_fail, len(current_chain.steps) - 1)

        # Track edited indices so we avoid repeating identical edits.
        edited_nodes = {e.step for e in edits if isinstance(e, StepEdit)}
        for node_idx in range(limit_node + 1):
            orig_idx = mapping[node_idx]
            if orig_idx is None or orig_idx in edited_nodes:
                continue
            step = current_chain.steps[node_idx]
            if _has_self_interference(current_chain, node_idx, cur_reach):
                node_d, edge_d = _backward_pass(
                    current_chain, wanted, cur_known, facts, blame_node=node_idx, reach=cur_reach
                )
            else:
                node_d, edge_d = shared_d, shared_e

            out_demand = node_d[node_idx]
            if out_demand.is_bot():
                continue

            next_cands = solve_step_edits(
                step, out_demand, cur_known, facts=facts, max_solutions=min(12, _MAX_LOCAL_SOLUTIONS)
            )
            for candidate in next_cands:
                if candidate == step:
                    continue
                nxt_chain = _with_step(current_chain, node_idx, candidate)
                nxt_key = _chain_key(nxt_chain)
                if nxt_key in visited_states:
                    continue
                visited_states.add(nxt_key)
                rebased_candidate = _rebase_step_refs(candidate, mapping)
                nxt_edits = (*edits, StepEdit(orig_idx, chain.steps[orig_idx], rebased_candidate))
                heapq.heappush(heap, (cost + 1, serial, nxt_chain, nxt_edits, mapping))
                serial += 1

            if allow_insert:
                for loc, ref in _operand_refs(step):
                    src_shape = cur_known.get(ref.to)
                    if src_shape is None or run_at(src_shape) is not None:
                        continue
                    if isinstance(ref.to, int):
                        mapped = mapping[ref.to]
                        if mapped is None:
                            continue
                        orig_ref = Ref(mapped)
                    else:
                        orig_ref = ref
                    ed = edge_d.get((node_idx, loc), TOP_DEMAND)
                    if ed.is_bot():
                        continue
                    src_layout = current_chain.layouts.get(ref.to) if isinstance(ref.to, str) else None
                    for target in _edge_targets(ed, src_shape, facts)[:4]:
                        if run_at(target) is not None:
                            continue
                        adapters = _synthesize_adapter_bound(
                            dialect, src_shape, target, facts=facts, layout=src_layout, max_candidates=2
                        )
                        for adapter in adapters:
                            if not adapter.steps:
                                continue
                            nxt_chain = _splice_adapter(current_chain, node_idx, loc, ref, adapter)
                            nxt_key = _chain_key(nxt_chain)
                            if nxt_key in visited_states:
                                continue
                            visited_states.add(nxt_key)
                            k = len(adapter.steps)
                            nxt_mapping = mapping[:node_idx] + (None,) * k + mapping[node_idx:]
                            nxt_edits = (*edits, EdgeEdit(orig_idx, loc, orig_ref, adapter))
                            heapq.heappush(heap, (cost + 1, serial, nxt_chain, nxt_edits, nxt_mapping))
                            serial += 1

    def edit_key(edit: Edit) -> tuple[object, ...]:
        if isinstance(edit, StepEdit):
            return (
                "step", edit.step, edit.before.rule, repr(edit.before.args), repr(sorted(edit.before.kwargs.items())),
                edit.after.rule, repr(edit.after.args), repr(sorted(edit.after.kwargs.items())),
            )
        return ("edge", edit.consumer, repr(edit.arg_index), repr(edit.source_ref.to), str(edit.adapter))

    found.sort(key=itemgetter(0))
    kept: list[tuple[RepairOrder, GraphRepair]] = []
    kept_sets: list[frozenset[tuple[object, ...]]] = []
    for order, repair in found:
        edit_set = frozenset(edit_key(e) for e in repair.edits)
        if any(smaller <= edit_set for smaller in kept_sets):
            continue
        kept.append((order, repair))
        kept_sets.append(edit_set)
    return tuple(repair for _, repair in kept[:max_candidates])


def _input_map(inputs: Mapping[str, Shape]) -> dict[str | int, Shape]:
    """Copy string-keyed input shapes into a mutable `str | int` mapping."""
    out: dict[str | int, Shape] = {}
    for key, shape in inputs.items():
        out[key] = shape
    return out


def _forward_pass(chain: Chain, facts: Facts | None, dialect: Any | None) -> tuple[ShapeList, int]:
    """Evaluate steps forward while `Known`, returning `(proven_shapes, first_fail_index)`."""
    values = _input_map(chain.inputs)
    shapes: list[Shape] = []
    for index, step in enumerate(chain.steps):
        try:
            outcome = _ask_step(step, values, facts, dialect)
        except (TypeError, ValueError):
            return tuple(shapes), index
        if not isinstance(outcome, Known):
            return tuple(shapes), index
        values[index] = outcome.value
        shapes.append(outcome.value)
    return tuple(shapes), len(chain.steps)


def _known_map(chain: Chain, shapes: Sequence[Shape]) -> dict[str | int, Shape]:
    """Combine `chain.inputs` and proven step shapes into one lookup mapping."""
    out = _input_map(chain.inputs)
    for index, shape in enumerate(shapes):
        out[index] = shape
    return out


def _ask_step(
    step: Step,
    values: Mapping[str | int, Shape],
    facts: Facts | None,
    dialect: Any | None,
) -> Outcome[Shape]:
    """Resolve `step`'s references against `values` and invoke its shape rule."""
    try:
        args = tuple(_resolve(arg, values) for arg in step.args)
        kwargs = {key: _resolve(value, values) for key, value in step.kwargs.items()}
    except KeyError:
        return Unknown("an operand of this step is not proven")
    kwargs["facts"] = facts
    if dialect is not None and step.rule == "ravel":
        return cast("Outcome[Shape]", dialect.reshape(*args, (-1,), **kwargs))
    rule = _lookup_rule(step.rule, dialect)
    return rule(*args, **kwargs)


def _lookup_rule(name: str, dialect: Any | None) -> Callable[..., Outcome[Any]]:
    """Return the shape rule function for `name`, using `dialect` when provided."""
    if dialect is None:
        return _SHAPE_RULES[name]
    return cast("Callable[..., Outcome[Any]]", getattr(dialect, name))


def _forward_reachability(chain: Chain) -> tuple[frozenset[int], ...]:
    """Compute for each step `v` the set of steps reachable from `v` (including `v`)."""
    n = len(chain.steps)
    consumers: list[list[int]] = [[] for _ in range(n)]
    for i, step in enumerate(chain.steps):
        for _, ref in _operand_refs(step):
            if isinstance(ref.to, int):
                consumers[ref.to].append(i)
    reach: list[frozenset[int]] = [frozenset() for _ in range(n)]
    for i in range(n - 1, -1, -1):
        items = {i}
        for c in consumers[i]:
            items.update(reach[c])
        reach[i] = frozenset(items)
    return tuple(reach)


def _has_self_interference(chain: Chain, blame_node: int, reach: Sequence[frozenset[int]]) -> bool:
    """Return True when `blame_node` reaches two or more operands of some downstream step."""
    reachable = reach[blame_node]
    for idx in reachable:
        if idx == blame_node:
            continue
        hits = 0
        for _, ref in _operand_refs(chain.steps[idx]):
            if isinstance(ref.to, int) and ref.to in reachable:
                hits += 1
                if hits >= 2:
                    return True
    return False


def _backward_pass(
    chain: Chain,
    wanted: Shape | None,
    known_map: Mapping[str | int, Shape],
    facts: Facts | None,
    *,
    blame_node: int | None,
    reach: Sequence[frozenset[int]],
) -> tuple[list[ShapeDemand], dict[tuple[int, ArgLoc], ShapeDemand]]:
    """Run reverse topological demand propagation across `chain`."""
    n = len(chain.steps)
    demands: list[ShapeDemand] = [TOP_DEMAND] * n
    edge_demands: dict[tuple[int, ArgLoc], ShapeDemand] = {}
    if wanted is not None:
        demands[n - 1] = demand_from_shape(wanted, facts)

    reachable = reach[blame_node] if blame_node is not None else None
    for idx in range(n - 1, -1, -1):
        step = chain.steps[idx]
        self_int = False
        if reachable is not None and idx != blame_node and idx in reachable:
            hits = sum(1 for _, ref in _operand_refs(step) if isinstance(ref.to, int) and ref.to in reachable)
            self_int = hits >= 2
        edges = backward_demands(step, demands[idx], known_map, facts=facts, self_interfering=self_int)
        for loc, ref, demand in edges:
            edge_demands[(idx, loc)] = demand
            if isinstance(ref.to, int):
                demands[ref.to] = meet_demand(demands[ref.to], demand, facts)
    return demands, edge_demands


def _edge_targets(demand: ShapeDemand, src_shape: Shape, facts: Facts | None) -> list[Shape]:
    """Instantiate candidate target shapes for adapting `src_shape` to satisfy `demand`."""
    targets = instantiate_targets(demand, src_shape, facts=facts, limit=_MAX_TARGETS_PER_EDGE)
    # Remove the no-op source shape when present.
    return [t for t in targets if t != src_shape]


def _verify_candidate(
    edits: tuple[Edit, ...],
    edited: Chain,
    wanted: Shape | None,
    facts: Facts | None,
    dialect: Any | None,
    allow_guarded: bool,
) -> GraphRepair | None:
    """Verify `edited` forward through shape rules (or `requires` when `allow_guarded=True`)."""
    shapes, fail_at = _forward_pass(edited, facts, dialect)
    if fail_at == len(edited.steps) and (wanted is None or _matches(shapes[-1], wanted, facts)):
        return _build_repair(edits, edited, shapes, TRUE)
    if not allow_guarded:
        return None
    if dialect is not None:
        pre = _requires_bound(dialect, edited, facts=facts, expect=wanted)
    else:
        pre = requires(edited, facts=facts, expect=wanted)
    if not pre.paths or pre.guard == FALSE:
        return None
    # Keep a guard-verified repair with its first proven path's sink shape.
    sink = pre.paths[0].shape
    shape_map = _input_map(edited.inputs)
    for i, s in enumerate(shapes):
        shape_map[i] = s
    shape_map[len(edited.steps) - 1] = sink
    return GraphRepair(edits, edited, MappingProxyType(shape_map), sink, pre.guard)


def _build_repair(edits: tuple[Edit, ...], chain: Chain, shapes: ShapeList, guard: Condition) -> GraphRepair:
    """Build a `GraphRepair` with read-only `shapes` mapping."""
    shape_map = _input_map(chain.inputs)
    for idx, shape in enumerate(shapes):
        shape_map[idx] = shape
    return GraphRepair(edits, chain, MappingProxyType(shape_map), shapes[-1], guard)


def _with_step(chain: Chain, index: int, step: Step) -> Chain:
    """Return a copy of `chain` replacing step `index` with `step`."""
    steps = list(chain.steps)
    steps[index] = step
    return Chain(dict(chain.inputs), steps, layouts=dict(chain.layouts) if chain.layouts else None)


def _splice_adapter(chain: Chain, consumer: int, loc: ArgLoc, source_ref: Ref, adapter: Adapter) -> Chain:
    """Splice `adapter.steps` immediately before `consumer`, shifting later step references."""
    k = len(adapter.steps)
    prefix = [_shift_step(s, 0, 0) for s in chain.steps[:consumer]]
    inserted: list[Step] = []
    for i, astep in enumerate(adapter.steps):
        operand = source_ref if i == 0 else Ref(consumer + i - 1)
        inserted.append(astep.to_step(operand))
    new_consumer = _replace_operand(chain.steps[consumer], loc, Ref(consumer + k - 1))
    suffix = [_shift_step(s, consumer, k) for s in chain.steps[consumer + 1:]]
    all_steps = [*prefix, *inserted, new_consumer, *suffix]
    return Chain(dict(chain.inputs), all_steps, layouts=dict(chain.layouts) if chain.layouts else None)


def _rebase_step_refs(step: Step, mapping: Sequence[int | None]) -> Step:
    """Map integer operand references from expanded-chain to original-chain indices."""
    def rebase_ref(value: Ref) -> Ref:
        if not isinstance(value.to, int):
            return value
        if value.to >= len(mapping):
            return value
        mapped = mapping[value.to]
        if mapped is not None:
            return Ref(mapped)
        for index in range(min(value.to, len(mapping) - 1), -1, -1):
            previous = mapping[index]
            if previous is not None:
                return Ref(previous)
        return value

    def rebase_value(value: Any) -> Any:
        if isinstance(value, Ref):
            return rebase_ref(value)
        if type(value) is list:
            return [rebase_value(item) for item in value]
        if type(value) is tuple:
            return tuple(rebase_value(item) for item in value)
        return value

    args = tuple(rebase_value(arg) for arg in step.args)
    kwargs = {key: rebase_value(val) for key, val in step.kwargs.items()}
    return Step(step.rule, *args, **kwargs)


def _shift_step(step: Step, threshold: int, delta: int) -> Step:
    """Shift integer `Ref` targets `>= threshold` by `+delta`."""
    if delta == 0:
        return step
    args = tuple(_shift_value(arg, threshold, delta) for arg in step.args)
    kwargs = {key: _shift_value(val, threshold, delta) for key, val in step.kwargs.items()}
    return Step(step.rule, *args, **kwargs)


def _shift_value(value: Any, threshold: int, delta: int) -> Any:
    """Recursively shift integer `Ref` targets `>= threshold` by `+delta`."""
    if isinstance(value, Ref):
        if isinstance(value.to, int) and value.to >= threshold:
            return Ref(value.to + delta)
        return value
    if type(value) is list:
        return [_shift_value(item, threshold, delta) for item in value]
    if type(value) is tuple:
        return tuple(_shift_value(item, threshold, delta) for item in value)
    return value


def _replace_operand(step: Step, loc: ArgLoc, new_ref: Ref) -> Step:
    """Return a copy of `step` replacing the operand at `loc` with `new_ref`."""
    args = list(step.args)
    kwargs = dict(step.kwargs)
    if isinstance(loc, str):
        value = kwargs[loc]
        if isinstance(value, (list, tuple)):
            replaced = False
            seq = []
            for item in value:
                if item == new_ref:
                    seq.append(new_ref)
                elif isinstance(item, Ref) and not replaced:
                    seq.append(new_ref)
                    replaced = True
                else:
                    seq.append(item)
            kwargs[loc] = tuple(seq) if isinstance(value, tuple) else seq
        else:
            kwargs[loc] = new_ref
    elif isinstance(loc, tuple):
        i, j = loc
        if isinstance(i, str):
            value = kwargs[i]
            seq = list(value)
            seq[j] = new_ref
            kwargs[i] = tuple(seq) if isinstance(value, tuple) else seq
        else:
            seq = list(args[i])
            seq[j] = new_ref
            args[i] = tuple(seq) if isinstance(args[i], tuple) else seq
    else:
        args[loc] = new_ref
    return Step(step.rule, *args, **kwargs)


def _first_edit_step(edits: Sequence[Edit]) -> int:
    """Return the earliest step index touched by `edits`."""
    if not edits:
        return 0
    return min(e.step if isinstance(e, StepEdit) else e.consumer for e in edits)


def _repair_order(
    repair: GraphRepair,
    first_step: int,
    known_map: Mapping[str | int, Shape],
    input_names: set[str],
    expect_ones: int,
) -> RepairOrder:
    """Compute the deterministic ranking key for `repair`."""
    n_edits = len(repair.edits)
    has_edge = 1 if any(isinstance(e, EdgeEdit) for e in repair.edits) else 0
    edge_view_rank = 0
    for e in repair.edits:
        if isinstance(e, EdgeEdit):
            if isinstance(e.adapter.view, Known):
                vr = 0 if e.adapter.view.value else 2
            else:
                vr = 1
            edge_view_rank = max(edge_view_rank, vr)
    kept = input_names <= {*names(repair.result), *run_names(repair.result)}
    extra_ones = _ones(repair.result) > expect_ones

    lost = 0
    rank_change = 0
    for e in repair.edits:
        if isinstance(e, StepEdit):
            refs = _operand_refs(e.before)
            in_shape = known_map.get(refs[0][1].to) if refs else None
            out_shape = repair.shapes.get(e.step, ())
            lost += len(set(_shape_names(in_shape or ())) - set(_shape_names(out_shape)))
            rank_change += abs(len(out_shape) - len(in_shape or ()))
    return (n_edits, has_edge, edge_view_rank, not kept, lost, rank_change, extra_ones, first_step, str(repair))


def _axis_matches(got: Dim | Run, want: Dim | Run, facts: Facts | None) -> bool:
    """Return True when one axis matches, where `ANY` takes any size."""
    if isinstance(want, Run):
        return want.name is None or (isinstance(got, Run) and got == want)
    if isinstance(got, Run):
        return False
    if isinstance(want, AnyDim):
        return True
    if isinstance(got, AnyDim):
        return False
    return equal(got, want, facts)


def _matches(result: Shape, wanted: Shape, facts: Facts | None = None) -> bool:
    """Return True when `result` matches `wanted`, allowing `ANY` and runs (`ANY_RUN`)."""
    at = run_at(wanted)
    if at is not None:
        wrun = wanted[at]
        head, tail = wanted[:at], wanted[at + 1:]
        if len(result) < len(head) + len(tail):
            return False
        if not all(_axis_matches(g, w, facts) for g, w in zip(result[:len(head)], head, strict=True)):
            return False
        if not all(_axis_matches(g, w, facts) for g, w in zip(result[len(result) - len(tail):], tail, strict=True)):
            return False
        if isinstance(wrun, Run) and wrun.name is not None:
            if len(result) != len(wanted):
                return False
            return isinstance(result[at], Run) and result[at] == wrun
        return True
    if len(result) != len(wanted):
        return False
    return all(_axis_matches(got, want, facts) for got, want in zip(result, wanted, strict=True))


def _ones(shape: Shape) -> int:
    """Count literal size-1 axes in `shape`."""
    return sum(1 for dim in shape if isinstance(dim, int) and dim == 1)


def _shape_names(shape: Shape) -> tuple[str, ...]:
    """Return every symbolic name in `shape`, including named runs."""
    out: list[str] = []
    for dim in shape:
        out.extend(run_names((dim,)) if isinstance(dim, Run) else names(dim))
    return tuple(out)


def _chain_key(chain: Chain) -> str:
    """Return a deterministic structural key for deduplicating candidate chains."""
    parts = [f"{s.rule}({s.args!r}, {sorted(s.kwargs.items())!r})" for s in chain.steps]
    return "|".join(parts)


def _describe_step(before: Step, after: Step) -> str:
    """Describe how `after` differs from `before`."""
    if before.rule != after.rule:
        return f"{before.rule} -> {after.rule}"

    changed: list[str] = []
    for field_name in (
        "keepdims", "axis", "axes", "source", "destination", "axis1", "axis2", "newshape", "target", "key"
    ):
        old_val = _argument(before, field_name)
        new_val = _argument(after, field_name)
        if field_name == "keepdims" and bool(old_val) == bool(new_val):
            continue
        if old_val != new_val:
            if field_name in ("newshape", "target"):
                changed.append(f"{field_name} {_format_shape_arg(old_val)} -> {_format_shape_arg(new_val)}")
            else:
                changed.append(f"{field_name} {old_val!r} -> {new_val!r}")
    if changed:
        return ", ".join(changed)
    if before.args != after.args:
        return f"args {before.args!r} -> {after.args!r}"
    return "edit"


def _format_shape_arg(value: Any) -> str:
    """Format a shape-like step argument cleanly, falling back to `repr`."""
    if isinstance(value, (tuple, list)):
        try:
            return fmt_shape(as_shape(value))
        except (TypeError, ValueError):
            pass
    return repr(value)
