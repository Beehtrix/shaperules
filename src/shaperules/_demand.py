"""Shape-demand meet-semilattice, backward adjoints, and local parameter solvers.

Whole-DAG shape repair propagates shape demands backward over a bounded
meet-semilattice `(ShapeDemand, <=, meet, TOP_DEMAND, BOT_DEMAND)`:

- `TOP_DEMAND` accepts every shape; `BOT_DEMAND` accepts none.
- `meet_demand(a, b, facts)` combines two constraints (greatest lower bound)
  and cross-tightens `Fixed` slots against `Numel` via `dims.exact_div`.
- Every backward adjoint over-approximates the true pre-image of its rule so
  valid upstream repairs are never pruned.
- Local solvers solve rule parameters directly from input shapes and output
  demands without rank-factorial or subset-exponential cutoffs.
"""
from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeAlias, cast

from ._context import LIBRARY
from ._libraries.records import EmptyTuple, SqueezeOther
from .axes import _normalize_axis, normalize_axes
from .chains import Ref, Step, _resolve
from .dims import (
    AnyDim,
    Dim,
    Run,
    Shape,
    add,
    as_shape,
    at_least,
    at_most,
    can_be,
    equal,
    exact_div,
    fmt,
    prod,
    run_at,
    sub,
    unequal,
)
from .facts import Facts
from .outcome import Refused

ArgLoc: TypeAlias = int | tuple[int, int] | tuple[str, int] | str
"""Location of an operand `Ref` in a step: position `i`, `(i, j)` inside a sequence, or keyword name."""

EdgeDemand: TypeAlias = tuple[ArgLoc, Ref, "ShapeDemand"]
"""A backward demand attached to one operand edge of a step."""

FieldUpdate: TypeAlias = tuple[str, Any]
"""One argument replacement `(field_name, value)` for a `Step`."""


class SlotKind(StrEnum):
    """Kind of constraint on a single axis size."""

    TOP = "top"
    """Unconstrained axis size."""

    BOT = "bot"
    """Unsatisfiable axis constraint."""

    AT_LEAST = "at_least"
    """Axis size at least `bound`."""

    BCAST = "bcast"
    """Axis size equal to 1 or `dim`."""

    EXACT = "exact"
    """Axis size equal to `dim`."""


@dataclass(frozen=True, slots=True)
class SlotDemand:
    """One axis constraint in the bounded meet-semilattice `S`."""

    kind: SlotKind
    dim: Dim | None = None
    bound: int = 0

    def __str__(self) -> str:
        """Render this slot constraint compactly."""
        if self.kind is SlotKind.TOP:
            return "?"
        if self.kind is SlotKind.BOT:
            return "⊥"
        if self.kind is SlotKind.AT_LEAST:
            return f">={self.bound}"
        assert self.dim is not None
        if self.kind is SlotKind.BCAST:
            return f"1|{fmt(self.dim)}"
        return fmt(self.dim)


TOP_SLOT = SlotDemand(SlotKind.TOP)
"""Unconstrained slot accepting any size."""

BOT_SLOT = SlotDemand(SlotKind.BOT)
"""Contradictory slot accepting no size."""


def exact_slot(size: Dim, facts: Facts | None = None) -> SlotDemand:
    """Build an `Exact(size)` slot, returning `TOP_SLOT` for `ANY`."""
    if isinstance(size, AnyDim):
        return TOP_SLOT
    simplified = facts.simplify(size) if facts is not None else size
    return SlotDemand(SlotKind.EXACT, dim=simplified)


def bcast_slot(size: Dim, facts: Facts | None = None) -> SlotDemand:
    """Build a `Bcast(size)` slot accepting `1` or `size`."""
    if isinstance(size, AnyDim):
        return TOP_SLOT
    simplified = facts.simplify(size) if facts is not None else size
    if equal(simplified, 1, facts):
        return exact_slot(1, facts)
    return SlotDemand(SlotKind.BCAST, dim=simplified)


def at_least_slot(bound: int) -> SlotDemand:
    """Build an `AtLeast(bound)` slot, normalizing `bound <= 0` to `TOP_SLOT`."""
    if bound <= 0:
        return TOP_SLOT
    return SlotDemand(SlotKind.AT_LEAST, bound=bound)


def _canonical_dim(a: Dim, b: Dim) -> Dim:
    """Pick a deterministic representative between two dimensions for commutativity."""
    return a if (fmt(a), repr(a)) <= (fmt(b), repr(b)) else b


def meet_slot(a: SlotDemand, b: SlotDemand, facts: Facts | None = None) -> SlotDemand:
    """Compute the sound greatest lower bound of two axis constraints."""
    if a.kind is SlotKind.BOT or b.kind is SlotKind.BOT:
        return BOT_SLOT
    if a.kind is SlotKind.TOP:
        return b
    if b.kind is SlotKind.TOP:
        return a

    # Canonicalize pair order so the implementation is symmetric by construction.
    if _slot_order(a.kind) > _slot_order(b.kind):
        a, b = b, a

    if a.kind is SlotKind.AT_LEAST:
        if b.kind is SlotKind.AT_LEAST:
            return at_least_slot(max(a.bound, b.bound))
        assert b.dim is not None
        if b.kind is SlotKind.BCAST:
            if a.bound >= 2:
                if at_most(b.dim, a.bound - 1, facts):
                    return BOT_SLOT
                return exact_slot(b.dim, facts)
            if at_most(b.dim, 0, facts):
                return exact_slot(1, facts)
            return b
        # b is EXACT
        if at_most(b.dim, a.bound - 1, facts):
            return BOT_SLOT
        return b

    if a.kind is SlotKind.BCAST:
        assert a.dim is not None and b.dim is not None
        if b.kind is SlotKind.BCAST:
            if equal(a.dim, b.dim, facts):
                return SlotDemand(SlotKind.BCAST, dim=_canonical_dim(a.dim, b.dim))
            if unequal(a.dim, b.dim, facts):
                return exact_slot(1, facts)
            # Neither proven equal nor unequal: keep sound over-approximation.
            return SlotDemand(SlotKind.BCAST, dim=_canonical_dim(a.dim, b.dim))
        # b is EXACT
        if equal(b.dim, 1, facts) or equal(b.dim, a.dim, facts):
            return b
        if unequal(b.dim, 1, facts) and unequal(b.dim, a.dim, facts):
            return BOT_SLOT
        return b

    # Both are EXACT.
    assert a.dim is not None and b.dim is not None
    if equal(a.dim, b.dim, facts):
        return SlotDemand(SlotKind.EXACT, dim=_canonical_dim(a.dim, b.dim))
    if unequal(a.dim, b.dim, facts):
        return BOT_SLOT
    return SlotDemand(SlotKind.EXACT, dim=_canonical_dim(a.dim, b.dim))


def _slot_order(kind: SlotKind) -> int:
    """Order slot kinds for symmetric dispatch in `meet_slot`."""
    order = {
        SlotKind.AT_LEAST: 0,
        SlotKind.BCAST: 1,
        SlotKind.EXACT: 2,
    }
    return order[kind]


def slot_accepts(slot: SlotDemand, size: Dim | Run, facts: Facts | None = None) -> bool:
    """Return True when `size` may satisfy `slot` (sound over-approximation)."""
    if slot.kind is SlotKind.BOT:
        return False
    if slot.kind is SlotKind.TOP or isinstance(size, (AnyDim, Run)):
        return True
    if slot.kind is SlotKind.AT_LEAST:
        return not at_most(size, slot.bound - 1, facts)
    assert slot.dim is not None
    if slot.kind is SlotKind.BCAST:
        return (not unequal(size, 1, facts)) or (not unequal(size, slot.dim, facts))
    return not unequal(size, slot.dim, facts)


def slot_proven(slot: SlotDemand, size: Dim | Run, facts: Facts | None = None) -> bool:
    """Return True when `size` is proven to satisfy `slot` for all admissible sizes."""
    if slot.kind is SlotKind.TOP:
        return True
    if slot.kind is SlotKind.BOT or isinstance(size, (AnyDim, Run)):
        return False
    if slot.kind is SlotKind.AT_LEAST:
        return at_least(size, slot.bound, facts)
    assert slot.dim is not None
    if slot.kind is SlotKind.BCAST:
        return equal(size, 1, facts) or equal(size, slot.dim, facts)
    return equal(size, slot.dim, facts)


class PatternKind(StrEnum):
    """Rank-pattern component of a `ShapeDemand`."""

    TOP = "top"
    """Any rank and any axes."""

    BOT = "bot"
    """Unsatisfiable shape demand."""

    FIXED = "fixed"
    """Exact rank matching `slots` element by element."""

    SUFFIX = "suffix"
    """Right-aligned broadcast suffix matching `slots` from the end."""


@dataclass(frozen=True, slots=True)
class ShapeDemand:
    """An element `(pattern, numel, min_rank)` of the shape-demand semilattice `L`."""

    kind: PatternKind
    slots: tuple[SlotDemand, ...] = ()
    numel: Dim | None = None
    min_rank: int = 0

    def is_bot(self) -> bool:
        """Return True when this demand is unsatisfiable."""
        return self.kind is PatternKind.BOT

    def is_top(self) -> bool:
        """Return True when this demand imposes no constraint."""
        return self.kind is PatternKind.TOP and self.numel is None and self.min_rank == 0

    def __str__(self) -> str:
        """Render this demand compactly."""
        if self.kind is PatternKind.BOT:
            return "⊥"
        parts: list[str] = []
        if self.kind is PatternKind.FIXED:
            parts.append("(" + ", ".join(str(s) for s in self.slots) + ")")
        elif self.kind is PatternKind.SUFFIX:
            parts.append("(*, " + ", ".join(str(s) for s in self.slots) + ")")
        if self.numel is not None:
            parts.append(f"numel={fmt(self.numel)}")
        if self.min_rank > 0:
            parts.append(f"rank>={self.min_rank}")
        return " & ".join(parts) if parts else "⊤"


TOP_DEMAND = ShapeDemand(PatternKind.TOP)
"""Unconstrained shape demand accepting every shape."""

BOT_DEMAND = ShapeDemand(PatternKind.BOT)
"""Contradictory shape demand accepting no shape."""


def fixed_demand(
    slots: Sequence[SlotDemand],
    *,
    numel: Dim | None = None,
    min_rank: int = 0,
    facts: Facts | None = None,
) -> ShapeDemand:
    """Build a `FIXED` demand, collapsing to `BOT_DEMAND` on contradiction and cross-tightening."""
    slot_tuple = tuple(slots)
    if any(s.kind is SlotKind.BOT for s in slot_tuple):
        return BOT_DEMAND
    if len(slot_tuple) < min_rank:
        return BOT_DEMAND
    return _cross_tighten(ShapeDemand(PatternKind.FIXED, slot_tuple, numel, len(slot_tuple)), facts)


def suffix_demand(
    slots: Sequence[SlotDemand],
    *,
    numel: Dim | None = None,
    min_rank: int = 0,
) -> ShapeDemand:
    """Build a `SUFFIX` demand, stripping leading `TOP_SLOT`s that impose no constraint."""
    slot_tuple = tuple(slots)
    if any(s.kind is SlotKind.BOT for s in slot_tuple):
        return BOT_DEMAND
    start = 0
    while start < len(slot_tuple) and slot_tuple[start].kind is SlotKind.TOP:
        start += 1
    trimmed = slot_tuple[start:]
    if not trimmed:
        return ShapeDemand(PatternKind.TOP, (), numel, min_rank)
    return ShapeDemand(PatternKind.SUFFIX, trimmed, numel, min_rank)


def numel_demand(volume: Dim, *, min_rank: int = 0, facts: Facts | None = None) -> ShapeDemand:
    """Build a volume-only demand requiring `vol(S) == volume`."""
    if isinstance(volume, AnyDim):
        return ShapeDemand(PatternKind.TOP, (), None, min_rank)
    simplified = facts.simplify(volume) if facts is not None else volume
    return ShapeDemand(PatternKind.TOP, (), simplified, min_rank)


def demand_from_shape(shape: Shape, facts: Facts | None = None) -> ShapeDemand:
    """Convert an expected `Shape` (possibly containing `ANY` or `Run`) into a `ShapeDemand`."""
    if run_at(shape) is not None:
        return ShapeDemand(PatternKind.TOP, (), None, len(shape) - 1)
    slots = tuple(exact_slot(cast(Dim, d), facts) for d in shape)
    return fixed_demand(slots, facts=facts)


def _cross_tighten(demand: ShapeDemand, facts: Facts | None) -> ShapeDemand:
    """Cross-tighten `FIXED` slots against `numel` via `dims.exact_div`."""
    if demand.kind is not PatternKind.FIXED or demand.numel is None:
        return demand
    open_indices = [i for i, s in enumerate(demand.slots) if s.kind is not SlotKind.EXACT]
    if not open_indices:
        dims = tuple(s.dim for s in demand.slots if s.dim is not None)
        vol = prod(dims)
        if unequal(vol, demand.numel, facts):
            return BOT_DEMAND
        return demand
    if len(open_indices) == 1:
        idx = open_indices[0]
        target_slot = demand.slots[idx]
        if target_slot.kind not in (SlotKind.TOP, SlotKind.AT_LEAST):
            return demand
        others = tuple(s.dim for i, s in enumerate(demand.slots) if i != idx and s.dim is not None)
        known_prod = prod(others)
        if can_be(known_prod, 0, facts):
            return demand
        quot = exact_div(demand.numel, known_prod)
        if quot is None:
            return demand
        tightened = meet_slot(target_slot, exact_slot(quot, facts), facts)
        if tightened.kind is SlotKind.BOT:
            return BOT_DEMAND
        new_slots = list(demand.slots)
        new_slots[idx] = tightened
        return ShapeDemand(PatternKind.FIXED, tuple(new_slots), demand.numel, demand.min_rank)
    return demand


def meet_demand(a: ShapeDemand, b: ShapeDemand, facts: Facts | None = None) -> ShapeDemand:
    """Compute the sound greatest lower bound of two `ShapeDemand`s."""
    if a.is_bot() or b.is_bot():
        return BOT_DEMAND
    if a.is_top():
        return b
    if b.is_top():
        return a

    # Meet volume invariants.
    if a.numel is None:
        numel = b.numel
    elif b.numel is None:
        numel = a.numel
    elif equal(a.numel, b.numel, facts):
        numel = _canonical_dim(a.numel, b.numel)
    elif unequal(a.numel, b.numel, facts):
        return BOT_DEMAND
    else:
        numel = _canonical_dim(a.numel, b.numel)

    min_rank = max(a.min_rank, b.min_rank)

    # Meet rank patterns.
    if a.kind is PatternKind.TOP:
        kind, slots = b.kind, b.slots
    elif b.kind is PatternKind.TOP:
        kind, slots = a.kind, a.slots
    elif a.kind is PatternKind.FIXED and b.kind is PatternKind.FIXED:
        if len(a.slots) != len(b.slots):
            return BOT_DEMAND
        met = tuple(meet_slot(x, y, facts) for x, y in zip(a.slots, b.slots, strict=True))
        if any(s.kind is SlotKind.BOT for s in met):
            return BOT_DEMAND
        kind, slots = PatternKind.FIXED, met
    elif a.kind is PatternKind.SUFFIX and b.kind is PatternKind.SUFFIX:
        k1, k2 = len(a.slots), len(b.slots)
        length = max(k1, k2)
        out_slots: list[SlotDemand] = []
        for idx in range(length):
            i1 = idx - (length - k1)
            i2 = idx - (length - k2)
            s1 = a.slots[i1] if i1 >= 0 else TOP_SLOT
            s2 = b.slots[i2] if i2 >= 0 else TOP_SLOT
            ms = meet_slot(s1, s2, facts)
            if ms.kind is SlotKind.BOT:
                return BOT_DEMAND
            out_slots.append(ms)
        return suffix_demand(out_slots, numel=numel, min_rank=min_rank)
    else:
        fixed, suf = (a, b) if a.kind is PatternKind.FIXED else (b, a)
        r = len(fixed.slots)
        k = len(suf.slots)
        if r < min_rank:
            return BOT_DEMAND
        new_fixed = list(fixed.slots)
        for j in range(k):
            fi = r - k + j
            if fi >= 0:
                ms = meet_slot(new_fixed[fi], suf.slots[j], facts)
                if ms.kind is SlotKind.BOT:
                    return BOT_DEMAND
                new_fixed[fi] = ms
            elif not slot_accepts(suf.slots[j], 1, facts):
                return BOT_DEMAND
        kind, slots = PatternKind.FIXED, tuple(new_fixed)

    if kind is PatternKind.FIXED:
        if len(slots) < min_rank:
            return BOT_DEMAND
        return _cross_tighten(ShapeDemand(kind, slots, numel, len(slots)), facts)
    return ShapeDemand(kind, slots, numel, min_rank)


def demand_accepts(demand: ShapeDemand, shape: Shape, facts: Facts | None = None) -> bool:
    """Return True when `shape` may satisfy `demand` (sound over-approximation)."""
    if demand.is_bot():
        return False
    if run_at(shape) is not None:
        return True
    if len(shape) < demand.min_rank:
        return False
    if demand.kind is PatternKind.FIXED:
        if len(shape) != len(demand.slots):
            return False
        if not all(slot_accepts(s, d, facts) for s, d in zip(demand.slots, shape, strict=True)):
            return False
    elif demand.kind is PatternKind.SUFFIX:
        k = len(demand.slots)
        r = len(shape)
        for j in range(k):
            si = r - k + j
            val: Dim = cast(Dim, shape[si]) if si >= 0 else 1
            if not slot_accepts(demand.slots[j], val, facts):
                return False
    if demand.numel is not None:
        vol = prod(cast(tuple[Dim, ...], shape))
        if unequal(vol, demand.numel, facts):
            return False
    return True


def demand_proven(demand: ShapeDemand, shape: Shape, facts: Facts | None = None) -> bool:
    """Return True when `shape` is proven to satisfy `demand`."""
    if demand.is_bot():
        return False
    if run_at(shape) is not None:
        return demand.is_top()
    if len(shape) < demand.min_rank:
        return False
    if demand.kind is PatternKind.FIXED:
        if len(shape) != len(demand.slots):
            return False
        if not all(slot_proven(s, d, facts) for s, d in zip(demand.slots, shape, strict=True)):
            return False
    elif demand.kind is PatternKind.SUFFIX:
        k = len(demand.slots)
        r = len(shape)
        for j in range(k):
            si = r - k + j
            val: Dim = cast(Dim, shape[si]) if si >= 0 else 1
            if not slot_proven(demand.slots[j], val, facts):
                return False
    if demand.numel is not None:
        vol = prod(cast(tuple[Dim, ...], shape))
        if not equal(vol, demand.numel, facts):
            return False
    return True


def _operand_refs(step: Step) -> list[tuple[ArgLoc, Ref]]:
    """Collect every shape-operand `(location, Ref)` in `step`, including keyword endpoints."""
    out: list[tuple[ArgLoc, Ref]] = []
    start = 1 if step.rule == "reduce_shape" else 0
    for i in range(start, len(step.args)):
        arg = step.args[i]
        if isinstance(arg, Ref):
            out.append((i, arg))
        elif isinstance(arg, (list, tuple)) and step.rule in (
            "concatenate", "stack", "hstack", "vstack", "dstack", "column_stack", "broadcast_arrays"
        ):
            for j, item in enumerate(arg):
                if isinstance(item, Ref):
                    out.append(((i, j), item))
    for key, value in step.kwargs.items():
        if isinstance(value, Ref):
            out.append((key, value))
        elif isinstance(value, (list, tuple)):
            for j, item in enumerate(value):
                if isinstance(item, Ref):
                    out.append(((key, j), item))
    return out


def _shape_at(arg: Any, known: Mapping[str | int, Shape]) -> Shape | None:
    """Resolve an operand `Ref` or constant shape against `known`, returning None if absent."""
    if isinstance(arg, Ref):
        return known.get(arg.to)
    try:
        resolved = _resolve(arg, known)
        return as_shape(resolved)
    except (KeyError, TypeError, ValueError):
        return None


def _argument(step: Step, name: str, default: Any = None) -> Any:
    """Read a step argument positionally or by keyword."""
    if name in step.kwargs:
        return step.kwargs[name]
    order = _FIELD_ORDER.get(step.rule, ())
    if name in order:
        idx = order.index(name)
        if idx < len(step.args):
            return step.args[idx]
    return default


def _has_field(step: Step, name: str) -> bool:
    """Return True when `step` specifies `name` positionally or by keyword."""
    if name in step.kwargs:
        return True
    order = _FIELD_ORDER.get(step.rule, ())
    return name in order and order.index(name) < len(step.args)


def _replace_fields(step: Step, *updates: FieldUpdate) -> Step:
    """Return a copy of `step` with `updates` preserving positional/keyword style."""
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


def _moveaxis_perm(rank: int, source: int, destination: int) -> tuple[int, ...]:
    """Return the permutation tuple produced by `moveaxis(a, source, destination)`."""
    order = [i for i in range(rank) if i != source]
    order.insert(destination, source)
    return tuple(order)


def _inverse_perm(perm: tuple[int, ...]) -> tuple[int, ...]:
    """Return the inverse of permutation `perm`."""
    inv = [0] * len(perm)
    for out_i, in_i in enumerate(perm):
        inv[in_i] = out_i
    return tuple(inv)


def _bcast_or_top(size: Dim, facts: Facts | None) -> SlotDemand:
    """Return `TOP_SLOT` for sibling size `1`, else `Bcast(size)`."""
    if isinstance(size, AnyDim) or equal(size, 1, facts):
        return TOP_SLOT
    return bcast_slot(size, facts)


def _broadcast_invert(
    out_demand: ShapeDemand,
    sibling: Shape | None,
    facts: Facts | None,
) -> ShapeDemand:
    """Invert a binary broadcast against a known sibling shape (sound over-approximation)."""
    if sibling is not None and run_at(sibling) is not None:
        return TOP_DEMAND
    if out_demand.kind is PatternKind.TOP:
        if sibling is None:
            return TOP_DEMAND
        # Seed broadcast compatibility with sibling even when sink demand is TOP.
        slots = [_bcast_or_top(cast(Dim, d), facts) for d in sibling]
        return suffix_demand(slots)
    if out_demand.kind is PatternKind.BOT:
        return BOT_DEMAND
    if sibling is None:
        if out_demand.kind is PatternKind.FIXED:
            slots = [
                bcast_slot(s.dim, facts) if s.kind is SlotKind.EXACT and s.dim is not None else s
                for s in out_demand.slots
            ]
            return suffix_demand(slots)
        return out_demand

    out_slots = out_demand.slots
    r_out = len(out_slots)
    r_sib = len(sibling)
    length = max(r_out, r_sib)
    req: list[SlotDemand] = []
    for k in range(1, length + 1):
        t = out_slots[r_out - k] if k <= r_out else TOP_SLOT
        b_dim: Dim = cast(Dim, sibling[r_sib - k]) if k <= r_sib else 1
        if t.kind is SlotKind.EXACT and t.dim is not None:
            if equal(b_dim, t.dim, facts):
                req.append(bcast_slot(t.dim, facts))
            elif equal(b_dim, 1, facts):
                req.append(t)
            elif not unequal(b_dim, 1, facts) or not unequal(b_dim, t.dim, facts):
                req.append(bcast_slot(t.dim, facts))
            else:
                return BOT_DEMAND
        elif t.kind is SlotKind.BCAST and t.dim is not None:
            if equal(b_dim, t.dim, facts):
                req.append(bcast_slot(t.dim, facts))
            elif equal(b_dim, 1, facts):
                req.append(t)
            else:
                req.append(bcast_slot(t.dim, facts))
        elif t.kind is SlotKind.AT_LEAST:
            if equal(b_dim, 1, facts):
                req.append(t)
            elif at_least(b_dim, t.bound, facts):
                req.append(bcast_slot(b_dim, facts))
            else:
                req.append(TOP_SLOT)
        else:
            req.append(_bcast_or_top(b_dim, facts))
    req.reverse()
    # A missing leading axis of the target operand acts as 1; collapse satisfied prefixes.
    return suffix_demand(req)


def _exact_volume(demand: ShapeDemand) -> Dim | None:
    """Return the exact volume of `demand` if `numel` is set or all `FIXED` slots are `EXACT`."""
    if demand.numel is not None:
        return demand.numel
    if demand.kind is PatternKind.FIXED and all(s.kind is SlotKind.EXACT and s.dim is not None for s in demand.slots):
        return prod(tuple(s.dim for s in demand.slots if s.dim is not None))
    return None


def backward_demands(
    step: Step,
    out_demand: ShapeDemand,
    known_shapes: Mapping[str | int, Shape],
    *,
    facts: Facts | None = None,
    self_interfering: bool = False,
) -> list[EdgeDemand]:
    """Compute sound backward `ShapeDemand`s for every `Ref` operand of `step`."""
    refs = _operand_refs(step)
    if not refs:
        return []
    if out_demand.is_bot():
        return [(loc, ref, BOT_DEMAND) for loc, ref in refs]

    rule = step.rule

    # When a blame node feeds multiple operands of this step, avoid holding
    # co-varying siblings constant so diamond repairs are never wrongly pruned.
    if self_interfering and rule not in ("transpose", "swapaxes", "moveaxis", "reshape", "ravel", "broadcast_to"):
        return [(loc, ref, TOP_DEMAND) for loc, ref in refs]

    # 1. Group actions (axis permutations).
    if rule in ("transpose", "swapaxes", "moveaxis"):
        loc, ref = refs[0]
        if out_demand.kind is PatternKind.FIXED:
            rank = len(out_demand.slots)
            perm = _step_permutation(step, rank)
            if perm is not None:
                inv = _inverse_perm(perm)
                in_slots = tuple(out_demand.slots[inv[i]] for i in range(rank))
                return [(loc, ref, fixed_demand(in_slots, numel=out_demand.numel, facts=facts))]
            return [(loc, ref, fixed_demand([TOP_SLOT] * rank, numel=_exact_volume(out_demand), facts=facts))]
        return [(loc, ref, ShapeDemand(PatternKind.TOP, (), out_demand.numel, out_demand.min_rank))]

    # 2. Broadcast monoid.
    if rule == "broadcast_to":
        loc, ref = refs[0]
        target = _argument(step, "target")
        try:
            tgt_shape = as_shape(target)
        except (TypeError, ValueError):
            return [(loc, ref, TOP_DEMAND)]
        if run_at(tgt_shape) is not None:
            return [(loc, ref, TOP_DEMAND)]
        slots = [bcast_slot(cast(Dim, d), facts) for d in tgt_shape]
        return [(loc, ref, suffix_demand(slots))]

    if rule in ("broadcast", "where", "clip", "broadcast_arrays"):
        out_edges: list[EdgeDemand] = []
        raw_operands = step.args[0] if rule == "broadcast_arrays" else step.args
        all_shapes = [_shape_at(arg, known_shapes) for arg in raw_operands]
        for _idx, (loc, ref) in enumerate(refs):
            pos = loc[1] if isinstance(loc, tuple) else (None if isinstance(loc, str) else loc)
            sib_shapes = [s for j, s in enumerate(all_shapes) if j != pos and s is not None]
            if any(j != pos and s is None for j, s in enumerate(all_shapes)):
                # An unknown sibling could take any shape: invert without siblings.
                demand = _broadcast_invert(out_demand, None, facts)
            elif len(sib_shapes) == 1:
                demand = _broadcast_invert(out_demand, sib_shapes[0], facts)
            elif sib_shapes and all(run_at(s) is None for s in sib_shapes):
                merged_sib = _combine_sibling_broadcast(sib_shapes, facts)
                demand = _broadcast_invert(out_demand, merged_sib, facts)
            else:
                demand = _broadcast_invert(out_demand, None, facts)
            out_edges.append((loc, ref, demand))
        return out_edges

    # 3. Contractions.
    if rule == "matmul":
        return _matmul_backward(step, out_demand, known_shapes, facts)
    if rule in ("dot", "inner", "vecdot", "tensordot", "outer"):
        return _product_backward(step, out_demand, known_shapes, facts)

    # 4. Projections and injections.
    if rule in ("reduce", "reduce_shape", "arg_reduce"):
        return _reduce_backward(step, out_demand, known_shapes, facts)
    if rule == "squeeze":
        return _squeeze_backward(step, out_demand, known_shapes, facts)
    if rule == "expand_dims":
        return _expand_dims_backward(step, out_demand, known_shapes, facts)
    if rule == "index":
        return [(refs[0][0], refs[0][1], TOP_DEMAND)]

    # 5. Volume-preserving.
    if rule in ("reshape", "ravel"):
        loc, ref = refs[0]
        vol = _exact_volume(out_demand)
        if vol is None and rule == "reshape":
            newshape = _argument(step, "newshape")
            if isinstance(newshape, Sequence) and not isinstance(newshape, (str, bytes)):
                try:
                    parsed = as_shape(newshape)
                    if run_at(parsed) is None and all(d != -1 for d in parsed):
                        vol = prod(cast(tuple[Dim, ...], parsed))
                except (TypeError, ValueError):
                    vol = None
        return [(loc, ref, numel_demand(vol, facts=facts) if vol is not None else TOP_DEMAND)]

    # 6. Affine / additive axis ops.
    if rule in ("concatenate", "stack"):
        return _join_backward(step, out_demand, known_shapes, facts)
    if rule == "diff":
        return _diff_backward(step, out_demand, known_shapes, facts)
    if rule == "pad":
        return _pad_backward(step, out_demand, known_shapes, facts)
    if rule == "tile":
        return _tile_backward(step, out_demand, known_shapes, facts)
    if rule == "repeat":
        return _repeat_backward(step, out_demand, known_shapes, facts)

    # 7. Shape-preserving, except axis=None flattens like ravel.
    if rule in ("cumulative", "partition", "argpartition"):
        loc, ref = refs[0]
        default_axis = None if rule == "cumulative" else -1
        if _argument(step, "axis", default_axis) is None:
            vol = _exact_volume(out_demand)
            return [(loc, ref, numel_demand(vol, facts=facts) if vol is not None else TOP_DEMAND)]
        return [(loc, ref, out_demand)]
    return [(loc, ref, TOP_DEMAND) for loc, ref in refs]


def _step_permutation(step: Step, rank: int) -> tuple[int, ...] | None:
    """Extract normalized permutation tuple from a transpose/swapaxes/moveaxis step."""
    if step.rule == "transpose":
        axes = _argument(step, "axes")
        if axes is None:
            return tuple(reversed(range(rank)))
        norm = normalize_axes(axes, rank)
        if isinstance(norm, Refused) or len(norm) != rank:
            return None
        return norm
    if step.rule == "swapaxes":
        a1 = _argument(step, "axis1")
        a2 = _argument(step, "axis2")
        if not isinstance(a1, int) or not isinstance(a2, int):
            return None
        n1, n2 = _normalize_axis(a1, rank), _normalize_axis(a2, rank)
        if isinstance(n1, Refused) or isinstance(n2, Refused):
            return None
        perm = list(range(rank))
        perm[n1], perm[n2] = perm[n2], perm[n1]
        return tuple(perm)
    if step.rule == "moveaxis":
        src = _argument(step, "source")
        dst = _argument(step, "destination")
        if not isinstance(src, int) or not isinstance(dst, int):
            return None
        ns, nd = _normalize_axis(src, rank), _normalize_axis(dst, rank)
        if isinstance(ns, Refused) or isinstance(nd, Refused):
            return None
        return _moveaxis_perm(rank, ns, nd)
    return None


def _combine_sibling_broadcast(siblings: Sequence[Shape], facts: Facts | None) -> Shape | None:
    """Compute the broadcast shape of known sibling shapes, or None if incompatible."""
    if not siblings:
        return None
    rank = max(len(s) for s in siblings)
    out: list[Dim] = []
    for k in range(1, rank + 1):
        chosen: Dim = 1
        for s in siblings:
            if k > len(s):
                continue
            d = cast(Dim, s[-k])
            if equal(chosen, 1, facts):
                chosen = d
            elif equal(d, 1, facts) or equal(d, chosen, facts):
                continue
            else:
                return None
        out.append(chosen)
    out.reverse()
    return tuple(out)


def _matmul_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demands for `matmul(a, b)` covering 1-D and batched operands."""
    if len(step.args) != 2:
        return [(loc, ref, TOP_DEMAND) for loc, ref in _operand_refs(step)]
    left_arg, right_arg = step.args[0], step.args[1]
    left_shape = _shape_at(left_arg, known)
    right_shape = _shape_at(right_arg, known)
    out_edges: list[EdgeDemand] = []

    if isinstance(left_arg, Ref):
        demand = _matmul_operand_demand(out_demand, right_shape, is_left=True, facts=facts)
        out_edges.append((0, left_arg, demand))
    if isinstance(right_arg, Ref):
        demand = _matmul_operand_demand(out_demand, left_shape, is_left=False, facts=facts)
        out_edges.append((1, right_arg, demand))
    return out_edges


def _matmul_operand_demand(
    out_demand: ShapeDemand,
    sibling: Shape | None,
    *,
    is_left: bool,
    facts: Facts | None,
) -> ShapeDemand:
    """Compute backward demand for one operand of `matmul` given the other's shape."""
    if sibling is not None and run_at(sibling) is not None:
        return TOP_DEMAND
    if out_demand.kind is PatternKind.BOT:
        return BOT_DEMAND
    if sibling is None or len(sibling) == 0:
        return ShapeDemand(PatternKind.TOP, (), None, 1)

    if len(sibling) == 1:
        contract_slot = exact_slot(cast(Dim, sibling[0]), facts)
    elif is_left:
        contract_slot = exact_slot(cast(Dim, sibling[-2]), facts)
    else:
        contract_slot = exact_slot(cast(Dim, sibling[-1]), facts)

    if out_demand.kind is PatternKind.TOP:
        if is_left:
            if len(sibling) == 1:
                return suffix_demand((contract_slot,), min_rank=1)
            return suffix_demand((TOP_SLOT, contract_slot), min_rank=1)
        # Right operand may be 1-D `(k,)` or rank >= 2 `(..., k, n)`.
        return ShapeDemand(PatternKind.TOP, (), None, 1)

    out_slots = out_demand.slots
    if len(out_slots) == 0:
        return suffix_demand((contract_slot,), min_rank=1)

    if len(sibling) == 1:
        if is_left:
            return suffix_demand((*out_slots, contract_slot), min_rank=1)
        if out_demand.kind is PatternKind.FIXED or not demand_accepts(out_demand, (), facts):
            return suffix_demand((*out_slots[:-1], contract_slot, out_slots[-1]), min_rank=1)
        return ShapeDemand(PatternKind.TOP, (), None, 1)

    # `sibling` has rank >= 2.
    one_d_out: Shape = (*sibling[:-2], sibling[-1]) if is_left else sibling[:-1]
    if out_demand.kind is PatternKind.FIXED:
        if len(out_slots) < len(sibling) - 1:
            return BOT_DEMAND
        if len(out_slots) == len(sibling) - 1:
            # Output rank forces this operand to be 1-D `(k,)`.
            if demand_accepts(out_demand, one_d_out, facts):
                return suffix_demand((contract_slot,), min_rank=1)
            return BOT_DEMAND
    elif demand_accepts(out_demand, one_d_out, facts):
        # Operand may be 1-D `(k,)`.
        if is_left:
            return suffix_demand((contract_slot,), min_rank=1)
        return ShapeDemand(PatternKind.TOP, (), None, 1)

    # Operand is proven to have rank >= 2.
    if len(out_slots) >= 2:
        t_row, t_col = out_slots[-2], out_slots[-1]
        batch_out = out_slots[:-2]
    elif is_left:
        t_row, t_col = out_slots[-1], TOP_SLOT
        batch_out = ()
    else:
        t_row, t_col = TOP_SLOT, out_slots[-1]
        batch_out = ()

    sib_batch: Shape = sibling[:-2]
    batch_demand = _broadcast_invert(
        suffix_demand(batch_out) if batch_out else TOP_DEMAND,
        sib_batch,
        facts,
    )
    batch_slots = batch_demand.slots if batch_demand.kind is PatternKind.SUFFIX else ()

    if is_left:
        return suffix_demand((*batch_slots, t_row, contract_slot), min_rank=2)
    return suffix_demand((*batch_slots, contract_slot, t_col), min_rank=2)


def _product_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demands for `dot`, `inner`, `vecdot`, `tensordot`, and `outer`."""
    rule = step.rule
    if len(step.args) != 2:
        return [(loc, ref, TOP_DEMAND) for loc, ref in _operand_refs(step)]
    left_arg, right_arg = step.args[0], step.args[1]
    left_shape = _shape_at(left_arg, known)
    right_shape = _shape_at(right_arg, known)
    out_edges: list[EdgeDemand] = []

    if rule == "outer":
        if out_demand.kind is PatternKind.FIXED and len(out_demand.slots) == 2:
            s0, s1 = out_demand.slots
            if isinstance(left_arg, Ref):
                ld = (
                    numel_demand(s0.dim, facts=facts)
                    if s0.kind is SlotKind.EXACT and s0.dim is not None
                    else TOP_DEMAND
                )
                out_edges.append((0, left_arg, ld))
            if isinstance(right_arg, Ref):
                rd = (
                    numel_demand(s1.dim, facts=facts)
                    if s1.kind is SlotKind.EXACT and s1.dim is not None
                    else TOP_DEMAND
                )
                out_edges.append((1, right_arg, rd))
            return out_edges
        return [(loc, ref, TOP_DEMAND) for loc, ref in _operand_refs(step)]

    if rule == "inner":
        if isinstance(left_arg, Ref):
            if (
                right_shape is not None
                and run_at(right_shape) is None
                and right_shape
                and out_demand.kind is PatternKind.FIXED
                and not demand_accepts(out_demand, right_shape, facts)
            ):
                out_edges.append(
                    (0, left_arg, suffix_demand((exact_slot(cast(Dim, right_shape[-1]), facts),), min_rank=1))
                )
            else:
                out_edges.append((0, left_arg, TOP_DEMAND))
        if isinstance(right_arg, Ref):
            if (
                left_shape is not None
                and run_at(left_shape) is None
                and left_shape
                and out_demand.kind is PatternKind.FIXED
                and not demand_accepts(out_demand, left_shape, facts)
            ):
                out_edges.append(
                    (1, right_arg, suffix_demand((exact_slot(cast(Dim, left_shape[-1]), facts),), min_rank=1))
                )
            else:
                out_edges.append((1, right_arg, TOP_DEMAND))
        return out_edges

    if rule == "dot":
        if isinstance(left_arg, Ref):
            if (
                right_shape is not None
                and run_at(right_shape) is None
                and right_shape
                and out_demand.kind is PatternKind.FIXED
                and not demand_accepts(out_demand, right_shape, facts)
            ):
                k_dim = right_shape[-2] if len(right_shape) >= 2 else right_shape[-1]
                out_edges.append((0, left_arg, suffix_demand((exact_slot(cast(Dim, k_dim), facts),), min_rank=1)))
            else:
                out_edges.append((0, left_arg, TOP_DEMAND))
        if isinstance(right_arg, Ref):
            if (
                left_shape is not None
                and run_at(left_shape) is None
                and left_shape
                and out_demand.kind is PatternKind.FIXED
                and not demand_accepts(out_demand, left_shape, facts)
            ):
                k_slot = exact_slot(cast(Dim, left_shape[-1]), facts)
                if len(out_demand.slots) > len(left_shape) - 1:
                    out_edges.append((1, right_arg, suffix_demand((k_slot, TOP_SLOT), min_rank=2)))
                elif len(out_demand.slots) == len(left_shape) - 1:
                    out_edges.append((1, right_arg, suffix_demand((k_slot,), min_rank=1)))
                else:
                    out_edges.append((1, right_arg, TOP_DEMAND))
            else:
                out_edges.append((1, right_arg, TOP_DEMAND))
        return out_edges

    return [(loc, ref, TOP_DEMAND) for loc, ref in _operand_refs(step)]


def _reduce_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demand for `reduce`, `reduce_shape`, and `arg_reduce`."""
    refs = _operand_refs(step)
    if not refs:
        return []
    loc, ref = refs[0]
    if out_demand.kind is not PatternKind.FIXED:
        return [(loc, ref, TOP_DEMAND)]
    axis = _argument(step, "axis")
    keepdims = bool(_argument(step, "keepdims", False))
    needs_el = _reduction_needs_elements(step)
    drop_slot = at_least_slot(1) if needs_el else TOP_SLOT
    out_slots = out_demand.slots
    rule = None
    if step.rule == "reduce_shape":
        rule_name = _argument(step, "name")
        if isinstance(rule_name, str):
            rule = LIBRARY.get().reductions.get(rule_name)
    if (
        rule is not None
        and rule.empty_tuple is EmptyTuple.ALL
        and isinstance(axis, Sequence)
        and not isinstance(axis, (str, bytes))
        and len(axis) == 0
    ):
        # Named torch reductions read an empty axis tuple as every axis.
        axis = None

    if keepdims:
        rank = len(out_slots)
        if (
            rule is not None
            and rule.keepdims_scalar_one
            and rank == 1
            and slot_accepts(out_slots[0], 1, facts)
        ):
            # JAX reductions return (1,) for a scalar input with keepdims, so
            # keep both the scalar and the rank-one preimage open.
            return [(loc, ref, TOP_DEMAND)]
        if axis is None:
            if any(not slot_accepts(s, 1, facts) for s in out_slots):
                return [(loc, ref, BOT_DEMAND)]
            return [(loc, ref, fixed_demand([drop_slot] * rank, facts=facts))]
        if rank == 0 and isinstance(axis, int) and not isinstance(axis, bool) and axis in (0, -1):
            # Forward reductions accept integer axis 0 or -1 on a scalar.
            return [(loc, ref, fixed_demand([], facts=facts))]
        norm = normalize_axes(axis, rank)
        if isinstance(norm, Refused):
            return [(loc, ref, BOT_DEMAND)]
        drop_set = set(norm)
        in_slots: list[SlotDemand] = []
        for i in range(rank):
            if i in drop_set:
                if not slot_accepts(out_slots[i], 1, facts):
                    return [(loc, ref, BOT_DEMAND)]
                in_slots.append(drop_slot)
            else:
                in_slots.append(out_slots[i])
        return [(loc, ref, fixed_demand(in_slots, facts=facts))]

    if axis is None:
        if len(out_slots) != 0:
            return [(loc, ref, BOT_DEMAND)]
        return [(loc, ref, TOP_DEMAND)]
    if len(out_slots) == 0 and isinstance(axis, int) and not isinstance(axis, bool) and axis in (0, -1):
        # Both a scalar and a rank-one input of size 1 are accepted here.
        return [(loc, ref, TOP_DEMAND)]
    dropped = 1 if isinstance(axis, int) else (
        len(axis) if isinstance(axis, Sequence) and not isinstance(axis, (str, bytes)) else None
    )
    if dropped is None:
        return [(loc, ref, TOP_DEMAND)]
    rank = len(out_slots) + dropped
    norm = normalize_axes(axis, rank)
    if isinstance(norm, Refused) or len(norm) != dropped:
        return [(loc, ref, BOT_DEMAND)]
    drop_set = set(norm)
    in_slots = []
    oi = 0
    for i in range(rank):
        if i in drop_set:
            in_slots.append(drop_slot)
        else:
            in_slots.append(out_slots[oi])
            oi += 1
    return [(loc, ref, fixed_demand(in_slots, facts=facts))]


def _reduction_needs_elements(step: Step) -> bool:
    """Return True when the reduction step refuses empty reduced axes."""
    if step.rule == "reduce":
        return bool(_argument(step, "needs_elements", False))
    if step.rule == "arg_reduce":
        return True
    if step.rule == "reduce_shape" and step.args:
        return step.args[0] in ("max", "amax", "min", "amin", "argmax", "argmin", "median", "quantile", "percentile")
    return False


def _squeeze_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demand for `squeeze(x, axis)`."""
    refs = _operand_refs(step)
    loc, ref = refs[0]
    axis = _argument(step, "axis")
    if axis is None or out_demand.kind is not PatternKind.FIXED:
        return [(loc, ref, TOP_DEMAND)]
    dropped = 1 if isinstance(axis, int) else (
        len(axis) if isinstance(axis, Sequence) and not isinstance(axis, (str, bytes)) else None
    )
    if dropped is None:
        return [(loc, ref, TOP_DEMAND)]
    if LIBRARY.get().axes.squeeze_other is SqueezeOther.IGNORE:
        # A named nonsingleton axis stays in place; the preimage can have any rank
        # between the output rank and the output rank plus the named axes.
        return [(loc, ref, TOP_DEMAND)]
    out_slots = out_demand.slots
    rank = len(out_slots) + dropped
    norm = normalize_axes(axis, rank)
    if isinstance(norm, Refused) or len(norm) != dropped:
        return [(loc, ref, BOT_DEMAND)]
    if rank == 1 and dropped == 1 and isinstance(axis, int) and not isinstance(axis, bool) and axis in (0, -1):
        # `squeeze` accepts a scalar for a single 0/-1 axis as well as a rank-one `(1,)`.
        return [(loc, ref, ShapeDemand(PatternKind.TOP, (), out_demand.numel, out_demand.min_rank))]
    drop_set = set(norm)
    in_slots: list[SlotDemand] = []
    oi = 0
    for i in range(rank):
        if i in drop_set:
            in_slots.append(exact_slot(1, facts))
        else:
            in_slots.append(out_slots[oi])
            oi += 1
    return [(loc, ref, fixed_demand(in_slots, numel=out_demand.numel, facts=facts))]


def _expand_dims_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demand for `expand_dims(x, axis)`."""
    refs = _operand_refs(step)
    loc, ref = refs[0]
    axis = _argument(step, "axis")
    if out_demand.kind is not PatternKind.FIXED or axis is None:
        return [(loc, ref, TOP_DEMAND)]
    out_rank = len(out_demand.slots)
    norm = normalize_axes(axis, out_rank)
    if isinstance(norm, Refused):
        return [(loc, ref, TOP_DEMAND)]
    ins_set = set(norm)
    for i in ins_set:
        if not slot_accepts(out_demand.slots[i], 1, facts):
            return [(loc, ref, BOT_DEMAND)]
    in_slots = [out_demand.slots[i] for i in range(out_rank) if i not in ins_set]
    return [(loc, ref, fixed_demand(in_slots, numel=out_demand.numel, facts=facts))]


def _join_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demand for `concatenate` and `stack`."""
    refs = _operand_refs(step)
    operands = None
    if step.args and isinstance(step.args[0], (list, tuple)):
        operands = step.args[0]
    else:
        for name in ("shapes", "arrays"):
            value = step.kwargs.get(name)
            if isinstance(value, (list, tuple)):
                operands = value
                break
    if not refs or not isinstance(operands, (list, tuple)):
        return [(loc, ref, TOP_DEMAND) for loc, ref in refs]
    all_shapes = [_shape_at(op, known) for op in operands]
    axis = _argument(step, "axis", 0)
    if axis is None:
        return [(loc, ref, TOP_DEMAND) for loc, ref in refs]
    if out_demand.kind is not PatternKind.FIXED:
        # When out_demand is TOP, still pass off-axis compatibility from known siblings.
        return _join_sibling_demands(step.rule, axis, refs, all_shapes, facts)

    out_rank = len(out_demand.slots)
    norm = _normalize_axis(axis, out_rank)
    if isinstance(norm, Refused):
        return [(loc, ref, TOP_DEMAND) for loc, ref in refs]
    if step.rule == "stack":
        if not slot_accepts(out_demand.slots[norm], len(operands), facts):
            return [(loc, ref, BOT_DEMAND) for loc, ref in refs]
        in_slots = [out_demand.slots[i] for i in range(out_rank) if i != norm]
        demand = fixed_demand(in_slots, facts=facts)
        return [(loc, ref, demand) for loc, ref in refs]

    # concatenate
    out_edges: list[EdgeDemand] = []
    for loc, ref in refs:
        pos = loc[1] if isinstance(loc, tuple) else (None if isinstance(loc, str) else loc)
        in_slots = list(out_demand.slots)
        sib_dims: list[Dim] = []
        all_sibs_known = True
        for j, s in enumerate(all_shapes):
            if j == pos:
                continue
            if s is None or run_at(s) is not None or len(s) != out_rank:
                all_sibs_known = False
                break
            sib_dims.append(cast(Dim, s[norm]))
        if all_sibs_known and in_slots[norm].kind is SlotKind.EXACT and in_slots[norm].dim is not None:
            rem: Any = in_slots[norm].dim
            for sd in sib_dims:
                rem = sub(rem, sd)
            if isinstance(rem, int) and rem < 0:
                out_edges.append((loc, ref, BOT_DEMAND))
                continue
            if not isinstance(rem, AnyDim):
                in_slots[norm] = exact_slot(rem, facts) if not (isinstance(rem, int) and rem < 0) else BOT_SLOT
        else:
            in_slots[norm] = TOP_SLOT
        out_edges.append((loc, ref, fixed_demand(in_slots, facts=facts)))
    return out_edges


def _join_sibling_demands(
    rule: str,
    axis: int,
    refs: Sequence[tuple[ArgLoc, Ref]],
    all_shapes: Sequence[Shape | None],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Propagate off-axis sibling demands for a join when `out_demand` is `TOP`."""
    out_edges: list[EdgeDemand] = []
    for loc, ref in refs:
        pos = loc[1] if isinstance(loc, tuple) else (None if isinstance(loc, str) else loc)
        sib = next((s for j, s in enumerate(all_shapes) if j != pos and s is not None and run_at(s) is None), None)
        if sib is None:
            out_edges.append((loc, ref, TOP_DEMAND))
            continue
        rank = len(sib)
        if rule == "stack":
            slots = [exact_slot(cast(Dim, d), facts) for d in sib]
            out_edges.append((loc, ref, fixed_demand(slots, facts=facts)))
        else:
            norm = _normalize_axis(axis, rank)
            if isinstance(norm, Refused):
                out_edges.append((loc, ref, TOP_DEMAND))
                continue
            slots = [TOP_SLOT if i == norm else exact_slot(cast(Dim, d), facts) for i, d in enumerate(sib)]
            out_edges.append((loc, ref, fixed_demand(slots, facts=facts)))
    return out_edges


def _diff_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demand for `diff(x, n, axis, prepend, append)`."""
    refs = _operand_refs(step)
    if not refs:
        return []
    data_loc: ArgLoc | None = None
    data_ref: Ref | None = None
    if step.args and isinstance(step.args[0], Ref):
        data_loc, data_ref = 0, step.args[0]
    elif isinstance(step.kwargs.get("shape"), Ref):
        data_loc, data_ref = "shape", step.kwargs["shape"]
    n = _argument(step, "n", 1)
    axis = _argument(step, "axis", -1)
    if out_demand.kind is not PatternKind.FIXED or not isinstance(n, int) or n < 0 or not isinstance(axis, int):
        return [(loc, ref, TOP_DEMAND) for loc, ref in refs]
    if data_ref is None:
        return [(loc, ref, TOP_DEMAND) for loc, ref in refs]
    if n == 0:
        data_demand = out_demand
    else:
        rank = len(out_demand.slots)
        norm = _normalize_axis(axis, rank)
        if isinstance(norm, Refused):
            return [(loc, ref, TOP_DEMAND) for loc, ref in refs]

        def end_len(name: str) -> Dim | None:
            value = _argument(step, name)
            if value is None:
                return 0
            shape = _shape_at(value, known)
            if shape is None or run_at(shape) is not None:
                return None
            if len(shape) == 0:
                return 1
            if len(shape) != rank:
                return None
            return cast(Dim, shape[norm])

        pre = end_len("prepend")
        app = end_len("append")
        slots = list(out_demand.slots)
        slot = slots[norm]
        if slot.kind is SlotKind.EXACT and slot.dim is not None:
            if equal(slot.dim, 0, facts) or pre is None or app is None:
                slots[norm] = TOP_SLOT
                data_demand = fixed_demand(slots, facts=facts)
            else:
                wanted = sub(add(slot.dim, n), add(pre, app))
                if isinstance(wanted, int) and wanted < 0:
                    data_demand = BOT_DEMAND
                else:
                    slots[norm] = exact_slot(wanted, facts)
                    data_demand = fixed_demand(slots, facts=facts)
        else:
            slots[norm] = TOP_SLOT
            data_demand = fixed_demand(slots, facts=facts)
    out_edges: list[EdgeDemand] = []
    for loc, ref in refs:
        if ref == data_ref and loc == data_loc:
            out_edges.append((loc, ref, data_demand))
        else:
            out_edges.append((loc, ref, TOP_DEMAND))
    return out_edges


def _pad_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demand for `pad(x, pad_width)`."""
    loc, ref = _operand_refs(step)[0]
    del known
    width = _argument(step, "pad_width")
    if out_demand.kind is not PatternKind.FIXED or width is None:
        return [(loc, ref, TOP_DEMAND)]
    rank = len(out_demand.slots)
    if isinstance(width, int) and width >= 0:
        pairs = [(width, width)] * rank
    elif isinstance(width, (tuple, list)) and len(width) == 2 and all(isinstance(w, int) and w >= 0 for w in width):
        pairs = [(width[0], width[1])] * rank
    elif isinstance(width, (tuple, list)) and len(width) == rank:
        pairs = []
        for item in width:
            if isinstance(item, int) and item >= 0:
                pairs.append((item, item))
            elif (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and all(isinstance(w, int) and w >= 0 for w in item)
            ):
                pairs.append((item[0], item[1]))
            else:
                return [(loc, ref, TOP_DEMAND)]
    else:
        return [(loc, ref, TOP_DEMAND)]
    slots = list(out_demand.slots)
    for i, (left_w, right_w) in enumerate(pairs):
        s = slots[i]
        if s.kind is SlotKind.EXACT and s.dim is not None:
            rem = sub(s.dim, left_w + right_w)
            if isinstance(rem, int) and rem < 0:
                return [(loc, ref, BOT_DEMAND)]
            slots[i] = exact_slot(cast(Dim, rem), facts) if not isinstance(rem, AnyDim) else TOP_SLOT
        else:
            slots[i] = TOP_SLOT
    return [(loc, ref, fixed_demand(slots, facts=facts))]


def _tile_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demand for `tile(x, reps)`."""
    loc, ref = _operand_refs(step)[0]
    del known
    reps = _argument(step, "reps")
    if out_demand.kind is not PatternKind.FIXED or reps is None:
        return [(loc, ref, TOP_DEMAND)]
    rep_seq = (reps,) if isinstance(reps, int) else tuple(reps) if isinstance(reps, (tuple, list)) else None
    if rep_seq is None or any(not isinstance(r, int) or r <= 0 for r in rep_seq):
        return [(loc, ref, TOP_DEMAND)]
    if len(rep_seq) > len(out_demand.slots):
        return [(loc, ref, TOP_DEMAND)]
    out_slots = out_demand.slots
    r_out = len(out_slots)
    r_rep = len(rep_seq)
    in_slots: list[SlotDemand] = []
    for i in range(r_out):
        rep = rep_seq[i - (r_out - r_rep)] if i >= r_out - r_rep else 1
        s = out_slots[i]
        if s.kind is SlotKind.EXACT and s.dim is not None:
            quot = exact_div(s.dim, rep)
            if quot is not None:
                in_slots.append(exact_slot(quot, facts))
            elif isinstance(s.dim, int):
                in_slots.append(BOT_SLOT)
            else:
                in_slots.append(TOP_SLOT)
        else:
            in_slots.append(TOP_SLOT)
    return [(loc, ref, suffix_demand(in_slots))]


def _repeat_backward(
    step: Step,
    out_demand: ShapeDemand,
    known: Mapping[str | int, Shape],
    facts: Facts | None,
) -> list[EdgeDemand]:
    """Sound backward demand for `repeat(x, repeats, axis)`."""
    loc, ref = _operand_refs(step)[0]
    del known
    reps = _argument(step, "repeats")
    axis = _argument(step, "axis")
    if (
        out_demand.kind is not PatternKind.FIXED
        or axis is None
        or not isinstance(axis, int)
        or not isinstance(reps, int)
        or reps <= 0
    ):
        return [(loc, ref, TOP_DEMAND)]
    rank = len(out_demand.slots)
    norm = _normalize_axis(axis, rank)
    if isinstance(norm, Refused):
        return [(loc, ref, TOP_DEMAND)]
    slots = list(out_demand.slots)
    s = slots[norm]
    if s.kind is SlotKind.EXACT and s.dim is not None:
        quot = exact_div(s.dim, reps)
        if quot is not None:
            slots[norm] = exact_slot(quot, facts)
        elif isinstance(s.dim, int):
            return [(loc, ref, BOT_DEMAND)]
        else:
            slots[norm] = TOP_SLOT
    else:
        slots[norm] = TOP_SLOT
    return [(loc, ref, fixed_demand(slots, facts=facts))]


# --- Local algebraic parameter solvers ------------------------------------------------


def solve_step_edits(
    step: Step,
    out_demand: ShapeDemand,
    values: Mapping[str | int, Shape],
    *,
    facts: Facts | None = None,
    max_solutions: int = 32,
) -> list[Step]:
    """Solve candidate argument edits for `step` directly from input shapes and `out_demand`."""
    if not step.args:
        return []
    rule = step.rule
    first_shape = _first_operand_shape(step, values)
    if rule in ("reduce", "reduce_shape", "arg_reduce"):
        cands = _solve_reduce(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "transpose":
        cands = _solve_transpose(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "swapaxes":
        cands = _solve_swapaxes(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "moveaxis":
        cands = _solve_moveaxis(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "squeeze":
        cands = _solve_squeeze(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "expand_dims":
        cands = _solve_expand_dims(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "reshape":
        cands = _solve_reshape(step, first_shape, out_demand, facts, max_solutions)
    elif rule == "broadcast_to":
        cands = _solve_broadcast_to(step, out_demand, facts, max_solutions)
    elif rule == "index":
        cands = _solve_index(step, first_shape, out_demand, facts, max_solutions)
    elif rule in ("concatenate", "stack"):
        cands = _solve_join(step, values, out_demand, facts, max_solutions)
    elif rule in ("matmul", "dot", "inner"):
        cands = _solve_exchange(step)
    elif rule == "tensordot":
        cands = _solve_tensordot(step, values, out_demand, facts, max_solutions)
    elif rule == "vecdot":
        cands = _solve_vecdot(step, values, out_demand, facts, max_solutions)
    else:
        return []
    return _unique_steps(cands)[:max_solutions]


def _first_operand_shape(step: Step, values: Mapping[str | int, Shape]) -> Shape | None:
    """Return the proven shape of `step`'s first array operand, or None."""
    if not step.args:
        return None
    arg = step.args[1] if step.rule == "reduce_shape" and len(step.args) >= 2 else step.args[0]
    if step.rule in ("concatenate", "stack"):
        try:
            listed = _resolve(arg, values)
        except KeyError:
            return None
        if not isinstance(listed, Sequence) or isinstance(listed, (str, bytes)) or not listed:
            return None
        arg = listed[0]
    return _shape_at(arg, values)


def _solve_transpose(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `transpose` axes via bipartite matching against `out_demand` (any rank)."""
    if in_shape is None or run_at(in_shape) is not None:
        return [_replace_fields(step, ("axes", None))]
    rank = len(in_shape)
    edits: list[Step] = [_replace_fields(step, ("axes", None))]
    if out_demand.kind is PatternKind.FIXED and len(out_demand.slots) == rank:
        perms = _bipartite_perms(in_shape, out_demand.slots, facts, limit)
    elif out_demand.kind is PatternKind.SUFFIX and len(out_demand.slots) <= rank:
        padded = [TOP_SLOT] * (rank - len(out_demand.slots)) + list(out_demand.slots)
        perms = _bipartite_perms(in_shape, padded, facts, limit)
    else:
        perms = _local_perm_neighbors(step, rank, limit)
    for perm in perms:
        edits.append(_replace_fields(step, ("axes", perm)))
    return edits


def _bipartite_perms(
    in_shape: Shape,
    target_slots: Sequence[SlotDemand],
    facts: Facts | None,
    limit: int,
) -> list[tuple[int, ...]]:
    """Find permutations `perm` with `in_shape[perm[j]]` accepted by `target_slots[j]`."""
    rank = len(in_shape)
    compat: list[list[int]] = []
    for j in range(rank):
        proven = [i for i in range(rank) if slot_proven(target_slots[j], in_shape[i], facts)]
        maybe = [
            i for i in range(rank)
            if i not in proven and slot_accepts(target_slots[j], in_shape[i], facts)
        ]
        allowed = proven + maybe
        if not allowed:
            return []
        compat.append(allowed)
    if not _has_perfect_matching(compat, rank):
        return []
    results: list[tuple[int, ...]] = []
    assignment = [-1] * rank
    used = [False] * rank
    # Order positions by proven match count then Minimum Remaining Values (MRV).
    order = [
        j for _, _, j in sorted(
            (
                0 if any(slot_proven(target_slots[j], in_shape[i], facts) for i in range(rank)) else 1,
                len(compat[j]),
                j,
            )
            for j in range(rank)
        )
    ]
    _mrv_match(0, order, compat, used, assignment, results, limit)
    return results


def _has_perfect_matching(compat: Sequence[Sequence[int]], size: int) -> bool:
    """Return True when the compatibility graph has a perfect matching (Kuhn's algorithm)."""
    match = [-1] * size

    def augment(pos: int, seen: list[bool]) -> bool:
        for src in compat[pos]:
            if seen[src]:
                continue
            seen[src] = True
            other = match[src]
            if other == -1 or augment(other, seen):
                match[src] = pos
                return True
        return False

    for pos in range(size):
        if not augment(pos, [False] * size):
            return False
    return True


def _mrv_match(
    depth: int,
    order: Sequence[int],
    compat: Sequence[Sequence[int]],
    used: list[bool],
    assignment: list[int],
    out: list[tuple[int, ...]],
    limit: int,
) -> None:
    """MRV backtracking for perfect bipartite matchings."""
    if len(out) >= limit:
        return
    if depth == len(order):
        out.append(tuple(assignment))
        return
    pos = order[depth]
    for src_idx in compat[pos]:
        if used[src_idx]:
            continue
        used[src_idx] = True
        assignment[pos] = src_idx
        _mrv_match(depth + 1, order, compat, used, assignment, out, limit)
        used[src_idx] = False
        assignment[pos] = -1
        if len(out) >= limit:
            return


def _local_perm_neighbors(step: Step, rank: int, limit: int) -> list[tuple[int, ...]]:
    """Return identity, reverse, swaps, and single moves around a step's written axes."""
    if rank <= 0:
        return [()]
    written = _argument(step, "axes")
    if isinstance(written, Sequence) and not isinstance(written, (str, bytes)):
        try:
            base_list = [int(a) % rank for a in written]
            if len(base_list) == rank and sorted(base_list) == list(range(rank)):
                base = base_list
            else:
                base = list(range(rank))
        except (TypeError, ValueError):
            base = list(range(rank))
    else:
        base = list(range(rank))
    out: list[tuple[int, ...]] = [tuple(range(rank)), tuple(reversed(range(rank))), tuple(reversed(base))]
    for i in range(rank):
        for j in range(i + 1, rank):
            swapped = list(range(rank))
            swapped[i], swapped[j] = swapped[j], swapped[i]
            out.append(tuple(swapped))
            if len(out) >= limit:
                return out
    return out


def _solve_swapaxes(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `swapaxes` pairs matching `out_demand`, falling back to all pairs."""
    if in_shape is None or run_at(in_shape) is not None:
        return []
    rank = len(in_shape)
    edits: list[Step] = []
    for i in range(rank):
        for j in range(i + 1, rank):
            swapped = list(in_shape)
            swapped[i], swapped[j] = swapped[j], swapped[i]
            if demand_accepts(out_demand, tuple(swapped), facts):
                edits.append(_replace_fields(step, ("axis1", i), ("axis2", j)))
                if len(edits) >= limit:
                    return edits
    return edits


def _solve_moveaxis(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `moveaxis(src, dst)` pairs matching `out_demand`."""
    if in_shape is None or run_at(in_shape) is not None:
        return []
    rank = len(in_shape)
    edits: list[Step] = []
    for src in range(rank):
        for dst in range(rank):
            perm = _moveaxis_perm(rank, src, dst)
            moved = tuple(in_shape[k] for k in perm)
            if demand_accepts(out_demand, moved, facts):
                edits.append(_replace_fields(step, ("source", src), ("destination", dst)))
                if len(edits) >= limit:
                    return edits
    return edits


def _solve_reduce(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `(axis, keepdims)` via DP subsequence alignment for any rank."""
    if step.rule == "reduce_shape" and len(step.args) < 2:
        return []
    keepdims = bool(_argument(step, "keepdims", False))
    edits: list[Step] = []
    if step.rule != "arg_reduce":
        edits.append(_replace_fields(step, ("keepdims", not keepdims)))
    if in_shape is None or run_at(in_shape) is not None:
        return edits
    rank = len(in_shape)

    # Always try toggling keepdims with the existing axis first.
    if out_demand.kind is PatternKind.FIXED:
        t_slots = out_demand.slots
        # keepdims=True solutions (exact rank match: dropped axes must accept 1).
        if step.rule != "arg_reduce" and len(t_slots) == rank:
            dropped = [
                i for i in range(rank)
                if not slot_accepts(t_slots[i], in_shape[i], facts) and slot_accepts(t_slots[i], 1, facts)
            ]
            # Also try dropping any single axis where target accepts 1 (e.g. axis=-1 -> keepdims=True).
            if dropped:
                axis_val: Any = dropped[0] if len(dropped) == 1 else tuple(dropped)
                edits.append(_replace_fields(step, ("axis", axis_val), ("keepdims", True)))
            for i in range(rank):
                if slot_accepts(t_slots[i], 1, facts):
                    kept_ok = all(slot_accepts(t_slots[j], in_shape[j], facts) for j in range(rank) if j != i)
                    if kept_ok:
                        edits.append(_replace_fields(step, ("axis", i), ("keepdims", True)))
        # keepdims=False solutions via DP subsequence alignment (skip degenerate axis=()).
        for drop_axes in _subsequence_drops(in_shape, t_slots, facts, limit):
            if not drop_axes:
                continue
            axis_val = None if len(drop_axes) == rank else (drop_axes[0] if len(drop_axes) == 1 else drop_axes)
            edits.append(_replace_fields(step, ("axis", axis_val), ("keepdims", False)))
            if len(edits) >= limit:
                return edits
    elif out_demand.kind is PatternKind.SUFFIX:
        t_slots = out_demand.slots
        # For suffix demands (like broadcast upstream), check keepdims=True first.
        if step.rule != "arg_reduce":
            cur_axis = _argument(step, "axis")
            if cur_axis is None:
                edits.append(_replace_fields(step, ("axis", None), ("keepdims", True)))
            elif isinstance(cur_axis, int):
                edits.append(_replace_fields(step, ("axis", cur_axis), ("keepdims", True)))
            for i in range(rank):
                edits.append(_replace_fields(step, ("axis", i), ("keepdims", True)))
        if len(t_slots) <= rank:
            padded = [TOP_SLOT] * (rank - len(t_slots)) + list(t_slots)
            for i in range(rank):
                if step.rule != "arg_reduce" and slot_accepts(padded[i], 1, facts):
                    edits.append(_replace_fields(step, ("axis", i), ("keepdims", True)))
            for drop_axes in _subsequence_drops(in_shape, t_slots, facts, limit):
                if not drop_axes:
                    continue
                axis_val = None if len(drop_axes) == rank else (drop_axes[0] if len(drop_axes) == 1 else drop_axes)
                edits.append(_replace_fields(step, ("axis", axis_val), ("keepdims", False)))
                if len(edits) >= limit:
                    return edits
    else:
        # Unconstrained demand: try None and each single axis.
        edits.append(_replace_fields(step, ("axis", None)))
        for i in range(rank):
            edits.append(_replace_fields(step, ("axis", i)))
            if i:
                edits.append(_replace_fields(step, ("axis", i - rank)))
    return edits


def _subsequence_drops(
    in_shape: Shape,
    target_slots: Sequence[SlotDemand],
    facts: Facts | None,
    limit: int,
) -> list[tuple[int, ...]]:
    """Use DP subsequence alignment to find dropped axes turning `in_shape` into `target_slots`."""
    n = len(in_shape)
    m = len(target_slots)
    if m > n:
        return []
    # dp[i][j] = True iff target_slots[j:] can match a subsequence of in_shape[i:].
    dp = [[False] * (m + 1) for _ in range(n + 1)]
    dp[n][m] = True
    for i in range(n - 1, -1, -1):
        dp[i][m] = True
        for j in range(m - 1, -1, -1):
            skip = dp[i + 1][j]
            take = slot_accepts(target_slots[j], in_shape[i], facts) and dp[i + 1][j + 1]
            dp[i][j] = skip or take
    if not dp[0][0]:
        return []
    out: list[tuple[int, ...]] = []
    _collect_subseq_drops(0, 0, in_shape, target_slots, dp, facts, [], out, limit)
    return out


def _collect_subseq_drops(
    i: int,
    j: int,
    in_shape: Shape,
    target_slots: Sequence[SlotDemand],
    dp: Sequence[Sequence[bool]],
    facts: Facts | None,
    dropped: list[int],
    out: list[tuple[int, ...]],
    limit: int,
) -> None:
    """Reconstruct dropped-axis tuples from the DP reachability table."""
    if len(out) >= limit:
        return
    if j == len(target_slots):
        out.append(tuple(dropped) + tuple(range(i, len(in_shape))))
        return
    if i == len(in_shape):
        return
    # Prefer keeping matching axes before dropping them.
    if slot_accepts(target_slots[j], in_shape[i], facts) and dp[i + 1][j + 1]:
        _collect_subseq_drops(i + 1, j + 1, in_shape, target_slots, dp, facts, dropped, out, limit)
    if dp[i + 1][j]:
        dropped.append(i)
        _collect_subseq_drops(i + 1, j, in_shape, target_slots, dp, facts, dropped, out, limit)
        dropped.pop()


def _solve_squeeze(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `squeeze` axes using unit-axis subsequence alignment (any rank)."""
    edits: list[Step] = [_replace_fields(step, ("axis", None))]
    if in_shape is None or run_at(in_shape) is not None:
        return edits
    rank = len(in_shape)
    unit_axes = [i for i in range(rank) if not isinstance(in_shape[i], Run) and equal(cast(Dim, in_shape[i]), 1, facts)]
    if out_demand.kind is PatternKind.FIXED:
        for dropped in _subsequence_drops(in_shape, out_demand.slots, facts, limit):
            if all(i in unit_axes for i in dropped):
                axis_val: Any = None if not dropped else (dropped[0] if len(dropped) == 1 else dropped)
                if axis_val is not None:
                    edits.append(_replace_fields(step, ("axis", axis_val)))
    for i in unit_axes:
        edits.append(_replace_fields(step, ("axis", i)))
    return edits


def _solve_expand_dims(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `expand_dims` insertion axes using subsequence alignment (any rank)."""
    if in_shape is None or run_at(in_shape) is not None:
        return []
    rank = len(in_shape)
    edits: list[Step] = []
    if out_demand.kind is PatternKind.FIXED and len(out_demand.slots) > rank:
        m = len(out_demand.slots)
        # Align in_shape as a subsequence of out_demand.slots; gaps must accept 1.
        dp = [[False] * (rank + 1) for _ in range(m + 1)]
        dp[m][rank] = True
        for i in range(m - 1, -1, -1):
            dp[i][rank] = slot_accepts(out_demand.slots[i], 1, facts) and dp[i + 1][rank]
            for j in range(rank - 1, -1, -1):
                skip = slot_accepts(out_demand.slots[i], 1, facts) and dp[i + 1][j]
                take = slot_accepts(out_demand.slots[i], in_shape[j], facts) and dp[i + 1][j + 1]
                dp[i][j] = skip or take
        if dp[0][0]:
            inserted_list: list[tuple[int, ...]] = []
            _collect_expand_positions(0, 0, in_shape, out_demand.slots, dp, facts, [], inserted_list, limit)
            for ins in inserted_list:
                axis_val: Any = ins[0] if len(ins) == 1 else ins
                edits.append(_replace_fields(step, ("axis", axis_val)))
    if not edits:
        new_rank = rank + 1
        for i in range(-new_rank, new_rank):
            edits.append(_replace_fields(step, ("axis", i)))
            if len(edits) >= limit:
                break
    return edits


def _collect_expand_positions(
    i: int,
    j: int,
    in_shape: Shape,
    target_slots: Sequence[SlotDemand],
    dp: Sequence[Sequence[bool]],
    facts: Facts | None,
    inserted: list[int],
    out: list[tuple[int, ...]],
    limit: int,
) -> None:
    """Reconstruct inserted axis tuples for `expand_dims` from the DP table."""
    if len(out) >= limit:
        return
    if j == len(in_shape):
        rest = tuple(range(i, len(target_slots)))
        if all(slot_accepts(target_slots[k], 1, facts) for k in rest):
            out.append(tuple(inserted) + rest)
        return
    if i == len(target_slots):
        return
    if slot_accepts(target_slots[i], in_shape[j], facts) and dp[i + 1][j + 1]:
        _collect_expand_positions(i + 1, j + 1, in_shape, target_slots, dp, facts, inserted, out, limit)
    if slot_accepts(target_slots[i], 1, facts) and dp[i + 1][j]:
        inserted.append(i)
        _collect_expand_positions(i + 1, j, in_shape, target_slots, dp, facts, inserted, out, limit)
        inserted.pop()


def _solve_reshape(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `reshape` `newshape` directly from `out_demand` at any DAG depth."""
    if not _has_field(step, "newshape"):
        return []
    edits: list[Step] = []

    # Instantiate concrete target shapes directly from out_demand.
    for target in instantiate_targets(out_demand, in_shape, facts=facts, limit=limit):
        edits.append(_replace_fields(step, ("newshape", target)))

    # Also try replacing one open dim with -1 if the demand has an open slot.
    if out_demand.kind is PatternKind.FIXED:
        open_idx = [i for i, s in enumerate(out_demand.slots) if s.kind is not SlotKind.EXACT]
        if len(open_idx) == 1:
            idx = open_idx[0]
            spec: list[Any] = [s.dim if s.kind is SlotKind.EXACT else -1 for s in out_demand.slots]
            if all(d is not None for d in spec):
                edits.append(_replace_fields(step, ("newshape", tuple(spec))))
            if in_shape is not None and run_at(in_shape) is None:
                in_vol = prod(cast(tuple[Dim, ...], in_shape))
                others = prod(tuple(spec[i] for i in range(len(spec)) if i != idx))
                quot = exact_div(in_vol, others)
                if quot is not None:
                    exact_spec = list(spec)
                    exact_spec[idx] = quot
                    edits.append(_replace_fields(step, ("newshape", tuple(exact_spec))))

    # Standard -1 rewrites of the written newshape.
    newshape = _argument(step, "newshape")
    if isinstance(newshape, Sequence) and not isinstance(newshape, (str, bytes)):
        dims = list(newshape)
        if -1 not in dims and "-1" not in dims:
            for i in range(len(dims)):
                changed = list(dims)
                changed[i] = -1
                edits.append(_replace_fields(step, ("newshape", tuple(changed))))
    edits.append(_replace_fields(step, ("newshape", (-1,))))
    return edits


def _solve_broadcast_to(
    step: Step,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `broadcast_to` target directly from `out_demand` at any DAG depth."""
    if not _has_field(step, "target"):
        return []
    edits: list[Step] = []
    for target in instantiate_targets(out_demand, None, facts=facts, limit=limit):
        edits.append(_replace_fields(step, ("target", target)))
    return edits


def _solve_index(
    step: Step,
    in_shape: Shape | None,
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve basic `index` key edits: add/remove/move `None` and int <-> unit-slice."""
    del in_shape, out_demand, facts
    if not _has_field(step, "key"):
        return []
    key = _argument(step, "key")
    items: list[Any] = list(key) if isinstance(key, tuple) else [key]
    variants: list[object] = []
    seen: set[str] = set()

    # Toggle integer indices to length-1 slices to preserve axes.
    for i, item in enumerate(items):
        if isinstance(item, int) and not isinstance(item, bool):
            stop = None if item == -1 else item + 1
            changed = list(items)
            changed[i] = slice(item, stop)
            _append_key(variants, seen, changed[0] if len(changed) == 1 else tuple(changed))

    # Remove each existing None.
    for i, item in enumerate(items):
        if item is None:
            rest = [x for j, x in enumerate(items) if j != i]
            _append_key(variants, seen, rest[0] if len(rest) == 1 else tuple(rest))

    # Insert a None at every position.
    for pos in range(len(items) + 1):
        _append_key(variants, seen, tuple([*items[:pos], None, *items[pos:]]))

    # Move an existing None or strip all Nones.
    for i, item in enumerate(items):
        if item is not None:
            rest = [x for j, x in enumerate(items) if j != i]
            for pos in range(len(rest) + 1):
                _append_key(variants, seen, tuple([*rest[:pos], item, None, *rest[pos:]]))
                _append_key(variants, seen, tuple([*rest[:pos], None, item, *rest[pos:]]))
    _append_key(variants, seen, tuple(x for x in items if x is not None))

    return [_replace_fields(step, ("key", variant)) for variant in variants[:limit]]


def _append_key(out: list[object], seen: set[str], variant: object) -> None:
    """Append an index key variant unless its repr was already seen."""
    text = repr(variant)
    if text not in seen:
        seen.add(text)
        out.append(variant)


def _solve_join(
    step: Step,
    values: Mapping[str | int, Shape],
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `concatenate` and `stack` axis by checking off-axis compatibility."""
    del out_demand, facts
    first = _first_operand_shape(step, values)
    if first is None or run_at(first) is not None:
        return []
    rank = len(first) + (1 if step.rule == "stack" else 0)
    edits: list[Step] = []
    for axis in range(-rank, rank):
        edits.append(_replace_fields(step, ("axis", axis)))
        if len(edits) >= limit:
            break
    return edits


def _solve_exchange(step: Step) -> list[Step]:
    """Exchange the two operands of a binary contraction."""
    if len(step.args) != 2:
        return []
    return [Step(step.rule, step.args[1], step.args[0], **dict(step.kwargs))]


def _solve_tensordot(
    step: Step,
    values: Mapping[str | int, Shape],
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `tensordot` operand exchange or contraction `axes`."""
    del out_demand
    edits = _solve_exchange(step)
    if len(step.args) != 2:
        return edits
    a = _shape_at(step.args[0], values)
    b = _shape_at(step.args[1], values)
    if a is None or b is None or run_at(a) is not None or run_at(b) is not None:
        return edits
    max_n = min(len(a), len(b))
    for count in range(max_n + 1):
        edits.append(_replace_fields(step, ("axes", count)))
        if len(edits) >= limit:
            return edits
    for i in range(len(a)):
        for j in range(len(b)):
            if equal(cast(Dim, a[i]), cast(Dim, b[j]), facts):
                edits.append(_replace_fields(step, ("axes", ([i], [j]))))
                if len(edits) >= limit:
                    return edits
    return edits


def _solve_vecdot(
    step: Step,
    values: Mapping[str | int, Shape],
    out_demand: ShapeDemand,
    facts: Facts | None,
    limit: int,
) -> list[Step]:
    """Solve `vecdot` contraction axis."""
    del out_demand, facts
    if len(step.args) < 2:
        return []
    a = _shape_at(step.args[0], values)
    b = _shape_at(step.args[1], values)
    if a is None or b is None or run_at(a) is not None or run_at(b) is not None:
        return []
    rank = max(len(a), len(b))
    edits: list[Step] = []
    for axis in range(-rank, rank):
        edits.append(_replace_fields(step, ("axis", axis)))
        if len(edits) >= limit:
            break
    return edits


def instantiate_targets(
    demand: ShapeDemand,
    source_shape: Shape | None,
    *,
    facts: Facts | None = None,
    limit: int = 16,
) -> list[Shape]:
    """Instantiate concrete candidate target shapes satisfying `demand`."""
    if demand.is_bot() or demand.kind is PatternKind.TOP:
        if demand.numel is not None:
            return [(demand.numel,)]
        return []

    if demand.kind is PatternKind.FIXED:
        choices: list[list[Dim]] = []
        for idx, slot in enumerate(demand.slots):
            opts = _slot_options(slot, source_shape, idx, len(demand.slots), facts)
            if not opts:
                return []
            choices.append(opts)
        out: list[Shape] = []
        for combo in itertools.product(*choices):
            cand = tuple(combo)
            if demand.numel is not None and unequal(prod(cand), demand.numel, facts):
                continue
            if cand not in out:
                out.append(cand)
            if len(out) >= limit:
                break
        return out

    # SUFFIX demand: align against source_shape if available.
    k = len(demand.slots)
    if source_shape is None or run_at(source_shape) is not None:
        if all(s.kind is SlotKind.EXACT and s.dim is not None for s in demand.slots):
            return [tuple(s.dim for s in demand.slots if s.dim is not None)]
        return []

    r = len(source_shape)
    rank = max(r, k)
    choices = []
    for pos in range(rank):
        si = pos - (rank - r)
        di = pos - (rank - k)
        src_d = cast(Dim, source_shape[si]) if si >= 0 else None
        if di >= 0:
            slot = demand.slots[di]
            if slot.kind is SlotKind.EXACT and slot.dim is not None:
                choices.append([slot.dim])
            elif slot.kind is SlotKind.BCAST and slot.dim is not None:
                opts = [slot.dim]
                if src_d is not None and equal(src_d, 1, facts):
                    opts = [1, slot.dim]
                choices.append(opts)
            elif src_d is not None:
                choices.append([src_d])
            else:
                choices.append([1])
        else:
            choices.append([src_d if src_d is not None else 1])

    out = []
    for combo in itertools.product(*choices):
        cand = tuple(combo)
        if cand not in out:
            out.append(cand)
        if len(out) >= limit:
            break

    # Also offer direct permutations of source_shape that satisfy the suffix demand.
    if r <= 6:
        for i in range(r):
            for j in range(i + 1, r):
                swapped = list(source_shape)
                swapped[i], swapped[j] = swapped[j], swapped[i]
                cand_swap = cast(Shape, tuple(swapped))
                if demand_accepts(demand, cand_swap, facts) and cand_swap not in out:
                    out.append(cand_swap)
                    if len(out) >= limit:
                        return out
    return out


def _slot_options(
    slot: SlotDemand,
    source_shape: Shape | None,
    idx: int,
    target_rank: int,
    facts: Facts | None,
) -> list[Dim]:
    """Return candidate concrete dimensions for one slot in `FIXED` instantiation."""
    if slot.kind is SlotKind.EXACT and slot.dim is not None:
        return [slot.dim]
    if slot.kind is SlotKind.BCAST and slot.dim is not None:
        if source_shape is not None and run_at(source_shape) is None and idx < len(source_shape):
            d = cast(Dim, source_shape[idx])
            if equal(d, 1, facts):
                return [1, slot.dim]
        return [slot.dim, 1]
    if source_shape is not None and run_at(source_shape) is None:
        # Try matching position from front or back if rank matches.
        if len(source_shape) == target_rank:
            return [cast(Dim, source_shape[idx])]
        back = target_rank - idx
        if back <= len(source_shape):
            return [cast(Dim, source_shape[-back])]
    return []


def _unique_steps(steps: Sequence[Step]) -> list[Step]:
    """Deduplicate steps preserving first occurrence order."""
    out: list[Step] = []
    seen: set[tuple[str, str, str]] = set()
    for step in steps:
        key = (step.rule, repr(step.args), repr(sorted(step.kwargs.items())))
        if key not in seen:
            seen.add(key)
            out.append(step)
    return out


_FIELD_ORDER: dict[str, tuple[str, ...]] = {
    "reduce": ("shape", "axis", "keepdims"),
    "reduce_shape": ("name", "shape", "axis", "keepdims"),
    "arg_reduce": ("shape", "axis", "keepdims"),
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
    "diff": ("shape", "n", "axis"),
    "cumulative": ("shape", "axis"),
    "partition": ("shape", "kth", "axis"),
    "argpartition": ("shape", "kth", "axis"),
    "pad": ("shape", "pad_width"),
    "tile": ("shape", "reps"),
    "repeat": ("shape", "repeats", "axis"),
    "tensordot": ("a", "b", "axes"),
    "vecdot": ("a", "b", "axis"),
}
