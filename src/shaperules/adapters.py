"""Strided layout morphism algebra: synthesize proven view pipelines between shapes.

An adapter sits between a producer tensor (with shape and strided `Layout`) and
a consumer expecting another shape. `synthesize_adapter` factors the
coordinate-preserving map into three canonical phases over strided row-major
(C-order) memory layouts:

1. drop size-1 axes and split source modes into common `PolyForm` atoms;
2. permute the atomic modes using the coalescence digraph to keep contiguous
   merges zero-copy;
3. merge atomic groups into target axes and insert target size-1 axes.

Every candidate is checked forward through the active shape rules and
`shaperules.layout` (and `sr.requires(..., no_copy=True)` where a `reshape` is
in doubt). Emitted `AdapterStep`s use `shaperules`'s library-neutral canonical
operation names rather than any single runtime's syntax.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from operator import itemgetter
from typing import Any, TypeAlias, cast

from . import forms
from . import layout as _layout
from ._gate import gated
from .axes import expand_dims, moveaxis, squeeze, swapaxes, transpose
from .cases import FALSE, TRUE, Condition
from .chains import Chain, Ref, Step, requires
from .dims import (
    AnyDim,
    Dim,
    Shape,
    ShapeLike,
    Sizes,
    as_shape,
    at_least,
    equal,
    fmt_shape,
    mul,
    normalize,
    prod,
    run_at,
)
from .facts import Facts, _given
from .forms import PolyForm
from .layout import Layout, Reshaped, Stride
from .outcome import Known, Outcome, Unknown
from .reshaping import reshape

_MAX_REFINEMENTS = 256
"""Maximum number of multiplicative transport plans explored for one shape pair."""

_MAX_CHUNK_ORDERS = 16
"""Maximum number of chunk orderings tried for one split source mode."""

StepKey: TypeAlias = tuple["AdapterOp", tuple[Any, ...]]
"""Identity of one adapter step for deduplication."""

Pipeline: TypeAlias = tuple["AdapterStep", ...]
"""Sequence of canonical adapter steps; empty for the identity."""

PipelineKey: TypeAlias = tuple[StepKey, ...]
"""Identity of one pipeline for deduplication."""

CandidateEntry: TypeAlias = tuple[bool, int, Pipeline]
"""Candidate pipeline tagged with `(is_opaque, semantic_class, steps)`."""

AdapterOrder: TypeAlias = tuple[bool, int, int, int, int, int, tuple[tuple[str, str], ...]]
"""Deterministic sort key: opaque, view class, semantic tier, length, reshapes, perm cost, steps."""

Atom: TypeAlias = tuple[Dim, Stride]
"""One refined mode `(size, stride)`."""

Chunk: TypeAlias = tuple[int, int, Dim, Stride]
"""One split chunk `(source_index, target_index, size, induced_stride)`."""

TransportPlan: TypeAlias = tuple[tuple[tuple[Dim, ...], ...], ...]
"""Matrix `plan[i][j]` of atomic factors moving from source mode `i` to target axis `j`."""

FactoredMode: TypeAlias = tuple[int, Counter[PolyForm]]
"""Uniform content-primitive factorization `(integer_content, symbolic_factor_counts)`."""


class AdapterOp(StrEnum):
    """Canonical view operations an adapter step can call.

    Each member matches the corresponding `shaperules` shape rule name and
    `Chain` step rule name.
    """

    TRANSPOSE = "transpose"
    """Permute axes by an explicit axes tuple."""

    SWAPAXES = "swapaxes"
    """Exchange two axes."""

    MOVEAXIS = "moveaxis"
    """Move one axis to a new position."""

    SQUEEZE = "squeeze"
    """Remove axes proven to have size 1."""

    EXPAND_DIMS = "expand_dims"
    """Insert axes of size 1."""

    RESHAPE = "reshape"
    """Split or merge axes into a new shape."""


@dataclass(frozen=True, slots=True, init=False)
class AdapterStep:
    """One library-neutral view operation in an adapter pipeline.

    Attributes:
        op: The canonical view operation, stored as an `AdapterOp`.
        args: Arguments after the implicit operand shape.
    """

    op: AdapterOp
    args: tuple[Any, ...] = ()

    def __init__(self, op: AdapterOp | str, args: Sequence[Any] = ()) -> None:
        """Normalize `op` to an `AdapterOp` and `args` to a tuple.

        Raises:
            ValueError: When `op` is not one of the six adapter operations.
        """
        try:
            normalized = AdapterOp(op)
        except ValueError as error:
            allowed = ", ".join(member.value for member in AdapterOp)
            raise ValueError(f"AdapterStep op must be one of {allowed}, not {op!r}") from error
        object.__setattr__(self, "op", normalized)
        object.__setattr__(self, "args", tuple(args))

    def to_step(self, operand: Ref) -> Step:
        """Convert this step into a `shaperules.chains.Step` consuming `operand`."""
        return Step(self.op.value, operand, *self.args)

    def __str__(self) -> str:
        """Format this step in library-neutral syntax."""
        if not self.args:
            return f"{self.op.value}()"
        shown = ", ".join(_show_arg(arg) for arg in self.args)
        return f"{self.op.value}({shown})"


@dataclass(frozen=True, slots=True)
class Adapter:
    """A proven pipeline of canonical view operations and its buffer behavior.

    Attributes:
        steps: The steps in execution order; empty for the identity.
        result: The target shape, proven equal to the final output under `facts`.
        view: `Known(True)` when every step keeps the buffer for every admissible
            assignment, `Known(False)` when a `reshape` is proven to copy, and
            `Unknown` when the answer depends on sizes (with `guard` saying when
            the pipeline stays a view).
        guard: The `Condition` under which the pipeline runs without copying:
            `TRUE` for proven views, `FALSE` for proven copies, and the exact
            guard for `Unknown` views.
    """

    steps: Pipeline
    result: Shape
    view: Outcome[bool]
    guard: Condition = field(default=TRUE)

    @property
    def zero_copy(self) -> bool | None:
        """Return `True` for `Known(True)`, `False` for `Known(False)`, else `None`."""
        return self.view.value if isinstance(self.view, Known) else None

    def __str__(self) -> str:
        """Format the pipeline as semicolon-separated steps, or `identity`."""
        return "; ".join(str(step) for step in self.steps) or "identity"


@gated
def synthesize_adapter(
    source: ShapeLike | str,
    expect: ShapeLike | str,
    *,
    facts: Facts | None = None,
    layout: Layout | None = None,
    zero_copy: bool = False,
    max_candidates: int = 64,
) -> tuple[Adapter, ...]:
    """Synthesize the shortest proven view pipelines from `source` to `expect`.

    Models strided row-major (C-order) memory layouts using a three-phase
    factorization (drop units and split, permute using the coalescence digraph,
    merge and insert units) over a uniform content-primitive `PolyForm`
    factorization. Emits a flat opaque `reshape(expect)` fallback only when no
    semantic axis-preserving or block-coalesced pipeline exists.

    Args:
        source: Producer shape without a run of axes.
        expect: Target consumer shape without a run of axes.
        facts: Facts restricting admissible dimension assignments, or None.
        layout: Producer buffer `Layout`. None assumes C order.
        zero_copy: When True, drop pipelines proven to copy.
        max_candidates: Maximum number of ranked adapters returned.

    Returns:
        Proven adapters ordered by: non-opaque before opaque, `Known(True)`
        before `Unknown` before `Known(False)`, semantic tier (uncoalesced
        before block-coalesced before opaque), fewer steps, fewer reshapes,
        and canonical step text.

    Raises:
        TypeError: When `facts` is not a `Facts` or None, or `layout` is not a
            `Layout` or None.
        ValueError: When `max_candidates < 1`, either shape contains a run of
            axes, or `layout.shape` does not match `source`.

    Example:
        >>> import shaperules as sr
        >>> found = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))
        >>> str(found[0])
        'reshape((B, T, H, D)); swapaxes(1, 2)'
        >>> found[0].zero_copy
        True
    """
    return _synthesize_adapter_bound(
        None,
        source,
        expect,
        facts=facts,
        layout=layout,
        zero_copy=zero_copy,
        max_candidates=max_candidates,
    )


def _synthesize_adapter_bound(
    dialect: Any | None,
    source: ShapeLike | str,
    expect: ShapeLike | str,
    *,
    facts: Facts | None = None,
    layout: Layout | None = None,
    zero_copy: bool = False,
    max_candidates: int = 64,
) -> tuple[Adapter, ...]:
    """Run `synthesize_adapter` verifying shapes through `dialect` when provided."""
    if facts is not None and not isinstance(facts, Facts):
        raise TypeError(f"facts must be a Facts object, not {facts!r}")
    if layout is not None and not isinstance(layout, Layout):
        raise TypeError(f"layout must be a Layout object or None, not {layout!r}")
    if isinstance(max_candidates, bool) or type(max_candidates) is not int or max_candidates < 1:
        raise ValueError(f"max_candidates must be a positive int, not {max_candidates!r}")

    raw_source = as_shape(source)
    raw_target = as_shape(expect)
    if run_at(raw_source) is not None or run_at(raw_target) is not None:
        raise ValueError("synthesize_adapter does not support a run of axes")
    source_shape = cast(Sizes, raw_source)
    target = cast(Sizes, raw_target)
    if layout is not None and layout.shape != source_shape:
        raise ValueError(f"layout has shape {fmt_shape(layout.shape)}, expected {fmt_shape(source_shape)}")
    initial_layout = _layout.c_order(source_shape) if layout is None else layout

    entries: list[CandidateEntry] = []
    seen: set[PipelineKey] = set()

    if _shapes_equal(source_shape, target, facts):
        _add_entry(entries, seen, False, 0, ())

    tier1_entries = _tier1_candidates(source_shape, target, initial_layout, facts)
    for is_opaque, semantic_class, pipeline in tier1_entries:
        _add_entry(entries, seen, is_opaque, semantic_class, pipeline)

    # Prove Tier 1 candidates first so Tier 2 opaque flat reshape is only used
    # when no semantic axis-preserving or block-coalesced pipeline succeeds.
    proven: list[tuple[AdapterOrder, Adapter]] = []
    tier1_shape_valid = False
    for is_opaque, semantic_class, pipeline in entries:
        adapter = _prove(pipeline, source_shape, target, initial_layout, facts, dialect)
        if adapter is None:
            continue
        tier1_shape_valid = True
        if zero_copy and isinstance(adapter.view, Known) and adapter.view.value is False:
            continue
        proven.append((_adapter_order(adapter, is_opaque, semantic_class), adapter))

    if not proven and not tier1_shape_valid:
        fallback: Pipeline = (AdapterStep(AdapterOp.RESHAPE, (target,)),)
        adapter = _prove(fallback, source_shape, target, initial_layout, facts, dialect)
        if adapter is not None and not (zero_copy and isinstance(adapter.view, Known) and adapter.view.value is False):
            proven.append((_adapter_order(adapter, True, 2), adapter))

    proven.sort(key=itemgetter(0))
    return tuple(adapter for _, adapter in proven[:max_candidates])


def _add_entry(
    entries: list[CandidateEntry],
    seen: set[PipelineKey],
    is_opaque: bool,
    semantic_class: int,
    steps: Pipeline,
) -> None:
    """Append a candidate pipeline if its canonical step sequence is new."""
    key: PipelineKey = tuple((step.op, step.args) for step in steps)
    if key not in seen:
        seen.add(key)
        entries.append((is_opaque, semantic_class, steps))


def _adapter_order(adapter: Adapter, is_opaque: bool, semantic_class: int) -> AdapterOrder:
    """Compute the deterministic sort key for a proven adapter."""
    if isinstance(adapter.view, Known):
        view_rank = 0 if adapter.view.value else 2
    else:
        view_rank = 1
    reshapes = sum(1 for step in adapter.steps if step.op is AdapterOp.RESHAPE)
    perm_costs = {AdapterOp.SWAPAXES: 1, AdapterOp.MOVEAXIS: 2, AdapterOp.TRANSPOSE: 3}
    perm_cost = sum(perm_costs.get(step.op, 0) for step in adapter.steps)
    canonical = tuple((step.op.value, repr(step.args)) for step in adapter.steps)
    return (is_opaque, view_rank, semantic_class, len(adapter.steps), reshapes, perm_cost, canonical)


def _tier1_candidates(
    source: Sizes,
    target: Sizes,
    initial_layout: Layout,
    facts: Facts | None,
) -> list[CandidateEntry]:
    """Generate Tier 1a (uncoalesced) and Tier 1b (constant-coalesced) pipelines."""
    out: list[CandidateEntry] = []
    if not source:
        if target and all(equal(d, 1, facts) for d in target):
            holes = tuple(range(len(target)))
            axis: Any = holes[0] if len(holes) == 1 else holes
            out.append((False, 0, (AdapterStep(AdapterOp.EXPAND_DIMS, (axis,)),)))
        return out

    # Strip axes proven equal to 1.
    src_kept_idx = [i for i, d in enumerate(source) if not equal(d, 1, facts)]
    dropped_idx = [i for i, d in enumerate(source) if equal(d, 1, facts)]
    tgt_kept_idx = [j for j, d in enumerate(target) if not equal(d, 1, facts)]

    src_modes: list[Atom] = [(source[i], initial_layout.strides[i]) for i in src_kept_idx]
    tgt_dims: list[Dim] = [target[j] for j in tgt_kept_idx]

    if not src_modes or not tgt_dims:
        if not src_modes and not tgt_dims:
            steps: list[AdapterStep] = []
            if dropped_idx:
                sq_axis: Any = dropped_idx[0] if len(dropped_idx) == 1 else tuple(dropped_idx)
                steps.append(AdapterStep(AdapterOp.SQUEEZE, (sq_axis,)))
            if target:
                ex_axis: Any = 0 if len(target) == 1 else tuple(range(len(target)))
                steps.append(AdapterStep(AdapterOp.EXPAND_DIMS, (ex_axis,)))
            if steps:
                out.append((False, 0, tuple(steps)))
        return out

    # Sub-tier 1a: uncoalesced source modes.
    for pipeline in _refine_and_lower(source, target, src_modes, tgt_dims, dropped_idx, tgt_kept_idx, facts, False):
        out.append((False, 0, pipeline))

    # Sub-tier 1b: coalesce adjacent contiguous constant modes (e.g. (4, 3) -> 12),
    # without collapsing the entire tensor into a single opaque flat mode.
    const_coal_modes, const_changed = _coalesce_constant_blocks(src_modes, facts)
    if const_changed and len(const_coal_modes) > 1:
        tier = 0 if any(type(size) is not int for size, _ in src_modes) else 1
        for pipeline in _refine_and_lower(
            source, target, const_coal_modes, tgt_dims, dropped_idx, tgt_kept_idx, facts, True
        ):
            out.append((False, tier, pipeline))

    # Sub-tier 1b (general): coalesce adjacent contiguous modes only when 1a found nothing.
    if not out:
        coal_modes, coal_changed = _coalesce_blocks(src_modes, facts)
        if coal_changed and len(coal_modes) > 1 and coal_modes != const_coal_modes:
            for pipeline in _refine_and_lower(
                source, target, coal_modes, tgt_dims, dropped_idx, tgt_kept_idx, facts, True
            ):
                out.append((False, 1, pipeline))

    return out


def _coalesce_constant_blocks(modes: Sequence[Atom], facts: Facts | None) -> tuple[list[Atom], bool]:
    """Coalesce adjacent contiguous modes that are both literal integers."""
    out: list[Atom] = []
    changed = False
    for size, stride in modes:
        if (
            out
            and type(out[-1][0]) is int
            and type(size) is int
            and equal(out[-1][1], mul(size, stride), facts)
        ):
            out[-1] = (out[-1][0] * size, stride)
            changed = True
        else:
            out.append((size, stride))
    return out, changed


def _coalesce_blocks(modes: Sequence[Atom], facts: Facts | None) -> tuple[list[Atom], bool]:
    """Compute the full block-coalesced normal form of non-unit modes."""
    out: list[Atom] = []
    changed = False
    for size, stride in modes:
        if out and equal(out[-1][1], mul(size, stride), facts):
            out[-1] = (mul(out[-1][0], size), stride)
            changed = True
        else:
            out.append((size, stride))
    return out, changed


def _refine_and_lower(
    source: Sizes,
    target: Sizes,
    src_modes: Sequence[Atom],
    tgt_dims: Sequence[Dim],
    dropped_idx: Sequence[int],
    tgt_kept_idx: Sequence[int],
    facts: Facts | None,
    coalesced_phase1: bool,
) -> list[Pipeline]:
    """Compute multiplicative transport plans and lower them to canonical pipelines."""
    src_dims = tuple(mode[0] for mode in src_modes)
    plans = _transport_plans(src_dims, tuple(tgt_dims), facts)
    pipelines: list[Pipeline] = []
    for plan in plans:
        pipelines.extend(
            _lower_plan(source, target, src_modes, plan, dropped_idx, tgt_kept_idx, facts, coalesced_phase1)
        )
    return pipelines


def _to_poly(value: Dim) -> PolyForm | None:
    """Convert a non-ANY dimension into its `PolyForm`, or None for `ANY`."""
    if isinstance(value, AnyDim):
        return None
    if isinstance(value, int):
        return forms.const(value)
    return value


def _factor_poly(poly: PolyForm) -> tuple[int, Counter[PolyForm], PolyForm]:
    """Apply uniform content-primitive factorization `p = c * prod(x_k^e_k) * prim`."""
    if not poly.terms:
        return 0, Counter(), forms.const(1)
    content = math.gcd(*(abs(coeff) for _, coeff in poly.terms))
    common_atoms: Counter[Any] | None = None
    for mono, _ in poly.terms:
        counts = Counter(mono)
        common_atoms = counts if common_atoms is None else (common_atoms & counts)
    sym_factors: Counter[PolyForm] = Counter()
    mono_atoms: list[Any] = []
    if common_atoms:
        for atom, power in common_atoms.items():
            sym_factors[forms.atom(atom)] += power
            mono_atoms.extend([atom] * power)
    divisor_mono = tuple(sorted(mono_atoms, key=forms._atom_key))
    divisor = forms.mul(forms.const(content), PolyForm(((divisor_mono, 1),)))
    prim = forms.exact_div(poly, divisor)
    if prim is None:
        return content, Counter(), poly
    return content, sym_factors, prim


def _refine_primitives(
    factors_list: Sequence[Counter[PolyForm]],
) -> tuple[list[Counter[PolyForm]], bool]:
    """Refine distinct primitive polynomial factors by pairwise exact division."""
    all_prims = {
        p for counter in factors_list for p in counter if len(p.terms) > 1
    }
    if len(all_prims) <= 1:
        return [Counter(c) for c in factors_list], True

    split_map: dict[PolyForm, Counter[PolyForm]] = {}
    changed = True
    while changed:
        changed = False
        ordered = sorted(all_prims, key=_prim_sort_key)
        for small in ordered:
            for big in list(all_prims):
                if big == small or len(big.terms) < len(small.terms):
                    continue
                quot = forms.exact_div(big, small)
                if quot is not None and quot != forms.const(1):
                    c_q, sym_q, prim_q = _factor_poly(quot)
                    if c_q == 0:
                        return [], False
                    piece = Counter(sym_q)
                    if c_q > 1:
                        piece[forms.const(c_q)] += 1
                    if prim_q != forms.const(1):
                        piece[prim_q] += 1
                        if len(prim_q.terms) > 1 and prim_q not in all_prims:
                            all_prims.add(prim_q)
                            changed = True
                    piece[small] += 1
                    split_map[big] = piece
                    all_prims.discard(big)
                    changed = True

    out: list[Counter[PolyForm]] = []
    for counter in factors_list:
        refined: Counter[PolyForm] = Counter()
        for factor, mult in counter.items():
            expanded = _expand_factor(factor, split_map)
            for atom, count in expanded.items():
                refined[atom] += count * mult
        out.append(refined)
    return out, True


def _expand_factor(factor: PolyForm, split_map: Mapping[PolyForm, Counter[PolyForm]]) -> Counter[PolyForm]:
    """Recursively expand a factor through `split_map`."""
    if factor not in split_map:
        return Counter({factor: 1})
    out: Counter[PolyForm] = Counter()
    for part, mult in split_map[factor].items():
        for leaf, leaf_mult in _expand_factor(part, split_map).items():
            out[leaf] += mult * leaf_mult
    return out


def _prime_factors(value: int) -> Counter[int]:
    """Return the prime factorization of a positive integer."""
    out: Counter[int] = Counter()
    n = value
    d = 2
    while d * d <= n:
        while n % d == 0:
            out[d] += 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        out[n] += 1
    return out


def _transport_plans(
    src_dims: tuple[Dim, ...],
    tgt_dims: tuple[Dim, ...],
    facts: Facts | None,
) -> list[TransportPlan]:
    """Find multiplicative transport plans assigning source factors to target axes."""
    src_norm = tuple(facts.simplify(d) if facts is not None else d for d in src_dims)
    tgt_norm = tuple(facts.simplify(d) if facts is not None else d for d in tgt_dims)

    src_polys = [_to_poly(d) for d in src_norm]
    tgt_polys = [_to_poly(d) for d in tgt_norm]
    if any(p is None for p in src_polys) or any(p is None for p in tgt_polys):
        return []

    src_raw: list[FactoredMode] = []
    tgt_raw: list[FactoredMode] = []
    for poly in src_polys:
        assert poly is not None
        c, syms, prim = _factor_poly(poly)
        if c == 0:
            return []
        if prim != forms.const(1):
            syms[prim] += 1
        src_raw.append((c, syms))
    for poly in tgt_polys:
        assert poly is not None
        c, syms, prim = _factor_poly(poly)
        if c == 0:
            return []
        if prim != forms.const(1):
            syms[prim] += 1
        tgt_raw.append((c, syms))

    # Cross-axis primitive division refinement (handles (n*n - 1) vs (n - 1, n + 1)).
    combined, ok = _refine_primitives([item[1] for item in src_raw] + [item[1] for item in tgt_raw])
    if not ok:
        return []
    n_src = len(src_raw)
    n_tgt = len(tgt_raw)
    src_syms: list[Counter[PolyForm]] = []
    tgt_syms: list[Counter[PolyForm]] = []
    src_ints: list[int] = [item[0] for item in src_raw]
    tgt_ints: list[int] = [item[0] for item in tgt_raw]

    for i in range(n_src):
        counter: Counter[PolyForm] = Counter()
        for atom, mult in combined[i].items():
            const_val = forms.as_constant(atom)
            if const_val is not None:
                src_ints[i] *= const_val**mult
            else:
                counter[atom] += mult
        src_syms.append(counter)
    for j in range(n_tgt):
        counter = Counter()
        for atom, mult in combined[n_src + j].items():
            const_val = forms.as_constant(atom)
            if const_val is not None:
                tgt_ints[j] *= const_val**mult
            else:
                counter[atom] += mult
        tgt_syms.append(counter)

    # Check total symbolic multiset equality and total integer content equality.
    total_src_sym: Counter[PolyForm] = Counter()
    total_tgt_sym: Counter[PolyForm] = Counter()
    for sym_c in src_syms:
        total_src_sym += sym_c
    for sym_c in tgt_syms:
        total_tgt_sym += sym_c
    if total_src_sym != total_tgt_sym:
        return []
    if math.prod(src_ints) != math.prod(tgt_ints):
        return []

    # Keep integer contents unsplit when their multisets (>1) already match 1-to-1.
    src_int_multi = Counter(v for v in src_ints if v > 1)
    tgt_int_multi = Counter(v for v in tgt_ints if v > 1)
    src_atoms: list[Counter[Dim]] = []
    tgt_atoms: list[Counter[Dim]] = []
    if src_int_multi == tgt_int_multi:
        for i in range(n_src):
            merged: Counter[Dim] = Counter({normalize(p): m for p, m in src_syms[i].items()})
            if src_ints[i] > 1:
                merged[src_ints[i]] += 1
            src_atoms.append(merged)
        for j in range(n_tgt):
            merged = Counter({normalize(p): m for p, m in tgt_syms[j].items()})
            if tgt_ints[j] > 1:
                merged[tgt_ints[j]] += 1
            tgt_atoms.append(merged)
    else:
        for i in range(n_src):
            merged = Counter({normalize(p): m for p, m in src_syms[i].items()})
            if src_ints[i] > 1:
                for prime, exp in _prime_factors(src_ints[i]).items():
                    merged[prime] += exp
            src_atoms.append(merged)
        for j in range(n_tgt):
            merged = Counter({normalize(p): m for p, m in tgt_syms[j].items()})
            if tgt_ints[j] > 1:
                for prime, exp in _prime_factors(tgt_ints[j]).items():
                    merged[prime] += exp
            tgt_atoms.append(merged)

    # Order distinct atomic symbols deterministically and solve per-atom transport.
    all_atoms = sorted({a for c in src_atoms for a in c}, key=_dim_sort_key)
    per_atom_solutions: list[list[list[tuple[int, int, int]]]] = []
    for sym_atom in all_atoms:
        supply = [src_atoms[i].get(sym_atom, 0) for i in range(n_src)]
        demand = [tgt_atoms[j].get(sym_atom, 0) for j in range(n_tgt)]
        sols: list[list[tuple[int, int, int]]] = []
        _solve_atom_transport(supply, demand, 0, [], sols, _MAX_REFINEMENTS)
        if not sols:
            return []
        per_atom_solutions.append(sols)

    plans: list[TransportPlan] = []
    for combo in itertools.product(*per_atom_solutions):
        matrix: list[list[list[Dim]]] = [[[] for _ in range(n_tgt)] for _ in range(n_src)]
        for sym_atom, triples in zip(all_atoms, combo, strict=True):
            for i, j, count in triples:
                matrix[i][j].extend([sym_atom] * count)
        plans.append(tuple(tuple(tuple(cell) for cell in row) for row in matrix))
        if len(plans) >= _MAX_REFINEMENTS:
            break
    return plans


def _solve_atom_transport(
    supply: list[int],
    demand: list[int],
    src_idx: int,
    chosen: list[tuple[int, int, int]],
    out: list[list[tuple[int, int, int]]],
    limit: int,
) -> None:
    """Backtrack all non-negative integer matrices matching `supply` and `demand`."""
    if len(out) >= limit:
        return
    while src_idx < len(supply) and supply[src_idx] == 0:
        src_idx += 1
    if src_idx == len(supply):
        if all(d == 0 for d in demand):
            out.append(list(chosen))
        return
    need = supply[src_idx]
    active_targets = [j for j, d in enumerate(demand) if d > 0]
    _assign_supply(supply, demand, src_idx, need, active_targets, 0, chosen, out, limit)


def _assign_supply(
    supply: list[int],
    demand: list[int],
    src_idx: int,
    rem: int,
    targets: list[int],
    t_pos: int,
    chosen: list[tuple[int, int, int]],
    out: list[list[tuple[int, int, int]]],
    limit: int,
) -> None:
    """Distribute `rem` units of supply from `src_idx` across `targets`."""
    if len(out) >= limit:
        return
    if rem == 0:
        old = supply[src_idx]
        supply[src_idx] = 0
        _solve_atom_transport(supply, demand, src_idx + 1, chosen, out, limit)
        supply[src_idx] = old
        return
    if t_pos == len(targets):
        return
    j = targets[t_pos]
    max_take = min(rem, demand[j])
    # Try taking as much as possible first (prefers diagonal/identity matchings).
    for take in range(max_take, -1, -1):
        if take > 0:
            demand[j] -= take
            chosen.append((src_idx, j, take))
        _assign_supply(supply, demand, src_idx, rem - take, targets, t_pos + 1, chosen, out, limit)
        if take > 0:
            chosen.pop()
            demand[j] += take
        if len(out) >= limit:
            return


def _lower_plan(
    source: Sizes,
    target: Sizes,
    src_modes: Sequence[Atom],
    plan: TransportPlan,
    dropped_idx: Sequence[int],
    tgt_kept_idx: Sequence[int],
    facts: Facts | None,
    coalesced_phase1: bool,
) -> list[Pipeline]:
    """Build lowered canonical pipelines from one multiplicative transport plan."""
    n_src = len(src_modes)
    n_tgt = len(plan[0])

    # Coalesce multiple atoms sharing the same (source_idx, target_idx) cell into one chunk.
    src_chunks: list[list[tuple[int, Dim]]] = []
    for i in range(n_src):
        row: list[tuple[int, Dim]] = []
        for j in range(n_tgt):
            atoms = plan[i][j]
            if atoms:
                row.append((j, prod(atoms)))
        src_chunks.append(row)

    # Order outgoing chunks inside each split source mode (natural target order first).
    chunk_orders = _source_chunk_orders(src_chunks, n_tgt)
    out: list[Pipeline] = []
    for order_choice in chunk_orders:
        atom_list: list[Chunk] = []
        for i, ordered_row in enumerate(order_choice):
            stride: Stride = src_modes[i][1]
            # Compute induced strides from the last (innermost) chunk to the first.
            rev_chunks: list[Chunk] = []
            for j, size in reversed(ordered_row):
                rev_chunks.append((i, j, size, stride))
                stride = mul(stride, size)
            atom_list.extend(reversed(rev_chunks))

        # Group atoms by target axis j and order each group via the coalescence digraph.
        aligned_indices: list[int] = []
        groups: list[list[int]] = [[] for _ in range(n_tgt)]
        for idx, chunk in enumerate(atom_list):
            groups[chunk[1]].append(idx)
        for group in groups:
            aligned_indices.extend(_order_group_by_coalescence(group, atom_list, facts))

        s_atoms = tuple(chunk[2] for chunk in atom_list)
        perm = tuple(aligned_indices)
        any_split = coalesced_phase1 or any(len(row) > 1 for row in order_choice)
        any_merge = any(len(group) > 1 for group in groups)
        identity_perm = perm == tuple(range(len(atom_list)))

        out.extend(
            _emit_pipelines(
                source, target, s_atoms, perm, groups, dropped_idx, tgt_kept_idx,
                any_split=any_split, any_merge=any_merge, identity_perm=identity_perm, facts=facts,
            )
        )
    return out


def _source_chunk_orders(
    src_chunks: Sequence[Sequence[tuple[int, Dim]]],
    n_tgt: int,
) -> list[list[list[tuple[int, Dim]]]]:
    """Return candidate orderings of outgoing chunks for each source mode."""
    per_source: list[list[list[tuple[int, Dim]]]] = []
    for row in src_chunks:
        base = list(row)
        if len(base) <= 1 or len(base) > 4:
            per_source.append([base])
        else:
            variants = [base, list(reversed(base))]
            if len(base) <= 3:
                for p in itertools.permutations(base):
                    cand = list(p)
                    if cand not in variants:
                        variants.append(cand)
            per_source.append(variants[:4])
    del n_tgt
    choices: list[list[list[tuple[int, Dim]]]] = []
    for combo in itertools.product(*per_source):
        choices.append([list(row) for row in combo])
        if len(choices) >= _MAX_CHUNK_ORDERS:
            break
    return choices


def _order_group_by_coalescence(
    group: Sequence[int],
    chunks: Sequence[Chunk],
    facts: Facts | None,
) -> list[int]:
    """Order atoms in one target group along a directed Hamiltonian path if one exists."""
    if len(group) <= 1:
        return list(group)
    # Tier 1: proven edges E+ only.
    proven_adj: dict[int, list[int]] = {u: [] for u in group}
    cond_adj: dict[int, list[int]] = {u: [] for u in group}
    for u in group:
        a_u, tau_u = chunks[u][2], chunks[u][3]
        for v in group:
            if u == v:
                continue
            a_v, tau_v = chunks[v][2], chunks[v][3]
            wanted = mul(a_v, tau_v)
            if equal(tau_u, wanted, facts):
                proven_adj[u].append(v)
                cond_adj[u].append(v)
            elif not _proven_copy_edge(a_u, tau_u, a_v, wanted, facts):
                cond_adj[u].append(v)

    path = _hamiltonian_path(group, proven_adj)
    if path is not None:
        return path
    path = _hamiltonian_path(group, cond_adj)
    if path is not None:
        return path
    return list(group)


def _prim_sort_key(poly: PolyForm) -> tuple[int, str]:
    """Sort primitive polynomials by term count then canonical repr."""
    return (len(poly.terms), repr(poly))


def _proven_copy_edge(a_u: Dim, tau_u: Stride, a_v: Dim, wanted: Stride, facts: Facts | None) -> bool:
    """Return True when merging `u` before `v` provably copies on non-empty tensors."""
    if isinstance(tau_u, AnyDim) or isinstance(wanted, AnyDim):
        return False
    if at_least(a_u, 2, facts) and at_least(a_v, 2, facts):
        return _given(facts, _layout._differ, tau_u, wanted)
    return False


def _hamiltonian_path(nodes: Sequence[int], adj: Mapping[int, Sequence[int]]) -> list[int] | None:
    """Find a directed Hamiltonian path through `nodes`, stopping at the first match."""
    target_len = len(nodes)
    # Prefer starting from nodes with in-degree 0 or natural order.
    in_deg = {u: 0 for u in nodes}
    for u in nodes:
        for v in adj[u]:
            in_deg[v] += 1
    starts = [u for _, u in sorted((in_deg[u], u) for u in nodes)]
    for start in starts:
        visited = {start}
        path = [start]
        if _dfs_ham(start, target_len, adj, visited, path):
            return path
    return None


def _dfs_ham(
    current: int,
    target_len: int,
    adj: Mapping[int, Sequence[int]],
    visited: set[int],
    path: list[int],
) -> bool:
    """Depth-first search for a Hamiltonian path extending `path`."""
    if len(path) == target_len:
        return True
    for nxt in adj[current]:
        if nxt in visited:
            continue
        visited.add(nxt)
        path.append(nxt)
        if _dfs_ham(nxt, target_len, adj, visited, path):
            return True
        path.pop()
        visited.remove(nxt)
    return False


def _emit_pipelines(
    source: Sizes,
    target: Sizes,
    s_atoms: tuple[Dim, ...],
    perm: tuple[int, ...],
    groups: Sequence[Sequence[int]],
    dropped_idx: Sequence[int],
    tgt_kept_idx: Sequence[int],
    *,
    any_split: bool,
    any_merge: bool,
    identity_perm: bool,
    facts: Facts | None,
) -> list[Pipeline]:
    """Emit canonical lowered pipelines for one aligned atom permutation."""
    out: list[Pipeline] = []

    if identity_perm:
        if _shapes_equal(source, target, facts):
            out.append(())
            return out
        if not any_split and not any_merge:
            # Pure unit insert/delete without permutation.
            steps: list[AdapterStep] = []
            if dropped_idx:
                sq_axis: Any = dropped_idx[0] if len(dropped_idx) == 1 else tuple(dropped_idx)
                steps.append(AdapterStep(AdapterOp.SQUEEZE, (sq_axis,)))
            holes = tuple(j for j in range(len(target)) if j not in tgt_kept_idx)
            if holes:
                ex_axis: Any = holes[0] if len(holes) == 1 else holes
                steps.append(AdapterStep(AdapterOp.EXPAND_DIMS, (ex_axis,)))
            if steps:
                out.append(tuple(steps))
        out.append((AdapterStep(AdapterOp.RESHAPE, (target,)),))
        return out

    # Non-identity permutation: emit Phase 1 -> Phase 2 -> Phase 3.
    phase1_steps: list[AdapterStep] = []
    if any_split:
        phase1_steps.append(AdapterStep(AdapterOp.RESHAPE, (s_atoms,)))
    elif dropped_idx:
        sq_axis = dropped_idx[0] if len(dropped_idx) == 1 else tuple(dropped_idx)
        phase1_steps.append(AdapterStep(AdapterOp.SQUEEZE, (sq_axis,)))

    move = _permute_step(perm, len(s_atoms))
    phase2_steps: list[AdapterStep] = [] if move is None else [move]

    aligned_shape = tuple(s_atoms[i] for i in perm)
    phase3_steps: list[AdapterStep] = []
    if not _shapes_equal(aligned_shape, target, facts):
        if all(len(g) <= 1 for g in groups):
            holes = tuple(j for j in range(len(target)) if j not in tgt_kept_idx)
            if holes:
                ex_axis = holes[0] if len(holes) == 1 else holes
                phase3_steps.append(AdapterStep(AdapterOp.EXPAND_DIMS, (ex_axis,)))
            else:
                phase3_steps.append(AdapterStep(AdapterOp.RESHAPE, (target,)))
        else:
            phase3_steps.append(AdapterStep(AdapterOp.RESHAPE, (target,)))

    out.append(tuple(phase1_steps + phase2_steps + phase3_steps))

    # Alternative when units were dropped without splitting: fuse drop into trailing reshape.
    if dropped_idx and not any_split and phase3_steps and phase3_steps[0].op is AdapterOp.RESHAPE:
        rank = len(source)
        kept_positions = [i for i in range(rank) if i not in dropped_idx]
        mapped_order = tuple(kept_positions[p] for p in perm)
        for full_perm in (tuple(dropped_idx) + mapped_order, mapped_order + tuple(dropped_idx)):
            alt_move = _permute_step(full_perm, rank)
            alt_steps: list[AdapterStep] = [] if alt_move is None else [alt_move]
            alt_steps.append(AdapterStep(AdapterOp.RESHAPE, (target,)))
            out.append(tuple(alt_steps))

    return out


def _permute_step(perm: tuple[int, ...], rank: int) -> AdapterStep | None:
    """Return the shortest single step for `perm`, or None for the identity."""
    identity = tuple(range(rank))
    if perm == identity:
        return None
    # Check single swap (2-cycle).
    diffs = [i for i in range(rank) if perm[i] != i]
    if len(diffs) == 2 and perm[diffs[0]] == diffs[1] and perm[diffs[1]] == diffs[0]:
        return AdapterStep(AdapterOp.SWAPAXES, (diffs[0], diffs[1]))
    # Check single axis move.
    for src in range(rank):
        for dst in range(rank):
            if src != dst and _moveaxis_perm(rank, src, dst) == perm:
                return AdapterStep(AdapterOp.MOVEAXIS, (src, dst))
    return AdapterStep(AdapterOp.TRANSPOSE, (perm,))


def _moveaxis_perm(rank: int, source: int, destination: int) -> tuple[int, ...]:
    """Return the permutation tuple produced by `moveaxis(a, source, destination)`."""
    order = [i for i in range(rank) if i != source]
    order.insert(destination, source)
    return tuple(order)


def _shapes_equal(a: Shape, b: Shape, facts: Facts | None) -> bool:
    """Return True when two same-rank shapes are proven equal on every axis."""
    if len(a) != len(b):
        return False
    return all(equal(cast(Any, x), cast(Any, y), facts) for x, y in zip(a, b, strict=True))


def _prove(
    steps: Pipeline,
    source: Sizes,
    target: Sizes,
    initial_layout: Layout,
    facts: Facts | None,
    dialect: Any | None,
) -> Adapter | None:
    """Verify shape soundness (under `dialect`) and strided zero-copy status."""
    shape: Shape = source
    for step in steps:
        rule = _shape_rule(step.op, dialect)
        outcome = rule(shape, *step.args, facts=facts)
        if not isinstance(outcome, Known):
            return None
        shape = outcome.value
    if not _shapes_equal(shape, target, facts):
        return None

    if not steps:
        return Adapter((), target, Known(True), TRUE)

    if dialect is not None and dialect.name != "numpy":
        return Adapter(
            steps,
            target,
            Unknown(f"zero-copy layout proofs are supported for numpy only, not {dialect.name}", None),
            TRUE,
        )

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
    """Build a `Chain` for `steps` consuming input `"x"` with `initial_layout`."""
    chain_steps: list[Step] = []
    for index, step in enumerate(steps):
        previous: Ref = Ref("x") if index == 0 else Ref(index - 1)
        chain_steps.append(step.to_step(previous))
    return Chain({"x": source}, chain_steps, layouts={"x": initial_layout})


def _shape_rule(op: AdapterOp, dialect: Any | None) -> Callable[..., Outcome[Shape]]:
    """Return the shape rule for `op`, using `dialect` when provided."""
    if dialect is not None:
        return cast("Callable[..., Outcome[Shape]]", getattr(dialect, op.value))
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
    """Apply `op` to `current` layout via `shaperules.layout`."""
    rules: dict[AdapterOp, Callable[..., Outcome[Any]]] = {
        AdapterOp.TRANSPOSE: _layout.transpose,
        AdapterOp.SWAPAXES: _layout.swapaxes,
        AdapterOp.MOVEAXIS: _layout.moveaxis,
        AdapterOp.SQUEEZE: _layout.squeeze,
        AdapterOp.EXPAND_DIMS: _layout.expand_dims,
        AdapterOp.RESHAPE: _layout.reshape,
    }
    return rules[op](current, *args, facts=facts)


def _dim_sort_key(value: Dim) -> tuple[int, str]:
    """Return a deterministic sort key for atomic dimensions."""
    if isinstance(value, int):
        return (0, f"{value:020d}")
    return (1, fmt_shape((value,)))


def _show_arg(arg: Any) -> str:
    """Format one argument for `AdapterStep.__str__`."""
    if (
        isinstance(arg, tuple)
        and (
            not arg
            or all(isinstance(dim, int) or hasattr(dim, "terms") or isinstance(dim, AnyDim) for dim in arg)
        )
    ):
        return fmt_shape(arg)
    return repr(arg)
