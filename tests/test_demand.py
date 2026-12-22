"""Property tests for `shaperules._demand`: lattice laws and Galois soundness."""
from __future__ import annotations

import os
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known
from shaperules._demand import (
    BOT_DEMAND,
    BOT_SLOT,
    TOP_DEMAND,
    TOP_SLOT,
    ShapeDemand,
    SlotDemand,
    at_least_slot,
    backward_demands,
    bcast_slot,
    demand_accepts,
    demand_from_shape,
    exact_slot,
    fixed_demand,
    meet_demand,
    meet_slot,
    numel_demand,
    suffix_demand,
)
from shaperules.chains import _SHAPE_RULES, Ref, Step

EXAMPLES = settings(max_examples=max(20, int(os.environ.get("SHAPERULES_EXAMPLES", "100"))), deadline=None)

_DIMS = st.sampled_from([sr.dim(1), sr.dim(2), sr.dim(3), sr.dim("n"), sr.dim("m"), sr.dim("n*m")])
_CONC_SHAPES = st.lists(st.integers(min_value=1, max_value=4), min_size=1, max_size=4).map(tuple)


@st.composite
def _slot_strategy(draw: st.DrawFn) -> SlotDemand:
    kind = draw(st.sampled_from(["top", "bot", "at_least", "bcast", "exact"]))
    if kind == "top":
        return TOP_SLOT
    if kind == "bot":
        return BOT_SLOT
    if kind == "at_least":
        return at_least_slot(draw(st.integers(min_value=1, max_value=4)))
    d = draw(_DIMS)
    if kind == "bcast":
        return bcast_slot(d)
    return exact_slot(d)


@st.composite
def _demand_strategy(draw: st.DrawFn) -> ShapeDemand:
    kind = draw(st.sampled_from(["top", "bot", "fixed", "suffix", "numel"]))
    if kind == "top":
        return TOP_DEMAND
    if kind == "bot":
        return BOT_DEMAND
    if kind == "numel":
        return numel_demand(draw(st.sampled_from([sr.dim(2), sr.dim(4), sr.dim(6), sr.dim("n*m")])))
    slots = draw(st.lists(_slot_strategy(), min_size=0, max_size=3))
    if kind == "fixed":
        return fixed_demand(slots)
    return suffix_demand(slots)


@EXAMPLES
@given(_slot_strategy(), _slot_strategy())
def test_slot_meet_commutative_and_idempotent(a: SlotDemand, b: SlotDemand) -> None:
    assert meet_slot(a, b) == meet_slot(b, a)
    assert meet_slot(a, a) == a
    assert meet_slot(a, TOP_SLOT) == a
    assert meet_slot(a, BOT_SLOT) == BOT_SLOT


@EXAMPLES
@given(_demand_strategy(), _demand_strategy())
def test_demand_meet_commutative_and_idempotent(a: ShapeDemand, b: ShapeDemand) -> None:
    assert meet_demand(a, b) == meet_demand(b, a)
    assert meet_demand(a, a) == a
    assert meet_demand(a, TOP_DEMAND) == a
    assert meet_demand(a, BOT_DEMAND) == BOT_DEMAND


def test_cross_tightening_fixed_and_numel() -> None:
    d_fixed = fixed_demand((exact_slot(sr.dim("B")), TOP_SLOT))
    d_vol = numel_demand(sr.dim("B*D"))
    # Without B >= 1, B could be 0 so the open axis cannot safely tighten to D.
    assert meet_demand(d_fixed, d_vol).slots[1] == TOP_SLOT
    # With B >= 1, cross-tightening narrows the open axis to Exact(D).
    facts = sr.Facts().at_least("B", 1)
    met = meet_demand(d_fixed, d_vol, facts=facts)
    assert met == fixed_demand((exact_slot(sr.dim("B")), exact_slot(sr.dim("D"))), numel=sr.dim("B*D"), facts=facts)
    # Contradictory volume collapses to BOT.
    assert meet_demand(fixed_demand((exact_slot(2), exact_slot(3))), numel_demand(5)).is_bot()


def test_fixed_and_suffix_right_alignment() -> None:
    f = fixed_demand((exact_slot(sr.dim("B")), TOP_SLOT))
    s = suffix_demand((bcast_slot(sr.dim("T")),))
    met = meet_demand(f, s)
    assert met == fixed_demand((exact_slot(sr.dim("B")), bcast_slot(sr.dim("T"))))
    # Missing leading axis acts as 1; incompatible Exact(2) collapses to BOT.
    assert meet_demand(fixed_demand((exact_slot(3),)), suffix_demand((exact_slot(2), exact_slot(3)))).is_bot()


def _check_galois(step: Step, env: dict[str | int, sr.Shape], out_demand: ShapeDemand) -> None:
    """Assert forward Known(R) in out_demand implies every operand is accepted by backward_demands."""
    rule = _SHAPE_RULES[step.rule]
    from shaperules.chains import _resolve

    args = tuple(_resolve(a, env) for a in step.args)
    kwargs = {k: _resolve(v, env) for k, v in step.kwargs.items()}
    outcome = rule(*args, **kwargs)
    if not isinstance(outcome, Known):
        return
    if not demand_accepts(out_demand, outcome.value):
        return
    for _, ref, in_demand in backward_demands(step, out_demand, env):
        actual_in = env[ref.to]
        assert demand_accepts(in_demand, actual_in), (
            f"Galois violation on {step}: out={outcome.value} in {out_demand}, "
            f"but operand {ref.to}={actual_in} rejected by {in_demand}"
        )


@EXAMPLES
@given(_CONC_SHAPES, _CONC_SHAPES, _demand_strategy())
# outer backward demand must only emit numel_demand for SlotKind.EXACT slots, not BCAST (#277).
@example((1,), (1,), fixed_demand((TOP_SLOT, bcast_slot(2))))
def test_galois_soundness_broadcast_and_matmul(
    a: tuple[int, ...],
    b: tuple[int, ...],
    d_out: ShapeDemand,
) -> None:
    env: dict[str | int, sr.Shape] = {"a": a, "b": b}
    _check_galois(Step("broadcast", Ref("a"), Ref("b")), env, d_out)
    _check_galois(Step("matmul", Ref("a"), Ref("b")), env, d_out)
    _check_galois(Step("inner", Ref("a"), Ref("b")), env, d_out)
    _check_galois(Step("dot", Ref("a"), Ref("b")), env, d_out)
    _check_galois(Step("outer", Ref("a"), Ref("b")), env, d_out)


@EXAMPLES
@given(_CONC_SHAPES, st.data(), _demand_strategy())
def test_galois_soundness_axis_and_reshape_ops(
    shape: tuple[int, ...],
    data: st.DataObject,
    d_out: ShapeDemand,
) -> None:
    env: dict[str | int, sr.Shape] = {"x": shape}
    rank = len(shape)
    axis = data.draw(st.integers(min_value=0, max_value=rank - 1))
    keepdims = data.draw(st.booleans())
    _check_galois(Step("reduce", Ref("x"), axis=axis, keepdims=keepdims), env, d_out)
    _check_galois(Step("squeeze", Ref("x"), axis=axis), env, d_out)
    _check_galois(Step("expand_dims", Ref("x"), axis=axis), env, d_out)
    _check_galois(Step("diff", Ref("x"), 1, axis=axis), env, d_out)
    _check_galois(Step("pad", Ref("x"), 1), env, d_out)
    _check_galois(Step("tile", Ref("x"), 2), env, d_out)
    _check_galois(Step("repeat", Ref("x"), 2, axis=axis), env, d_out)
    _check_galois(Step("reshape", Ref("x"), (-1,)), env, d_out)
    _check_galois(Step("ravel", Ref("x")), env, d_out)
    _check_galois(Step("cumulative", Ref("x"), axis=axis), env, d_out)
    if rank >= 2:
        other = data.draw(st.integers(min_value=0, max_value=rank - 1))
        _check_galois(Step("swapaxes", Ref("x"), axis, other), env, d_out)
        _check_galois(Step("moveaxis", Ref("x"), axis, other), env, d_out)
        perm = tuple(reversed(range(rank)))
        _check_galois(Step("transpose", Ref("x"), perm), env, d_out)


@EXAMPLES
@given(_CONC_SHAPES, _CONC_SHAPES, st.data(), _demand_strategy())
def test_galois_soundness_joins(
    a: tuple[int, ...],
    b: tuple[int, ...],
    data: st.DataObject,
    d_out: ShapeDemand,
) -> None:
    env: dict[str | int, sr.Shape] = {"a": a, "b": b}
    axis = data.draw(st.integers(min_value=0, max_value=max(len(a), len(b))))
    _check_galois(Step("concatenate", [Ref("a"), Ref("b")], axis=axis), env, d_out)
    _check_galois(Step("stack", [Ref("a"), Ref("b")], axis=axis), env, d_out)


@EXAMPLES
@given(_CONC_SHAPES, _demand_strategy())
def test_galois_soundness_self_interfering_broadcast(a: tuple[int, ...], d_out: ShapeDemand) -> None:
    env: dict[str | int, sr.Shape] = {"a": a}
    step = Step("broadcast", Ref("a"), Ref("a"))
    outcome = sr.broadcast(a, a)
    if isinstance(outcome, Known) and demand_accepts(d_out, outcome.value):
        for _, ref, in_d in backward_demands(step, d_out, env, self_interfering=True):
            assert demand_accepts(in_d, env[ref.to])


def test_tile_and_repeat_symbolic_divisibility_sound() -> None:
    env: dict[str | int, sr.Shape] = {"x": (1, 1)}
    demand = fixed_demand((TOP_SLOT, exact_slot("n")))
    _check_galois(Step("tile", Ref("x"), 2), env, demand)
    _check_galois(Step("repeat", Ref("x"), 2, axis=1), env, demand)


def test_broadcast_to_demand_with_any() -> None:
    env: dict[str | int, sr.Shape] = {"x": (1, 3)}
    step: Any = Step("broadcast_to", Ref("x"), (2, 3))
    edges = backward_demands(step, TOP_DEMAND, env)
    assert len(edges) == 1
    assert demand_accepts(edges[0][2], (1, 3))

_BACKWARD_RULES = (
    "reduce", "squeeze", "expand_dims", "diff", "pad", "tile", "repeat", "reshape",
    "ravel", "cumulative", "partition", "argpartition", "transpose", "swapaxes",
    "moveaxis", "broadcast", "broadcast_to", "where", "matmul", "outer", "concatenate",
)


@settings(max_examples=25, deadline=None)
@given(_CONC_SHAPES, _CONC_SHAPES, _CONC_SHAPES, st.data())
@pytest.mark.parametrize("rule", _BACKWARD_RULES)
def test_backward_demand_accepts_right_shape_when_known_shape_is_wrong(
    rule: str,
    a: tuple[int, ...],
    b: tuple[int, ...],
    wrong: tuple[int, ...],
    data: st.DataObject,
) -> None:
    """A wrong forward shape at a node must not prune the backward demand for the right shape."""
    rank = len(a)
    axis = data.draw(st.integers(min_value=0, max_value=rank - 1))
    keepdims = data.draw(st.booleans())
    env: dict[str | int, sr.Shape] = {"x": a, "y": b, "p": (1,) * rank}
    known: dict[str | int, sr.Shape] = {"x": wrong, "y": b, "p": (1,) * rank}
    if rule == "reduce":
        step = Step("reduce", Ref("x"), axis=axis, keepdims=keepdims)
    elif rule == "squeeze":
        ones = [i for i in range(rank) if a[i] == 1]
        if not ones:
            return
        step = Step("squeeze", Ref("x"), axis=data.draw(st.sampled_from(ones)))
    elif rule == "expand_dims":
        step = Step("expand_dims", Ref("x"), axis=data.draw(st.integers(min_value=0, max_value=rank)))
    elif rule == "diff":
        step = Step("diff", Ref("x"), 1, axis=axis, prepend=Ref("p"))
    elif rule == "pad":
        step = Step("pad", Ref("x"), 1)
    elif rule == "tile":
        step = Step("tile", Ref("x"), 2)
    elif rule == "repeat":
        step = Step("repeat", Ref("x"), 2, axis=axis)
    elif rule == "reshape":
        step = Step("reshape", Ref("x"), (-1,))
    elif rule == "ravel":
        step = Step("ravel", Ref("x"))
    elif rule in ("cumulative", "partition", "argpartition"):
        flatten = data.draw(st.booleans())
        extra = () if rule == "cumulative" else (0,)
        step = Step(rule, Ref("x"), *extra, axis=None if flatten else axis)
    elif rule == "transpose":
        step = Step("transpose", Ref("x"), tuple(range(rank)))
    elif rule in ("swapaxes", "moveaxis"):
        if rank < 2:
            return
        other = data.draw(st.integers(min_value=0, max_value=rank - 1))
        step = Step(rule, Ref("x"), axis, other)
    elif rule == "broadcast":
        step = Step("broadcast", Ref("x"), Ref("y"))
    elif rule == "broadcast_to":
        step = Step("broadcast_to", Ref("x"), a)
    elif rule == "where":
        step = Step("where", Ref("y"), Ref("x"), Ref("y"))
    elif rule == "matmul":
        step = Step("matmul", Ref("x"), Ref("y"))
    elif rule == "outer":
        step = Step("outer", Ref("x"), Ref("y"))
    else:
        step = Step("concatenate", [Ref("x"), Ref("y")], axis=data.draw(st.integers(min_value=0, max_value=rank)))

    from shaperules.chains import _resolve

    rule_fn = _SHAPE_RULES[step.rule]
    args = tuple(_resolve(arg, env) for arg in step.args)
    kwargs = {key: _resolve(val, env) for key, val in step.kwargs.items()}
    outcome = rule_fn(*args, **kwargs)
    if not isinstance(outcome, Known):
        return
    demand = demand_from_shape(outcome.value)
    edges = backward_demands(step, demand, known)
    for _, ref, in_demand in edges:
        if ref.to == "x":
            assert demand_accepts(in_demand, a), f"{rule}: wrong known shape pruned {a}"

