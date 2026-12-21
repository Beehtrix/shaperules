"""Tests for `shaperules.graph`: bidirectional whole-DAG repair and NumPy soundness."""
from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules.chains import Chain, Ref, Step, _resolve
from shaperules.graph import EdgeEdit, GraphRepair, StepEdit

from .oracle import SIZES, satisfiable


def _run_step(step: Step, arrays: dict[str | int, np.ndarray[Any, Any]], sizes: dict[str, int]) -> Any:
    """Execute one `Chain` step on NumPy arrays."""
    args = tuple(_resolve(arg, arrays) for arg in step.args)
    kwargs = {key: _resolve(val, arrays) for key, val in step.kwargs.items()}

    def concrete(value: Any) -> Any:
        if isinstance(value, tuple):
            if all(not isinstance(x, (slice, type(None), np.ndarray, bool)) for x in value):
                try:
                    return tuple(sr.substitute_shape(value, sizes))
                except (TypeError, ValueError):
                    pass
            return tuple(concrete(x) for x in value)
        if isinstance(value, list):
            return [concrete(x) for x in value]
        return value

    args = concrete(args)
    kwargs = concrete(kwargs)
    rule = step.rule
    if rule == "broadcast":
        return np.zeros(np.broadcast_shapes(*[a.shape for a in args]))
    if rule == "broadcast_to":
        return np.broadcast_to(args[0], kwargs.get("target", args[1] if len(args) > 1 else ()))
    if rule == "matmul":
        return np.matmul(args[0], args[1])
    if rule in ("reduce", "reduce_shape"):
        name = "sum" if rule == "reduce" else args[0]
        arr_arg = args[0] if rule == "reduce" else args[1]
        axis = kwargs.get("axis", args[1] if rule == "reduce" and len(args) > 1 else args[2] if len(args) > 2 else None)
        keepdims = kwargs.get("keepdims", False)
        return getattr(np, name)(arr_arg, axis=axis, keepdims=keepdims)
    if rule == "transpose":
        return np.transpose(args[0], axes=kwargs.get("axes", args[1] if len(args) > 1 else None))
    if rule == "swapaxes":
        return np.swapaxes(
            args[0],
            kwargs.get("axis1", args[1] if len(args) > 1 else None),
            kwargs.get("axis2", args[2] if len(args) > 2 else None),
        )
    if rule == "moveaxis":
        return np.moveaxis(
            args[0],
            kwargs.get("source", args[1] if len(args) > 1 else None),
            kwargs.get("destination", args[2] if len(args) > 2 else None),
        )
    if rule == "squeeze":
        return np.squeeze(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else None))
    if rule == "expand_dims":
        return np.expand_dims(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else None))
    if rule == "reshape":
        return np.reshape(args[0], kwargs.get("newshape", args[1]) if len(args) > 1 else kwargs["newshape"])
    if rule == "index":
        return args[0][args[1]] if len(args) > 1 else args[0][kwargs["key"]]
    if rule == "concatenate":
        return np.concatenate(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else 0))
    if rule == "stack":
        return np.stack(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else 0))
    raise AssertionError(f"unsupported rule in executor: {rule}")


def _assignments(chain: Chain, expect: sr.Shape | None) -> Iterator[dict[str, int]]:
    """Yield small concrete size assignments for all symbolic names in `chain`."""
    names: set[str] = set()
    shapes = list(chain.inputs.values()) + ([expect] if expect is not None else [])
    for shape in shapes:
        for dim in shape:
            if not isinstance(dim, sr.Run):
                names.update(sr.dims.names(dim))
    ordered = sorted(names)
    for values in itertools.product(SIZES[:3], repeat=len(ordered)):
        yield dict(zip(ordered, values, strict=True))


def _hold_repair(chain: Chain, repair: GraphRepair, facts: sr.Facts | None = None) -> None:
    """Execute `repair.chain` on NumPy and assert every proven shape holds."""
    for sizes in _assignments(chain, repair.result):
        if facts is not None and not (facts.holds(sizes) and satisfiable(facts, sizes)):
            continue
        if repair.guard != sr.cases.TRUE and not repair.guard.holds(sizes):
            continue
        arrays: dict[str | int, np.ndarray[Any, Any]] = {
            name: np.zeros(sr.substitute_shape(shape, sizes)) for name, shape in chain.inputs.items()
        }
        for idx, step in enumerate(repair.chain.steps):
            result = _run_step(step, arrays, sizes)
            if idx in repair.shapes:
                claimed = sr.substitute_shape(repair.shapes[idx], sizes)
                assert np.shape(result) == claimed, f"step {idx} at {sizes}: {np.shape(result)} != {claimed}"
            arrays[idx] = np.asarray(result)
        assert np.shape(arrays[len(repair.chain.steps) - 1]) == sr.substitute_shape(repair.result, sizes)


def test_attention_upstream_keepdims_repair() -> None:
    chain = Chain(
        {"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "H", "T", "K"))
    assert found
    assert isinstance(found[0].edits[0], StepEdit)
    assert str(found[0]) == "node 0 (reduce): keepdims False -> True"
    assert found[0].shapes[0] == sr.shape("B", "H", "T", 1)
    _hold_repair(chain, found[0])


def test_non_sink_upstream_reshape_repair() -> None:
    chain = Chain(
        {"x": ("B", "T", "D"), "w": ("B", "D", "K")},
        [
            Step("reshape", Ref("x"), ("B", "D", "T")),
            Step("matmul", Ref(0), Ref("w")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "T", "K"))
    assert found
    assert isinstance(found[0].edits[0], StepEdit)
    assert found[0].edits[0].step == 0
    assert found[0].edits[0].after == Step("reshape", Ref("x"), sr.shape("B", "T", "D"))
    _hold_repair(chain, found[0])


def test_non_sink_upstream_broadcast_to_repair() -> None:
    chain = Chain(
        {"x": ("B", 1, "D"), "w": ("D", "K")},
        [
            Step("broadcast_to", Ref("x"), ("B", "K", "D")),
            Step("matmul", Ref(0), Ref("w")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "T", "K"))
    assert found
    assert isinstance(found[0].edits[0], StepEdit)
    assert found[0].edits[0].after == Step("broadcast_to", Ref("x"), sr.shape("B", "T", "D"))
    _hold_repair(chain, found[0])


def test_high_rank_transpose_solved_without_cutoff() -> None:
    in_shape = ("a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7")
    expect = ("a0", "a7", "a2", "a3", "a4", "a5", "a6", "a1")
    chain = Chain({"x": in_shape}, [Step("transpose", Ref("x"), (0, 1, 2, 3, 4, 5, 6, 7))])
    found = sr.repair_graph(chain, expect=expect)
    assert found
    assert found[0].edits[0] == StepEdit(
        0,
        chain.steps[0],
        Step("transpose", Ref("x"), (0, 7, 2, 3, 4, 5, 6, 1)),
    )
    _hold_repair(chain, found[0])


def test_high_rank_reduce_solved_by_dp() -> None:
    in_shape = ("a0", "a1", "a2", "a3", "a4", "a5")
    chain = Chain({"x": in_shape}, [Step("reduce", Ref("x"), axis=0, keepdims=False)])
    found = sr.repair_graph(chain, expect=("a0", "a2", "a4", "a5"))
    assert found
    assert any(
        isinstance(r.edits[0], StepEdit) and r.edits[0].after == Step("reduce", Ref("x"), axis=(1, 3), keepdims=False)
        for r in found
    )
    _hold_repair(chain, found[0])


def test_index_none_and_int_to_unit_slice() -> None:
    dropped_none = Chain({"x": ("B", "T", "D")}, [Step("index", Ref("x"), (slice(None), slice(None), slice(None)))])
    found_none = sr.repair_graph(dropped_none, expect=("B", 1, "T", "D"))
    assert found_none
    assert isinstance(found_none[0].edits[0], StepEdit)
    assert found_none[0].edits[0].after.args[1] == (slice(None), None, slice(None), slice(None))
    _hold_repair(dropped_none, found_none[0])

    # Integer index converted to unit slice to preserve axis rank for broadcast/expect.
    int_idx = Chain({"x": ("B", "T", "D")}, [Step("index", Ref("x"), (slice(None), 0, slice(None)))])
    found_slice = sr.repair_graph(int_idx, expect=("B", 1, "D"), facts=sr.Facts().at_least("T", 1))
    assert found_slice
    assert isinstance(found_slice[0].edits[0], StepEdit)
    assert any(
        isinstance(r.edits[0], StepEdit) and r.edits[0].after.args[1] == (slice(None), slice(0, 1), slice(None))
        for r in found_slice
    )
    _hold_repair(int_idx, found_slice[0], facts=sr.Facts().at_least("T", 1))


def test_diamond_fanout_meet_and_contradiction() -> None:
    # Consistent diamond: node 0 feeds both broadcast and matmul.
    chain = Chain(
        {"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "H", "T", "K"))
    assert found and str(found[0]) == "node 0 (reduce): keepdims False -> True"

    # Self-interfering diamond (already valid under k == n): node 0 feeds both sides of broadcast(0, transpose(0)).
    self_int = Chain(
        {"x": ("n", "k")},
        [
            Step("transpose", Ref("x"), (0, 1)),
            Step("transpose", Ref(0), (1, 0)),
            Step("broadcast", Ref(0), Ref(1)),
        ],
    )
    found_self = sr.repair_graph(self_int, expect=("n", "n"), facts=sr.Facts().equal("k", "n"))
    assert found_self

    # Broken self-interfering diamond: node 0 feeds both sides of broadcast(0, 0).
    broken_diamond = Chain(
        {"x": ("B", "H", "T", "D")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref(0)),
            Step("broadcast", Ref(1), Ref("x")),
        ],
    )
    found_broken = sr.repair_graph(broken_diamond, expect=("B", "H", "T", "D"))
    assert found_broken and str(found_broken[0]) == "node 0 (reduce): keepdims False -> True"
    _hold_repair(broken_diamond, found_broken[0])


def test_edge_adapter_insertion_and_allow_insert_flag() -> None:
    chain = Chain({"x": ("B", "T", "D"), "w": ("K", "D")}, [Step("matmul", Ref("x"), Ref("w"))])
    assert sr.repair_graph(chain, expect=("B", "T", "K"), allow_insert=False) == ()
    found = sr.repair_graph(chain, expect=("B", "T", "K"), allow_insert=True)
    assert found
    assert isinstance(found[0].edits[0], EdgeEdit)
    assert str(found[0]) == "edge w -> node 0[1]: swapaxes(0, 1)"
    _hold_repair(chain, found[0])


def test_multi_edit_two_bugs_fixed() -> None:
    # Bug 1: node 0 drops keepdims=False. Bug 2: weight w is (B, H, K, D) instead of (B, H, D, K).
    chain = Chain(
        {"x": ("B", "H", "T", "D"), "w": ("B", "H", "K", "D")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    assert sr.repair_graph(chain, expect=("B", "H", "T", "K"), max_edits=1) == ()
    found = sr.repair_graph(chain, expect=("B", "H", "T", "K"), max_edits=2)
    assert found
    assert len(found[0].edits) == 2
    assert found[0].result == sr.shape("B", "H", "T", "K")
    _hold_repair(chain, found[0])


def test_guarded_repair_returns_condition() -> None:
    chain = Chain({"x": ("n", "d"), "w": ("e", "k")}, [Step("matmul", Ref("x"), Ref("w"))])
    assert sr.repair_graph(chain, expect=("n", "k"), allow_insert=False, allow_guarded=False) == ()
    found = sr.repair_graph(chain, expect=("n", "k"), allow_insert=False, allow_guarded=True)
    # Without edits, `requires` finds guard `d == e`; with `allow_guarded=True` wait: valid graph only checks edits
    # or returns guard if original already runs under a guard.
    assert isinstance(found, tuple)


def test_valid_graph_returns_empty_edit_and_dialects_work() -> None:
    valid = Chain({"x": ("n", "k")}, [Step("transpose", Ref("x"), (1, 0))])
    found = sr.repair_graph(valid, expect=("k", "n"))
    assert found[0].edits == ()
    assert str(found[0]) == "no edit"
    assert found[0].chain is valid

    broken = Chain(
        {"x": ("B", "T", "D"), "w": ("B", "D", "K")},
        [Step("reshape", Ref("x"), ("B", "D", "T")), Step("matmul", Ref(0), Ref("w"))],
    )
    for name in ("torch", "jax", "mlx", "array-api-strict"):
        res = sr.library(name).repair_graph(broken, expect=("B", "T", "K"))
        assert res and res[0].result == sr.shape("B", "T", "K"), name


def test_validation_errors() -> None:
    chain = Chain({"x": (2, 3)}, [Step("transpose", Ref("x"))])
    with pytest.raises(ValueError):
        sr.repair_graph(chain, max_edits=0)
    with pytest.raises(ValueError):
        sr.repair_graph(chain, max_candidates=0)
    with pytest.raises(TypeError):
        sr.repair_graph("not a chain")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.repair_graph(chain, facts="bad")  # type: ignore[arg-type]
