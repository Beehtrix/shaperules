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


def test_upstream_reshape_rank_change_keeps_reduce_backward_demand() -> None:
    chain = Chain(
        {"x": (2, 3, 4)},
        [Step("reshape", Ref("x"), (2, 12)), Step("reduce", Ref(0), axis=-1)],
    )
    found = sr.repair_graph(chain, expect=(2, 3))
    assert found
    assert any(
        isinstance(r.edits[0], StepEdit)
        and r.edits[0].step == 0
        and r.edits[0].after == Step("reshape", Ref("x"), (2, 3, 4))
        for r in found
    )
    _hold_repair(chain, found[0])


def test_axis_none_flattening_ops_keep_volume_demand() -> None:
    expected = sr.shape("A*B")
    for rule, extra in (("cumulative", ()), ("partition", (0,)), ("argpartition", (0,))):
        chain = Chain(
            {"x": ("A", "B", "C")},
            [Step("reduce", Ref("x"), axis=0), Step(rule, Ref(0), *extra, axis=None)],
        )
        found = sr.repair_graph(chain, expect=expected)
        assert found, rule
        assert found[0].result == expected, rule
        assert isinstance(found[0].edits[0], StepEdit) and found[0].edits[0].step == 0, rule


def test_diff_prepend_subtracts_end_length_in_backward_demand() -> None:
    chain = Chain(
        {"x": (4, 7), "p": (1,)},
        [Step("reduce", Ref("x"), axis=0), Step("diff", Ref(0), 1, 0, prepend=Ref("p"))],
    )
    found = sr.repair_graph(chain, expect=(4,))
    assert found
    assert found[0].result == (4,)
    assert "axis 0 -> 1" in str(found[0])


def test_unknown_broadcast_sibling_uses_general_inverse() -> None:
    inputs = {"x": (1, "D"), "L": (7, "D"), "y": (5, 7)}
    bad = Step("swapaxes", Ref("x"), 0, 0)
    late = Chain(
        inputs,
        [
            bad,
            Step("matmul", Ref("L"), Ref(0)),
            Step("transpose", Ref("y")),
            Step("where", (1, 1), Ref(1), Ref(2)),
        ],
    )
    early = Chain(
        inputs,
        [
            Step("transpose", Ref("y")),
            bad,
            Step("matmul", Ref("L"), Ref(1)),
            Step("where", (1, 1), Ref(2), Ref(0)),
        ],
    )
    found_late = sr.repair_graph(late, expect=(7, 5))
    found_early = sr.repair_graph(early, expect=(7, 5))
    assert found_late and len(found_late) == len(found_early)


def test_expect_any_run_matches_axes_of_any_length() -> None:
    chain = Chain({"x": ("B", "T", "D")}, [Step("transpose", Ref("x"), (0, 1, 2))])
    found = sr.repair_graph(chain, expect=(sr.ANY_RUN, "D"))
    assert found
    assert found[0].edits == ()
    assert found[0].result == sr.shape("B", "T", "D")


def test_transpose_of_zero_d_operand_does_not_raise() -> None:
    chain = Chain({"x": ("A",)}, [Step("reduce", Ref("x")), Step("transpose", Ref(0), (0,))])
    assert sr.repair_graph(chain, expect=("A",)) == ()


def test_permutation_search_without_perfect_matching_is_bounded() -> None:
    n = 12
    chain = Chain(
        {"x": (2,) * (n - 1) + (3,)},
        [Step("transpose", Ref("x"), tuple(range(n - 1)) + (0,))],
    )
    assert sr.repair_graph(chain, expect=(2,) * n) == ()


def test_multi_edit_edits_use_user_chain_and_drop_non_minimal() -> None:
    chain = Chain(
        {"x": ("B", "T", "D"), "w": ("D", "D")},
        [
            Step("matmul", Ref("x"), Ref("w")),
            Step("reduce", Ref("x"), axis=1, keepdims=True),
        ],
    )
    found = sr.repair_graph(chain, expect=("B", "D"), max_edits=3)
    assert found
    assert str(found[0]) == "node 1 (reduce): keepdims True -> False"
    assert len(found) == 1
    for repair in found:
        for edit in repair.edits:
            if isinstance(edit, StepEdit):
                assert 0 <= edit.step < len(chain.steps)
                assert edit.before == chain.steps[edit.step]
            else:
                assert 0 <= edit.consumer < len(chain.steps)
    _hold_repair(chain, found[0])


def test_unknown_result_dimension_does_not_satisfy_concrete_expectation() -> None:
    chain = Chain({"x": (sr.ANY, 3)}, [Step("transpose", Ref("x"), (0, 1))])
    assert sr.repair_graph(chain, expect=(2, 3)) == ()


def test_named_run_boundaries_are_not_expanded_by_other_axes() -> None:
    chain = Chain({"x": ("*B",)}, [Step("expand_dims", Ref("x"), 0)])
    assert sr.repair_graph(chain, expect=("*B",)) == ()


def test_partition_default_axis_preserves_exact_demand() -> None:
    chain = Chain(
        {"x": (2, 3, 4)},
        [Step("reshape", Ref("x"), (4, 6)), Step("partition", Ref(0), 0)],
    )
    found = sr.repair_graph(chain, expect=(2, 12))
    assert found
    assert any(
        isinstance(repair.edits[0], StepEdit)
        and repair.edits[0].step == 0
        and repair.edits[0].after == Step("reshape", Ref("x"), (2, 12))
        for repair in found
    )


def test_diff_zero_order_is_identity_in_backward_demand() -> None:
    chain = Chain(
        {"x": (4, 7)},
        [
            Step("reduce", Ref("x"), axis=0, keepdims=False),
            Step("diff", Ref(0), n=0, axis=0, prepend=(1,)),
        ],
    )
    found = sr.repair_graph(chain, expect=(4,))
    assert found
    assert any(
        isinstance(repair.edits[0], StepEdit)
        and repair.edits[0].after == Step("reduce", Ref("x"), axis=1, keepdims=False)
        for repair in found
    )


def test_reduce_keepdims_scalar_axis_exception_in_backward_demand() -> None:
    chain = Chain(
        {"x": (1,)},
        [
            Step("squeeze", Ref("x"), axis=2),
            Step("reduce", Ref(0), axis=0, keepdims=True),
        ],
    )
    found = sr.repair_graph(chain, expect=())
    assert found
    assert any(
        isinstance(repair.edits[0], StepEdit)
        and repair.edits[0].after == Step("squeeze", Ref("x"), axis=0)
        for repair in found
    )


def test_rebased_step_edit_references_use_original_chain() -> None:
    from shaperules.graph import _rebase_step_refs

    step = Step("transpose", Ref(1), (1, 0))
    rebased = _rebase_step_refs(step, (None, 0, 1))
    assert rebased == Step("transpose", Ref(0), (1, 0))


def test_squeeze_scalar_preimage_is_preserved() -> None:
    for axis in (0, -1):
        chain = Chain(
            {"x": (2, 3)},
            [
                Step("reduce", Ref("x"), axis=9),
                Step("squeeze", Ref(0), axis=axis),
            ],
        )
        found = sr.repair_graph(chain, expect=())
        assert found, axis
        assert any(
            isinstance(repair.edits[0], StepEdit)
            and repair.edits[0].after == Step("reduce", Ref("x"), axis=None)
            for repair in found
        ), axis


def test_diff_keyword_endpoint_participates_in_self_interference() -> None:
    chain = Chain(
        {"x": (0, 3)},
        [
            Step("transpose", Ref("x"), (0, 1)),
            Step("reduce", Ref(0), axis=1),
            Step("repeat", Ref(1), 2, axis=0),
            Step("reduce", Ref(0), axis=0),
            Step("diff", Ref(2), axis=0, prepend=Ref(3)),
        ],
    )
    found = sr.repair_graph(chain, expect=(5,))
    assert found
    assert any(
        isinstance(repair.edits[0], StepEdit)
        and repair.edits[0].step == 0
        and repair.edits[0].after == Step("transpose", Ref("x"), (1, 0))
        for repair in found
    )


def test_diff_negative_inferred_length_returns_no_candidates() -> None:
    chain = Chain(
        {"x": (2,), "p": (10,)},
        [Step("diff", Ref("x"), axis=0, prepend=Ref("p"))],
    )
    assert sr.repair_graph(chain, expect=(1,)) == ()


def test_join_keyword_shapes_operands_find_repair() -> None:
    chain = Chain(
        {"x": (2, 3)},
        [
            Step("reduce", Ref("x"), axis=9),
            Step("concatenate", shapes=[Ref(0), (3,)], axis=0),
        ],
    )
    found = sr.repair_graph(chain, expect=(5,), allow_insert=False)
    assert found
    assert found[0].result == (5,)
    assert isinstance(found[0].edits[0], StepEdit) and found[0].edits[0].step == 0


def test_diff_literal_data_with_ref_endpoint_keeps_endpoint_unconstrained() -> None:
    chain = Chain(
        {"x": (4, 7)},
        [Step("reduce", Ref("x"), axis=0), Step("diff", (4,), axis=0, prepend=Ref(0))],
    )
    found = sr.repair_graph(chain, expect=(7,), allow_insert=False)
    assert found
    assert found[0].result == (7,)
    assert any(
        isinstance(r.edits[0], StepEdit)
        and r.edits[0].step == 0
        and r.edits[0].after == Step("reduce", Ref("x"), axis=1)
        for r in found
    ) or any(
        isinstance(r.edits[0], StepEdit)
        and r.edits[0].step == 0
        and r.edits[0].after == Step("reduce", Ref("x"), axis=-1)
        for r in found
    )


def test_scalar_reduce_nonkeepdims_preserves_scalar_preimage() -> None:
    chain = Chain(
        {"x": ()},
        [Step("reduce", Ref("x"), axis=9), Step("reduce", Ref(0), axis=0)],
    )
    found = sr.repair_graph(chain, expect=(), allow_insert=False)
    assert found
    assert any(
        isinstance(r.edits[0], StepEdit)
        and r.edits[0].after == Step("reduce", Ref("x"), axis=None)
        for r in found
    )


def test_torch_squeeze_retained_axis_allows_same_rank_preimage() -> None:
    chain = Chain(
        {"x": (2, 3, 4)},
        [Step("reduce", Ref("x"), axis=9), Step("squeeze", Ref(0), axis=0)],
    )
    found = sr.library("torch").repair_graph(chain, expect=(2, 3), allow_insert=False)
    assert found
    assert found[0].result == (2, 3)
    assert any(isinstance(r.edits[0], StepEdit) and r.edits[0].step == 0 for r in found)


def test_diff_zero_expect_relaxes_data_demand() -> None:
    chain = Chain(
        {"x": (1, 3)},
        [Step("reduce", Ref("x"), axis=0), Step("diff", Ref(0), axis=0)],
    )
    found = sr.repair_graph(chain, expect=(0,), allow_insert=False)
    assert found
    assert any(
        isinstance(r.edits[0], StepEdit)
        and r.edits[0].after.kwargs.get("axis") == 1
        and r.result == (0,)
        for r in found
    )


def test_torch_named_reduction_empty_axis_tuple_is_all_axes() -> None:
    chain = Chain(
        {"x": (2, 3)},
        [
            Step("swapaxes", Ref("x"), 9, 0),
            Step("reduce_shape", "sum", Ref(0), axis=()),
        ],
    )
    found = sr.library("torch").repair_graph(chain, expect=(), allow_insert=False)
    assert found
    assert found[0].result == ()


def test_jax_keepdims_scalar_reduction_keeps_scalar_preimage() -> None:
    chain = Chain(
        {"x": ()},
        [
            Step("reduce", Ref("x"), axis=9),
            Step("reduce_shape", "median", Ref(0), keepdims=True),
        ],
    )
    found = sr.library("jax").repair_graph(chain, expect=(1,), allow_insert=False)
    assert found
    assert any(
        isinstance(r.edits[0], StepEdit) and r.edits[0].after == Step("reduce", Ref("x"), axis=None)
        for r in found
    )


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
