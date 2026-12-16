"""Tensor-adapter synthesis: shape proofs and zero-copy checks against NumPy."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Unknown
from shaperules.adapters import Adapter, AdapterStep


def _concrete_arg(arg: Any, sizes: dict[str, int]) -> Any:
    if isinstance(arg, tuple):
        try:
            return tuple(sr.substitute_shape(arg, sizes))
        except (TypeError, ValueError):
            return tuple(_concrete_arg(x, sizes) for x in arg)
    return arg


def execute(adapter: Adapter, array: np.ndarray[Any, Any], sizes: dict[str, int]) -> np.ndarray[Any, Any]:
    out = array
    for step in adapter.steps:
        args = tuple(_concrete_arg(arg, sizes) for arg in step.args)
        out = getattr(np, step.op)(out, *args)
    return out


def test_the_transpose_and_regroup_pipeline() -> None:
    found = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D"))
    assert found
    adapter = found[0]
    assert adapter.steps[0].op in ("swapaxes", "moveaxis", "transpose")
    assert adapter.steps[-1].op == "reshape"
    assert adapter.zero_copy is None
    assert isinstance(adapter.view, Unknown)
    assert str(adapter.guard) != "True"
    # Generic sizes make the transposed reshape copy; the shape proof still holds.
    sizes = {"B": 2, "H": 3, "T": 4, "D": 5}
    x = np.arange(120).reshape((2, 3, 4, 5))
    y = execute(adapter, x, sizes)
    assert y.shape == (2, 4, 15)
    assert not np.shares_memory(x, y)
    assert not adapter.guard.holds(sizes)
    assert not sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D"), zero_copy=True)[
        0
    ].guard.holds(sizes)


def test_a_pure_axis_move_is_proven_zero_copy() -> None:
    found = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H", "D"), zero_copy=True)
    assert len(found) == 1
    adapter = found[0]
    assert adapter.view == Known(True)
    assert adapter.zero_copy is True
    assert adapter.guard == sr.cases.TRUE
    assert len(adapter.steps) == 1
    sizes = {"B": 2, "H": 3, "T": 4, "D": 5}
    x = np.arange(120).reshape((2, 3, 4, 5))
    y = execute(adapter, x, sizes)
    assert y.shape == (2, 4, 3, 5)
    assert np.shares_memory(x, y)
    assert np.array_equal(y, x.swapaxes(1, 2))


def test_identity_comes_first_and_ambiguity_is_exposed() -> None:
    found = sr.synthesize_adapter(("n", "n"), expect=("n", "n"))
    assert found[0].steps == ()
    assert found[0].view == Known(True)
    assert any(step.op in ("swapaxes", "transpose", "moveaxis") for adapter in found[1:] for step in adapter.steps)


def test_singletons_use_squeeze_and_expand_dims() -> None:
    grow = sr.synthesize_adapter(("B",), expect=("B", 1))
    assert grow[0].steps[0].op == "expand_dims"
    assert grow[0].view == Known(True)
    shrink = sr.synthesize_adapter((1, "B"), expect=("B",))
    assert shrink[0].steps[0].op == "squeeze"
    assert shrink[0].view == Known(True)


def test_reshape_can_split_a_concrete_axis() -> None:
    found = sr.synthesize_adapter((6,), expect=(2, 3), zero_copy=True)
    assert len(found) == 1
    assert found[0].steps == (AdapterStep("reshape", ((2, 3),)),)
    assert found[0].view == Known(True)
    x = np.arange(6)
    assert np.shares_memory(x, execute(found[0], x, {}))


def test_a_copying_pipeline_is_reported_and_filtered_out() -> None:
    source = (2, 3, 4, 5)
    target = (2, 4, 15)
    all_found = sr.synthesize_adapter(source, expect=target)
    assert all_found
    assert all(isinstance(adapter.view, Known) and adapter.view.value is False for adapter in all_found)
    assert sr.synthesize_adapter(source, expect=target, zero_copy=True) == ()
    x = np.arange(120).reshape(source)
    y = execute(all_found[0], x, {})
    assert y.shape == target and not np.shares_memory(x, y)


def test_guarded_zero_copy_and_facts() -> None:
    found = sr.synthesize_adapter(("m",), expect=("n",), facts=sr.Facts().equal("m", "n"))
    assert found[0].steps == () and found[0].view == Known(True)
    # A guarded view is returned with its guard, and the guard is true where it stays a view.
    adapter = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D"))[0]
    assert isinstance(adapter.view, Unknown)
    for sizes in ({"B": 2, "H": 3, "T": 4, "D": 5}, {"B": 1, "H": 3, "T": 1, "D": 5}, {"B": 2, "H": 1, "T": 1, "D": 4}):
        concrete = tuple(sr.substitute_shape(("B", "H", "T", "D"), sizes))
        x = np.arange(int(np.prod(concrete))).reshape(concrete)
        y = execute(adapter, x, sizes)
        assert y.shape == tuple(sr.substitute_shape(("B", "T", "H*D"), sizes))
        if adapter.guard.holds(sizes):
            assert np.shares_memory(x, y), (sizes, adapter)


def test_unsatisfiable_and_errors() -> None:
    assert sr.synthesize_adapter((2, 3), expect=(4, 5)) == ()
    with pytest.raises(ValueError):
        sr.synthesize_adapter(("*B", "n"), expect=("n",))
    with pytest.raises(ValueError):
        sr.synthesize_adapter(("n",), expect=("m",), layout=sr.layout.c_order(("k",)))
    with pytest.raises(TypeError):
        sr.synthesize_adapter(("n",), expect=("n",), facts="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.synthesize_adapter(("n",), expect=("n",), layout="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AdapterStep("not-an-op")
    assert AdapterStep("reshape").op is sr.AdapterOp.RESHAPE
    assert AdapterStep(sr.AdapterOp.TRANSPOSE, ((1, 0),)).op is sr.AdapterOp.TRANSPOSE


EXAMPLES = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "100")) // 4, deadline=None)

DIMS = st.sampled_from(["n", "m", "1"])
TARGET_DIMS = st.sampled_from(["n", "m", "n*m", "1"])


@st.composite
def shape_pairs(draw: st.DrawFn) -> tuple[tuple[str, ...], tuple[str, ...]]:
    source = tuple(draw(st.lists(DIMS, min_size=1, max_size=3)))
    target = tuple(draw(st.lists(TARGET_DIMS, min_size=1, max_size=3)))
    return source, target


@EXAMPLES
@given(shape_pairs())
def test_every_synthesized_adapter_is_sound_in_numpy(drawn: tuple[tuple[str, ...], tuple[str, ...]]) -> None:
    source, target = drawn
    found = sr.synthesize_adapter(source, expect=target)
    for adapter in found:
        assert adapter.result == tuple(sr.as_shape(target))
        for n in (1, 2):
            for m in (1, 2):
                sizes = {"n": n, "m": m}
                src_shape = tuple(sr.substitute_shape(sr.as_shape(source), sizes))
                tgt_shape = tuple(sr.substitute_shape(sr.as_shape(target), sizes))
                if int(np.prod(src_shape)) != int(np.prod(tgt_shape)):
                    continue
                x = np.arange(int(np.prod(src_shape))).reshape(src_shape)
                y = execute(adapter, x, sizes)
                assert y.shape == tgt_shape, (source, target, adapter, sizes, y.shape, tgt_shape)
                if adapter.view == Known(True):
                    assert np.shares_memory(x, y), (source, target, adapter, sizes)
