"""Tests for `shaperules.adapters`: layout morphism algebra and NumPy soundness."""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Layout, Unknown
from shaperules.adapters import Adapter, AdapterOp, AdapterStep


def _concrete_arg(arg: Any, sizes: dict[str, int]) -> Any:
    """Substitute concrete integer sizes into a shape tuple argument."""
    if isinstance(arg, tuple):
        try:
            return tuple(sr.substitute_shape(arg, sizes))
        except (TypeError, ValueError):
            return tuple(_concrete_arg(x, sizes) for x in arg)
    return arg


def _execute(adapter: Adapter, array: np.ndarray[Any, Any], sizes: dict[str, int]) -> np.ndarray[Any, Any]:
    """Run an `Adapter`'s canonical view steps against NumPy."""
    out = array
    for step in adapter.steps:
        args = tuple(_concrete_arg(arg, sizes) for arg in step.args)
        out = getattr(np, step.op.value)(out, *args)
    return out


def test_split_then_permute_attention_adapter() -> None:
    found = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))
    assert found
    adapter = found[0]
    assert str(adapter) == "reshape((B, T, H, D)); swapaxes(1, 2)"
    assert adapter.view == Known(True)
    assert adapter.zero_copy is True
    sizes = {"B": 2, "T": 4, "H": 3, "D": 5}
    x = np.arange(120).reshape((2, 4, 15))
    y = _execute(adapter, x, sizes)
    assert y.shape == (2, 3, 4, 5)
    assert np.shares_memory(x, y)
    assert np.array_equal(y, x.reshape(2, 4, 3, 5).swapaxes(1, 2))


def test_permute_then_merge_is_guarded_never_flat_reshape() -> None:
    found = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D"))
    assert found
    adapter = found[0]
    assert str(adapter) == "swapaxes(1, 2); reshape((B, T, D*H))"
    assert isinstance(adapter.view, Unknown)
    assert adapter.zero_copy is None
    for sizes in (
        {"B": 2, "H": 3, "T": 4, "D": 5},
        {"B": 1, "H": 3, "T": 4, "D": 5},
        {"B": 2, "H": 1, "T": 4, "D": 5},
        {"B": 2, "H": 3, "T": 1, "D": 5},
        {"B": 2, "H": 3, "T": 4, "D": 1},
    ):
        concrete = tuple(sr.substitute_shape(("B", "H", "T", "D"), sizes))
        x = np.arange(int(np.prod(concrete))).reshape(concrete)
        y = _execute(adapter, x, sizes)
        assert y.shape == tuple(sr.substitute_shape(("B", "T", "H*D"), sizes))
        if adapter.guard.holds(sizes):
            assert np.shares_memory(x, y), (sizes, adapter)


def test_non_c_order_layout_coalescence_finds_zero_copy_order() -> None:
    layout = Layout(("B", "D", "H"), ("D*H", 1, "D"))
    found = sr.synthesize_adapter(("B", "D", "H"), expect=("B", "H*D"), layout=layout, zero_copy=True)
    assert found
    adapter = found[0]
    assert str(adapter) == "swapaxes(1, 2); reshape((B, D*H))"
    assert adapter.view == Known(True)
    base = np.arange(2 * 3 * 4).reshape((2, 3, 4))
    arr = base.swapaxes(1, 2)  # shape (2, 4, 3), strides (12, 1, 4) in elements
    y = _execute(adapter, arr, {"B": 2, "D": 4, "H": 3})
    assert y.shape == (2, 12)
    assert np.shares_memory(arr, y)


def test_block_refactoring_coalesces_constants() -> None:
    found = sr.synthesize_adapter(("B", 4, 3, "T"), expect=("B", 2, "T", 6), zero_copy=True)
    assert found
    adapter = found[0]
    assert str(adapter) == "reshape((B, 2, 6, T)); swapaxes(2, 3)"
    assert adapter.view == Known(True)
    x = np.arange(2 * 4 * 3 * 5).reshape((2, 4, 3, 5))
    y = _execute(adapter, x, {"B": 2, "T": 5})
    assert y.shape == (2, 2, 5, 6)
    assert np.shares_memory(x, y)


def test_split_permute_merge_three_phase() -> None:
    found = sr.synthesize_adapter(("B*H", "T", "D"), expect=("B", "T", "H*D"))
    assert found
    adapter = found[0]
    assert str(adapter) == "reshape((B, H, T, D)); swapaxes(1, 2); reshape((B, T, D*H))"
    x = np.arange(2 * 3 * 4 * 5).reshape((6, 4, 5))
    y = _execute(adapter, x, {"B": 2, "H": 3, "T": 4, "D": 5})
    assert y.shape == (2, 4, 15)


def test_polynomial_factorization_with_facts() -> None:
    facts = sr.Facts().at_least("n", 1)
    found = sr.synthesize_adapter(("n*n - 1",), expect=("n - 1", "n + 1"), facts=facts, zero_copy=True)
    assert found
    adapter = found[0]
    assert adapter.steps == (AdapterStep(AdapterOp.RESHAPE, ((sr.dim("n - 1"), sr.dim("n + 1")),)),)
    assert adapter.view == Known(True)
    for n in (1, 2, 4):
        x = np.arange(n * n - 1)
        y = _execute(adapter, x, {"n": n})
        assert y.shape == (n - 1, n + 1)
        if x.size > 0:
            assert np.shares_memory(x, y)


def test_coarse_integer_preserved_when_matching() -> None:
    found = sr.synthesize_adapter((6, "n"), expect=("n", 6), zero_copy=True)
    assert found
    assert str(found[0]) == "swapaxes(0, 1)"
    assert found[0].view == Known(True)


def test_copying_pipeline_reported_and_filtered() -> None:
    source = (2, 3, 4, 5)
    target = (2, 4, 15)
    found = sr.synthesize_adapter(source, expect=target)
    assert found
    assert found[0].view == Known(False)
    assert sr.synthesize_adapter(source, expect=target, zero_copy=True) == ()
    x = np.arange(120).reshape(source)
    y = _execute(found[0], x, {})
    assert y.shape == target and not np.shares_memory(x, y)


def test_zero_d_scalar_and_empty_shapes() -> None:
    to_scalar = sr.synthesize_adapter((1,), expect=(), zero_copy=True)
    assert to_scalar and to_scalar[0].view == Known(True)
    assert _execute(to_scalar[0], np.array([7]), {}).shape == ()

    from_scalar = sr.synthesize_adapter((), expect=(1,), zero_copy=True)
    assert from_scalar and from_scalar[0].view == Known(True)
    assert _execute(from_scalar[0], np.array(7), {}).shape == (1,)

    empty = sr.synthesize_adapter((0, 5), expect=(0, 6), zero_copy=True)
    assert empty and empty[0].view == Known(True)
    assert _execute(empty[0], np.zeros((0, 5)), {}).shape == (0, 6)


def test_identity_first_and_symmetry_ambiguity() -> None:
    found = sr.synthesize_adapter(("n", "n"), expect=("n", "n"))
    assert found[0].steps == ()
    assert str(found[0]) == "identity"
    assert found[0].view == Known(True)
    assert any(step.op is AdapterOp.SWAPAXES for a in found[1:] for step in a.steps)


def test_dialect_shape_proof_without_numpy_zero_copy_claim() -> None:
    jax = sr.library("jax")
    found = jax.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))
    assert found
    assert str(found[0]) == "reshape((B, T, H, D)); swapaxes(1, 2)"
    assert isinstance(found[0].view, Unknown)
    assert "numpy only" in found[0].view.reason


def test_validation_errors() -> None:
    assert sr.synthesize_adapter((2, 3), expect=(4, 5)) == ()
    with pytest.raises(ValueError):
        sr.synthesize_adapter(("*B", "n"), expect=("n",))
    with pytest.raises(ValueError):
        sr.synthesize_adapter(("n",), expect=("m",), layout=sr.layout.c_order(("k",)))
    with pytest.raises(ValueError):
        sr.synthesize_adapter(("n",), expect=("n",), max_candidates=0)
    with pytest.raises(TypeError):
        sr.synthesize_adapter(("n",), expect=("n",), facts="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.synthesize_adapter(("n",), expect=("n",), layout="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AdapterStep("invalid")


EXAMPLES = settings(max_examples=max(10, int(os.environ.get("SHAPERULES_EXAMPLES", "100")) // 4), deadline=None)


@st.composite
def _shape_pair(draw: st.DrawFn) -> tuple[tuple[str, ...], tuple[str, ...]]:
    src = tuple(draw(st.lists(st.sampled_from(["n", "m", "1", "2"]), min_size=1, max_size=3)))
    tgt = tuple(draw(st.lists(st.sampled_from(["n", "m", "n*m", "2*n", "1", "2"]), min_size=1, max_size=3)))
    return src, tgt


@EXAMPLES
@given(_shape_pair())
def test_property_synthesized_adapters_sound_in_numpy(pair: tuple[tuple[str, ...], tuple[str, ...]]) -> None:
    source, target = pair
    found = sr.synthesize_adapter(source, expect=target)
    tgt_shape_sym = tuple(sr.as_shape(target))
    for adapter in found:
        assert adapter.result == tgt_shape_sym
        for n in (1, 2):
            for m in (1, 2):
                sizes = {"n": n, "m": m}
                s_conc = tuple(sr.substitute_shape(sr.as_shape(source), sizes))
                t_conc = tuple(sr.substitute_shape(tgt_shape_sym, sizes))
                if int(np.prod(s_conc)) != int(np.prod(t_conc)):
                    continue
                x = np.arange(int(np.prod(s_conc))).reshape(s_conc)
                y = _execute(adapter, x, sizes)
                assert y.shape == t_conc, (source, target, adapter, sizes)
                if adapter.view == Known(True):
                    assert np.shares_memory(x, y), (source, target, adapter, sizes)
                elif adapter.view == Known(False) and int(np.prod(s_conc)) > 0:
                    assert not np.shares_memory(x, y), (source, target, adapter, sizes)
                elif isinstance(adapter.view, Unknown) and adapter.guard.holds(sizes):
                    assert np.shares_memory(x, y), (source, target, adapter, sizes)


@EXAMPLES
@given(
    st.lists(st.integers(min_value=2, max_value=4), min_size=2, max_size=3),
    st.data(),
)
def test_property_arbitrary_strided_layouts(base_shape: list[int], data: st.DataObject) -> None:
    shape_tuple = tuple(base_shape)
    lay = sr.layout.c_order(shape_tuple)
    arr = np.arange(int(np.prod(shape_tuple))).reshape(shape_tuple)
    if data.draw(st.booleans()):
        i, j = data.draw(st.sampled_from([(0, 1), (0, len(shape_tuple) - 1)]))
        lay = sr.layout.swapaxes(lay, i, j).unwrap()
        arr = np.swapaxes(arr, i, j)
    target = (shape_tuple[0], int(np.prod(shape_tuple[1:])))
    found = sr.synthesize_adapter(lay.shape, expect=target, layout=lay)
    for adapter in found:
        y = _execute(adapter, arr, {})
        assert y.shape == target
        if adapter.view == Known(True):
            assert np.shares_memory(arr, y), (lay, target, adapter)
        elif adapter.view == Known(False):
            assert not np.shares_memory(arr, y), (lay, target, adapter)
