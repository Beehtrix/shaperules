"""Tests for `shaperules._diophantine` and `_smt` layout solvers."""
from __future__ import annotations

import itertools
from math import gcd

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import _diophantine as dio
from shaperules import _smt, dims
from shaperules import layout as L


def _brute_1d(
    d_a: int, s_a: int, o_a: int, d_b: int, s_b: int, o_b: int, order: str
) -> bool:
    for i in range(d_a):
        ai = o_a + s_a * i
        for j in range(d_b):
            if order == "lt" and not (i < j):
                continue
            if ai == o_b + s_b * j:
                return True
    return False


def test_extgcd_properties() -> None:
    with pytest.raises(ValueError):
        dio.extgcd(0, 0)
    for a in range(-8, 9):
        for b in range(-8, 9):
            if a == 0 and b == 0:
                continue
            g, x, y = dio.extgcd(a, b)
            assert g == gcd(abs(a), abs(b)) > 0
            assert a * x + b * y == g


@settings(max_examples=200)
@given(
    st.integers(0, 8),
    st.integers(-6, 6),
    st.integers(-10, 10),
    st.integers(0, 8),
    st.integers(-6, 6),
    st.integers(-10, 10),
    st.sampled_from(["any", "lt"]),
)
def test_solve_1d_exact_on_concrete(
    d_a: int, s_a: int, o_a: int, d_b: int, s_b: int, o_b: int, order: str
) -> None:
    expected = _brute_1d(d_a, s_a, o_a, d_b, s_b, o_b, order)
    mode = "any" if order == "any" else "lt"
    res = dio.solve_1d(d_a, s_a, o_a, d_b, s_b, o_b, order=mode)
    assert res.verdict is expected, (d_a, s_a, o_a, d_b, s_b, o_b, order, res)
    if expected and res.witness is not None:
        wi, wj = res.witness
        assert isinstance(wi, int) and isinstance(wj, int)
        assert 0 <= wi < d_a and 0 <= wj < d_b
        assert o_a + s_a * wi == o_b + s_b * wj
        if order == "lt":
            assert wi < wj


def test_solve_1d_symbolic_and_zero_stride() -> None:
    n = dims.dim("n")
    # Parity-switching collision: u[::-2] vs u[::3] for n >= 3.
    f3 = sr.Facts().at_least("n", 3)
    res = dio.solve_1d(
        dims.floordiv(dims.add(n, 1), 2), -2, dims.add(n, -1), dims.floordiv(dims.add(n, 2), 3), 3, 0, facts=f3
    )
    assert res.verdict is True
    # Multiple-of fact separates 4*i and 4*j + (k + 2) when 4 divides k.
    fm = sr.Facts().multiple_of("k", 4).at_least("n", 2)
    m = dims.add(dims.dim("k"), 2)
    assert dio.solve_1d(n, 4, 0, n, 4, m, facts=fm).verdict is False
    # Zero stride with order="lt" needs d_b >= 2.
    assert dio.solve_1d(1, 0, 5, 1, 0, 5, order="any").verdict is True
    assert dio.solve_1d(1, 0, 5, 1, 0, 5, order="lt").verdict is False
    assert dio.solve_1d(1, 0, 5, 2, 0, 5, order="lt").verdict is True
    assert dio.solve_1d(1, 0, 5, 2, 0, 6, order="lt").verdict is False
    # One zero stride, one nonzero stride.
    assert dio.solve_1d(3, 0, 4, 3, 2, 0, order="lt").verdict is True
    assert dio.solve_1d(3, 0, 0, 3, 2, 0, order="lt").verdict is False
    assert dio.solve_1d(3, 2, 0, 3, 0, 2, order="lt").verdict is True
    assert dio.solve_1d(3, 2, 0, 2, 0, 2, order="lt").verdict is False
    # Equal nonzero strides with order="lt".
    assert dio.solve_1d(3, 2, 2, 3, 2, 0, order="lt").verdict is True
    assert dio.solve_1d(3, 2, 0, 3, 2, 2, order="lt").verdict is False


def test_solve_1d_any_dim_and_signed_div() -> None:
    assert dio.solve_1d(dims.ANY, 2, 0, 4, 3, 1).verdict is None
    assert dio.solve_1d(4, 2, dims.ANY, 4, 3, 1).verdict is None
    assert dio._signed_floordiv(-3, 2) == -2
    assert dio._signed_ceildiv(-3, 2) == -1
    assert dio._signed_ceildiv(3, 2) == 2


@settings(max_examples=100)
@given(
    st.integers(1, 6),
    st.integers(-5, 5).filter(lambda x: x != 0),
    st.integers(1, 6),
    st.integers(-5, 5).filter(lambda x: x != 0),
)
def test_2d_injectivity_and_self_collision(d0: int, s0: int, d1: int, s1: int) -> None:
    seen: set[int] = set()
    dup = False
    for i0, i1 in itertools.product(range(d0), range(d1)):
        addr = s0 * i0 + s1 * i1
        if addr in seen:
            dup = True
            break
        seen.add(addr)
    assert dio.is_2d_injective(d0, s0, d1, s1) is (not dup)
    if dup:
        (i0, i1), (j0, j1) = dio.self_collision_2d(s0, s1)
        assert (i0, i1) != (j0, j1)
        assert 0 <= i0 < d0 and 0 <= i1 < d1
        assert 0 <= j0 < d0 and 0 <= j1 < d1
        assert s0 * i0 + s1 * i1 == s0 * j0 + s1 * j1


def test_smt_gates_for_any_and_rank_cap() -> None:
    assert _smt.layout_overlap_smt((dims.ANY,), (1,), 0, (4,), (1,), 0, (), (0,), (0,), True) is None
    assert _smt.layout_overlap_smt(
        (2, 2, 2, 2, 2), (16, 8, 4, 2, 1), 0, (2, 2, 2, 2), (8, 4, 2, 1), 0, (), (2,) * 5, (2,) * 4, True
    ) is None
    assert _smt.layout_in_place_smt(
        (2, 2, 2, 2, 2), (16, 8, 4, 2, 1), 0, (16, 8, 4, 2, 1), 0, (), (2,) * 5, True, False
    ) is None
    # Layout with AnyDim stays Unknown in public rules.
    assert isinstance(L.overlap(L.Layout((dims.ANY,), (2,), 0), L.Layout((4,), (3,), 1)), sr.Unknown)
    assert isinstance(L.in_place(L.Layout((dims.ANY,), (2,), 0), L.Layout((dims.ANY,), (3,), 1)), sr.Unknown)
