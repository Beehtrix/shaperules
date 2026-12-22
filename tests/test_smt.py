"""Tests for the isolated Z3-backed SMT proof layer and the reproducers it resolves (#263)."""
from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import _smt, dims, forms
from shaperules.cases import all_of, compare, divides
from shaperules.dims import ANY, Dim
from shaperules.facts import Contradiction, Facts
from shaperules.matching import Bindings
from shaperules.outcome import Known, Refused, Unknown


def test_floor_division_matches_python_on_negative_dividends() -> None:
    z3, ctx = _smt._z3()
    env = _smt._Env(z3, ctx)
    solver = _smt._new_solver(z3, ctx, _smt.DEFAULT_RLIMIT)
    diff = dims.sub(dims.sym("a"), dims.sym("b"))
    assert isinstance(diff, forms.PolyForm)
    # Test both `dims.floordiv` and a raw `Floor` over a negative dividend.
    floored = _smt.to_z3(dims.floordiv(diff, 3), env)
    raw_floor = _smt.to_z3(forms.atom(forms.Floor(diff, 3)), env)
    solver.add(*env.nonneg(), env.var("a") == 1, env.var("b") == 2)
    assert solver.check() == z3.sat
    model = solver.model()
    assert model.eval(floored).as_long() == (1 - 2) // 3
    assert model.eval(raw_floor).as_long() == (1 - 2) // 3


def test_any_slots_do_not_alias() -> None:
    # Two ANY values are distinct fresh variables, so they are neither proven equal nor unequal.
    assert _smt.prove_poly((), ANY, "==", ANY) is False
    assert _smt.prove_poly((), ANY, "!=", ANY) is False
    assert _smt.joint_unsat((("meet", ANY, 2), ("meet", ANY, 3))) is False


def test_find_model_and_unique_filtering() -> None:
    facts = Facts().equal("u", "2*a + 3*b").equal("u", 13).equal("v", "3*a + 2*b").equal("v", 12)
    model = _smt.find_model(facts._stated)
    assert model is not None
    assert model["a"] == 2 and model["b"] == 3
    verdict, pinned = _smt.solve_unique([(dims.dim("a + b"), 5), (dims.dim("a - b"), 1)], ["a", "b"])
    assert verdict == "sat"
    assert pinned == {"a": 3, "b": 2}
    # Underdetermined system pins nothing.
    verdict2, pinned2 = _smt.solve_unique([(dims.dim("a + b"), 5)], ["a", "b"])
    assert verdict2 == "sat"
    assert pinned2 == {}


def test_rlimit_returns_inconclusive() -> None:
    # A tiny rlimit should never raise or fabricate a proof.
    res = _smt.prove_poly((), dims.dim("a*a*a + b*b*b - c*c*c"), "!=", 0, rlimit=1)
    assert res in (None, False)


def test_facts_coupled_linear_systems_and_contradictions() -> None:
    f = Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "3*a+2*b").equal("v", 12)
    assert f.bounds("a") == (2, 2)
    assert f.bounds("b") == (3, 3)

    with pytest.raises(Contradiction):
        Facts().equal("u", "2*a+3*b").equal("u", 13).equal("v", "4*a+6*b").equal("v", 24)


def test_facts_transitive_inequality_chain() -> None:
    f = Facts().at_most("a", "b").at_most("b", "c").at_most("c", "d")
    assert dims.never_negative("d - a", facts=f) is True
    sliced = sr.index(("d",), slice(dims.sym("a"), dims.sym("d")), facts=f)
    assert isinstance(sliced, Known)
    assert dims.equal(sliced.value[0], "d - a", facts=f)


def test_dims_floor_quadratic_and_frobenius() -> None:
    assert dims.equal("n//2 + (n+1)//2", "n") is True
    assert dims.never_negative("n*n - 3*n + 2") is True
    assert dims.never_negative("n*n - 2*n*m + m*m") is True
    assert dims.can_be("2*a + 3*b", 1) is False
    assert dims.unequal("2*a + 3*b", 1) is True
    assert dims.can_be("3*a + 5*b", 7) is False
    assert dims.can_be("2*a + 3*b", 5) is True


def test_condition_under_via_smt() -> None:
    f = Facts().at_most("a", "b").at_most("b", "c").at_most("c", "d")
    assert compare("d", ">=", "a").under(f) is True
    assert compare("d", "<=", "a").under(Facts().at_most("a", "b - 1").at_most("b", "c").at_most("c", "d")) is False
    assert divides("n*n + n", 2).under() is True
    assert all_of(compare("a + b", "==", 5), compare("a + b", "==", 6)).under() is False


def test_reshape_smt_divisibility_and_fixed_fallthrough() -> None:
    even = sr.reshape(("n", "n+1"), (2, -1))
    assert isinstance(even, Known)
    assert dims.equal(even.value[0], 2)
    assert dims.equal(even.value[1], "(n*n + n)//2")

    even_four = sr.reshape(("n+1", "2*n"), (2, 2, -1))
    assert isinstance(even_four, Known)
    assert dims.equal(even_four.value[2], "(n*n + n)//2")

    odd_never = sr.reshape(("2*n + 1", "2*m + 1"), (2, -1))
    assert isinstance(odd_never, Refused)
    assert odd_never.refusal.kind == "reshape-size"

    f = Facts().equal("m", "n")
    r = sr.reshape(("n", "n"), ("m", -1), facts=f)
    assert isinstance(r, Unknown)
    assert r.cases is not None
    assert str(r.cases.valid) == "m >= 1"


def test_match_shapes_smt() -> None:
    assert sr.match_shapes({"x": ("a+b", "a-b")}, {"x": (10, 2)}) == Known(Bindings({"a": 6, "b": 4}))
    assert sr.match_shapes({"x": ("a*a",)}, {"x": (9,)}) == Known(Bindings({"a": 3}))
    f = Facts().equal("a", 2).equal("z", 99)
    res = sr.match_shapes({"x": ("a+b",)}, {"x": (5,)}, facts=f)
    assert res == Known(Bindings({"a": 2, "b": 3}))
    assert "z" not in res.value.dims

    bad = sr.match_shapes({"x": ("a+b", "2*a+2*b")}, {"x": (5, 11)})
    assert isinstance(bad, Refused)
    assert bad.refusal.kind == "match-size"

    bad_facts = sr.match_shapes({"x": ("a+b",)}, {"x": (1,)}, facts=Facts().at_least("a", 2))
    assert isinstance(bad_facts, Refused)
    assert bad_facts.refusal.kind == "match-facts"


def test_cross_axis_joint_unsat_and_likely() -> None:
    f = Facts().at_least("n", 2)
    b = sr.broadcast(("n", "n"), (2, 3), facts=f)
    assert isinstance(b, Refused)
    assert b.refusal.kind == "broadcast"

    bt = sr.broadcast_to(("n", "n"), (2, 3), facts=f)
    assert isinstance(bt, Refused)
    assert bt.refusal.kind == "broadcast-to"

    mm = sr.matmul(("n", 2, "n"), (3, 4, 5))
    assert isinstance(mm, Unknown)
    assert isinstance(mm.likely, Refused) and mm.likely.refusal.kind == "matmul-core"
    assert mm.cases is not None and mm.cases.valid.under() is False

    mm_batch = sr.matmul(("n", "n", 2, 4), (2, 3, 4, 5), facts=f)
    assert isinstance(mm_batch, Refused)
    assert mm_batch.refusal.kind == "matmul-batch"

    mm_core = sr.matmul(("n-5", 2, "n"), (3, 4, 5))
    assert isinstance(mm_core, Refused)
    assert mm_core.refusal.kind == "matmul-core"

    td = sr.tensordot(("a+b", "a-b"), (10, 3), axes=2)
    assert isinstance(td, Refused)
    assert td.refusal.kind == "tensordot-size"

    vc = sr.vecdot(("n", "n"), (3, 4))
    assert isinstance(vc, Unknown)
    assert isinstance(vc.likely, Refused) and vc.likely.refusal.kind == "vecdot-core"
    assert vc.cases is not None and vc.cases.valid.under() is False

    vc_batch = sr.vecdot(("n", "n", 4), (2, 3, 4), facts=f)
    assert isinstance(vc_batch, Refused)
    assert vc_batch.refusal.kind == "vecdot-batch"

    cc = sr.concatenate([("a", "a+b", "a-b"), ("a", 10, 3)], axis=0)
    assert isinstance(cc, Refused)
    assert cc.refusal.kind == "join-mismatch"

    # Without facts, broadcast(("n", "n"), (2, 3)) can succeed at n=1, but likely is Refused.
    b_open = sr.broadcast(("n", "n"), (2, 3))
    assert isinstance(b_open, Unknown)
    assert isinstance(b_open.likely, Refused)


@given(n=st.integers(min_value=0, max_value=30))
@settings(max_examples=30, deadline=None)
def test_floor_identity_property(n: int) -> None:
    lhs: Dim = dims.dim("n//2 + (n+1)//2")
    assert dims.equal(lhs, "n")
    assert forms.evaluate(lhs, {"n": n}) == n


def test_facts_monotonicity_under_rlimit_fallback() -> None:
    # Issue #273: adding k >= 1 pushed Z3's NIA search past DEFAULT_RLIMIT (100_000).
    ops = [("k*n+1", "k*m+1", 0), ("m", "n//2*n", 0)]
    f = Facts().at_least("k", 1)
    plain = sr.concatenate(ops, -1)
    with_facts = sr.concatenate(ops, -1, facts=f)
    assert isinstance(plain, Refused) and plain.refusal.kind == "join-mismatch"
    assert isinstance(with_facts, Refused) and with_facts.refusal.kind == "join-mismatch"

    s0 = (dims.dim("k*n+1"), dims.dim("k*m+1"), 0)
    s1 = (dims.dim("m"), dims.dim("n//2*n"), 0)
    constraints = (("meet", s0[0], s1[0]), ("meet", s0[1], s1[1]))
    sizes = (s0[0], s0[1], s1[0], s1[1])
    assert _smt.joint_unsat(constraints, sizes=sizes, stated=()) is True
    assert _smt.joint_unsat(constraints, sizes=sizes, stated=f._stated) is True

    # Other proof entry points also preserve unconditional proofs under non-empty stated facts.
    assert _smt.prove_poly(f._stated, dims.dim("n//2 + (n+1)//2"), "==", dims.dim("n")) is True
    assert _smt.prove_divides(f._stated, dims.dim("n*n + n"), 2) is True
    assert _smt.prove_condition(f._stated, compare("n//2 + (n+1)//2", "==", "n")) is True


def test_smt_cache_keys_normalized_for_default_and_explicit_rlimit() -> None:
    # Issue #276: omitted default kwargs vs. explicit rlimit must hit the same lru_cache entry.
    s0 = (dims.dim("n//2*k"), dims.dim("m*n"))
    s1 = (dims.dim("2*m"), dims.dim("k*k+1"))
    cs = (("meet", s0[0], s1[0]), ("meet", s0[1], s1[1]))
    szs = (s0[0], s0[1], s0[0], s0[1], s1[0], s1[1], dims.dim("k"))
    _smt._joint_unsat_cached.cache_clear()
    first = _smt.joint_unsat(cs, sizes=szs, stated=())
    after_first = _smt._joint_unsat_cached.cache_info()
    second = _smt.joint_unsat(cs, sizes=szs, stated=(), rlimit=_smt.DEFAULT_RLIMIT)
    after_second = _smt._joint_unsat_cached.cache_info()
    assert first == second
    assert after_second.hits == after_first.hits + 1
    assert after_second.misses == after_first.misses

    # sr.stack with and without Facts(n >= 1) agree on the #276 case.
    ops = [("n//2*k", "m*n", ANY), ("n//2*k", "m*n", ANY), ("2*m", "k*k+1", "k")]
    plain = sr.stack(ops, 0)
    with_facts = sr.stack(ops, 0, facts=Facts().at_least("n", 1))
    assert type(plain) is type(with_facts)
    if isinstance(plain, Refused):
        assert isinstance(with_facts, Refused) and with_facts.refusal.raises == plain.refusal.raises
