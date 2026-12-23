"""Tests for the isolated Z3-backed SMT proof layer and the reproducers it resolves (#263)."""
from __future__ import annotations

import itertools
import random
import threading
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import _smt, dims, forms
from shaperules.cases import all_of, any_of, compare, divides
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


def _forget() -> None:
    """Empty the caches of `_smt`, so that every question reaches Z3 again."""
    for cached in (
        _smt._check_stated_sat_cached, _smt._unique_from_stated_cached, _smt._prove_poly_cached,
        _smt._prove_divides_cached, _smt._prove_condition_cached, _smt._solve_unique_cached, _smt._joint_unsat_cached,
    ):
        cached.cache_clear()


@pytest.mark.parametrize("earlier", [0, 3, 5, 8])
def test_answers_do_not_depend_on_earlier_calls(earlier: int) -> None:
    # Issue #279: in a context shared by all queries, only 5 earlier calls or more gave `Contradiction`.
    _forget()
    for i in range(earlier):
        dims.equal(f"(a+{i})//3 + b*b", "c//2 + d", Facts())
    f = Facts().equal("b", "e*f + d").equal("u", "7*d + 5*e + 6*f + 1").equal("u", 26)
    with pytest.raises(Contradiction):
        f.equal("v", "3*a + 7*b + 3*c + 1").equal("v", 21)


def _hard_questions(count: int) -> list[tuple[_smt.Stated, Dim, int]]:
    """Nonlinear systems, some near or past what `rlimit` allows, each with a formula and a value."""
    r = random.Random(279)

    def formula() -> Dim:
        products = ("*".join(r.choices("abcde", k=r.randint(1, 3))) for _ in range(3))
        text = " + ".join(f"{r.randint(1, 9)}*{product}" for product in products)
        return dims.dim(f"({text})//{r.randint(2, 7)}" if r.random() < 0.3 else text)

    out: list[tuple[_smt.Stated, Dim, int]] = []
    for _ in range(count):
        stated: list[tuple[str, str, Dim]] = []
        for i in range(r.randint(1, 3)):
            stated += [(f"y{i}", "==", formula()), (f"y{i}", "==", r.randint(5, 300))]
        stated += [(r.choice("abcde"), ">=", r.randint(1, 4)), (r.choice("abcde"), "<=", formula())]
        out.append((tuple(stated), formula(), r.randint(1, 400)))
    return out


def test_answers_do_not_depend_on_order_or_threads() -> None:
    questions = _hard_questions(16)

    def ask(i: int, order: random.Random | None = None) -> Any:
        stated, size, value = questions[i]
        if order is not None:
            stated = tuple(order.sample(stated, len(stated)))
        return _smt.unique_from_stated(stated, "abcde"), _smt.prove_poly(stated, size, "!=", value)

    _forget()
    want = [ask(i) for i in range(len(questions))]
    _forget()
    assert [ask(i, random.Random(1)) for i in reversed(range(len(questions)))] == want[::-1]
    _forget()
    got: dict[int, Any] = {}
    threads = [
        threading.Thread(target=lambda first: got.update({i: ask(i) for i in range(first, 16, 4)}), args=(first,))
        for first in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [got[i] for i in range(len(questions))] == want


def test_hard_systems_return() -> None:
    # Issue #279: `rlimit` did not bound these. The first took minutes at 9 facts, and the second at 12 axes.
    f = Facts()
    for i in range(12):
        f = f.equal(f"y{i}", f"x{i}*x{i + 1} + x{i + 2} - {i}")
    sizes = tuple(f"a{i}*a{i + 1}+a{i + 2}" for i in range(12))
    assert isinstance(sr.match_shapes({"x": sizes}, {"x": tuple(100 + 7 * i for i in range(12))}), Unknown)
    # A system in two names, which the exact real-algebra step alone does not finish.
    small = (("u", "==", dims.dim("460668*b*b - 14398*a")), ("u", "==", 207744), ("v", "==", dims.dim("a*a + 43")),
             ("v", "==", dims.dim("236361*a*b - 189022*b*b + 896116*a - 284512*b")))
    assert _smt.check_stated_sat(small) in (None, False)


def test_six_distinct_names_do_not_fit_five_values() -> None:
    names = [f"p{i}" for i in range(6)]
    f = Facts()
    for name in names:
        f = f.at_most(name, 4)
    with pytest.raises(Contradiction):
        for a, b in itertools.combinations(names, 2):
            f = f.not_equal(a, b)


def test_an_integer_too_long_for_z3_is_undecided() -> None:
    # Issue #279: Python refuses to convert more than 4300 digits, and that `ValueError` reads as a contradiction.
    big = 10**4400
    assert dims.can_be("n*n", big)
    assert not dims.unequal("n*n + m", big, Facts())
    assert _smt.solve_unique([(dims.dim("n*m"), big)], ["n", "m"]) == ("unknown", {})
    # A fact with such an integer is left out, and what holds without it is still proven.
    f = Facts().at_least("k", 1).equal("n", big)
    assert _smt.prove_poly(f._stated, dims.dim("m//2 + (m+1)//2"), "==", dims.dim("m")) is True
    assert _smt.check_stated_sat(f._stated) is None
    # The value Z3 finds may be longer than the integers it was given.
    long = 10**600
    products = [(dims.dim("a"), long), (dims.dim("b"), long), (dims.dim("c"), long), (dims.dim("d"), dims.dim("a*b*c"))]
    assert _smt.solve_unique([*products, (dims.dim("e"), dims.dim("a*b*c*d"))], "abcde")[0] != "unsat"


def test_a_deep_condition_asks_z3_a_bounded_number_of_times(monkeypatch: pytest.MonkeyPatch) -> None:
    # Issue #279: each level asked about its whole subtree, so the work was quadratic in the depth.
    condition = compare("a0*b0", ">=", "c0 + 1")
    for i in range(1, 200):
        condition = (all_of if i % 2 else any_of)(condition, compare(f"a{i % 5}*b{i % 7}", ">=", f"c{i % 3} + {i}"))
    asked: list[object] = []
    prove = _smt.prove_condition
    monkeypatch.setattr(_smt, "prove_condition", lambda stated, c: asked.append(c) or prove(stated, c))
    assert condition.under(Facts().at_least("a0", 1)) is None
    assert 0 < len(asked) <= 40


@pytest.mark.parametrize(("size", "never"), [
    ("n*n + m*m - 2*n*m", True),
    ("n*n + m*m - 3*n*m", False),
    ("4*n*n - 4*n + 1", True),
    ("n*n + m*m + k*k - n*m - m*k - n*k", True),
    ("n*n - 2*n*m + m*m - m", False),
    ("n*n - m", False),
    ("n*n - 2*n", False),
])
def test_a_sum_of_squares_is_never_negative(size: str, never: bool) -> None:
    assert dims.never_negative(size) is never
    form = dims.sub(dims.dim(size), 0)
    assert isinstance(form, forms.PolyForm)
    assert _smt._never_negative_quadratic(form) is never



@pytest.mark.parametrize(("a", "b"), [("n*n", "2*n+1"), ("n*n", "n*m*n + 2*n + 1"), ("4*n*n", "2*m + 1"), ("n", "m")])
def test_no_facts_are_the_empty_facts(a: str, b: str) -> None:
    # Issue #280: `unequal` did not ask Z3 where `facts` was None.
    for ask in (dims.equal, dims.unequal):
        assert ask(a, b) == ask(a, b, Facts())
    for bound in (dims.never_negative, dims.never_positive):
        assert bound(dims.sub(a, b)) == bound(dims.sub(a, b), Facts())
    calls = (
        lambda **kw: sr.matmul(("a", a), (b, "b"), **kw),
        lambda **kw: sr.concatenate([("a", a), ("a", b)], 0, **kw),
        lambda **kw: sr.reshape((a, 3), (b, 3), **kw),
    )
    for call in calls:
        assert type(call()) is type(call(facts=Facts()))


def _refusal(answer: Any) -> Any:
    assert isinstance(answer, Refused), answer
    return answer.refusal


def test_a_joint_refusal_blames_the_axes_that_conflict() -> None:
    # Issue #280: the last axis in doubt was named, whether or not it took part.
    f = Facts().at_least("m", 3)
    assert _refusal(sr.broadcast(("n-1", "n-2"), ("2*n", "m"), ("n-2", 3), facts=f)).axis == -2
    joined = _refusal(sr.concatenate([("a+b", "a-b", "k", 1), (10, 3, "m", 1)], axis=3))
    assert (joined.axis, joined.sizes) == (None, ())
    assert "axes 0 and 1" in joined.message
    stacked = _refusal(sr.stack([("k", "a+b", "a-b"), ("m", 10, 3)]))
    assert stacked.axis is None and "axes 1 and 2" in stacked.message
    two = Facts().at_least("n", 2)
    wide = _refusal(sr.broadcast(("n", "n", "k"), (2, 3, "m"), facts=two))
    assert wide.axis is None and "axes -3 and -2" in wide.message
    to = _refusal(sr.broadcast_to(("n", "n", "k"), (2, 3, "m"), facts=two))
    assert to.axis is None and "axes -3 and -2" in to.message
    batch = _refusal(sr.matmul(("n", "n", "k", 2, 4), (2, 3, "m", 4, 5), facts=two))
    assert (batch.kind, batch.axis) == ("matmul-batch", None) and "axes -3 and -2" in batch.message
    likely = sr.broadcast(("n", "n", "k"), (2, 3, "m"))
    assert isinstance(likely, Unknown) and _refusal(likely.likely).axis is None


def test_a_name_the_facts_fix_is_bound_where_its_axis_no_longer_holds_it() -> None:
    # Issue #280: `n = 0` turns `n*m` into 0, which no longer mentions `m`.
    f = Facts().equal("m", 2)
    for patterns, shape in ((("n*m",), (0,)), (("n", "n*m"), (0, 0))):
        assert sr.match_shapes({"x": patterns}, {"x": shape}, facts=f) == Known(Bindings({"n": 0, "m": 2}))
    assert isinstance(sr.match_shapes({"x": ("n", "n*m")}, {"x": (0, 0)}), Unknown)


_ATOMS = st.sampled_from(["a", "b", "c", "a*b", "a*a", "b*c", "a//2", "(a+1)//2", "(a*b+1)//3", "c//3*b"])
_FORMULAS = st.lists(st.tuples(st.integers(-3, 4).filter(bool), _ATOMS), min_size=1, max_size=3)
_SIZES = [dict(zip("abc", sizes, strict=True)) for sizes in itertools.product(range(7), repeat=3)]


def _formula(terms: list[tuple[int, str]], extra: int) -> Dim:
    out: Dim = extra
    for times, text in terms:
        out = dims.add(out, dims.mul(times, dims.dim(text)))
    return out


def _at(size: Dim, sizes: dict[str, int]) -> int:
    return size if isinstance(size, int) else forms.evaluate(size, sizes)  # type: ignore[arg-type]


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.tuples(st.sampled_from("abc"), st.sampled_from(["==", "<=", ">=", "!="]),
                       st.one_of(st.integers(0, 6), _ATOMS)), max_size=4),
    _FORMULAS, st.integers(-6, 9), st.sampled_from(["==", "!=", "<=", ">=", "<", ">"]), st.integers(2, 6),
)
def test_proofs_hold_at_every_small_size(
    facts: list[tuple[str, str, int | str]], terms: list[tuple[int, str]], extra: int, op: str, divisor: int
) -> None:
    holds = {"==": int.__eq__, "!=": int.__ne__, "<=": int.__le__, ">=": int.__ge__, "<": int.__lt__, ">": int.__gt__}
    stated = tuple((who, relation, dims.dim(bound)) for who, relation, bound in facts)
    size = _formula(terms, extra)
    allowed = [s for s in _SIZES if all(holds[relation](s[who], _at(bound, s)) for who, relation, bound in stated)]
    if allowed:
        assert _smt.check_stated_sat(stated) is not False
    if _smt.prove_poly(stated, size, op, 0) is True:
        assert all(holds[op](_at(size, s), 0) for s in allowed)
    divides = _smt.prove_divides(stated, size, divisor)
    if divides is not None:
        assert all((_at(size, s) % divisor == 0) is divides for s in allowed)
    verdict, pinned = _smt.solve_unique([(size, 0)], "abc", stated=stated)
    solutions = [s for s in allowed if _at(size, s) == 0]
    assert not (verdict == "unsat" and solutions)
    assert all(s[name] == value for s in solutions for name, value in pinned.items())
