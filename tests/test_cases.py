"""The cases of an `Unknown`: conditions on the sizes, and the answer under each.

The oracle (`check` in `oracle.py`) holds the cases of every rule tested
there against NumPy, at every assignment of small sizes. This file checks
the table of the issue that asked for them, the algebra of conditions, and
what facts do to the cases.
"""
from __future__ import annotations

import itertools
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import Known, Refused, Unknown
from shaperules._cases import holding
from shaperules.cases import FALSE, TRUE, Divides, all_of, any_of, compare, divides, negate

from .oracle import EXCEPTIONS, call, check, empty, formulas, integers, seen, shapes
from .test_facts import facts
from .test_shape_rules import (
    RUNS,
    axis_arguments,
    counts,
    keys,
    optional_shapes,
    pad_widths,
    reps,
    reshape_targets,
    tensordot_axes,
)

N = sr.sym("n")

# The table of the issue: a call, its cases as printed, and the NumPy call.
TABLE: list[tuple[Callable[[], sr.Outcome[Any]], list[tuple[str, str]], Callable[[int], object]]] = [
    (
        lambda: sr.broadcast(("n",), (3,)),
        [("n == 3 or n == 1", "(3,)"), ("n != 1 and n != 3", "ValueError")],
        lambda n: np.broadcast_shapes((n,), (3,)),
    ),
    (
        lambda: sr.index(("n", 4), 0),
        [("n >= 1", "(4,)"), ("n == 0", "IndexError")],
        lambda n: empty((n, 4))[0],
    ),
    (
        lambda: sr.index(("n",), slice(1, None)),
        [("n >= 1", "(n-1,)"), ("n == 0", "(0,)")],
        lambda n: empty((n,))[1:],
    ),
    (
        lambda: sr.index(("n",), slice(None, 5)),
        [("n >= 5", "(5,)"), ("n <= 4", "(n,)")],
        lambda n: empty((n,))[:5],
    ),
    (
        lambda: sr.squeeze(("n", 3)),
        [("n == 1", "(3,)"), ("n != 1", "(n, 3)")],
        lambda n: np.squeeze(empty((n, 3))),
    ),
    (
        lambda: sr.reshape(("n",), (2, -1)),
        [("n % 2 == 0", "(2, n//2)"), ("n % 2 != 0", "ValueError")],
        lambda n: np.reshape(empty((n,)), (2, -1)),
    ),
    (
        lambda: sr.reshape(("n", 3, 4), ("n", -1)),
        [("n >= 1", "(n, 12)"), ("n == 0", "ValueError")],
        lambda n: np.reshape(empty((n, 3, 4)), (n, -1)),
    ),
]


@pytest.mark.parametrize(("rule", "rows", "numpy_call"), TABLE)
def test_the_table(
    rule: Callable[[], sr.Outcome[Any]], rows: list[tuple[str, str]], numpy_call: Callable[[int], object]
) -> None:
    answer = rule()
    assert isinstance(answer, Unknown) and answer.cases is not None
    written = [
        (str(case.when), case.then.refusal.raises if isinstance(case.then, Refused) else sr.fmt_shape(case.then.value))
        for case in answer.cases.expanded()
    ]
    assert written == rows
    # Each printed condition, evaluated as Python, says what NumPy does.
    for n in range(12):
        real = call(lambda n=n: numpy_call(n))  # type: ignore[misc]
        holding = [case for case in answer.cases.expanded() if eval(str(case.when), {}, {"n": n})]
        assert len(holding) == 1, n
        then = holding[0].then
        if isinstance(then, Refused):
            assert isinstance(real, EXCEPTIONS[then.refusal.raises]), (n, real)
        else:
            assert not isinstance(real, BaseException), (n, real)
            assert sr.substitute_shape(then.value, {"n": n}) == real, (n, real)
        valid = eval(str(answer.cases.valid), {}, {"n": n})
        assert valid == (not isinstance(real, BaseException)), n


def test_a_guard_from_an_unknown() -> None:
    answer = sr.broadcast(("n", "m"), (3, 4))
    assert isinstance(answer, Unknown) and answer.cases is not None
    assert str(answer.cases.valid) == "(n == 3 or n == 1) and (m == 4 or m == 1)"
    assert [len(split.cases) for split in answer.cases.splits] == [2, 2]


def test_the_places_are_joined_not_multiplied() -> None:
    answer = sr.broadcast(("n", "m", "k"), ("m", "k", "n"))
    assert isinstance(answer, Unknown) and answer.cases is not None
    assert len(answer.cases.splits) == 3
    every = answer.cases.expanded()
    assert 2 <= sum(isinstance(case.then, Known) for case in every) <= 8
    for sizes in ({"n": a, "m": b, "k": c} for a in range(3) for b in range(3) for c in range(3)):
        assert sum(case.when.holds(sizes) for case in every) == 1
        claimed = answer.cases.at(sizes)
        real = call(lambda sizes=sizes: np.broadcast_shapes(  # type: ignore[misc]
            (sizes["n"], sizes["m"], sizes["k"]), (sizes["m"], sizes["k"], sizes["n"])))
        assert isinstance(claimed, Refused) == isinstance(real, BaseException)
        if isinstance(claimed, Known):
            assert claimed.value == real


def test_what_writes_no_cases() -> None:
    # ANY has no condition, a run of axes is not in the trial, nor is a symbolic divisor.
    for answer in (
        sr.broadcast((sr.ANY,), (3,)),
        sr.broadcast(("*B", "n"), ("*B", "k")),
        sr.matmul((2, sr.ANY), ("m", 5)),
        sr.matmul(("*B", 2, "n"), ("*B", "m", 5)),
        sr.reshape(("n",), ("m", -1)),
    ):
        assert isinstance(answer, Unknown) and answer.cases is None, answer


def test_the_cases_change_nothing_a_client_read() -> None:
    answer = sr.index(("n", 4), 0)
    assert repr(answer) == "Unknown(reason='index 0 needs n to be at least 1', likely=Known(value=(4,)))"
    assert answer == Unknown("index 0 needs n to be at least 1", Known((4,)))


def test_the_cases_are_written_when_they_are_read() -> None:
    # Writing them can cost far more than the rule, and most callers never
    # read them: the answer holds what writes them until then.
    answer = sr.broadcast(("a",), ("b",), ("c",), ("d",))
    assert isinstance(answer, Unknown) and callable(answer._cases)
    cases = answer.cases
    assert cases is not None and answer._cases is cases and answer.cases is cases
    # Given facts, the rule reads them to answer, so they are written at once.
    given_facts = sr.broadcast(("n",), (3,), facts=sr.Facts().at_least("n", 2))
    assert isinstance(given_facts, Unknown) and not callable(given_facts._cases)


def test_the_cases_are_written_with_no_facts_set() -> None:
    # Read inside another rule given facts, they are what the rule wrote.
    answer = sr.reshape(("n",), (2, -1))
    one = sr.Facts().at_least("n", 4).at_most("n", 4)
    with_facts = sr.facts.uses_facts(lambda *, facts=None: answer.cases)(facts=one)  # type: ignore[misc]
    assert with_facts is not None and [str(c.when) for c in with_facts.expanded()] == ["n % 2 == 0", "n % 2 != 0"]


def test_an_answer_pickles_with_its_cases() -> None:
    answer = sr.broadcast(("n", "m"), (3, 4))
    again = pickle.loads(pickle.dumps(answer))
    assert again == answer and again.cases == answer.cases
    assert str(again.cases.valid) == "(n == 3 or n == 1) and (m == 4 or m == 1)"


# Conditions.


def test_a_comparison_of_one_name_is_spelled_as_a_bound() -> None:
    assert str(compare("2*n+1", ">=", 3)) == "n >= 1"
    assert str(compare("n", "<=", 0)) == "n == 0"
    assert str(compare("3*n", "<=", 7)) == "n <= 2"
    assert compare("n + 1", "==", 0) == FALSE
    assert compare("2*n", "==", 3) == FALSE
    assert compare("n", ">=", 0) == TRUE
    assert str(compare("n*m", "<=", 0)) == "m*n == 0"
    assert str(compare("n", "==", "m")) == "n == m"


def test_and_merges_what_is_said_of_one_name() -> None:
    assert str(all_of(compare("n", "!=", 0), compare("n", "!=", 1))) == "n >= 2"
    assert str(all_of(compare("n", ">=", 2), compare("n", "<=", 2))) == "n == 2"
    assert all_of(compare("n", ">=", 3), compare("n", "<=", 2)) == FALSE
    assert str(all_of(compare("n", "!=", 1), compare("n", "==", 0))) == "n == 0"
    assert str(all_of(compare("n", "!=", 3), compare("m", ">=", 1), compare("n", "<=", 4))) == (
        "n <= 4 and n != 3 and m >= 1"
    )


def test_or_with_a_condition_and_its_opposite_is_true() -> None:
    assert any_of(compare("n", ">=", 1), compare("n", "==", 0)) == TRUE
    assert any_of() == FALSE
    assert all_of() == TRUE


def test_negation() -> None:
    assert str(negate(any_of(compare("n", "==", 3), compare("n", "==", 1)))) == "n != 1 and n != 3"
    assert str(~compare("n", ">=", 5)) == "n <= 4"
    assert str(~divides("n", 2)) == "n % 2 != 0"
    assert str(~(compare("n", "==", 1) & compare("m", "==", 1))) == "n != 1 or m != 1"


def test_printing_groups_what_python_would_read_otherwise() -> None:
    both = all_of(any_of(compare("n", "==", 3), compare("n", "==", 1)), compare("m", ">=", 1))
    assert str(both) == "(n == 3 or n == 1) and m >= 1"
    either = any_of(all_of(compare("n", "!=", 1), compare("m", "==", "n")), compare("n", "==", 1))
    assert str(either) == "(n != 1 and m == n) or n == 1"
    assert str(divides("n + 1", 2)) == "(n+1) % 2 == 0"
    assert str(divides("(n+1)//2", 3)) == "((n+1)//2) % 3 == 0"


def test_divides() -> None:
    assert divides("4*n", 2) == TRUE
    assert divides("4*n + 1", 2) == FALSE
    assert divides("n", 1) == TRUE
    assert isinstance(divides("n*m", 2), Divides)
    with pytest.raises(ValueError):
        divides("n", 0)


def test_a_condition_cannot_mention_any() -> None:
    with pytest.raises(ValueError):
        compare(sr.ANY, "==", 1)
    with pytest.raises(ValueError):
        compare("n", "<", 1)


@st.composite
def conditions(draw: st.DrawFn, depth: int = 2) -> sr.Condition:
    """A condition over the oracle's names."""
    a = draw(formulas(hidden=()))
    if depth == 0 or draw(st.booleans()):
        if draw(st.integers(0, 4)) == 0:
            return divides(a, draw(st.integers(2, 3)))
        b = draw(st.one_of(st.integers(0, 4).map(str), formulas(hidden=())))
        return compare(a, draw(st.sampled_from(["==", "!=", "<=", ">="])), b)
    parts = draw(st.lists(conditions(depth - 1), min_size=1, max_size=3))
    join = draw(st.sampled_from([all_of, any_of, lambda *c: negate(all_of(*c))]))
    return join(*parts)  # type: ignore[no-any-return]


@RUNS
@given(conditions())
def test_a_condition_says_what_its_text_says(condition: sr.Condition) -> None:
    """The simplified condition, its negation and its text agree with each other at every small assignment."""
    opposite = negate(condition)
    for n in range(4):
        for m in range(4):
            for k in range(4):
                sizes = {"n": n, "m": m, "k": k}
                held = condition.holds(sizes)
                assert eval(str(condition), {}, sizes) == held, (condition, sizes)
                assert opposite.holds(sizes) != held, (condition, opposite, sizes)


def test_negation_holds_where_the_condition_does_not() -> None:
    # A size below 0 is no size, so `n - 3 >= 0` and its opposite are read over names only.
    condition = compare("n - 3", ">=", 1)
    assert str(condition) == "n >= 4"
    assert str(negate(condition)) == "n <= 3"


# Facts.


def test_facts_settle_a_condition() -> None:
    condition = compare("n", ">=", 1)
    assert condition.under() is None
    assert condition.under(sr.Facts().at_least("n", 2)) is True
    assert condition.under(sr.Facts().at_most("n", 0)) is False
    assert divides("n", 2).under(sr.Facts().at_least("n", 4).at_most("n", 4)) is True
    assert any_of(compare("n", "==", 3), compare("n", "==", 1)).under(sr.Facts().at_least("n", 4)) is False


def test_a_bound_is_a_fact_for_its_branch() -> None:
    branch = all_of(compare("n", ">=", 1), compare("k", "<=", "n"))
    f = branch.as_facts()
    assert f == sr.Facts().at_least("n", 1).at_most("k", "n")
    assert compare("n", "==", 3).as_facts() == sr.Facts().at_least("n", 3).at_most("n", 3)
    assert compare("n", "==", "m").as_facts() == sr.Facts().at_most("n", "m").at_most("m", "n")
    assert compare("n", ">=", 2).as_facts(sr.Facts().at_most("k", 3)) == sr.Facts().at_most("k", 3).at_least("n", 2)
    # Non-bound facts: `!=`, divisibility and a name equal to a formula.
    assert compare("n", "!=", 1).as_facts() == sr.Facts().not_equal("n", 1)
    assert divides("a", 4).as_facts() == sr.Facts().multiple_of("a", 4)
    assert divides("2*a", 4).as_facts() == sr.Facts().multiple_of("a", 2)
    assert compare("b", "==", "2*c").as_facts() == sr.Facts().equal("b", "2*c")
    assert compare("2*c", "==", "b").as_facts() == sr.Facts().equal("b", "2*c")
    joined = all_of(compare("n", "!=", 1), divides("a", 4), compare("b", "==", "2*c")).as_facts()
    assert joined == sr.Facts().not_equal("n", 1).multiple_of("a", 4).equal("b", "2*c")
    # Conditions facts still cannot express: disjunctions, non-divisibility, general inequalities.
    assert any_of(compare("n", "==", 3), compare("n", "==", 1)).as_facts() is None
    assert (~divides("n", 2)).as_facts() is None
    assert compare("n", "!=", "m").as_facts() == sr.Facts().not_equal("n", "m")
    assert compare("n + 1", "!=", "2*m").as_facts() is None
    assert compare("2*b", "==", "3*c").as_facts() is None
    with pytest.raises(ValueError):
        compare("n", "<=", 2).as_facts(sr.Facts().at_least("n", 5))
    with pytest.raises(ValueError):
        divides("n", 4).as_facts(sr.Facts().equal("n", 6))
    with pytest.raises(ValueError):
        compare("n", "!=", 1).as_facts(sr.Facts().equal("n", 1))


def test_non_bound_facts_settle_cases_and_branches() -> None:
    sq = sr.squeeze(("n", 3))
    assert isinstance(sq, Unknown) and sq.cases is not None
    not_one = sq.cases.expanded()[1].when.as_facts()
    assert not_one == sr.Facts().not_equal("n", 1)
    assert sq.cases.under(not_one) == Known((N, 3))
    assert sr.squeeze(("n", 3), facts=not_one) == Known((N, 3))

    rsh = sr.reshape(("n",), (4, -1))
    assert isinstance(rsh, Unknown) and rsh.cases is not None
    by_four = rsh.cases.expanded()[0].when.as_facts()
    assert by_four == sr.Facts().multiple_of("n", 4)
    assert rsh.cases.under(by_four) == Known((4, sr.dims.floordiv(N, 4)))
    assert sr.reshape(("n",), (4, -1), facts=by_four) == Known((4, sr.dims.floordiv(N, 4)))

    even = sr.Facts().equal("b", "2*c")
    rsh_b = sr.reshape(("b",), (2, -1))
    assert isinstance(rsh_b, Unknown) and rsh_b.cases is not None
    assert rsh_b.cases.under(even) == Known((2, sr.dims.floordiv("b", 2)))

    # Multiple exclusions and bounds exhaust a broadcast split.
    bc = sr.broadcast(("m",), (3,))
    assert isinstance(bc, Unknown) and bc.cases is not None
    narrow = sr.Facts().at_least("m", 1).at_most("m", 3).not_equal("m", 2)
    assert bc.cases.under(narrow) == Known((3,))
    assert sr.broadcast(("m",), (3,), facts=narrow) == Known((3,))
    assert any_of(compare("m", "==", 1), compare("m", "==", 3)).under(narrow) is True
    assert all_of(compare("m", "!=", 1), compare("m", "!=", 3)).under(narrow) is False
    assert divides("n", 4).under(sr.Facts().multiple_of("n", 4)) is True
    assert divides("n + 1", 4).under(sr.Facts().multiple_of("n", 2)) is False
    # Pairwise `not_equal` settles `==`, `!=`, and strict inequalities through Z3.
    neq = sr.Facts().not_equal("n", "m")
    assert compare("n", "!=", "m").under(neq) is True
    assert compare("n", "==", "m").under(neq) is False
    assert compare("n", ">=", "m + 1").under(sr.Facts().at_most("m", "n").not_equal("m", "n")) is True
    bc_nm = sr.broadcast(("n",), ("m",))
    assert isinstance(bc_nm, Unknown) and bc_nm.cases is not None
    assert isinstance(bc_nm.cases.under(sr.Facts().at_least("n", 2).at_least("m", 2).not_equal("n", "m")), Refused)


@RUNS
@given(conditions(), facts())
def test_as_facts_and_under_agree_with_holds(condition: sr.Condition, f: sr.Facts) -> None:
    """`as_facts` matches `holds` at every small assignment, and `under` never disagrees with it."""
    from shaperules.facts import Contradiction

    every = [{"n": n, "m": m, "k": k} for n in range(4) for m in range(4) for k in range(4)]
    verdict = condition.under(f)
    if verdict is not None:
        for sizes in every:
            if f.holds(sizes):
                assert condition.holds(sizes) is verdict, (condition, f, sizes, verdict)
    try:
        combined = condition.as_facts(f)
    except Contradiction:
        assert not any(f.holds(sizes) and condition.holds(sizes) for sizes in every), (condition, f)
        return
    if combined is not None:
        for sizes in every:
            assert combined.holds(sizes) is (f.holds(sizes) and condition.holds(sizes)), (condition, f, combined, sizes)


def test_a_rule_given_facts_takes_the_one_case_left() -> None:
    four = sr.Facts().at_least("n", 4).at_most("n", 4)
    plain = sr.reshape(("n",), (2, -1))
    assert isinstance(plain, Unknown) and plain.cases is not None
    # The rule's own checks do not see that 4 is even; its cases do.
    assert plain.cases.under(four) == Known((2, sr.dims.floordiv(N, 2)))
    assert sr.reshape(("n",), (2, -1), facts=four) == Known((2, sr.dims.floordiv(N, 2)))


def test_facts_narrow_the_cases_they_do_not_settle() -> None:
    answer = sr.broadcast(("n",), ("m",), facts=sr.Facts().at_least("n", 2))
    assert isinstance(answer, Unknown) and answer.cases is not None
    assert [str(case.when) for case in answer.cases.expanded()] == ["m == 1 or m == n", "m != 1 and m != n"]


def test_squeeze_reads_its_facts_through_the_cases() -> None:
    one = sr.Facts().at_least("n", 1).at_most("n", 1)
    assert sr.squeeze(("n", 3), facts=one) == Known((3,))
    assert sr.squeeze(("n", 3), facts=sr.Facts().at_least("n", 2)) == Known((N, 3))
    assert sr.squeeze(("n", 3), 0, facts=one) == Known((3,))
    assert isinstance(sr.squeeze(("n", 3), 0, facts=sr.Facts().at_least("n", 2)), Refused)


def test_the_cases_left_may_give_one_answer() -> None:
    # `a[3:]` on `m + 2` is `m - 1` or 0; with `m <= 1` both are 0.
    plain = sr.index(("m + 2",), slice(3, None))
    assert isinstance(plain, Unknown) and plain.cases is not None
    assert plain.cases.under(sr.Facts().at_most("m", 1)) == Known((0,))


# Q5: facts applied by dropping the cases they rule out, held against NumPy.


def _through_cases(plain: sr.Outcome[Any], f: sr.Facts) -> sr.Outcome[Any]:
    """The answer the cases give under the facts, in the form `check` reads."""
    if not isinstance(plain, Unknown) or plain.cases is None:
        return plain
    narrowed = plain.cases.under(f)
    return narrowed if not isinstance(narrowed, sr.Cases) else holding(Unknown("narrowed"), narrowed)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=2, max_size=3), facts())
def test_broadcast_through_the_cases(operands: list[tuple[str, ...]], f: sr.Facts) -> None:
    answer = _through_cases(sr.broadcast(*[seen(s) for s in operands]), f)
    check(answer, operands, lambda real: np.broadcast_shapes(*real), likely=False, facts=f)


@RUNS
@given(shapes(), keys, facts())
def test_index_through_the_cases(shape: tuple[str, ...], key: Any, f: sr.Facts) -> None:
    answer = _through_cases(sr.index(seen(shape), key), f)
    check(answer, [shape], lambda real: empty(real[0])[key], likely=False, facts=f)


@RUNS
@given(shapes(), axis_arguments, facts())
def test_squeeze_through_the_cases(shape: tuple[str, ...], axis: Any, f: sr.Facts) -> None:
    answer = _through_cases(sr.squeeze(seen(shape), axis), f)
    check(answer, [shape], lambda real: np.squeeze(empty(real[0]), axis=axis), likely=False, facts=f)


@RUNS
@given(shapes(max_rank=3), reshape_targets(), facts())
def test_reshape_through_the_cases(shape: tuple[str, ...], target: tuple[str | int, ...], f: sr.Facts) -> None:
    asked = [-1 if d == -1 else seen([d])[0] for d in target]
    answer = _through_cases(sr.reshape(seen(shape), asked), f)
    named = [d for d in target if d != -1]

    def numpy_call(real: list[tuple[int, ...]]) -> object:
        rest = iter(real[1])
        return np.reshape(empty(real[0]), tuple(-1 if d == -1 else next(rest) for d in target))

    check(answer, [shape, tuple(named)], numpy_call, likely=False, facts=f)


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_matmul_through_the_cases(a: tuple[str, ...], b: tuple[str, ...], f: sr.Facts) -> None:
    answer = _through_cases(sr.matmul(seen(a), seen(b)), f)
    check(answer, [a, b], lambda real: np.matmul(empty(real[0]), empty(real[1])), likely=False, facts=f)


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_dot_through_the_cases(a: tuple[str, ...], b: tuple[str, ...], f: sr.Facts) -> None:
    answer = _through_cases(sr.dot(seen(a), seen(b)), f)
    check(answer, [a, b], lambda real: np.dot(empty(real[0]), empty(real[1])), likely=False, facts=f)


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), facts())
def test_inner_through_the_cases(a: tuple[str, ...], b: tuple[str, ...], f: sr.Facts) -> None:
    answer = _through_cases(sr.inner(seen(a), seen(b)), f)
    check(answer, [a, b], lambda real: np.inner(empty(real[0]), empty(real[1])), likely=False, facts=f)


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), integers(-4, 3), facts())
def test_vecdot_through_the_cases(a: tuple[str, ...], b: tuple[str, ...], axis: int, f: sr.Facts) -> None:
    answer = _through_cases(sr.vecdot(seen(a), seen(b), axis), f)
    check(answer, [a, b], lambda real: np.vecdot(empty(real[0]), empty(real[1]), axis=axis), likely=False, facts=f)


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=3), tensordot_axes, facts())
def test_tensordot_through_the_cases(a: tuple[str, ...], b: tuple[str, ...], axes: object, f: sr.Facts) -> None:
    plain = sr.tensordot(seen(a), seen(b), axes)  # type: ignore[arg-type]
    if isinstance(plain, Unknown) and "depends on the NumPy version" in plain.reason:
        return
    answer = _through_cases(plain, f)
    check(
        answer,
        [a, b],
        lambda real: np.tensordot(empty(real[0]), empty(real[1]), axes),  # type: ignore[arg-type]
        likely=False,
        facts=f,
    )


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=1, max_size=3), st.one_of(st.none(), integers(-3, 3)), facts())
def test_concatenate_through_the_cases(operands: list[tuple[str, ...]], axis: int | None, f: sr.Facts) -> None:
    answer = _through_cases(sr.concatenate([seen(s) for s in operands], axis), f)
    check(answer, operands, lambda real: np.concatenate([empty(s) for s in real], axis=axis), likely=False, facts=f)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=1, max_size=3), integers(-4, 4), facts())
def test_stack_through_the_cases(operands: list[tuple[str, ...]], axis: int, f: sr.Facts) -> None:
    answer = _through_cases(sr.stack([seen(s) for s in operands], axis), f)
    check(answer, operands, lambda real: np.stack([empty(s) for s in real], axis=axis), likely=False, facts=f)


@RUNS
@given(
    st.lists(shapes(max_rank=3), min_size=1, max_size=3),
    st.sampled_from(["hstack", "vstack", "column_stack", "dstack"]),
    facts(),
)
def test_the_stacks_through_the_cases(operands: list[tuple[str, ...]], name: str, f: sr.Facts) -> None:
    answer = _through_cases(getattr(sr, name)([seen(s) for s in operands]), f)
    check(answer, operands, lambda real: getattr(np, name)([empty(s) for s in real]), likely=False, facts=f)


@RUNS
@given(shapes(max_rank=3), shapes(max_rank=4), facts())
def test_broadcast_to_through_the_cases(shape: tuple[str, ...], target: tuple[str, ...], f: sr.Facts) -> None:
    answer = _through_cases(sr.broadcast_to(seen(shape), seen(target)), f)
    check(answer, [shape, target], lambda real: np.broadcast_to(empty(real[0]), real[1]), likely=False, facts=f)


@RUNS
@given(shapes(), axis_arguments, st.booleans(), facts())
def test_reduce_through_the_cases(shape: tuple[str, ...], axis: Any, keepdims: bool, f: sr.Facts) -> None:
    answer = _through_cases(sr.reduce(seen(shape), axis, keepdims, needs_elements=True), f)
    check(answer, [shape], lambda real: np.max(empty(real[0]), axis=axis, keepdims=keepdims), likely=False, facts=f)


@RUNS
@given(shapes(), st.one_of(st.none(), integers(-4, 3)), st.booleans(), facts())
def test_arg_reduce_through_the_cases(shape: tuple[str, ...], axis: int | None, keepdims: bool, f: sr.Facts) -> None:
    answer = _through_cases(sr.arg_reduce(seen(shape), axis, keepdims), f)
    check(
        answer,
        [shape],
        lambda real: np.argmax(empty(real[0]), axis=axis, keepdims=keepdims),  # type: ignore[call-overload]
        likely=False,
        facts=f,
    )


@RUNS
@given(
    st.sampled_from(["max", "min", "argmax", "argmin", "ptp", "average", "quantile"]),
    shapes(max_rank=3),
    axis_arguments,
    st.booleans(),
    facts(),
)
# NumPy 2.1 to 2.4 raise ValueError here and 2.5 gives (0,): Unknown for known sizes, held to the NumPy installed (#229)
@example("quantile", ("0",), (), False, sr.Facts())
@example("quantile", ("0", "0", "0"), (), False, sr.Facts())
def test_reduce_shape_through_the_cases(
    name: str, shape: tuple[str, ...], axis: Any, keepdims: bool, f: sr.Facts
) -> None:
    answer = _through_cases(sr.reduce_shape(name, seen(shape), axis, keepdims), f)

    def numpy_call(real: list[tuple[int, ...]]) -> object:
        arr = empty(real[0], dtype="float64")
        if name == "quantile":
            return np.quantile(arr, 0.5, axis=axis, keepdims=keepdims)
        return getattr(np, name)(arr, axis=axis, keepdims=keepdims)

    check(answer, [shape], numpy_call, likely=False, facts=f)


@RUNS
@given(shapes(max_rank=3), st.integers(-1, 3), integers(-3, 2), optional_shapes, optional_shapes, facts())
def test_diff_through_the_cases(
    shape: tuple[str, ...], n: int, axis: int, prepend: tuple[str, ...] | None, append: tuple[str, ...] | None,
    f: sr.Facts,
) -> None:
    answer = _through_cases(
        sr.diff(
            seen(shape), n, axis, None if prepend is None else seen(prepend), None if append is None else seen(append)
        ),
        f,
    )
    inputs = [s for s in (shape, prepend, append) if s is not None]

    def numpy_call(real: list[tuple[int, ...]]) -> object:
        values = iter(real)
        first = empty(next(values))
        keywords: dict[str, Any] = {}
        if prepend is not None:
            keywords["prepend"] = empty(next(values))
        if append is not None:
            keywords["append"] = empty(next(values))
        return np.diff(first, n=n, axis=axis, **keywords)

    check(answer, inputs, numpy_call, likely=False, facts=f)


@RUNS
@given(shapes(max_rank=3), reps, facts())
def test_tile_through_the_cases(shape: tuple[str, ...], repetitions: object, f: sr.Facts) -> None:
    answer = _through_cases(sr.tile(seen(shape), repetitions), f)  # type: ignore[arg-type]
    check(answer, [shape], lambda real: np.tile(empty(real[0]), repetitions), likely=False, facts=f)  # type: ignore[arg-type]


@RUNS
@given(shapes(max_rank=3), counts, st.one_of(st.none(), integers(-3, 2)), facts())
def test_repeat_through_the_cases(shape: tuple[str, ...], repeats: object, axis: int | None, f: sr.Facts) -> None:
    answer = _through_cases(sr.repeat(seen(shape), repeats, axis), f)  # type: ignore[arg-type]
    check(
        answer,
        [shape],
        lambda real: np.repeat(empty(real[0]), repeats, axis=axis),  # type: ignore[call-overload]
        likely=False,
        facts=f,
    )


@RUNS
@given(
    shapes(max_rank=3),
    pad_widths,
    st.sampled_from(["constant", "edge", "reflect", "wrap", "empty", "maximum"]),
    facts(),
)
def test_pad_through_the_cases(shape: tuple[str, ...], pad_width: object, mode: str, f: sr.Facts) -> None:
    answer = _through_cases(sr.pad(seen(shape), pad_width, mode), f)  # type: ignore[arg-type]
    check(
        answer,
        [shape],
        lambda real: np.pad(empty(real[0]), pad_width, mode=mode),  # type: ignore[call-overload]
        likely=False,
        facts=f,
    )


# Q4: the likely reading is one of the cases, outside slices.


def _likely_is_a_case(answer: sr.Outcome[Any]) -> None:
    if not isinstance(answer, Unknown) or answer.cases is None or answer.likely is None:
        return
    if isinstance(answer.likely, Known) and any(d is sr.ANY for d in answer.likely.value):
        return
    if np.prod([len(split.cases) for split in answer.cases.splits]) > 256:
        return
    every = answer.cases.expanded()
    if not any(isinstance(case.then, Known) for case in every):
        # NumPy raises wherever the operands are sizes: a likely shape is about none of them.
        return
    if isinstance(answer.likely, Refused):
        assert any(isinstance(case.then, Refused) for case in every), answer
    else:
        assert any(_same(case, answer.likely.value) for case in every), (answer, every)


def _same(case: sr.Case[Any], shape: sr.Shape) -> bool:
    """Whether a case's shape is this one where the case holds: `n == 1` makes `(n,)` the shape `(1,)`."""
    if not isinstance(case.then, Known) or len(case.then.value) != len(shape):
        return False
    fixed = case.when.pins()
    return case.then.value == tuple(sr.substitute(d, fixed) for d in shape)


@RUNS
@given(st.lists(shapes(max_rank=3), min_size=2, max_size=3), shapes(), keys, axis_arguments)
def test_the_likely_reading_is_a_case(
    operands: list[tuple[str, ...]], shape: tuple[str, ...], key: Any, axis: Any
) -> None:
    _likely_is_a_case(sr.broadcast(*[seen(s) for s in operands]))
    # The likely reading of a slice can be a length no axis gives (`a[-1:2]` on `2*k + 1`
    # is likely `2 - 2*k`), and is not checked: the cases of a slice are.
    if not any(isinstance(item, slice) for item in (key if isinstance(key, tuple) else (key,))):
        _likely_is_a_case(sr.index(seen(shape), key))
    _likely_is_a_case(sr.squeeze(seen(shape), axis))
    _likely_is_a_case(sr.reshape(seen(shape), (2, -1)))
    _likely_is_a_case(sr.reshape(seen(shape), seen(shape[::-1])))
    a, b = seen(operands[0]), seen(operands[1])
    _likely_is_a_case(sr.matmul(a, b))
    _likely_is_a_case(sr.dot(a, b))
    _likely_is_a_case(sr.inner(a, b))
    _likely_is_a_case(sr.vecdot(a, b))
    _likely_is_a_case(sr.tensordot(a, b, 1))
    _likely_is_a_case(sr.concatenate([a, b], axis=0))
    _likely_is_a_case(sr.stack([a, b], axis=0))
    _likely_is_a_case(sr.hstack([a, b]))
    _likely_is_a_case(sr.vstack([a, b]))
    _likely_is_a_case(sr.column_stack([a, b]))
    _likely_is_a_case(sr.dstack([a, b]))
    _likely_is_a_case(sr.broadcast_to(a, b))
    _likely_is_a_case(sr.reduce(seen(shape), axis, needs_elements=True))
    _likely_is_a_case(sr.arg_reduce(seen(shape)))
    _likely_is_a_case(sr.tile(seen(shape), (-1,)))
    _likely_is_a_case(sr.repeat(seen(shape), -1))
    _likely_is_a_case(sr.repeat(seen(shape), [1, 2]))
    _likely_is_a_case(sr.pad(seen(shape), 1, mode="reflect"))


def test_a_size_of_as_many_terms_as_a_size_keeps_is_compared() -> None:
    # A difference of 64 terms and one more is more than a size keeps, and is compared all the same (#151).
    wide = "+".join(f"x{i}" for i in range(64))
    assert len(sr.dim(wide).terms) == 64  # type: ignore[union-attr]
    for answer in (sr.squeeze((wide, 3)), sr.broadcast((wide,), ("n",), facts=sr.Facts().at_least("n", 1))):
        assert isinstance(answer, Unknown)
        assert answer.cases is not None and answer.cases.expanded()
    same = compare(wide, "==", "n")
    assert same.holds({**{f"x{i}": 1 for i in range(64)}, "n": 64})
    assert not same.holds({**{f"x{i}": 0 for i in range(64)}, "n": 1})
    assert compare(wide, ">=", wide) == TRUE
    assert str(compare(wide, ">=", "n")) == f"{sr.fmt(wide)} >= n"


def test_a_condition_past_the_term_limit_is_negated_and_joined() -> None:
    # Issue #187: the negation of `n <= x0 + ... + x63` holds 65 terms on the right, which `sub` read as ANY.
    wide = "+".join(f"x{i}" for i in range(64))
    small, large = compare("n", "<=", wide), compare("n", ">=", wide)
    other = compare("m", ">=", 3)
    for c in (small, large):
        opposite = ~c
        assert opposite == negate(c) and ~opposite == c
        assert c | opposite == TRUE and any_of(c, opposite) == TRUE and any_of(opposite, c) == TRUE
        assert c | other == any_of(c, other) != TRUE
        assert ~(c & other) == any_of(opposite, ~other)
        for n, m in itertools.product((62, 63, 64, 65, 66), (2, 3)):
            sizes = {**{f"x{i}": 1 for i in range(64)}, "n": n, "m": m}
            assert opposite.holds(sizes) is not c.holds(sizes)
            assert (c | other).holds(sizes) is (c.holds(sizes) or other.holds(sizes))
            assert (~(c | other)).holds(sizes) is not (c | other).holds(sizes)
    assert str(~small) == f"n >= {sr.fmt(wide)}+1" and str(~large) == f"n <= {sr.fmt(wide)}-1"
    # The facts bound the difference of 65 terms, which was ANY and bounded nothing.
    facts = sr.Facts().at_least("n", 100)
    for i in range(64):
        facts = facts.at_most(f"x{i}", 1)
    assert small.under(facts) is False and (~small).under(facts) is True
    assert large.under(facts) is True and (~large).under(facts) is False
    assert facts.bounds(sr.forms.sub(sr.forms.atom("n"), sr.dim(wide))) == (36, None)  # type: ignore[arg-type]
    # Where `n <= x0`, only the bounds of the difference, of 65 terms, part `x0 + ... + x62 + 1` from `n`.
    under = sr.Facts().at_most("n", "x0")
    narrow = "+".join(f"x{i}" for i in range(63)) + "+1"
    assert sr.dims.unequal(narrow, "n", under) and sr.dims.unequal("n", narrow, under)
    assert compare(narrow, "!=", "n").under(under) is True


def test_a_name_python_does_not_read_is_printed_between_backticks() -> None:
    picked = sr.index(("n",), sr.Mask(("n",)))
    assert isinstance(picked, Known)
    (count,) = picked.value
    name = sr.fmt(count)
    answer = sr.broadcast(picked.value, (3,))
    assert isinstance(answer, Unknown) and answer.cases is not None
    guard = answer.cases.valid
    assert str(guard) == f"`{name}` == 3 or `{name}` == 1"
    # Python refuses the text, where without the backticks it read `k#1` as `k`.
    with pytest.raises(SyntaxError):
        eval(str(guard), {}, {})
    shown = name.replace("#", "_")
    assert guard.text(lambda n: n.replace("#", "_")) == f"{shown} == 3 or {shown} == 1"
    assert guard.holds({name: 3}) and not guard.holds({name: 5})
    assert str(divides(sr.dims.add(count, 1), 2)) == f"(`{name}`+1) % 2 == 0"
    assert str(compare("pkg.mod.N", ">=", 1)) == "pkg.mod.N >= 1"


def test_a_condition_on_a_fresh_name_is_a_fact() -> None:
    # Issue #164: `as_facts` read the name `k#1` back as text, which `parse` refuses.
    k = sr.fresh("k")
    name = sr.fmt(k)
    f = compare("m", "==", k).as_facts()
    assert f == sr.Facts().equal("m", k)
    assert f is not None and f.holds({"m": 2, name: 2}) and not f.holds({"m": 2, name: 3})
    assert compare(k, "<=", "m").as_facts() == sr.Facts().at_most(k, "m")
    assert compare(k, ">=", 2).as_facts() == sr.Facts().at_least(k, 2)


def test_a_case_the_facts_cannot_read_is_not_taken_for_a_contradiction() -> None:
    # Issue #164: a case over `k#1` was dropped as contradicting the facts, and the answer was a wrong `Known`.
    k = sr.fresh("k")
    f = sr.Facts().equal("m", 4)
    answer = sr.index((sr.dims.sub(k, 1),), slice(None, sr.dim("m")), facts=f)
    assert isinstance(answer, Unknown) and answer.cases is not None
    assert answer.cases.at({sr.fmt(k): 2, "m": 4}) == Known((1,)) == Known(np.zeros(2 - 1)[:4].shape)
    assert answer.cases.at({sr.fmt(k): 9, "m": 4}) == Known((4,)) == Known(np.zeros(9 - 1)[:4].shape)


def test_a_name_python_reads_as_a_constant_is_printed_between_backticks() -> None:
    # Issue #164: Python reads `__debug__` as a constant, so `__debug__ == 1` was True at every size.
    answer = sr.squeeze((sr.sym("__debug__"), 3))
    assert isinstance(answer, Unknown) and answer.cases is not None
    when = answer.cases.expanded()[0].when
    assert str(when) == "`__debug__` == 1"
    assert not when.holds({"__debug__": 5})
    with pytest.raises(SyntaxError):
        eval(str(when), {}, {"__debug__": 5})
    assert str(compare("pkg.__debug__", ">=", 1)) == "pkg.__debug__ >= 1"
    # Every other name Python's builtins hold is read as given, or is a keyword, which is between backticks.
    import builtins
    import keyword

    for name in dir(builtins):
        if name.isidentifier() and not keyword.iskeyword(name):
            text = str(compare(sr.sym(name), "==", 7))
            if not text.startswith("`"):
                assert eval(text, {}, {name: 7}) is True, name


@pytest.mark.parametrize("depth", [400, 1000, 3000])
def test_conditions_nested_deep_print_and_join(depth: int) -> None:
    # Issue #164: `str()` raised `RecursionError` from about 400 deep, and `&` itself from about 1000.
    def nested() -> Any:
        c = compare("n", ">=", 1)
        for i in range(depth):
            part = compare(f"x{i}", "==", i % 3)
            c = (c & part) if i % 2 else (c | part)
        return c

    c, again = nested(), nested()
    # Built twice, the two are equal part by part, and compared without recursion.
    assert c == again and c is not again and not (c != again)
    text = str(c)
    assert text.count("(") == text.count(")") and text.startswith("(" * (depth - 2))
    assert ~c != c and hash(c) == hash(type(c)(c.parts))
    # Shallow enough for Python's parser, the text evaluates as `holds` does.
    shallow = compare("n", ">=", 1)
    for i in range(40):
        part = compare(f"x{i}", "==", i % 3)
        shallow = (shallow & part) if i % 2 else (shallow | part)
    for sizes in ({"n": 1, **{f"x{i}": 0 for i in range(40)}}, {"n": 0, **{f"x{i}": i % 3 for i in range(40)}}):
        assert eval(str(shallow), {}, dict(sizes)) == shallow.holds(sizes)


def test_a_deep_condition_pickles_with_its_hash_made_again() -> None:
    c = any_of(all_of(compare("n", ">=", 1), compare("m", "==", 2)), compare("k", "==", 0))
    again = pickle.loads(pickle.dumps(c))
    assert again == c and hash(again) == hash(c) and {c: 1}[again] == 1


def test_broadcast_to_a_target_of_1_says_must_be_1_once() -> None:
    # Issue #164: the reason said "must be 1 or 1".
    answer = sr.broadcast_to(("m-2",), (1,))
    assert isinstance(answer, Unknown)
    assert answer.reason == "size m-2 at axis -1 must be 1"
    other = sr.broadcast_to(("m-2",), (3,))
    assert isinstance(other, Unknown) and other.reason == "size m-2 at axis -1 must be 3 or 1"
    with pytest.raises(ValueError):
        np.broadcast_to(np.zeros(3 - 2 + 1), (1,))


def test_product_cases() -> None:
    # matmul checks inner sizes before batch axes.
    mm = sr.matmul(("b", 2, "d"), (3, "e", 5))
    assert isinstance(mm, Unknown) and mm.cases is not None
    assert str(mm.cases.valid) == "d == e and (b == 3 or b == 1)"
    assert mm.cases.at({"b": 1, "d": 4, "e": 4}) == Known((3, 2, 5))
    core_bad = mm.cases.at({"b": 2, "d": 4, "e": 5})
    batch_bad = mm.cases.at({"b": 2, "d": 4, "e": 4})
    assert isinstance(core_bad, Refused) and core_bad.refusal.kind == "matmul-core"
    assert isinstance(batch_bad, Refused) and batch_bad.refusal.kind == "matmul-batch"

    # Where batch already refuses and core is in doubt, core still decides which refusal holds.
    both_bad = sr.matmul((2, 1, 4), (3, "m", 5))
    assert isinstance(both_bad, Unknown) and both_bad.cases is not None
    assert both_bad.cases.valid == FALSE
    at_other = both_bad.cases.at({"m": 2})
    at_four = both_bad.cases.at({"m": 4})
    assert isinstance(at_other, Refused) and at_other.refusal.kind == "matmul-core"
    assert isinstance(at_four, Refused) and at_four.refusal.kind == "matmul-batch"
    # Narrowing with facts that leave `m` open keeps both refusals in order.
    open_under = both_bad.cases.under(sr.Facts().at_least("m", 1))
    assert isinstance(open_under, sr.Cases)
    assert isinstance(open_under.at({"m": 2}), Refused) and open_under.at({"m": 2}).refusal.kind == "matmul-core"  # type: ignore[union-attr]
    assert isinstance(open_under.at({"m": 4}), Refused) and open_under.at({"m": 4}).refusal.kind == "matmul-batch"  # type: ignore[union-attr]
    settled_four = both_bad.cases.under(sr.Facts().equal("m", 4))
    assert isinstance(settled_four, Refused) and settled_four.refusal.kind == "matmul-batch"

    # dot and inner keep the unsummed axes and check the summed pair.
    d = sr.dot((2, "k"), (4, "m", 5))
    assert isinstance(d, Unknown) and d.cases is not None
    assert str(d.cases.valid) == "k == m"
    assert d.cases.at({"k": 3, "m": 3}) == Known((2, 4, 5))
    d_bad = d.cases.at({"k": 3, "m": 2})
    assert isinstance(d_bad, Refused) and d_bad.refusal.kind == "dot-core"

    inn = sr.inner((2, "k"), (4, "m"))
    assert isinstance(inn, Unknown) and inn.cases is not None
    assert str(inn.cases.valid) == "k == m"
    assert inn.cases.at({"k": 3, "m": 3}) == Known((2, 4))
    inn_bad = inn.cases.at({"k": 3, "m": 2})
    assert isinstance(inn_bad, Refused) and inn_bad.refusal.kind == "inner-core"

    # vecdot checks the summed axis before the batch axes under NumPy, and broadcasts whole under torch.
    vd = sr.vecdot(("b", "k"), (3, "m"))
    assert isinstance(vd, Unknown) and vd.cases is not None
    assert str(vd.cases.valid) == "k == m and (b == 3 or b == 1)"
    assert vd.cases.at({"b": 1, "k": 4, "m": 4}) == Known((3,))
    vd_core = vd.cases.at({"b": 2, "k": 4, "m": 5})
    vd_batch = vd.cases.at({"b": 2, "k": 4, "m": 4})
    assert isinstance(vd_core, Refused) and vd_core.refusal.kind == "vecdot-core"
    assert isinstance(vd_batch, Refused) and vd_batch.refusal.kind == "vecdot-batch"

    torch = sr.library("torch")
    tvd = torch.vecdot(("b", "k"), (3, "m"))
    assert isinstance(tvd, Unknown) and tvd.cases is not None
    assert str(tvd.cases.valid) == "(b == 3 or b == 1) and (k == 1 or m == 1 or m == k)"
    assert tvd.cases.at({"b": 1, "k": 1, "m": 5}) == Known((3,))
    tvd_bad = tvd.cases.at({"b": 3, "k": 2, "m": 5})
    assert isinstance(tvd_bad, Refused) and tvd_bad.refusal.raises == "RuntimeError"

    # tensordot checks each summed pair in turn, and broadcasts 1s under torch.
    td = sr.tensordot((2, "k", "m"), ("m", 3, 5), ([1, 2], [1, 0]))
    assert isinstance(td, Unknown) and td.cases is not None
    assert str(td.cases.valid) == "k == 3"
    assert td.cases.at({"k": 3, "m": 4}) == Known((2, 5))
    td_oob = sr.tensordot(("n", 3), (3, 4), ([0, 1], [0, 5]))
    assert isinstance(td_oob, Unknown) and td_oob.cases is not None
    assert td_oob.cases.valid == FALSE
    oob_size = td_oob.cases.at({"n": 2})
    oob_axis = td_oob.cases.at({"n": 3})
    assert isinstance(oob_size, Refused) and oob_size.refusal.kind == "tensordot-size"
    assert isinstance(oob_axis, Refused) and oob_axis.refusal.kind == "axis-out-of-range"

    ttd = torch.tensordot(("n", "n"), (2, 3), 2)
    assert isinstance(ttd, Unknown) and ttd.cases is not None
    assert ttd.cases.at({"n": 1}) == Known(())
    ttd_bad = ttd.cases.at({"n": 2})
    assert isinstance(ttd_bad, Refused) and ttd_bad.refusal.raises == "RuntimeError"


def test_join_and_broadcast_to_cases() -> None:
    # concatenate matches columns off the joined axis and sums the joined axis.
    cat = sr.concatenate([("a", "n", 3), ("b", "m", "k")], axis=0)
    assert isinstance(cat, Unknown) and cat.cases is not None
    assert str(cat.cases.valid) == "n == m and k == 3"
    assert cat.cases.at({"a": 2, "b": 4, "n": 5, "m": 5, "k": 3}) == Known((6, 5, 3))
    cat_bad = cat.cases.at({"a": 2, "b": 4, "n": 5, "m": 6, "k": 3})
    assert isinstance(cat_bad, Refused) and cat_bad.refusal.kind == "join-mismatch"

    # concatenate checks earlier operands before a later rank mismatch.
    cat_rank = sr.concatenate([(1, 1), ("m", 1), (1,)], axis=1)
    assert isinstance(cat_rank, Unknown) and cat_rank.cases is not None
    assert cat_rank.cases.valid == FALSE
    at_two = cat_rank.cases.at({"m": 2})
    at_one = cat_rank.cases.at({"m": 1})
    assert isinstance(at_two, Refused) and at_two.refusal.kind == "join-mismatch"
    assert isinstance(at_one, Refused) and at_one.refusal.kind == "join-rank"

    # stack matches every column and inserts the count at `axis`, checking shapes before `axis`.
    stk = sr.stack([("n", 3), (2, "m")], axis=1)
    assert isinstance(stk, Unknown) and stk.cases is not None
    assert str(stk.cases.valid) == "n == 2 and m == 3"
    assert stk.cases.at({"n": 2, "m": 3}) == Known((2, 2, 3))
    stk_oob = sr.stack([(1,), ("n",)], axis=5)
    assert isinstance(stk_oob, Unknown) and stk_oob.cases is not None
    assert stk_oob.cases.valid == FALSE
    oob_mis = stk_oob.cases.at({"n": 2})
    oob_axis = stk_oob.cases.at({"n": 1})
    assert isinstance(oob_mis, Refused) and oob_mis.refusal.kind == "stack-mismatch"
    assert isinstance(oob_axis, Refused) and oob_axis.refusal.kind == "axis-out-of-range"

    # hstack, vstack, column_stack, dstack inherit concatenate's cases.
    hs = sr.hstack([("n", 2), ("m", 3)])
    assert isinstance(hs, Unknown) and hs.cases is not None
    assert str(hs.cases.valid) == "n == m" and hs.cases.at({"n": 4, "m": 4}) == Known((4, 5))
    vs = sr.vstack([("n",), ("m",)])
    assert isinstance(vs, Unknown) and vs.cases is not None
    assert str(vs.cases.valid) == "n == m" and vs.cases.at({"n": 4, "m": 4}) == Known((2, 4))
    cs = sr.column_stack([("n",), ("m", 3)])
    assert isinstance(cs, Unknown) and cs.cases is not None
    assert str(cs.cases.valid) == "n == m" and cs.cases.at({"n": 4, "m": 4}) == Known((4, 4))
    ds = sr.dstack([("n", "m"), (2, 3)])
    assert isinstance(ds, Unknown) and ds.cases is not None
    assert str(ds.cases.valid) == "n == 2 and m == 3" and ds.cases.at({"n": 2, "m": 3}) == Known((2, 3, 2))

    # broadcast_to is asymmetric: only the source size stretches from 1, never the target.
    bt_sym = sr.broadcast_to(("a",), ("b",))
    assert isinstance(bt_sym, Unknown) and bt_sym.cases is not None
    assert str(bt_sym.cases.valid) == "a == b or a == 1"
    assert bt_sym.cases.at({"a": 1, "b": 3}) == Known((3,))
    assert bt_sym.cases.at({"a": 1, "b": 0}) == Known((0,))
    assert isinstance(bt_sym.cases.at({"a": 3, "b": 1}), Refused)
    bt_target = sr.broadcast_to((3,), ("n",))
    assert isinstance(bt_target, Unknown) and bt_target.cases is not None
    assert str(bt_target.cases.valid) == "n == 3"
    assert bt_target.cases.at({"n": 3}) == Known((3,))
    assert isinstance(bt_target.cases.at({"n": 1}), Refused)
    bt_lead = sr.broadcast_to(("n",), ("k", 3))
    assert isinstance(bt_lead, Unknown) and bt_lead.cases is not None
    assert str(bt_lead.cases.valid) == "n == 3 or n == 1"
    assert bt_lead.cases.at({"k": 5, "n": 1}) == Known((5, 3))

    # A target size that may be negative leaves cases as None until facts prove it non-negative.
    bt_neg = sr.broadcast_to(("m",), ("n-1",))
    assert isinstance(bt_neg, Unknown) and bt_neg.cases is None
    bt_pos = sr.broadcast_to(("m",), ("n-1",), facts=sr.Facts().at_least("n", 1))
    assert isinstance(bt_pos, Unknown) and bt_pos.cases is not None
    assert bt_pos.cases.at({"m": 1, "n": 3}) == Known((2,))
    assert isinstance(bt_pos.cases.at({"m": 4, "n": 3}), Refused)

    # ANY and runs leave cases as None.
    for no_cases in (
        sr.concatenate([(sr.ANY, 2), (3, 2)], axis=1),
        sr.concatenate([("*B", "n", 2), ("*B", "m", 2)], axis=-1),
        sr.stack([(sr.ANY,), (2,)]),
        sr.broadcast_to((sr.ANY,), (3,)),
        sr.broadcast_to((3,), (sr.ANY,)),
        sr.broadcast_to(("*B", "n"), ("*B", 3)),
    ):
        assert isinstance(no_cases, Unknown) and no_cases.cases is None, no_cases

    # torch broadcast_to with -1 keeps the source size and writes cases on the remaining axes.
    torch = sr.library("torch")
    tbt = torch.broadcast_to(("n", "m"), (3, -1, 4))
    assert isinstance(tbt, Unknown) and tbt.cases is not None
    assert str(tbt.cases.valid) == "m == 4 or m == 1"
    assert tbt.cases.at({"n": 5, "m": 1}) == Known((3, 5, 4))
    tbt_bad = tbt.cases.at({"n": 5, "m": 2})
    assert isinstance(tbt_bad, Refused) and tbt_bad.refusal.raises == "RuntimeError"


def test_reduction_and_function_cases() -> None:
    # Reductions that need an element along an axis or over the whole array.
    mx = sr.reduce_shape("max", ("n", 3), axis=0)
    assert isinstance(mx, Unknown) and mx.cases is not None
    assert str(mx.cases.valid) == "n >= 1"
    assert mx.cases.at({"n": 2}) == Known((3,))
    mx_zero = mx.cases.at({"n": 0})
    assert isinstance(mx_zero, Refused) and mx_zero.refusal.kind == "reduce-empty"

    mx_all = sr.reduce_shape("max", ("n", "m"), axis=None)
    assert isinstance(mx_all, Unknown) and mx_all.cases is not None
    assert str(mx_all.cases.valid) == "n >= 1 and m >= 1"
    assert mx_all.cases.at({"n": 1, "m": 2}) == Known(())
    assert isinstance(mx_all.cases.at({"n": 0, "m": 2}), Refused)

    ag = sr.arg_reduce(("n", 3), axis=0)
    assert isinstance(ag, Unknown) and ag.cases is not None
    assert str(ag.cases.valid) == "n >= 1" and ag.cases.at({"n": 2}) == Known((3,))

    # quantile raises IndexError (`quantile-empty`) on empty reduced axes, and leaves cases None where
    # several axes with a kept axis that may be empty depend on the NumPy version.
    qt = sr.reduce_shape("quantile", ("n", 3), axis=0)
    assert isinstance(qt, Unknown) and qt.cases is not None
    assert str(qt.cases.valid) == "n >= 1"
    qt_zero = qt.cases.at({"n": 0})
    assert isinstance(qt_zero, Refused) and qt_zero.refusal.kind == "quantile-empty"
    assert qt_zero.refusal.raises == "IndexError"
    qt_multi = sr.reduce_shape("quantile", ("n", "m", "k"), axis=(0, 1))
    assert isinstance(qt_multi, Unknown) and qt_multi.cases is None
    qt_multi_nonempty = sr.reduce_shape("quantile", ("n", "m", 3), axis=(0, 1))
    assert isinstance(qt_multi_nonempty, Unknown) and qt_multi_nonempty.cases is not None
    assert str(qt_multi_nonempty.cases.valid) == "n >= 1 and m >= 1"

    # average raises ZeroDivisionError when the result holds no elements.
    avg = sr.reduce_shape("average", ("n", 3), axis=1)
    assert isinstance(avg, Unknown) and avg.cases is not None
    assert str(avg.cases.valid) == "n >= 1"
    avg_zero = avg.cases.at({"n": 0})
    assert isinstance(avg_zero, Refused) and avg_zero.refusal.kind == "average-empty"
    assert avg_zero.refusal.raises == "ZeroDivisionError"

    # torch quantile refuses any empty array (`reduce-empty-array`).
    torch = sr.library("torch")
    tqt = torch.reduce_shape("quantile", ("n", 2), axis=1)
    assert isinstance(tqt, Unknown) and tqt.cases is not None
    assert str(tqt.cases.valid) == "n >= 1" and tqt.cases.at({"n": 2}) == Known((2,))
    tqt_zero = tqt.cases.at({"n": 0})
    assert isinstance(tqt_zero, Refused) and tqt_zero.refusal.raises == "RuntimeError"

    # diff clamps at 0 when the axis is shorter than n, and combines with prepend/append joins.
    df = sr.diff(("n", 4), n=2, axis=0)
    assert isinstance(df, Unknown) and df.cases is not None
    assert df.cases.valid == TRUE
    assert df.cases.at({"n": 5}) == Known((3, 4)) and df.cases.at({"n": 1}) == Known((0, 4))
    df_pre = sr.diff(("n", "m"), n=2, axis=1, prepend=("k", 1))
    assert isinstance(df_pre, Unknown) and df_pre.cases is not None
    assert str(df_pre.cases.valid) == "k == n"
    assert df_pre.cases.at({"k": 3, "n": 3, "m": 0}) == Known((3, 0))
    assert df_pre.cases.at({"k": 3, "n": 3, "m": 4}) == Known((3, 3))
    assert isinstance(df_pre.cases.at({"k": 2, "n": 3, "m": 4}), Refused)

    # tile: negative counts pass only on an empty axis under NumPy/torch, and never under JAX.
    tl = sr.tile(("n", 3), (-1, 2))
    assert isinstance(tl, Unknown) and tl.cases is not None
    assert str(tl.cases.valid) == "n == 0"
    assert tl.cases.at({"n": 0}) == Known((0, 6))
    assert isinstance(tl.cases.at({"n": 2}), Refused)
    tl_sym = sr.tile(("n", 3), ("k - 1", 2))
    assert isinstance(tl_sym, Unknown) and tl_sym.cases is not None
    assert str(tl_sym.cases.valid) == "k >= 1 or n == 0"
    assert tl_sym.cases.at({"n": 0, "k": 0}) == Known((0, 6))
    assert tl_sym.cases.at({"n": 2, "k": 3}) == Known((4, 6))
    assert isinstance(tl_sym.cases.at({"n": 2, "k": 0}), Refused)
    jax = sr.library("jax")
    jtl = jax.tile(("n", 3), ("k - 1", 2))
    assert isinstance(jtl, Unknown) and jtl.cases is not None
    assert str(jtl.cases.valid) == "k >= 1"
    assert isinstance(jtl.cases.at({"n": 0, "k": 0}), Refused)

    # repeat: single negative or formula count, and sequence of counts (length before sign).
    rp1 = sr.repeat(("n", 3), -1, axis=0)
    assert isinstance(rp1, Unknown) and rp1.cases is not None
    assert str(rp1.cases.valid) == "n == 0" and rp1.cases.at({"n": 0}) == Known((0, 3))
    assert isinstance(rp1.cases.at({"n": 1}), Refused)
    rp_sym = sr.repeat(("n", 3), "k - 1", axis=0)
    assert isinstance(rp_sym, Unknown) and rp_sym.cases is not None
    assert str(rp_sym.cases.valid) == "k >= 1 or n == 0"
    assert rp_sym.cases.at({"n": 0, "k": 0}) == Known((0, 3))
    assert isinstance(rp_sym.cases.at({"n": 2, "k": 0}), Refused)
    rp_many = sr.repeat(("n",), [1, -3], axis=0)
    assert isinstance(rp_many, Unknown) and rp_many.cases is not None
    assert rp_many.cases.valid == FALSE
    rm_cnt = rp_many.cases.at({"n": 3})
    rm_neg = rp_many.cases.at({"n": 2})
    assert isinstance(rm_cnt, Refused) and rm_cnt.refusal.kind == "repeat-count"
    assert isinstance(rm_neg, Refused) and rm_neg.refusal.kind == "negative-size"
    rp_many_sym = sr.repeat(("n",), ["k - 1", 2], axis=0)
    assert isinstance(rp_many_sym, Unknown) and rp_many_sym.cases is not None
    assert str(rp_many_sym.cases.valid) == "n == 2 and k >= 1"
    assert rp_many_sym.cases.at({"n": 2, "k": 1}) == Known((2,))
    assert isinstance(rp_many_sym.cases.at({"n": 2, "k": 0}), Refused)
    assert isinstance(rp_many_sym.cases.at({"n": 1, "k": 1}), Refused)

    # pad: negative formula widths and reading-mode empty axes, plus torch cropping.
    pd_neg = sr.pad(("n",), ("k - 1",))
    assert isinstance(pd_neg, Unknown) and pd_neg.cases is not None
    assert str(pd_neg.cases.valid) == "k >= 1"
    assert pd_neg.cases.at({"n": 2, "k": 1}) == Known((2,))
    assert isinstance(pd_neg.cases.at({"n": 0, "k": 0}), Refused)
    pd_ref = sr.pad(("n",), (("k - 1", 0),), mode="reflect")
    assert isinstance(pd_ref, Unknown) and pd_ref.cases is not None
    assert pd_ref.cases.at({"n": 0, "k": 1}) == Known((0,))
    assert pd_ref.cases.at({"n": 2, "k": 3}) == Known((4,))
    pd_ref_neg = pd_ref.cases.at({"n": 1, "k": 0})
    pd_ref_emp = pd_ref.cases.at({"n": 0, "k": 2})
    assert isinstance(pd_ref_neg, Refused) and pd_ref_neg.refusal.kind == "pad-width"
    assert isinstance(pd_ref_emp, Refused) and pd_ref_emp.refusal.kind == "pad-empty-axis"
    tpd = torch.pad(("n", 3), ((-2, 1), (0, 0)))
    assert isinstance(tpd, Unknown) and tpd.cases is not None
    assert str(tpd.cases.valid) == "n >= 2" and tpd.cases.at({"n": 2}) == Known((1, 3))
    assert isinstance(tpd.cases.at({"n": 1}), Refused)

    # ANY and runs leave cases as None.
    for no_cases in (
        sr.reduce_shape("max", (sr.ANY, 3), axis=0),
        sr.reduce_shape("max", ("*B", "n"), axis=-1),
        sr.diff((sr.ANY,), n=1),
        sr.tile((sr.ANY,), (-1,)),
        sr.repeat((sr.ANY,), -1, axis=0),
        sr.pad((sr.ANY,), 1, mode="reflect"),
    ):
        assert isinstance(no_cases, Unknown) and no_cases.cases is None, no_cases


# Path conditions (#181): substitute, pins, facts_part.


def test_condition_substitute() -> None:
    both = all_of(compare("n", "==", 2), compare("k", "==", "n - 1"))
    assert str(both.substitute({"n": 2})) == "k == 1"
    assert all_of(compare("b", "==", 1), compare("b", "==", "2*c")).substitute({"b": 1}) == FALSE
    # Sides below 0 are allowed, as `n//2 - 1` is at `n = 0`, where `dims.substitute` raises.
    assert compare("n//2 - 1", ">=", "k").substitute({"n": 0}) == FALSE
    assert compare("n//2 - 1", "<=", "k").substitute({"n": 0}) == TRUE
    assert compare("n//2 - 1", "==", "k - 1").substitute({"n": 0}) == compare("k", "==", 0)
    assert divides("n//2 - 1", 2).substitute({"n": 0}) == FALSE
    assert (~divides("n//2 - 1", 2)).substitute({"n": 0}) == TRUE
    assert divides("n//2 - 1", 2).substitute({"n": 2}) == TRUE
    assert str((~divides("n + m", 2)).substitute({"n": 1})) == "(m+1) % 2 != 0"
    # Empty mapping or unmentioned names leave the condition as it is.
    cond = compare("n", "==", "m")
    assert cond.substitute({}) is cond
    assert cond.substitute({"k": 3}) is cond
    assert cond.substitute({sr.sym("n"): 3}) == compare("m", "==", 3)
    # Short-circuiting and simplification across joins.
    assert any_of(compare("n", "==", "m"), compare("k", ">=", 1)).substitute({"k": 2}) == TRUE
    assert all_of(compare("n", ">=", 1), compare("n", "<=", "m")).substitute({"m": 0}) == FALSE
    assert any_of(compare("n", ">=", 1), compare("n", "<=", "m")).substitute({"m": 0}) == TRUE


def test_condition_pins() -> None:
    assert compare("n", "==", 3).pins() == {"n": 3}
    assert compare("n", "<=", 0).pins() == {"n": 0}
    assert all_of(compare("n", "==", 3), compare("m", ">=", 1), compare("k", "==", 0)).pins() == {"n": 3, "k": 0}
    assert any_of(compare("n", "==", 3), compare("n", "==", 1)).pins() == {}
    assert divides("n", 2).pins() == {}
    assert TRUE.pins() == {}
    assert FALSE.pins() == {}
    cond = compare("n", "==", 3)
    got = cond.pins()
    got["m"] = 9
    assert cond.pins() == {"n": 3}


def test_condition_facts_part() -> None:
    mixed = all_of(
        compare("n", ">=", 1),
        compare("n", "!=", 2),
        compare("k", "<=", "n"),
        divides("m", 2),
        ~divides("k", 3),
    )
    assert mixed.as_facts() is None
    assert mixed.facts_part() == sr.Facts().at_least("n", 1).not_equal("n", 2).at_most("k", "n").multiple_of("m", 2)
    base = sr.Facts().at_most("m", 5)
    assert (
        mixed.facts_part(base)
        == base.at_least("n", 1).not_equal("n", 2).at_most("k", "n").multiple_of("m", 2)
    )
    assert compare("n", "!=", 1).facts_part() == sr.Facts().not_equal("n", 1)
    assert compare("n", "!=", 1).facts_part(base) == base.not_equal("n", 1)
    assert divides("n", 2).facts_part() == sr.Facts().multiple_of("n", 2)
    assert (~divides("n", 2)).facts_part() == sr.Facts()
    assert (~divides("n", 2)).facts_part(base) == base
    assert any_of(compare("n", "==", 1), compare("n", "==", 3)).facts_part() == sr.Facts()
    assert TRUE.facts_part() == sr.Facts()
    assert FALSE.facts_part() == sr.Facts()
    with pytest.raises(sr.facts.Contradiction):
        all_of(compare("n", "<=", 2), ~divides("m", 2)).facts_part(sr.Facts().at_least("n", 5))
    with pytest.raises(sr.facts.Contradiction):
        all_of(compare("n", "<=", "m"), compare("m", "<=", "n - 1"), ~divides("k", 2)).facts_part()
    # A bound past MAX_TERMS is left out rather than failing with ANY.
    wide = "+".join(f"x{i}" for i in range(64))
    oversized = ~compare("n", ">=", wide)
    assert oversized.as_facts() is None
    assert all_of(oversized, compare("m", ">=", 1)).facts_part() == sr.Facts().at_least("m", 1)


@RUNS
@given(conditions(), st.dictionaries(st.sampled_from(["n", "m", "k"]), st.integers(0, 4)))
def test_condition_substitute_agrees_with_holds(condition: sr.Condition, pins: dict[str, int]) -> None:
    replaced = condition.substitute(pins)
    assert not (set(replaced.names()) & set(pins)), (condition, pins, replaced)
    if set(condition.names()) <= set(pins):
        assert replaced in (TRUE, FALSE), (condition, pins, replaced)
    for n in range(4):
        for m in range(4):
            for k in range(4):
                sizes = {"n": n, "m": m, "k": k}
                full = {**sizes, **pins}
                expected = condition.holds(full)
                assert replaced.holds(sizes) == expected, (condition, pins, replaced, sizes)
                assert eval(str(replaced), {}, sizes) == expected, (condition, pins, replaced, sizes)


@RUNS
@given(conditions())
def test_condition_pins_agrees_with_holds(condition: sr.Condition) -> None:
    fixed = condition.pins()
    for n in range(4):
        for m in range(4):
            for k in range(4):
                sizes = {"n": n, "m": m, "k": k}
                if condition.holds(sizes):
                    for name, value in fixed.items():
                        assert sizes[name] == value, (condition, fixed, sizes)


@RUNS
@given(conditions(), facts())
def test_condition_facts_part_agrees_with_holds(condition: sr.Condition, base: sr.Facts) -> None:
    try:
        combined = condition.facts_part(base)
    except sr.facts.Contradiction:
        for n in range(4):
            for m in range(4):
                for k in range(4):
                    sizes = {"n": n, "m": m, "k": k}
                    assert not (base.holds(sizes) and condition.holds(sizes)), (condition, base, sizes)
        return
    whole = condition.as_facts(base)
    if whole is not None:
        assert combined == whole
    for n in range(4):
        for m in range(4):
            for k in range(4):
                sizes = {"n": n, "m": m, "k": k}
                if base.holds(sizes) and condition.holds(sizes):
                    assert combined.holds(sizes), (condition, base, combined, sizes)


def test_reshape_factored_cases() -> None:
    # Multi-head attention reshape: `(b, s, d)` into `(b, s, 4, -1)` cancels `b*s`.
    attn = sr.reshape(("b", "s", "d"), ("b", "s", 4, -1))
    assert isinstance(attn, Unknown) and attn.cases is not None
    assert str(attn.cases.valid) == "b*s >= 1 and d % 4 == 0"
    rows = [
        (str(c.when), c.then.refusal.kind if isinstance(c.then, Refused) else sr.fmt_shape(c.then.value))
        for c in attn.cases.expanded()
    ]
    assert rows == [
        ("b*s >= 1 and d % 4 == 0", "(b, s, 4, d//4)"),
        ("b*s == 0 or d % 4 != 0", "reshape-size"),
    ]
    for b in range(3):
        for s in range(3):
            for d in range(6):
                sizes = {"b": b, "s": s, "d": d}
                real = call(lambda b=b, s=s, d=d: np.reshape(empty((b, s, d)), (b, s, 4, -1)))  # type: ignore[misc]
                claimed = attn.cases.at(sizes)
                if isinstance(claimed, Known):
                    assert not isinstance(real, BaseException)
                    assert sr.substitute_shape(claimed.value, sizes) == real
                else:
                    assert isinstance(real, ValueError)

    # With facts: narrowing drops satisfied conditions, or settles completely.
    pos = sr.Facts().at_least("b", 1).at_least("s", 1)
    under_pos = sr.reshape(("b", "s", "d"), ("b", "s", 4, -1), facts=pos)
    assert isinstance(under_pos, Unknown) and under_pos.cases is not None
    assert str(under_pos.cases.valid) == "d % 4 == 0"
    under_div = sr.reshape(("b", "s", "d"), ("b", "s", 4, -1), facts=sr.Facts().multiple_of("d", 4))
    assert isinstance(under_div, Unknown) and under_div.cases is not None
    assert str(under_div.cases.valid) == "b*s >= 1"
    assert sr.reshape(("b", "s", "d"), ("b", "s", 4, -1), facts=pos.multiple_of("d", 4)) == Known(
        sr.shape("b", "s", 4, "d//4")
    )
    assert isinstance(sr.reshape(("b", "s", "d"), ("b", "s", 4, -1), facts=sr.Facts().at_most("b", 0)), Refused)

    # Common factor also reduces integer gcd (`2*b*d / 4*b -> d / 2`) and refuses impossible quotients (`6*b / 4*b`).
    half = sr.reshape((2, "b", "d"), (4, "b", -1))
    assert isinstance(half, Unknown) and half.cases is not None
    assert str(half.cases.valid) == "b >= 1 and d % 2 == 0"
    impossible = sr.reshape((6, "b"), (4, "b", -1))
    assert isinstance(impossible, Refused) and impossible.refusal.kind == "reshape-size"

    # Unreduced symbolic divisor still writes no cases.
    plain = sr.reshape(("n",), ("m", -1))
    assert isinstance(plain, Unknown) and plain.cases is None


@RUNS
@given(
    st.lists(st.sampled_from(["n", "m", "k", 1, 2, 3, 4]), min_size=1, max_size=3),
    st.sampled_from([2, 3, 4, 6]),
    st.sampled_from(["k", "m", "n", "2*k", "k+1"]),
    facts(),
)
def test_reshape_factored_cases_with_facts_match_numpy(
    prefix: list[str | int], factor: int, extra: str, given: sr.Facts
) -> None:
    src = tuple([*prefix, extra])
    dst = tuple([*prefix, factor, -1])
    check(
        sr.reshape(src, dst, facts=given),
        [src],
        lambda actual: np.reshape(empty(actual[0]), (*actual[0][:-1], factor, -1)),
        facts=given,
    )


def test_advanced_index_cases() -> None:
    # IntArray on an axis with positive kept axes writes "axis has an element".
    ia = sr.index(("n", 4), sr.IntArray((3,)))
    assert isinstance(ia, Unknown) and ia.cases is not None
    assert str(ia.cases.valid) == "n >= 1"

    # IntArray with symbolic shape passes when empty (k == 0) or axis has an element (n >= 1).
    ia_sym = sr.index(("n",), sr.IntArray(("k",)))
    assert isinstance(ia_sym, Unknown) and ia_sym.cases is not None
    assert str(ia_sym.cases.valid) == "n >= 1 or k == 0"

    # Under NumPy, IntArray beside a kept axis that may be 0 is version-dependent without facts,
    # and writes cases once facts rule out an empty kept axis.
    ia_kept = sr.index(("n", "m"), sr.IntArray((3,)))
    assert isinstance(ia_kept, Unknown) and ia_kept.cases is None
    ia_kept_f = sr.index(("n", "m"), sr.IntArray((3,)), facts=sr.Facts().at_least("m", 1))
    assert isinstance(ia_kept_f, Unknown) and ia_kept_f.cases is not None
    assert str(ia_kept_f.cases.valid) == "n >= 1"

    # torch (REFUSE) and JAX (ACCEPT) decide kept axes without version dependence.
    torch_ia = sr.library("torch").index(("n", "m"), sr.IntArray((3,)))
    assert isinstance(torch_ia, Unknown) and torch_ia.cases is not None
    assert str(torch_ia.cases.valid) == "n >= 1"
    jax_ia = sr.library("jax").index(("n", "m"), sr.IntArray((3,)))
    assert isinstance(jax_ia, Unknown) and jax_ia.cases is not None
    assert str(jax_ia.cases.valid) == "n >= 1 or m == 0"

    # Mask: NumPy/JAX allow empty mask axis (k == 0 or k == n); torch requires exact match (k == n).
    mk = sr.index(("n", "m"), sr.Mask(("k",), length="j"))
    assert isinstance(mk, Unknown) and mk.cases is not None
    assert str(mk.cases.valid) == "k == 0 or k == n"
    torch_mk = sr.library("torch").index(("n", "m"), sr.Mask(("k",), length="j"))
    assert isinstance(torch_mk, Unknown) and torch_mk.cases is not None
    assert str(torch_mk.cases.valid) == "k == n"

    # Two index arrays: broadcast condition plus position check on each axis.
    pair = sr.index(("n", "m"), (sr.IntArray(("a",)), sr.IntArray(("b",))))
    assert isinstance(pair, Unknown) and pair.cases is not None
    for n in range(3):
        for m in range(3):
            for a in range(3):
                for b in range(3):
                    sizes = {"n": n, "m": m, "a": a, "b": b}
                    real = call(
                        lambda n=n, m=m, a=a, b=b: empty((n, m))[  # type: ignore[misc]
                            np.zeros((a,), np.intp), np.zeros((b,), np.intp)
                        ]
                    )
                    claimed = pair.cases.at(sizes)
                    if isinstance(claimed, Known):
                        assert not isinstance(real, BaseException)
                        assert sr.substitute_shape(claimed.value, sizes) == real
                    else:
                        assert isinstance(real, IndexError)

    # Written list positions: bounds check beside empty-array bypass.
    written = sr.index(("n",), [0, 2])
    assert isinstance(written, Unknown) and written.cases is not None
    assert str(written.cases.valid) == "n >= 3"
    written_pair = sr.index((2, 3), ([5], sr.IntArray(("k",))))
    assert isinstance(written_pair, Unknown) and written_pair.cases is not None
    assert str(written_pair.cases.valid) == "k == 0"
