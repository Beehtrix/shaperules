"""`match_shapes`: symbolic shapes matched against concrete ones (#236).

The examples hold each capability and each refusal kind. The property tests
hold the two promises: a `Known` reproduces every concrete shape exactly
(soundness), and shapes made from sizes of the names are never refused, and
are `Known` with those sizes wherever every name has an axis that fixes it
(completeness). NumPy plays no part: the matching is arithmetic alone.
"""
from __future__ import annotations

import os
import pickle
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import ANY, ANY_RUN, Bindings, Known, Refused, Run, Unknown, forms
from shaperules.dims import AnyDim, Shape
from shaperules.matching import KINDS

RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "400")), deadline=None)


def kind(answer: sr.Outcome[Bindings]) -> str:
    assert isinstance(answer, Refused), answer
    return answer.refusal.kind


# --- the two examples of the issue --------------------------------------------------------------------------


def test_the_names_of_two_operands_are_bound() -> None:
    answer = sr.match_shapes({"x": sr.shape("batch", "2*c"), "w": sr.shape("c", "out")}, {"x": (8, 6), "w": (3, 16)})
    assert answer == Known(Bindings(dims={"batch": 8, "c": 3, "out": 16}, runs={}))
    assert repr(answer) == "Known(value=Bindings(dims={'batch': 8, 'c': 3, 'out': 16}, runs={}))"


def test_a_size_no_multiple_of_the_factor_is_refused() -> None:
    answer = sr.match_shapes({"x": ("batch", "2*c"), "w": ("c", "out")}, {"x": (8, 5), "w": (3, 16)})
    assert isinstance(answer, Refused)
    refusal = answer.refusal
    assert refusal.kind == "match-divisible"
    assert refusal.message == "x axis 1: 5 is not 2*c for any size c: c would be 5/2"
    assert refusal.axis == 1
    assert refusal.sizes == (sr.dim("2*c"), 5)
    assert refusal.raises == "ValueError"


def test_the_first_binding_is_named_in_a_conflict() -> None:
    # w first: c is bound at w axis 0, and x axis 1 is then evaluated.
    answer = sr.match_shapes({"w": ("c", "out"), "x": ("batch", "2*c")}, {"x": (8, 5), "w": (3, 16)})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-size"
    assert answer.refusal.message == "x axis 1: 5 is not 2*c, which is 6 with c = 3 from w axis 0"
    assert answer.refusal.sizes == (6, 5)


# --- literals, names, ranks ---------------------------------------------------------------------------------


def test_literals_and_any() -> None:
    assert sr.match_shapes({"x": (3, "?", ANY)}, {"x": (3, 7, 0)}) == Known(Bindings())
    answer = sr.match_shapes({"x": (3, 4)}, {"x": (3, 5)})
    assert kind(answer) == "match-size"
    assert isinstance(answer, Refused)
    assert answer.refusal.message == "x axis 1: 5 is not 4"
    assert (answer.refusal.axis, answer.refusal.sizes) == (1, (4, 5))


def test_a_name_is_one_size_across_axes_and_operands() -> None:
    assert sr.match_shapes({"x": ("n", "n")}, {"x": (2, 2)}) == Known(Bindings({"n": 2}))
    answer = sr.match_shapes({"x": ("n", "m"), "y": ("m", "n")}, {"x": (2, 3), "y": (3, 4)})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-name"
    assert answer.refusal.message == "y axis 1: 4 is not n, with n = 2 from x axis 0"
    assert (answer.refusal.axis, answer.refusal.sizes) == (1, (2, 4))


def test_the_rank_must_match() -> None:
    answer = sr.match_shapes({"x": ("n", 3)}, {"x": (4,)})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-rank"
    assert answer.refusal.message == "x: (4,) has 1 axis, (n, 3) has 2"
    assert (answer.refusal.axis, answer.refusal.sizes) == (None, (2, 1))
    answer = sr.match_shapes({"x": ("*B", "n", 3)}, {"x": (4,)})
    assert isinstance(answer, Refused)
    assert answer.refusal.message == "x: (4,) has 1 axis, (*B, n, 3) has at least 2"
    # Every rank is checked before any size.
    assert kind(sr.match_shapes({"x": (1,), "y": (1, 2)}, {"x": (2,), "y": (1,)})) == "match-rank"


def test_shapes_given_as_text_lists_and_numpy_integers() -> None:
    answer = sr.match_shapes({"x": "batch, 2*c", "w": ["c", "out"]}, {"x": [8, np.int64(6)], "w": (3, 16)})
    assert answer == Known(Bindings({"batch": 8, "c": 3, "out": 16}))
    assert sr.match_shapes({}, {}) == Known(Bindings())
    assert sr.match_shapes({"x": ()}, {"x": ()}) == Known(Bindings())


# --- runs ---------------------------------------------------------------------------------------------------


def test_a_named_run_is_one_tuple_across_operands() -> None:
    patterns = {"x": ("*B", "n", "k"), "y": ("*B", "k", "m")}
    assert sr.match_shapes(patterns, {"x": (2, 3, 4, 5), "y": (2, 3, 5, 6)}) == Known(
        Bindings({"n": 4, "k": 5, "m": 6}, {"B": (2, 3)})
    )
    assert sr.match_shapes(patterns, {"x": (4, 5), "y": (5, 6)}) == Known(Bindings({"n": 4, "k": 5, "m": 6}, {"B": ()}))
    answer = sr.match_shapes(patterns, {"x": (2, 3, 4, 5), "y": (2, 5, 6)})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-run"
    assert answer.refusal.message == "y: *B is (2,), not (2, 3) from x"
    assert (answer.refusal.axis, answer.refusal.sizes) == (None, ((2, 3), (2,)))


def test_a_run_in_the_middle_counts_the_axes_after_it_from_the_back() -> None:
    answer = sr.match_shapes({"x": ("m", "*B", "n")}, {"x": (1, 2, 3, 4)})
    assert answer == Known(Bindings({"m": 1, "n": 4}, {"B": (2, 3)}))
    answer = sr.match_shapes({"x": ("m", "*B", 5)}, {"x": (1, 2, 3, 4)})
    assert isinstance(answer, Refused)
    assert answer.refusal.message == "x axis 3: 4 is not 5"
    assert answer.refusal.axis == 3


def test_any_run_takes_any_axes_and_binds_nothing() -> None:
    assert sr.match_shapes({"x": ("*?", "n"), "y": (ANY_RUN, "n")}, {"x": (1, 2, 3), "y": (3,)}) == Known(
        Bindings({"n": 3})
    )


# --- formulas -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "actual", "bound"), [("2*n", 6, 3), ("n + 1", 1, 0), ("2*n - 1", 5, 3), ("3 - n", 1, 2)]
)
def test_a_formula_of_one_name_is_solved(size: str, actual: int, bound: int) -> None:
    assert sr.match_shapes({"x": (size,)}, {"x": (actual,)}) == Known(Bindings({"n": bound}))


def test_a_solved_size_must_not_be_negative() -> None:
    answer = sr.match_shapes({"x": ("n + 1",)}, {"x": (0,)})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-negative"
    assert answer.refusal.message == "x axis 0: 0 is not n+1 for any size n: n would be -1"
    assert sr.match_shapes({"x": ("2*n - 1",)}, {"x": (1,)}) == Known(Bindings({"n": 1}))
    assert kind(sr.match_shapes({"x": ("3 - n",)}, {"x": (4,)})) == "match-negative"


def test_a_formula_that_is_negative_under_its_bindings_is_refused() -> None:
    answer = sr.match_shapes({"x": ("n", "n - 1")}, {"x": (0, 0)})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-negative"
    assert answer.refusal.message == "x axis 1: n-1 is -1 with n = 0 from x axis 0, and no size is negative"
    assert answer.refusal.sizes == (-1, 0)


def test_a_formula_of_several_names_waits_for_another_operand() -> None:
    # `a + b` comes first and has two names free; y binds a, after which x binds b.
    patterns = {"x": ("a + b", "a*b"), "y": ("a",)}
    assert sr.match_shapes(patterns, {"x": (5, 6), "y": (2,)}) == Known(Bindings({"a": 2, "b": 3}))
    answer = sr.match_shapes(patterns, {"x": (5, 7), "y": (2,)})
    assert isinstance(answer, Refused)
    assert answer.refusal.message == "x axis 1: 7 is not a*b, which is 6 with a = 2 from y axis 0, b = 3 from x axis 0"


def test_a_division_and_a_product_are_checked_forward() -> None:
    assert sr.match_shapes({"x": ("n", "(n + 1)//2", "n*n")}, {"x": (5, 3, 25)}) == Known(Bindings({"n": 5}))
    assert kind(sr.match_shapes({"x": ("n", "(n + 1)//2")}, {"x": (5, 2)})) == "match-size"
    # A unique nonlinear root is solved via Z3; an underdetermined division stays Unknown.
    assert sr.match_shapes({"x": ("n*n",)}, {"x": (9,)}) == Known(Bindings({"n": 3}))
    assert isinstance(sr.match_shapes({"x": ("a*b",)}, {"x": (6,)}), Unknown)
    assert isinstance(sr.match_shapes({"x": ("n//2",)}, {"x": (2,)}), Unknown)


def test_a_formula_that_fixes_no_name_is_unknown() -> None:
    answer = sr.match_shapes({"x": ("a + b", "n")}, {"x": (5, 3)})
    assert answer == Unknown("the shapes do not fix a, b: x axis 0 is 5 = a+b; bound: n = 3")
    assert answer.likely is None


def test_a_formula_no_sizes_can_give_is_refused_at_once() -> None:
    answer = sr.match_shapes({"x": ("a + b + 2",)}, {"x": (1,)})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-size"
    assert answer.refusal.message == "x axis 0: 1 is not a+b+2 for any sizes of a, b"
    assert kind(sr.match_shapes({"x": ("2*a + 2*b",)}, {"x": (3,)})) == "match-size"
    assert kind(sr.match_shapes({"x": ("n*n",)}, {"x": (5,)})) == "match-size"


def test_two_axes_left_with_one_formula_must_agree() -> None:
    answer = sr.match_shapes({"x": ("a + b",), "y": ("a + b",)}, {"x": (5,), "y": (4,)})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-size"
    assert answer.refusal.message == "y axis 0: 4 is not a+b, which x axis 0 gives as 5"
    assert isinstance(sr.match_shapes({"x": ("a + b",), "y": ("a + b",)}, {"x": (5,), "y": (5,)}), Unknown)


# --- known, known_runs and facts ----------------------------------------------------------------------------


def test_known_sizes_bind_and_are_checked() -> None:
    assert sr.match_shapes({"x": ("2*c",)}, {"x": (6,)}, known={"c": 3, "k": 1}) == Known(Bindings({"c": 3, "k": 1}))
    answer = sr.match_shapes({"x": ("batch",)}, {"x": (8,)}, known={"batch": 4})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-name"
    assert answer.refusal.message == "x axis 0: 8 is not batch, with batch = 4 from known"
    # A known size settles a formula that would otherwise wait.
    assert sr.match_shapes({"x": ("a + b",)}, {"x": (5,)}, known={"a": 1}) == Known(Bindings({"a": 1, "b": 4}))
    assert sr.match_shapes({"x": ("n",)}, {"x": (3,)}, known={sr.sym("n"): 3}) == Known(Bindings({"n": 3}))


def test_known_runs_bind_and_are_checked() -> None:
    assert sr.match_shapes({"x": ("*B", "n")}, {"x": (2, 3)}, known_runs={"B": [2]}) == Known(
        Bindings({"n": 3}, {"B": (2,)})
    )
    answer = sr.match_shapes({"x": ("*B", "n")}, {"x": (2, 3)}, known_runs={"B": ()})
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-run"
    assert answer.refusal.message == "x: *B is (2,), not () from known_runs"


def test_the_bindings_must_keep_to_the_facts() -> None:
    facts = sr.Facts().at_least("n", 1)
    answer = sr.match_shapes({"x": ("n",)}, {"x": (0,)}, facts=facts)
    assert isinstance(answer, Refused)
    assert answer.refusal.kind == "match-facts"
    assert answer.refusal.message == "n = 0 from x axis 0 breaks Facts(n >= 1)"
    assert sr.match_shapes({"x": ("n",)}, {"x": (2,)}, facts=facts) == Known(Bindings({"n": 2}))
    # A fact relating two names, and one about a run's length.
    related = sr.Facts().equal("b", "c + 1")
    assert isinstance(sr.match_shapes({"x": ("b", "c")}, {"x": (4, 3)}, facts=related), Known)
    answer = sr.match_shapes({"x": ("b", "c")}, {"x": (7, 3)}, facts=related)
    assert isinstance(answer, Refused)
    assert answer.refusal.message == "b = 7 from x axis 0, c = 3 from x axis 1 breaks Facts(b == c+1)"
    # A name the facts make even is blamed alone.
    answer = sr.match_shapes({"x": ("b", "c")}, {"x": (7, 3)}, facts=sr.Facts().equal("b", "2*c"))
    assert isinstance(answer, Refused)
    assert answer.refusal.message == "b = 7 from x axis 0 breaks Facts(b == 2*c)"
    answer = sr.match_shapes({"x": ("*B",)}, {"x": ()}, facts=sr.Facts().rank_at_least("B", 1))
    assert isinstance(answer, Refused)
    assert answer.refusal.message == "*B = () from x breaks Facts(len(*B) >= 1)"
    # Under `Unknown`, the names bound so far.
    assert kind(sr.match_shapes({"x": ("n", "a + b")}, {"x": (0, 5)}, facts=facts)) == "match-facts"


# --- the arguments ------------------------------------------------------------------------------------------


def test_the_operands_must_be_the_same() -> None:
    with pytest.raises(ValueError, match="no shape for 'w'"):
        sr.match_shapes({"x": ("n",), "w": ("n",)}, {"x": (1,)})
    with pytest.raises(ValueError, match="a shape for 'w', which patterns do not name"):
        sr.match_shapes({"x": ("n",)}, {"x": (1,), "w": (1,)})


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        (([("x", ("n",))], {"x": (1,)}), TypeError),
        (({"x": ("n",)}, [("x", (1,))]), TypeError),
        (({1: ("n",)}, {1: (1,)}), TypeError),
        (({"x": ("n",)}, {"x": 1}), TypeError),
        (({"x": ("n",)}, {"x": range(1)}), TypeError),
        (({"x": ("n",)}, {"x": (1.0,)}), TypeError),
        (({"x": ("n",)}, {"x": (True,)}), TypeError),
        (({"x": ("n",)}, {"x": (-1,)}), ValueError),
        (({"x": 3}, {"x": (1,)}), TypeError),
        (({"x": ("*A", "*B")}, {"x": (1,)}), ValueError),
    ],
)
def test_an_argument_of_another_form_raises(arguments: tuple[Any, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        sr.match_shapes(*arguments)


def test_known_known_runs_and_facts_are_checked() -> None:
    with pytest.raises(ValueError):
        sr.match_shapes({"x": ("n",)}, {"x": (1,)}, known={"n": -1})
    with pytest.raises(TypeError):
        sr.match_shapes({"x": ("n",)}, {"x": (1,)}, known={"n": 1.0})  # type: ignore[dict-item]
    with pytest.raises(TypeError):
        sr.match_shapes({"x": ("n",)}, {"x": (1,)}, known=[("n", 1)])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.match_shapes({"x": ("*B",)}, {"x": (1,)}, known_runs={"B": 1})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        sr.match_shapes({"x": ("*B",)}, {"x": (1,)}, known_runs={"*B": (1,)})
    with pytest.raises(TypeError):
        sr.match_shapes({"x": ("n",)}, {"x": (1,)}, facts="n >= 1")  # type: ignore[arg-type]


# --- the bindings -------------------------------------------------------------------------------------------


def test_bindings_are_read_only_sorted_hashable_and_pickled() -> None:
    bindings = Bindings({"n": 2, "b": 1}, {"B": [1, 2]})
    assert list(bindings.dims) == ["b", "n"]
    assert bindings.runs == {"B": (1, 2)}
    with pytest.raises(TypeError):
        bindings.dims["n"] = 3  # type: ignore[index]
    with pytest.raises(AttributeError):
        bindings.dims = {}  # type: ignore[misc]
    assert hash(bindings) == hash(Bindings({"b": 1, "n": 2}, {"B": (1, 2)}))
    assert pickle.loads(pickle.dumps(bindings)) == bindings
    assert pickle.loads(pickle.dumps(Known(bindings))) == Known(bindings)
    assert Bindings({"n": 2}) != Bindings({"n": 3})
    assert Bindings() != {}


def test_every_kind_is_listed_in_the_reference() -> None:
    from .test_raises import listed_kinds

    assert set(KINDS) <= listed_kinds()


# --- properties ---------------------------------------------------------------------------------------------

NAMES = ("a", "b", "c", "n")
RUN_NAMES = ("B", "C")
names = st.sampled_from(NAMES)

# A size as text, and whether it fixes its one name: a name, or `k*n + c` with `k` not 0.
solving = st.one_of(
    names.map(lambda n: (n, n)),
    st.tuples(st.integers(1, 3), names, st.integers(-2, 3)).map(lambda t: (f"{t[0]}*{t[1]} + {t[2]}", t[1])),
    st.tuples(names, st.integers(1, 4)).map(lambda t: (f"{t[1]} - {t[0]}", t[0])),
)
waiting = st.one_of(
    st.tuples(names, names, st.integers(-1, 2)).map(lambda t: (f"{t[0]} + {t[1]} + {t[2]}", None)),
    st.tuples(names, names).map(lambda t: (f"{t[0]}*{t[1]}", None)),
    st.tuples(names, st.integers(0, 2), st.integers(2, 3)).map(lambda t: (f"({t[0]} + {t[1]})//{t[2]}", None)),
)
sizes_text = st.one_of(st.integers(0, 4).map(lambda k: (k, None)), st.just(("?", None)), solving, waiting)
runs_text = st.sampled_from([*(f"*{r}" for r in RUN_NAMES), "*?"])


@st.composite
def patterns(draw: st.DrawFn) -> tuple[dict[str, Shape], set[str]]:
    """Up to three operands' patterns, and the names some axis fixes alone."""
    out: dict[str, Shape] = {}
    fixed: set[str] = set()
    for operand in ("x", "y", "z")[: draw(st.integers(1, 3))]:
        entries = draw(st.lists(sizes_text, max_size=3))
        fixed.update(n for _, n in entries if n is not None)
        items: list[Any] = [text for text, _ in entries]
        if draw(st.booleans()):
            items.insert(draw(st.integers(0, len(items))), draw(runs_text))
        out[operand] = sr.as_shape(items)
    return out, fixed


def mentioned(shapes: dict[str, Shape]) -> set[str]:
    return {n for shape in shapes.values() for d in shape if not isinstance(d, Run) for n in sr.dims.names(d)}


def made(
    draw: st.DrawFn, shapes: dict[str, Shape], dims: dict[str, int], runs: dict[str, tuple[int, ...]]
) -> dict[str, tuple[int, ...]]:
    """The concrete shape of each pattern under the sizes, any size or run drawn; rejected where a size is negative."""
    out = {}
    for operand, shape in shapes.items():
        got: list[int] = []
        for d in shape:
            if isinstance(d, Run):
                got.extend(runs[d.name] if d.name is not None else draw(st.lists(st.integers(0, 4), max_size=2)))
            elif isinstance(d, AnyDim):
                got.append(draw(st.integers(0, 5)))
            elif isinstance(d, int):
                got.append(d)
            else:
                value = forms.evaluate(d, dims)
                assume(value >= 0)
                got.append(value)
        out[operand] = tuple(got)
    return out


def expanded(shape: Shape, bindings: Bindings, actual: tuple[int, ...]) -> list[int | None]:
    """A pattern under bindings, `None` for an axis of `ANY` or of `ANY_RUN`."""
    out: list[int | None] = []
    for d in shape:
        if isinstance(d, Run):
            length = len(actual) - (len(shape) - 1)
            out.extend(bindings.runs[d.name] if d.name is not None else [None] * length)
        elif isinstance(d, AnyDim):
            out.append(None)
        else:
            value = sr.substitute(d, bindings.dims)
            assert isinstance(value, int)
            out.append(value)
    return out


sizes_of_names = st.fixed_dictionaries({n: st.integers(0, 6) for n in NAMES})
axes_of_runs = st.fixed_dictionaries({r: st.lists(st.integers(0, 4), max_size=3).map(tuple) for r in RUN_NAMES})


@RUNS
@given(patterns(), sizes_of_names, axes_of_runs, st.data())
def test_shapes_made_from_sizes_are_matched(
    drawn: tuple[dict[str, Shape], set[str]],
    dims: dict[str, int],
    runs: dict[str, tuple[int, ...]],
    data: st.DataObject,
) -> None:
    shapes, fixed = drawn
    actual = made(data.draw, shapes, dims, runs)
    known = data.draw(st.sets(names)).intersection(dims)
    answer = sr.match_shapes(shapes, actual, known={n: dims[n] for n in known})
    assert not isinstance(answer, Refused), answer
    used = mentioned(shapes)
    used_runs = {d.name for shape in shapes.values() for d in shape if isinstance(d, Run) and d.name is not None}
    if used <= fixed | known:
        assert isinstance(answer, Known), answer
    if isinstance(answer, Known):
        assert {n: answer.value.dims[n] for n in used | known} == {n: dims[n] for n in used | known}
        assert {r: answer.value.runs[r] for r in used_runs} == {r: runs[r] for r in used_runs}


@RUNS
@given(patterns(), sizes_of_names, axes_of_runs, st.data())
def test_a_match_reproduces_the_shapes(
    drawn: tuple[dict[str, Shape], set[str]],
    dims: dict[str, int],
    runs: dict[str, tuple[int, ...]],
    data: st.DataObject,
) -> None:
    shapes, _ = drawn
    actual = made(data.draw, shapes, dims, runs)
    original = dict(actual)
    # Most of the time one size is changed, or one axis added or taken away.
    operand = data.draw(st.sampled_from(sorted(actual)))
    got = list(actual[operand])
    change = data.draw(st.sampled_from(["none", "size", "add", "drop"]))
    if change == "size" and got:
        at = data.draw(st.integers(0, len(got) - 1))
        got[at] = max(0, got[at] + data.draw(st.sampled_from([-1, 1, 2])))
    elif change == "add":
        got.insert(data.draw(st.integers(0, len(got))), data.draw(st.integers(0, 4)))
    elif change == "drop" and got:
        got.pop(data.draw(st.integers(0, len(got) - 1)))
    actual[operand] = tuple(got)
    answer = sr.match_shapes(shapes, actual)
    if isinstance(answer, Known):
        bindings = answer.value
        for name, shape in shapes.items():
            pattern = expanded(shape, bindings, actual[name])
            assert len(pattern) == len(actual[name]), (shape, actual[name])
            for want, size in zip(pattern, actual[name], strict=True):
                assert want is None or want == size, (shape, actual[name], bindings)
        assert set(bindings.dims) == mentioned(shapes)
    elif isinstance(answer, Refused):
        assert answer.refusal.kind in KINDS
        # A refusal is never made of shapes the sizes drawn give.
        assert actual != original
