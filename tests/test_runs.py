"""Runs of axes: the rules that take them, held against NumPy for every length of every run.

A run `*B` is given every tuple of length 0 to 3 with sizes 0 to 3, and each
name every size from 0 to 3; two runs in one example are given every tuple
of length 0 to 2, and one of length 3 each, drawn. `*H` is a run the rule
does not see: it is given `ANY_RUN`. See `oracle.check_runs`.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from shaperules import ANY_RUN, Known, Refused, Run, Unknown

from .oracle import (
    REDUCED_TYPES,
    at_most_elements,
    check_runs,
    empty,
    integers,
    length_three,
    long_enough,
    numpy_only,
    run_shapes,
    seen_runs,
    sized_shapes,
    some_shapes,
    xp,
)
from .oracle import rules as sr
from .test_advanced_indexing import LENGTH, advanced_keys, real_key, rule_key

# Each example with a Known or Refused answer makes up to 1360 NumPy calls.
RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_RUN_EXAMPLES", "150")), deadline=None)
axes = integers(-4, 4)
axis_lists = st.lists(axes, max_size=3).map(tuple)


def shown(answer: sr.Outcome[sr.Shape]) -> str:
    assert isinstance(answer, Known), answer
    return sr.fmt_shape(answer.value)


# Spelling.


def test_a_run_is_written_with_a_star() -> None:
    assert sr.as_shape("*B, n, 3") == (Run("B"), sr.sym("n"), 3)
    assert sr.as_shape(("*B", "n", 3)) == sr.as_shape("*B, n, 3") == sr.shape("*B", "n", 3)
    assert sr.as_shape(["*?"]) == (ANY_RUN,)
    assert sr.fmt_shape(sr.as_shape("*B, n, 3")) == "(*B, n, 3)"
    assert sr.fmt_shape((Run("B"),)) == "(*B,)"
    assert sr.fmt_shape((ANY_RUN, 2)) == "(*?, 2)"
    assert sr.fmt_shape((Run("B"), 2), display=str.lower) == "(*b, 2)"
    assert sr.as_shape(sr.fmt_shape(sr.as_shape("m, *pkg.B, 2*n + 1"))) == sr.as_shape("m, *pkg.B, 2*n + 1")


def test_a_shape_holds_one_run() -> None:
    with pytest.raises(ValueError, match="at most one run"):
        sr.as_shape(("*A", "*B"))
    with pytest.raises(ValueError, match="at most one run"):
        sr.as_shape(("*B", "*B"))


def test_a_run_is_not_a_size() -> None:
    with pytest.raises(ValueError, match="run of axes"):
        sr.dim("*B")
    with pytest.raises(TypeError, match="run of axes"):
        sr.dim(Run("B"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a run name"):
        Run("*B")
    with pytest.raises(ValueError, match="not a run name"):
        Run("")


def test_names_and_runs_of_a_shape() -> None:
    shape = sr.as_shape("m, *B, n + k")
    assert sr.dims.names(shape) == ("k", "m", "n")
    assert sr.dims.run_names(shape) == ("B",)
    assert sr.dims.run_names(sr.as_shape("*?, n")) == ()
    assert sr.dims.substitute_shape(shape, {"m": 2}, {"B": (3, "n")}) == sr.as_shape("2, 3, n, n + k")


@given(some_shapes())
def test_a_shape_reads_back_from_its_text(shape: tuple[str, ...]) -> None:
    read = seen_runs(shape)
    assert sr.as_shape(sr.fmt_shape(read)) == read


# The table of the issue: what each rule can prove.


def test_broadcast_lines_a_run_up_with_itself() -> None:
    assert shown(sr.broadcast(("*B", "n"), ("*B", 1))) == "(*B, n)"
    assert shown(sr.broadcast(("*B", "n"), ("n",))) == "(*B, n)"
    assert shown(sr.broadcast(("k", "*B", "n"), ("*B", 1), (1,))) == "(k, *B, n)"


def test_broadcast_of_a_run_at_other_axes() -> None:
    answer = sr.broadcast(("*B",), ("*B", "k"))
    assert isinstance(answer, Unknown) and answer.likely is None
    (doubt,) = answer.doubts
    assert (doubt.kind, doubt.axis, doubt.sizes) == ("broadcast", -1, (Run("B"), sr.sym("k")))


def test_broadcast_where_the_run_may_be_empty() -> None:
    answer = sr.broadcast(("*B",), (1,))
    assert isinstance(answer, Unknown) and answer.likely == Known((Run("B"),))
    assert answer.doubts == ()
    facts = sr.Facts().rank_at_least("B", 1)
    assert sr.broadcast(("*B",), (1,), facts=facts) == Known((Run("B"),))
    assert isinstance(sr.broadcast(("*B",), (1, 1), facts=facts), Unknown)


def test_broadcast_of_two_runs() -> None:
    answer = sr.broadcast(("*B", "n"), ("*C", "n"))
    assert isinstance(answer, Unknown) and answer.doubts[0].axis == -2
    assert isinstance(sr.broadcast(("*?", "n"), ("*?", "n")), Unknown)
    assert sr.broadcast(("*?", "n"), ("n",)) == Known((ANY_RUN, sr.sym("n")))
    refusal = sr.broadcast(("*B", 2), ("*C", 3))
    assert isinstance(refusal, Refused) and refusal.refusal.axis == -1


def test_matmul_of_stacks_of_matrices() -> None:
    assert shown(sr.matmul(("*B", "n", "k"), ("*B", "k", "m"))) == "(*B, n, m)"
    assert shown(sr.matmul(("*B", "n", "k"), ("k", "m"))) == "(*B, n, m)"
    assert shown(sr.matmul(("*B", "n", "k"), ("k",))) == "(*B, n)"
    assert shown(sr.matmul(("*B", "k"), ("k",))) == "(*B,)"
    assert shown(sr.matmul(("*B", "k"), ("k",), facts=sr.Facts().rank_at_least("B", 1))) == "(*B,)"
    assert shown(sr.matmul(("m", "*B", "k"), ("k",))) == "(m, *B)"
    assert sr.matmul(("*?", "k"), ("k",)) == Known((ANY_RUN,))
    assert shown(sr.matmul(("*B", "k"), ("k", "m"))) == "(*B, m)"
    assert shown(sr.matmul(("a", "*B", "k"), ("k", "m"))) == "(a, *B, m)"
    assert sr.matmul(("*?", "k"), ("k", "m")) == Known((ANY_RUN, sr.sym("m")))
    doubt_1d_int = sr.matmul(("*B", "k"), (3,))
    assert isinstance(doubt_1d_int, Unknown) and doubt_1d_int.likely == Known((Run("B"),))
    assert [d.kind for d in doubt_1d_int.doubts] == ["matmul-core"]
    doubt_1d_zero = sr.matmul(("*B", "k"), (0,))
    assert isinstance(doubt_1d_zero, Unknown) and isinstance(doubt_1d_zero.likely, Refused)
    assert doubt_1d_zero.likely.refusal.kind == "matmul-core"
    doubt_1d_sym = sr.matmul(("*B", "k"), ("m",))
    assert isinstance(doubt_1d_sym, Unknown) and doubt_1d_sym.likely is None
    assert [d.kind for d in doubt_1d_sym.doubts] == ["matmul-core"]
    doubt_2d_int = sr.matmul(("*B", "k"), (3, "m"))
    assert isinstance(doubt_2d_int, Unknown) and doubt_2d_int.likely == Known((Run("B"), sr.sym("m")))
    assert sr.matmul(("*B", "k"), ("m",), facts=sr.Facts().not_equal("k", "m")).refusal.kind == "matmul-core"  # type: ignore[union-attr]
    for non_invariant in (
        sr.matmul(("*B",), ("k",)),
        sr.matmul(("k",), ("*B", "k")),
        sr.matmul(("*B", "k"), ("d", "k", "m")),
        sr.matmul(("*B", "k"), ("*B", "k")),
    ):
        assert isinstance(non_invariant, Unknown), non_invariant
    assert sr.matmul(("*B", "n", 2), ("*B", 3, "m")).refusal.kind == "matmul-core"  # type: ignore[union-attr]


@numpy_only
@pytest.mark.parametrize(("name", "a", "b", "kind"), [
    # An operand with no axes is refused before the sizes multiplied are read, whatever the run of the other.
    ("matmul", ("*B", 3), (), "matmul-scalar"),
    ("matmul", (), ("*B", 3), "matmul-scalar"),
    ("matmul", ("*B",), (), "matmul-scalar"),
    # The sizes multiplied are settled around the runs, and differ.
    ("matmul", ("*B", 1), (2,), "matmul-core"),
    ("matmul", ("*B", 3), (2, 4), "matmul-core"),
    ("matmul", ("*B", 3), ("*B", 2, 4), "matmul-core"),
    ("matmul", ("*B", 3), ("*C", 2, 4), "matmul-core"),
    # The second operand's axis is out of range at every length, the first's only while its run is short.
    ("tensordot", ("*B",), (), "axis-out-of-range"),
    ("tensordot", ("*B", 1), (), "axis-out-of-range"),
])
def test_refused_at_every_length_of_the_run(
    name: str, a: tuple[object, ...], b: tuple[object, ...], kind: str
) -> None:
    rule, numpy_call = {
        "matmul": (sr.matmul, np.matmul),
        "tensordot": (lambda x, y: sr.tensordot(x, y, len(x)), lambda x, y: np.tensordot(x, y, len(a))),
    }[name]
    answer = rule(a, b)
    assert isinstance(answer, Refused) and answer.refusal.kind == kind, answer
    for fill in [(), (3,), (2, 1), (1, 2, 3)]:
        operands = [tuple(d for entry in s for d in (fill if entry in ("*B", "*C") else (entry,))) for s in (a, b)]
        with pytest.raises(Exception) as raised:  # noqa: PT011
            numpy_call(np.zeros(operands[0]), np.zeros(operands[1]))
        assert answer.refusal.raises in {cls.__name__ for cls in type(raised.value).__mro__}, (fill, raised.value)


@numpy_only
def test_the_products_where_the_summed_sizes_are_settled() -> None:
    # The calls of issue #80: the summed sizes come after the run, or in an operand with none.
    refusal = sr.dot(("*B", 3), (4, 5))
    assert isinstance(refusal, Refused) and (refusal.refusal.kind, refusal.refusal.sizes) == ("dot-core", (3, 4))
    assert shown(sr.dot(("*B", 3), (3, 5))) == "(*B, 5)"
    assert shown(sr.vecdot(("*B", 3), (3,))) == "(*B,)"
    assert shown(sr.tensordot(("*B", 3), (3, 4), 1)) == "(*B, 4)"
    assert shown(sr.inner(("*B", 3), (4, 3))) == "(*B, 4)"
    # In the second operand, and before the run.
    assert shown(sr.dot((2, 3), ("*B", 3, 5))) == "(2, *B, 5)"
    assert shown(sr.inner((2, 3), ("k", "*B", 3))) == "(2, k, *B)"
    assert shown(sr.tensordot((3, "*B"), (3, 4), ([0], [0]))) == "(*B, 4)"
    assert shown(sr.tensordot(("*B", "n", 3), (3, "n", 5), ([-1, -2], [0, 1]))) == "(*B, 5)"
    assert shown(sr.vecdot((2, "*B", 3), ("*B", 3), axis=-1)) == "(2, *B)"
    assert shown(sr.vecdot(("k", "*B"), ("k",), axis=0)) == "(*B,)"
    # An operand with no axes multiplies, whatever the other's run.
    assert shown(sr.dot((), ("*B", 3))) == "(*B, 3)"
    assert shown(sr.inner(("*B",), ())) == "(*B,)"
    # Refused at every length of the run.
    assert sr.inner(("*B", 3), (4,)).refusal.kind == "inner-core"  # type: ignore[union-attr]
    assert sr.vecdot(("*B", 3), (4,)).refusal.kind == "vecdot-core"  # type: ignore[union-attr]
    assert sr.vecdot(("*B", 3), ()).refusal.kind == "vecdot-scalar"  # type: ignore[union-attr]
    assert sr.vecdot(("*B", 3), (3,), axis=2).refusal.kind == "axis-out-of-range"  # type: ignore[union-attr]
    # An operand that has no axes when its run is empty is refused as such first.
    assert isinstance(sr.vecdot(("*B",), (0,), axis=1), Unknown)
    assert sr.vecdot(("*B", 2, 3), (4, 3)).refusal.kind == "vecdot-batch"  # type: ignore[union-attr]
    assert sr.tensordot(("*B", 3), (4,), 1).refusal.kind == "tensordot-size"  # type: ignore[union-attr]
    assert sr.tensordot(("*B", 3), (3,), ([-1], [1])).refusal.kind == "axis-out-of-range"  # type: ignore[union-attr]
    assert sr.tensordot(("*B", 3), (3,), ([-1, -1], [0, 0])).refusal.kind == "tensordot-axes"  # type: ignore[union-attr]
    # One name summed against two sizes, beside a run (issue #79).
    assert sr.tensordot(("*B", "n", "n"), (2, 3), 2).refusal.kind == "tensordot-size"  # type: ignore[union-attr]


def test_the_products_where_the_summed_axis_may_fall_in_the_run() -> None:
    for answer in [
        sr.dot(("*B",), (3,)),
        sr.dot((3,), ("*B", 3)),
        sr.inner(("*B",), (3,)),
        sr.vecdot(("*B", 3), (3,), axis=0),
        sr.vecdot(("*B",), (3,)),
        sr.tensordot(("*B", 3), (3, 3), 2),
        sr.tensordot(("*B", 3), (3,), ([0], [0])),
        sr.tensordot((3,), (3, "*B"), ([0], [1])),
    ]:
        assert isinstance(answer, Unknown) and answer.likely is None, answer
    # An axis in the run, in range at every length, does not hide a pair that never fits after it.
    assert sr.tensordot((2, "*B", 3), (3, 4), ([1, -1], [0, 1])).refusal.kind == "tensordot-size"  # type: ignore[union-attr]
    late = sr.tensordot(("*B", 3), (3, 4), ([-1, 0], [0, 1]))
    assert isinstance(late, Unknown) and "falls in its run" in late.reason
    # A rank fact settles nothing here: the axis then falls in the run itself.
    assert isinstance(sr.dot(("*B",), (3,), facts=sr.Facts().rank_at_least("B", 1)), Unknown)


@numpy_only
def test_the_products_whose_result_would_hold_two_runs() -> None:
    two = [sr.dot(("*B", 3), ("*B", 3, 5)), sr.inner(("*B", 3), ("*C", 3)), sr.tensordot(("*B", 3), (3, "*C"), 1)]
    for answer in two:
        assert isinstance(answer, Unknown) and answer.likely is None and "a shape holds one at most" in answer.reason
    # Their summed sizes are still checked.
    assert sr.dot(("*B", 3), ("*B", 4, 5)).refusal.kind == "dot-core"  # type: ignore[union-attr]
    doubt = sr.inner(("*B", "n"), ("*C", 3))
    assert isinstance(doubt, Unknown) and [d.kind for d in doubt.doubts] == ["inner-core"]
    # vecdot broadcasts the runs instead, as `broadcast` does.
    assert shown(sr.vecdot(("*B", 3), ("*B", 3))) == "(*B,)"


def test_broadcast_to_with_runs() -> None:
    # The calls of issue #99: the sizes after the target's run meet the array's from the back.
    refusal = sr.broadcast_to((4,), ("*Ts", 3))
    assert isinstance(refusal, Refused) and (refusal.refusal.kind, refusal.refusal.sizes) == ("broadcast-to", (4, 3))
    assert shown(sr.broadcast_to((3,), ("*Ts", 3))) == "(*Ts, 3)"
    # A 1 of the array meets the run, or the sizes before it: it fits, if the run is long enough to hold it.
    reaching = sr.broadcast_to((1, 3), ("*Ts", 3))
    assert isinstance(reaching, Unknown) and reaching.likely == Known((Run("Ts"), 3)) and reaching.doubts == ()
    assert shown(sr.broadcast_to((1, 3), ("*Ts", 3), facts=sr.Facts().rank_at_least("Ts", 1))) == "(*Ts, 3)"
    assert shown(sr.broadcast_to((1, 3), ("k", "*Ts", 3))) == "(k, *Ts, 3)"
    # Any other size there meets a size of the run.
    doubt = sr.broadcast_to((2, 3), ("*Ts", 3))
    assert isinstance(doubt, Unknown) and doubt.likely == Known((Run("Ts"), 3))
    assert [(d.kind, d.axis, d.sizes) for d in doubt.doubts] == [("broadcast-to", -2, (2, Run("Ts")))]
    # The array's run fits the target's own, with as many axes after it.
    assert shown(sr.broadcast_to(("*B", 1), ("k", "*B", 3))) == "(k, *B, 3)"
    assert shown(sr.broadcast_to((1, "*B", "n"), ("k", "*B", "n"))) == "(k, *B, n)"
    assert sr.broadcast_to((2, "*B", 1), (5, "*B", 3)).refusal.kind == "broadcast-to"  # type: ignore[union-attr]
    # Too many axes at every length of the run.
    assert sr.broadcast_to(("*B", 1, 1), ("*B", 3)).refusal.kind == "broadcast-to-rank"  # type: ignore[union-attr]
    assert sr.broadcast_to(("*B", 3, 3), (4,)).refusal.kind == "broadcast-to-rank"  # type: ignore[union-attr]
    # A run that must stretch to sizes of the target, or meets another run.
    for answer in [
        sr.broadcast_to(("*B", 3), (4, 3)),
        sr.broadcast_to(("*B", 3), ("*C", 3)),
        sr.broadcast_to(("*?", 3), ("*?", 3)),
        sr.broadcast_to(("*B", 3), ("*B", 2, 3)),
    ]:
        assert isinstance(answer, Unknown) and answer.likely is not None, answer
    # Sizes that never stretch, where the runs may give the array more axes than the target, refused for that
    # first (#163): the likely reading is the refusal of long runs.
    apart = sr.broadcast_to(("*B", 2), ("*C", 3))
    assert isinstance(apart, Unknown) and apart.likely.refusal.kind == "broadcast-to"  # type: ignore[union-attr]
    assert sr.broadcast_to(("*B", 2), ("*B", 3)).refusal.kind == "broadcast-to"  # type: ignore[union-attr]


@numpy_only
def test_outer_flattens_a_run() -> None:
    # Issue #99: the number of elements of a shape with a run has no size, but the rank is two.
    answer = sr.outer(("*Ts", 3), (4,))
    assert isinstance(answer, Unknown) and answer.likely == Known((sr.ANY, 4))
    assert sr.fmt_shape(answer.likely.value) == "(?, 4)"
    assert isinstance(sr.outer((2,), ("*Ts",)), Unknown)
    # A size of 0 beside the run empties it at every length.
    assert sr.outer(("*Ts", 0), (4,)) == Known((0, 4))


@numpy_only
def test_reduce_over_axes_on_either_side_of_the_run() -> None:
    assert shown(sr.reduce(("*B", "n"), axis=-1)) == "(*B,)"
    assert isinstance(sr.reduce(("*B", "n"), axis=0), Unknown)
    assert isinstance(sr.reduce(("*B", "n"), axis=0, facts=sr.Facts().rank_at_least("B", 1)), Unknown)
    assert shown(sr.reduce(("m", "*B", "n"), axis=(0, -1), keepdims=True)) == "(1, *B, 1)"
    assert sr.reduce(("*B", "n")) == Known(())
    assert sr.reduce(("*B", "n"), axis=(-1, 1 - 2)).refusal.kind == "axis-repeated"  # type: ignore[union-attr]


@numpy_only
def test_index_with_an_ellipsis() -> None:
    assert shown(sr.index(("*B", "n + 1"), (..., 0))) == "(*B,)"
    assert shown(sr.index(("*B",), (..., None))) == "(*B, 1)"
    assert shown(sr.index(("m + 1", "*B", "n"), (0, ..., slice(None, None, 2)))) == "(*B, (n+1)//2)"
    assert isinstance(sr.index(("*B", "n"), 0), Unknown)
    assert sr.index(("*B", "n"), (..., ..., 0)).refusal.kind == "index-ellipsis"  # type: ignore[union-attr]
    assert sr.index(("*B", 2), (..., 2)).refusal.kind == "index-out-of-bounds"  # type: ignore[union-attr]


@numpy_only
def test_axis_movers() -> None:
    assert shown(sr.moveaxis(("*B", "n"), -1, 0)) == "(n, *B)"
    assert shown(sr.swapaxes(("*B", "n", "k"), -1, -2)) == "(*B, k, n)"
    assert shown(sr.expand_dims(("*B", "n"), (0, -1))) == "(1, *B, n, 1)"
    assert isinstance(sr.transpose(("*B", "n")), Unknown)
    assert sr.transpose(("*B", "n", "k"), (1, 0, 2)) != Known(())
    assert sr.transpose(("*B", "n", "k"), (0,)).refusal.kind == "transpose-count"  # type: ignore[union-attr]


@numpy_only
def test_stack_and_concatenate() -> None:
    assert shown(sr.stack([("*B", "n"), ("*B", "n")], 0)) == "(2, *B, n)"
    assert shown(sr.stack([("*B", "n"), ("*B", "n")], -1)) == "(*B, n, 2)"
    assert shown(sr.concatenate([("*B", "n"), ("*B", "m")], -1)) == "(*B, m+n)"
    assert isinstance(sr.concatenate([("*B", "n"), ("*C", "n")], -1), Unknown)
    assert isinstance(sr.concatenate([("*B", "n"), ("*B", "n")], None), Unknown)
    # Issue #152: refused at every length of the run, as NumPy raises at each.
    assert sr.concatenate([(), ("*B",)]).refusal.kind == "join-scalar"  # type: ignore[union-attr]
    assert sr.concatenate([(2, 3), ("*B", 3, 4, 5)]).refusal.kind == "join-rank"  # type: ignore[union-attr]
    assert sr.concatenate([(2, 3), ("*B", 3, 4, 5)], 5).refusal.kind == "axis-out-of-range"  # type: ignore[union-attr]
    assert sr.stack([(2,), ("*B", 3)]).refusal.kind == "stack-mismatch"  # type: ignore[union-attr]
    assert sr.stack([(2,), ("*B", 4, 5)]).refusal.kind == "stack-mismatch"  # type: ignore[union-attr]
    for length in range(4):
        run = (2,) * length
        with pytest.raises(ValueError):
            np.concatenate([np.zeros(()), np.zeros(run)])
        with pytest.raises(ValueError):
            np.concatenate([np.zeros((2, 3)), np.zeros((*run, 3, 4, 5))])
        for other in ((*run, 3), (*run, 4, 5)):
            with pytest.raises(ValueError):
                np.stack([np.zeros(2), np.zeros(other)])
    # Shapes that are one at some length of the run are not refused.
    assert isinstance(sr.stack([(), ("*B",)]), Unknown)
    assert isinstance(sr.stack([(2,), ("*B", 2)]), Unknown)
    assert isinstance(sr.concatenate([(2,), ("*B", 3)]), Unknown)


@numpy_only
def test_one_run_beside_different_numbers_of_axes_is_refused() -> None:
    # The ranks differ at every length of the run, as they would without it.
    for operands in ([("*B", "k"), ("*B",)], [("*B", "k"), ("*B", "k", "j")], [("*B",), ("k", "*B")]):
        for axis in (0, -1, 5):
            answer = sr.concatenate(operands, axis)
            if axis == 5 or operands[0] == ("*B",):
                # NumPy brings the axis into range for the first array, and refuses one with no axes, before it
                # compares the ranks: out of range while the run is short, or no axes where it is empty (#163).
                # The likely reading is the ranks' refusal, which a long run raises. A run of three does not
                # reach axis 5; the oracle probes a run that does (#250).
                assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused), answer
                assert answer.likely.refusal.kind == "join-rank"  # type: ignore[union-attr]
            else:
                assert isinstance(answer, Refused) and answer.refusal.kind == "join-rank", answer
            answer = sr.stack(operands, axis)
            assert isinstance(answer, Refused) and answer.refusal.kind == "stack-mismatch", answer
    # The draw of #250: likely the ranks, which a run longer than the axis raises. At three axes, axis 3 is
    # still out of range for (*B,).
    drawn = sr.concatenate([("*B",), ("n", "*B"), ("*B",)], 3)
    assert isinstance(drawn, Unknown) and isinstance(drawn.likely, Refused), drawn
    assert drawn.likely.refusal.kind == "join-rank"  # type: ignore[union-attr]
    assert sr.concatenate([("n", "k"), ("n",)], -1).refusal.kind == "join-rank"  # type: ignore[union-attr]
    assert sr.stack([("n", "k"), ("n",)], -1).refusal.kind == "stack-mismatch"  # type: ignore[union-attr]
    # Flattened first, arrays of any rank join.
    assert isinstance(sr.concatenate([("*B", "k"), ("*B",)], None), Unknown)


def _filled(shape: tuple[Any, ...], length: int) -> tuple[int, ...]:
    """A shape with its run written as `length` axes of size 2."""
    return tuple(d for entry in shape for d in ((2,) * length if str(entry).startswith("*") else (entry,)))


# What NumPy's message says for each refusal of the calls below, to tell its ValueErrors apart.
_NUMPY_SAYS = {
    "join-scalar": "zero-dimensional", "join-rank": "same number of dimensions", "axis-out-of-range": "out of bounds",
    "join-mismatch": "must match exactly", "axis-repeated": "repeated axis", "moveaxis-count": "same number",
    "broadcast-to": "could not be broadcast", "broadcast-to-rank": "more dimensions",
}


def _refused_at_each_length(
    call: Callable[[list[tuple[Any, ...]]], sr.Outcome[sr.Shape]],
    numpy_call: Callable[[list[tuple[int, ...]]], object],
    shapes: list[tuple[Any, ...]],
) -> list[str]:
    """The kind the rule refuses with at each length of the run, 0 to 6, each held to what NumPy raises there."""
    kinds = []
    for length in range(7):
        real = [_filled(shape, length) for shape in shapes]
        concrete = call(real)
        assert isinstance(concrete, Refused), (real, concrete)
        with pytest.raises(Exception) as raised:  # noqa: PT011
            numpy_call(real)
        assert concrete.refusal.raises in {cls.__name__ for cls in type(raised.value).__mro__}, (real, raised.value)
        assert _NUMPY_SAYS[concrete.refusal.kind] in str(raised.value), (real, concrete, raised.value)
        kinds.append(concrete.refusal.kind)
    return kinds


def _zeros(shapes: list[tuple[int, ...]]) -> list[np.ndarray[Any, Any]]:
    return [np.zeros(shape) for shape in shapes]


@numpy_only
@pytest.mark.parametrize(("call", "numpy_call", "shapes", "likely"), [
    # No axes at an empty run, the axis out of range at a run of one, the ranks beyond.
    (lambda s: sr.concatenate(s, axis=1), lambda s: np.concatenate(_zeros(s), axis=1), [("*B",), (2, "*B")],
     "join-rank"),
    (lambda s: sr.concatenate(s, axis=1), lambda s: np.concatenate(_zeros(s), axis=1), [("*B", 3), ("*B", 3, 1)],
     "join-rank"),
    # Axis 9 is out of range for runs of up to 5 axes, and axis 0 is named twice beyond.
    (lambda s: sr.expand_dims(s[0], (0, 0, 9)), lambda s: np.expand_dims(*_zeros(s), (0, 0, 9)), [("*B", 3)],
     "axis-repeated"),
    # The sizes never stretch, and the array has more axes than the target at every run that is not empty.
    (lambda s: sr.broadcast_to(s[0], (1, 1)), lambda s: np.broadcast_to(*_zeros(s), (1, 1)), [("*B", 0, 5)],
     "broadcast-to-rank"),
    (lambda s: sr.broadcast_to(s[0], (3, 1, 1)), lambda s: np.broadcast_to(*_zeros(s), (3, 1, 1)), [("*B", 0, 5)],
     "broadcast-to-rank"),
    # The target's run: too many axes for a short one, sizes that never stretch for a long one.
    (lambda s: sr.broadcast_to(s[0], s[1]), lambda s: np.broadcast_to(np.zeros(s[0]), s[1]), [(5, 2), ("*T", 3)],
     "broadcast-to"),
    # The counts differ, and the destination is out of range while the run is short.
    (lambda s: sr.moveaxis(s[0], (0, 1), 5), lambda s: np.moveaxis(*_zeros(s), (0, 1), 5), [("*B", 3)],
     "moveaxis-count"),
])
def test_a_refusal_that_changes_with_the_length_of_the_run_is_unknown(
    call: Callable[[list[tuple[Any, ...]]], sr.Outcome[sr.Shape]],
    numpy_call: Callable[[list[tuple[int, ...]]], object],
    shapes: list[tuple[Any, ...]],
    likely: str,
) -> None:
    # Issue #163: the concrete rule and NumPy name another fault at some lengths, the likely one at long runs.
    answer = call(shapes)
    assert isinstance(answer, Unknown) and isinstance(answer.likely, Refused), answer
    assert answer.likely.refusal.kind == likely, answer
    kinds = _refused_at_each_length(call, numpy_call, shapes)
    assert kinds[-1] == likely and len(set(kinds)) > 1, kinds


@numpy_only
@pytest.mark.parametrize(("call", "numpy_call", "shapes", "kind"), [
    # A source named twice is refused for that at every length, before the counts are compared (#163).
    (lambda s: sr.moveaxis(s[0], (0, 0), 5), lambda s: np.moveaxis(*_zeros(s), (0, 0), 5), [("*B", 3)],
     "axis-repeated"),
    (lambda s: sr.moveaxis(s[0], 0, (1, 1)), lambda s: np.moveaxis(*_zeros(s), 0, (1, 1)), [("*B", 3, 4)],
     "axis-repeated"),
    (lambda s: sr.expand_dims(s[0], (0, 0, 1)), lambda s: np.expand_dims(*_zeros(s), (0, 0, 1)), [("*B", 3)],
     "axis-repeated"),
    # In range for the first array at every length, the ranks are refused at every length.
    (lambda s: sr.concatenate(s, axis=0), lambda s: np.concatenate(_zeros(s), axis=0), [("*B", 3), ("*B", 3, 1)],
     "join-rank"),
    # One run in both: the ranks fit at every length, and the sizes never do.
    (lambda s: sr.broadcast_to(s[0], s[1]), lambda s: np.broadcast_to(np.zeros(s[0]), s[1]),
     [("*B", 0, 5), ("*B", 1, 1)], "broadcast-to"),
])
def test_a_refusal_at_every_length_of_the_run_is_the_one_numpy_raises(
    call: Callable[[list[tuple[Any, ...]]], sr.Outcome[sr.Shape]],
    numpy_call: Callable[[list[tuple[int, ...]]], object],
    shapes: list[tuple[Any, ...]],
    kind: str,
) -> None:
    answer = call(shapes)
    assert isinstance(answer, Refused) and answer.refusal.kind == kind, answer
    assert set(_refused_at_each_length(call, numpy_call, shapes)) == {kind}


def test_different_runs_beside_different_numbers_of_axes_may_have_one_rank() -> None:
    for operands in (
        [("*B", "k"), ("*C",)],
        [("*B", "k"), ("n",)],
        [("*B", "k"), ("n", "k", "j")],
        [(ANY_RUN, "k"), (ANY_RUN,)],
    ):
        assert isinstance(sr.concatenate(operands, -1), Unknown), operands
        assert isinstance(sr.stack(operands, -1), Unknown), operands


# The first reproduction of sofeikov/numty#411.


def test_the_batch_axes_of_a_multinomial() -> None:
    n, p = ("*Ts",), ("*Ts", "K")
    s = sr.reduce(p, axis=-1).unwrap()
    newaxis = (..., None)
    # The three revealed types.
    assert shown(sr.broadcast(sr.index(n, newaxis).unwrap(), p)) == "(*Ts, K)"
    assert shown(sr.broadcast(n, s)) == "(*Ts,)"
    assert shown(sr.broadcast(p, sr.index(s, newaxis).unwrap())) == "(*Ts, K)"
    # The three returns numty accepted: each Unknown, with the axis in doubt.
    for answer, axis in [
        (sr.broadcast(n, p), -1),
        (sr.broadcast(sr.index(n, newaxis).unwrap(), s), -2),
        (sr.broadcast(p, s), -1),
    ]:
        assert isinstance(answer, Unknown), answer
        assert [d.axis for d in answer.doubts] == [axis]


# Every other rule answers Unknown, for now.

NOT_YET: list[tuple[str, Callable[[sr.Shape], Any]]] = [
    ("cumulative", lambda s: sr.cumulative(s, -1)),
    # With an axis: the Array API's squeeze refuses `axis=None` whatever the shape.
    ("squeeze", lambda s: sr.squeeze(s, 0)),
    ("reshape", lambda s: sr.reshape(s, (-1,))),
    ("reshape-to", lambda s: sr.reshape((6,), ("*B", 2))),
    ("hstack", lambda s: sr.hstack([s, s])),
    ("vstack", lambda s: sr.vstack([s, s])),
    ("dstack", lambda s: sr.dstack([s, s])),
    ("column_stack", lambda s: sr.column_stack([s, s])),
    ("like", lambda s: sr.like(s)),
    ("pad", lambda s: sr.pad(s, 1)),
    ("diff", lambda s: sr.diff(s)),
    ("tile", lambda s: sr.tile(s, 2)),
    ("repeat", lambda s: sr.repeat(s, 2)),
    ("searchsorted", lambda s: sr.searchsorted((4,), s)),
    ("partition", lambda s: sr.partition(s, 1)),
    ("argpartition", lambda s: sr.argpartition(s, 1)),
]


@pytest.mark.parametrize("rule", [rule for _, rule in NOT_YET], ids=[name for name, _ in NOT_YET])
def test_a_rule_that_has_not_learned_runs_answers_unknown(rule: Callable[[sr.Shape], Any]) -> None:
    answer = rule(sr.as_shape("*B, 3, 4"))
    assert isinstance(answer, Unknown), answer
    assert "run of axes" in answer.reason


def test_a_layout_or_an_index_array_has_no_run() -> None:
    for build in (
        lambda: sr.layout.c_order(("*B", 2)),
        lambda: sr.Layout(("*B", 2), (1,)),
        lambda: sr.IntArray(("*B",)),
        lambda: sr.Mask(("*B",)),
    ):
        with pytest.raises(sr.dims.RunNotModelled):
            build()
        with pytest.raises(ValueError):
            build()


# Facts about runs.


def test_rank_facts() -> None:
    facts = sr.Facts().rank_at_least("*B", 2).rank_at_least(Run("B"), 1).at_least("n", 1)
    assert facts.rank_low("B") == 2 and facts.rank_low("C") == 0
    assert repr(facts) == "Facts(len(*B) >= 2, len(*B) >= 1, n >= 1)"
    assert facts.holds({"n": 1}, {"B": (0, 0)}) and not facts.holds({"n": 1}, {"B": (0,)})
    assert facts == sr.Facts().at_least("n", 1).rank_at_least("B", 1).rank_at_least("B", 2)
    with pytest.raises(ValueError):
        sr.Facts().rank_at_least("B", -1)
    with pytest.raises(ValueError):
        sr.Facts().rank_at_least(ANY_RUN, 1)
    with pytest.raises(ValueError):
        sr.Facts().rank_at_least("B C", 1)


def test_a_run_name_is_read_in_nfkc_form() -> None:
    # As a size's name is (#151): the micro sign `µ` is the Greek letter `μ` (#164).
    micro, mu = "\u00b5", "\u03bc"
    assert sr.dim(micro) == sr.sym(mu)
    assert Run(micro) == Run(mu) and Run(micro).name == mu
    assert sr.dims.same_run(micro, mu) and sr.dims.same_run(f"*{micro}", Run(mu))
    assert sr.broadcast((f"*{micro}",), (f"*{mu}",)) == Known((Run(mu),))
    assert sr.as_shape((f"*{micro}", "n")) == sr.as_shape((f"*{mu}", "n"))
    facts = sr.Facts().rank_at_least(micro, 1)
    assert facts.rank_low(mu) == 1 and facts == sr.Facts().rank_at_least(f"*{mu}", 1)
    assert not facts.holds({}, {mu: ()}) and facts.holds({}, {micro: (2,)})
    assert sr.broadcast((f"*{mu}",), (1,), facts=facts) == Known((Run(mu),))
    assert sr.dims.substitute_shape(sr.as_shape((f"*{mu}", "n")), {"n": 2}, runs={micro: (3,)}) == (3, 2)
    with pytest.raises(ValueError):
        Run("\ufe61B")  # NFKC reads the small asterisk as `*`


# Held against NumPy.


def operand_lists(most: int = 3) -> st.SearchStrategy[list[tuple[str, ...]]]:
    return st.lists(some_shapes(), min_size=1, max_size=most).filter(lambda ops: any(_has_run(s) for s in ops))


def _has_run(shape: tuple[str, ...]) -> bool:
    return any(d.startswith("*") for d in shape)


facts_about_runs = st.sampled_from([None, None, sr.Facts().rank_at_least("B", 1), sr.Facts().rank_at_least("B", 2)])


@RUNS
@given(operand_lists(), length_three(), facts_about_runs)
def test_broadcast(operands: list[tuple[str, ...]], long: dict[str, tuple[int, ...]], facts: sr.Facts | None) -> None:
    answer = sr.broadcast(*[seen_runs(s) for s in operands], facts=facts)
    check_runs(answer, operands, lambda real: xp.broadcast_shapes(*real), long, facts)


@RUNS
@given(
    st.lists(run_shapes(runs=("B",)), min_size=1, max_size=2).flatmap(
        # At most three axes: the likely reading is checked with runs of three.
        lambda ops: st.lists(sized_shapes(1).map(lambda s: ("1", "1", *s)), max_size=1).map(lambda f: ops + f)
    ),
    length_three(),
    facts_about_runs,
)
def test_broadcast_of_one_run_with_ones(
    operands: list[tuple[str, ...]], long: dict[str, tuple[int, ...]], facts: sr.Facts | None
) -> None:
    # The cases a run's length decides: 1s that reach past the axes after the run.
    answer = sr.broadcast(*[seen_runs(s) for s in operands], facts=facts)
    check_runs(answer, operands, lambda real: xp.broadcast_shapes(*real), long, facts)


@st.composite
def matrix_stacks(draw: st.DrawFn) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Two operands of a matrix product, one with a run, whose inner sizes often agree."""
    inner = draw(st.sampled_from(["m", "n", "2", "m+1"]))
    size = st.sampled_from(["m", "n", "1", "2", "n+1"])

    def operand(left: bool) -> tuple[str, ...]:
        core = [draw(size), inner] if left else [inner, draw(size)]
        if draw(st.booleans()):
            core[0 if left else 1] = draw(size)
        kind = draw(st.sampled_from(["run", "run", "run", "matrix", "vector", "stack"]))
        if kind == "vector":
            return (inner,)
        if kind == "matrix":
            return tuple(core)
        if kind == "stack":
            return (draw(size), *core)
        lead = draw(st.lists(size, max_size=1))
        return (*lead, f"*{draw(st.sampled_from(['B', 'B', 'C', 'H']))}", *draw(st.lists(size, max_size=1)), *core)

    return operand(True), operand(False)


@RUNS
@given(st.one_of(matrix_stacks(), st.tuples(some_shapes(4), some_shapes(4))), length_three())
def test_matmul(pair: tuple[tuple[str, ...], tuple[str, ...]], long: dict[str, tuple[int, ...]]) -> None:
    a, b = pair
    answer = sr.matmul(seen_runs(a), seen_runs(b))
    check_runs(answer, [a, b], lambda real: xp.matmul(empty(real[0]), empty(real[1])), long)


@RUNS
@given(run_shapes(most=3), st.one_of(st.none(), axes, axis_lists), st.booleans(), length_three())
def test_reduce(shape: tuple[str, ...], axis: Any, keepdims: bool, long: dict[str, tuple[int, ...]]) -> None:
    for needs_elements, scalar_axis, function in [(False, True, xp.sum), (True, True, xp.max), (False, False, xp.mean)]:
        answer = sr.reduce(seen_runs(shape), axis, keepdims, needs_elements=needs_elements, scalar_axis=scalar_axis)
        check_runs(
            answer, [shape], lambda real, f=function: f(empty(real[0]), axis=axis, keepdims=keepdims), long,
            likely_runs=long_enough(axis),
        )


_QUANTILES = {"quantile": 0.5, "percentile": 50, "nanquantile": 0.5, "nanpercentile": 50}


@RUNS
@given(
    st.sampled_from(sr.reduce_shape_names()),
    run_shapes(runs=("B", "H")),
    st.one_of(st.none(), axes, axis_lists),
    st.booleans(),
    length_three(),
)
def test_reduce_shape_by_name(
    name: str, shape: tuple[str, ...], axis: Any, keepdims: bool, long: dict[str, tuple[int, ...]]
) -> None:
    answer = sr.reduce_shape(name, seen_runs(shape), axis, keepdims)
    if isinstance(answer, Unknown) and "before NumPy 2.5" in answer.reason:
        return
    if isinstance(answer, Unknown) and name in ("nanargmax", "nanargmin") and isinstance(axis, tuple):
        # Axes that may not be valid: AxisError for a float array, TypeError
        # for an integer one, which the likely reading names.
        return
    function = getattr(xp, name)
    extra = (_QUANTILES[name],) if name in _QUANTILES else ()
    for dtype in REDUCED_TYPES:
        check_runs(
            answer, [shape],
            lambda real, dtype=dtype: function(xp.zeros(real[0], dtype), *extra, axis=axis, keepdims=keepdims),
            long,
            likely_runs=long_enough(axis),
        )


bounds = st.one_of(st.none(), st.integers(-4, 4))
steps = st.one_of(st.none(), st.integers(-2, 2).filter(lambda s: s != 0))
items = st.one_of(st.integers(-3, 3), st.builds(slice, bounds, bounds, steps), st.none(), st.just(Ellipsis))
keys = st.one_of(items, st.lists(items, max_size=4).map(tuple))


@RUNS
@given(run_shapes(most=3), keys, length_three())
def test_index(shape: tuple[str, ...], key: Any, long: dict[str, tuple[int, ...]]) -> None:
    answer = sr.index(seen_runs(shape), key)
    check_runs(answer, [shape], lambda real: xp.index(empty(real[0]), key), long, likely=False)


@RUNS
@given(run_shapes(most=3), advanced_keys(concrete=True), st.integers(0, 3), length_three())
@example(  # likely 0, but 1 at m = 8 (#221)
    ("m-1", "*B"), [("basic", slice(2, -6, -1))], 0, {"B": (0, 0, 0), "C": (0, 0, 0), "H": (0, 0, 0)}
)
@example(  # likely m-9, negative at m = 8 (#221)
    ("m-1", "*B"), [("basic", slice(2, -6))], 0, {"B": (0, 0, 0), "C": (0, 0, 0), "H": (0, 0, 0)}
)
def test_index_by_arrays_and_masks(
    shape: tuple[str, ...], spec: list[tuple[Any, ...]], length: int, long: dict[str, tuple[int, ...]]
) -> None:
    for entry in spec:
        if entry[0] == "mask" and length > int(np.prod(entry[1])):
            return
    key = real_key(spec, {LENGTH: length})
    answer = sr.index(seen_runs(shape), rule_key(spec, length))
    if isinstance(answer, Unknown) and "from NumPy 2.3" in answer.reason:
        return
    # An integer or a slice is read for an axis long enough to hold it, and LARGE's axes are as short as 4: as
    # `test_index` does, hold the likely reading only of keys of index arrays and masks (#221).
    bounded = any(
        entry[0] == "basic" and isinstance(entry[1], (int, slice)) and not isinstance(entry[1], bool) for entry in spec
    )
    check_runs(answer, [shape], lambda real: xp.index(empty(real[0]), key), long, likely=not bounded)


@RUNS
@given(run_shapes(most=3), st.one_of(st.none(), st.lists(st.integers(-4, 4), max_size=4)), length_three())
def test_transpose(shape: tuple[str, ...], order: list[int] | None, long: dict[str, tuple[int, ...]]) -> None:
    answer = sr.transpose(seen_runs(shape), order)
    check_runs(answer, [shape], lambda real: xp.transpose(empty(real[0]), order), long, likely_runs=long_enough(order))


@RUNS
@given(run_shapes(most=3), axes, axes, length_three())
def test_swapaxes(shape: tuple[str, ...], a: int, b: int, long: dict[str, tuple[int, ...]]) -> None:
    answer = sr.swapaxes(seen_runs(shape), a, b)
    check_runs(answer, [shape], lambda real: xp.swapaxes(empty(real[0]), a, b), long, likely_runs=long_enough(a, b))


@RUNS
@given(run_shapes(most=3), st.one_of(axes, axis_lists), st.one_of(axes, axis_lists), length_three())
def test_moveaxis(shape: tuple[str, ...], source: Any, target: Any, long: dict[str, tuple[int, ...]]) -> None:
    answer = sr.moveaxis(seen_runs(shape), source, target)
    check_runs(
        answer, [shape], lambda real: xp.moveaxis(empty(real[0]), source, target), long,
        likely_runs=long_enough(source, target),
    )


@RUNS
@given(run_shapes(most=3), st.one_of(axes, axis_lists), length_three())
def test_expand_dims(shape: tuple[str, ...], axis: Any, long: dict[str, tuple[int, ...]]) -> None:
    answer = sr.expand_dims(seen_runs(shape), axis)
    check_runs(answer, [shape], lambda real: xp.expand_dims(empty(real[0]), axis), long, likely_runs=long_enough(axis))


def joined(most: int) -> st.SearchStrategy[list[tuple[str, ...]]]:
    """Shapes to join: one shape with a run, and others like it in places."""

    @st.composite
    def build(draw: st.DrawFn) -> list[tuple[str, ...]]:
        first = draw(run_shapes(runs=("B", "B", "H")))
        out = [first]
        for _ in range(draw(st.integers(0, most - 1))):
            other = list(first) if draw(st.booleans()) else list(draw(some_shapes()))
            if other and draw(st.booleans()):
                i = draw(st.integers(0, len(other) - 1))
                if not other[i].startswith("*"):
                    other[i] = draw(st.sampled_from(["m", "n", "1", "2", "m+n"]))
            if draw(st.integers(0, 3)) == 0:
                # One axis more or fewer beside the run.
                sides = [i for i, d in enumerate(other) if not d.startswith("*")]
                if sides and draw(st.booleans()):
                    del other[draw(st.sampled_from(sides))]
                else:
                    other.insert(draw(st.integers(0, len(other))), draw(st.sampled_from(["n", "1", "2"])))
            out.append(tuple(other))
        return out

    return build()


@RUNS
@given(joined(3), axes, length_three())
def test_stack(operands: list[tuple[str, ...]], axis: int, long: dict[str, tuple[int, ...]]) -> None:
    answer = sr.stack([seen_runs(s) for s in operands], axis)
    check_runs(
        answer, operands, lambda real: xp.stack([empty(s) for s in real], axis=axis), long,
        likely_runs=long_enough(axis),
    )


@st.composite
def concatenated(draw: st.DrawFn) -> tuple[list[tuple[str, ...]], int | None]:
    """Shapes that differ mostly at the axis they are joined along, and the axis."""
    first = list(draw(run_shapes(runs=("B", "B", "H"), most=2)))
    at = next(i for i, d in enumerate(first) if d.startswith("*"))
    sides = [i for i in range(len(first)) if i != at]
    if not sides or draw(st.integers(0, 4)) == 0:
        return draw(joined(3)), draw(st.one_of(st.none(), axes))
    joined_at = draw(st.sampled_from(sides))
    axis = joined_at if joined_at < at else joined_at - len(first)
    out = [tuple(first)]
    for _ in range(draw(st.integers(0, 2))):
        other = list(first)
        other[joined_at] = draw(st.sampled_from(["m", "n", "1", "2", "m+n"]))
        if draw(st.integers(0, 3)) == 0:
            other[draw(st.sampled_from(sides))] = draw(st.sampled_from(["m", "n", "2"]))
        out.append(tuple(other))
    return out, axis


@RUNS
@given(concatenated(), length_three())
@example(  # axis 3 is still out of range for (*B,) at a run of three (#250)
    ([("*B",), ("n", "*B"), ("*B",)], 3), {"B": (0, 0, 0), "C": (0, 0, 0), "H": (0, 0, 0)}
)
def test_concatenate(joining: tuple[list[tuple[str, ...]], int | None], long: dict[str, tuple[int, ...]]) -> None:
    operands, axis = joining
    answer = sr.concatenate([seen_runs(s) for s in operands], axis)
    check_runs(
        answer, operands, lambda real: xp.concatenate([empty(s) for s in real], axis=axis), long,
        likely_runs=long_enough(axis),
    )


@st.composite
def summed_operands(draw: st.DrawFn) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Two operands of a product, most with a run, whose last two sizes often hold one shared size."""
    inner = draw(st.sampled_from(["m", "n", "2", "m+1"]))
    size = st.sampled_from(["m", "n", "1", "2", "n+1"])

    def operand() -> tuple[str, ...]:
        body = [inner, *draw(st.lists(size, max_size=1))]
        if draw(st.booleans()):
            body.reverse()
        kind = draw(st.sampled_from(["run", "run", "run", "sizes", "scalar"]))
        if kind == "scalar":
            return ()
        if kind == "sizes":
            return (*draw(st.lists(size, max_size=1)), *body)
        run = f"*{draw(st.sampled_from(['B', 'B', 'C', 'H']))}"
        return (*draw(st.lists(size, max_size=1)), run, *draw(st.lists(size, max_size=1)), *body)

    return operand(), operand()


product_pairs = st.one_of(summed_operands(), st.tuples(some_shapes(3), some_shapes(3))).filter(
    lambda pair: _has_run(pair[0]) or _has_run(pair[1])
)
tensordot_axes = st.one_of(
    integers(-1, 3),
    st.tuples(st.lists(st.integers(-3, 3), max_size=2), st.lists(st.integers(-3, 3), max_size=2)),
    st.tuples(st.integers(-3, 2), st.integers(-3, 2)),
)


@st.composite
def stretched(draw: st.DrawFn) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """An array and a target of `broadcast_to`, one with a run at least; the array is often an end of the target."""
    target = draw(some_shapes(4))
    if draw(st.booleans()):
        shape = draw(some_shapes(3))
    else:
        end = list(target[len(target) - draw(st.integers(0, len(target))):])
        shape = [d if d.startswith("*") or draw(st.booleans()) else "1" for d in end]
        shape = [*draw(st.lists(st.sampled_from(["1", "2", "n"]), max_size=1)), *shape]
    pair = (tuple(shape), target)
    assume(_has_run(pair[0]) or _has_run(pair[1]))
    return pair


@RUNS
@given(stretched(), length_three(), facts_about_runs)
def test_broadcast_to(
    pair: tuple[tuple[str, ...], tuple[str, ...]], long: dict[str, tuple[int, ...]], facts: sr.Facts | None
) -> None:
    shape, target = pair
    answer = sr.broadcast_to(seen_runs(shape), seen_runs(target), facts=facts)
    check_runs(answer, [shape, target], lambda real: xp.broadcast_to(empty(real[0]), real[1]), long, facts)


@RUNS
@given(product_pairs, length_three())
def test_outer(pair: tuple[tuple[str, ...], tuple[str, ...]], long: dict[str, tuple[int, ...]]) -> None:
    a, b = pair
    answer = sr.outer(seen_runs(a), seen_runs(b))

    def outer(real: list[tuple[int, ...]]) -> object:
        at_most_elements(*real[0], *real[1])
        return xp.outer(empty(real[0]), empty(real[1]))

    check_runs(answer, [a, b], outer, long)


@RUNS
@given(product_pairs, length_three())
def test_dot(pair: tuple[tuple[str, ...], tuple[str, ...]], long: dict[str, tuple[int, ...]]) -> None:
    a, b = pair
    answer = sr.dot(seen_runs(a), seen_runs(b))
    check_runs(answer, [a, b], lambda real: xp.dot(empty(real[0]), empty(real[1])), long)


@RUNS
@given(product_pairs, length_three())
def test_inner(pair: tuple[tuple[str, ...], tuple[str, ...]], long: dict[str, tuple[int, ...]]) -> None:
    a, b = pair
    answer = sr.inner(seen_runs(a), seen_runs(b))
    check_runs(answer, [a, b], lambda real: xp.inner(empty(real[0]), empty(real[1])), long)


@RUNS
@given(product_pairs, integers(-3, 2), length_three())
def test_vecdot(pair: tuple[tuple[str, ...], tuple[str, ...]], axis: int, long: dict[str, tuple[int, ...]]) -> None:
    a, b = pair
    answer = sr.vecdot(seen_runs(a), seen_runs(b), axis)
    check_runs(
        answer, [a, b], lambda real: xp.vecdot(empty(real[0]), empty(real[1]), axis=axis), long,
        likely_runs=long_enough(axis),
    )


@RUNS
@given(product_pairs, tensordot_axes, length_three())
def test_tensordot(pair: tuple[tuple[str, ...], tuple[str, ...]], axes: Any, long: dict[str, tuple[int, ...]]) -> None:
    a, b = pair
    answer = sr.tensordot(seen_runs(a), seen_runs(b), axes)
    if isinstance(answer, Unknown) and "depends on the NumPy version" in answer.reason:
        return
    check_runs(
        answer, [a, b], lambda real: xp.tensordot(empty(real[0]), empty(real[1]), axes), long,
        likely_runs=long_enough(axes),
    )
