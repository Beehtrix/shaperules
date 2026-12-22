"""Loops in place held against NumPy: a target and an operand of one buffer, for every assignment.

The base is `np.arange(size).reshape(shape)`, so the value of each element
is where it lies in the buffer. Two chains of views are asked of the
layout rules and made on the real array: the target and the operand. In
C order over the target, step `j` writes the element `target.ravel()[j]`
and reads the element of the operand that NumPy's assignment broadcasts
to that place. Where `in_place` answers `Known`, its answer must be the
opposite of whether some step reads an element an earlier step wrote, or
two steps write one element from two different elements, for every
assignment the facts allow. Where it answers `Known(True)`, the loop run
in one pass must also leave the buffer as `target[...] = 3 * operand + 1`
does in NumPy. `Refused` must be NumPy's assignment raising, and nothing
else may be. Targets that hold an element twice are made with
`as_strided`, on layouts of known sizes.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from hypothesis import example, given
from hypothesis import strategies as st
from numpy.lib.stride_tricks import as_strided

import shaperules as sr
from shaperules import Known, Refused, Unknown
from shaperules import layout as L

from .oracle import NAMES, at, concrete_shapes, seen, shapes
from .test_layout import operations
from .test_overlap import allowed, chain, facts_of, long_sizes, lows, real_chain
from .test_shape_rules import RUNS


def read_after_write(writes: np.ndarray[Any, Any], reads: np.ndarray[Any, Any]) -> bool:
    """Whether some step reads an element that an earlier step wrote."""
    first: dict[int, int] = {}
    for step, where in enumerate(writes.tolist()):
        first.setdefault(where, step)
    return any(first.get(where, step) < step for step, where in enumerate(reads.tolist()))


def written_twice(writes: np.ndarray[Any, Any], reads: np.ndarray[Any, Any]) -> bool:
    """Whether two steps write one element from two different elements: then the order of the writes decides."""
    source: dict[int, int] = {}
    pairs = zip(writes.tolist(), reads.tolist(), strict=True)
    return any(source.setdefault(where, read) != read for where, read in pairs)


def fused(owner: np.ndarray[Any, Any], writes: np.ndarray[Any, Any], reads: np.ndarray[Any, Any]) -> Any:
    """The buffer after one pass that reads and writes as it goes."""
    buffer = owner.copy()
    for where, source in zip(writes.tolist(), reads.tolist(), strict=True):
        buffer[where] = 3 * buffer[source] + 1
    return buffer


def numpys(
    owner: np.ndarray[Any, Any], base: tuple[int, ...], ops_t: list[tuple[Any, ...]], ops_o: list[tuple[Any, ...]]
) -> Any:
    """The buffer after NumPy's own `target[...] = 3 * operand + 1`."""
    buffer = owner.copy()
    target, operand = real_chain(buffer, base, ops_t), real_chain(buffer, base, ops_o)
    target[...] = 3 * operand + 1
    return buffer


def held(
    base: tuple[Any, ...],
    ops_t: list[tuple[Any, ...]],
    ops_o: list[tuple[Any, ...]],
    facts: sr.Facts | None,
    limit: int = 12,
) -> sr.Outcome[bool] | None:
    """Ask `in_place` about the ends of two chains, and hold its answer to NumPy."""
    start = L.c_order(seen(base))
    target, operand = chain(start, ops_t, facts), chain(start, ops_o, facts)
    if target is None or operand is None:
        return None
    answer = L.in_place(target, operand, facts=facts)
    if isinstance(answer, Unknown):
        assert answer.likely == Known(False), answer
        return answer
    for sizes in allowed(base, facts):
        if facts is not None and not facts.holds(sizes):
            continue
        real_base = at(base, sizes, limit)
        if real_base is None:
            continue
        owner = np.arange(int(np.prod(real_base)), dtype=np.int64)
        real_t, real_o = real_chain(owner, real_base, ops_t), real_chain(owner, real_base, ops_o)
        if real_t is None or real_o is None:
            continue
        where = f"at {sizes}, base {real_base}, target {ops_t} gives {L.text(target)}, operand {ops_o}"
        # What each step reads, as NumPy's assignment broadcasts it.
        reads = np.empty(real_t.shape, dtype=np.int64)
        try:
            reads[...] = real_o
        except ValueError:
            assert isinstance(answer, Refused), f"{where}: {answer}, but NumPy's assignment raises"
            continue
        assert isinstance(answer, Known), f"{where}: {answer}, but NumPy's assignment works"
        writes = real_t.ravel()
        reads = reads.ravel()
        unsafe = read_after_write(writes, reads) or written_twice(writes, reads)
        assert unsafe != answer.value, f"{where} gives {L.text(operand)}: {answer}, but unsafe is {unsafe}"
        if answer.value:
            assert np.array_equal(fused(owner, writes, reads), numpys(owner, real_base, ops_t, ops_o)), where
    return answer


@RUNS
@given(shapes(min_rank=1, max_rank=3), st.lists(operations, max_size=3), st.lists(operations, max_size=3), lows)
# A size that may be negative, k-2, beside a broadcast: it once raised AssertionError (#157).
@example(("0", "k-2", "k"), [("transpose", None), ("index", 0)], [], {"k": 1, "m": 0, "n": 0})
def test_in_place_of_views(
    base: tuple[str, ...], ops_t: list[tuple[Any, ...]], ops_o: list[tuple[Any, ...]], low: dict[str, int]
) -> None:
    held(base, ops_t, ops_o, facts_of(low))


@RUNS
@given(concrete_shapes(min_rank=1, max_rank=3), st.lists(operations, max_size=3), st.lists(operations, max_size=3))
def test_in_place_of_known_sizes(
    base: tuple[int, ...], ops_t: list[tuple[Any, ...]], ops_o: list[tuple[Any, ...]]
) -> None:
    held(base, ops_t, ops_o, None)


# Pairs that a client fusing a loop meets: along each axis the target and
# the operand take slices of one length, shifted against each other, or the
# same or different integers, or the operand takes one element to be
# stretched over the target's axis. Either may then be reversed along an
# axis, or transposed.


def trimmed(start: int, total: int) -> slice:
    """The slice that drops `start` elements at the front and the rest of `total` at the back."""
    return slice(start or None, -(total - start) or None)


shifts = st.integers(0, 2).flatmap(
    lambda total: st.tuples(st.integers(0, total), st.integers(0, total)).map(
        lambda starts: (trimmed(starts[0], total), trimmed(starts[1], total))
    )
)
pairs = st.one_of(
    shifts,
    shifts,
    st.tuples(st.integers(-2, 2), st.integers(-2, 2)),
    st.tuples(st.sampled_from([slice(None), slice(1, None), slice(None, -1)]), st.integers(0, 1).map(
        lambda k: slice(k, k + 1)
    )),
    st.tuples(st.just(slice(None)), st.integers(-1, 1)),
)
axis_pairs = st.lists(st.tuples(pairs, st.booleans(), st.booleans()), min_size=1, max_size=3)


def side(axes: list[tuple[Any, bool]], transposed: bool) -> list[tuple[Any, ...]]:
    """The chain of one side: its picks, then its reversals, then a transpose."""
    ops: list[tuple[Any, ...]] = [("index", tuple(item for item, _ in axes))]
    kept = [backward for item, backward in axes if isinstance(item, slice)]
    if any(kept):
        ops.append(("index", tuple(slice(None, None, -1) if backward else slice(None) for backward in kept)))
    if transposed:
        ops.append(("transpose", None))
    return ops


def paired(
    picks: list[tuple[tuple[Any, Any], bool, bool]], transposes: tuple[bool, bool]
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    ops_t = side([(pair[0], back) for pair, back, _ in picks], transposes[0])
    ops_o = side([(pair[1], back) for pair, _, back in picks], transposes[1])
    return ops_t, ops_o


@RUNS
@given(long_sizes.map(tuple), axis_pairs, st.tuples(st.booleans(), st.booleans()))
def test_in_place_of_paired_picks(
    base: tuple[Any, ...], picks: list[tuple[tuple[Any, Any], bool, bool]], transposes: tuple[bool, bool]
) -> None:
    picks = picks[: len(base)]
    ops_t, ops_o = paired(picks, transposes)
    held(base, ops_t, ops_o, facts_of(dict.fromkeys(NAMES, 6)), limit=20)


@RUNS
@given(long_sizes.map(tuple), axis_pairs, st.tuples(st.booleans(), st.booleans()), lows)
def test_in_place_of_paired_picks_of_short_axes(
    base: tuple[Any, ...],
    picks: list[tuple[tuple[Any, Any], bool, bool]],
    transposes: tuple[bool, bool],
    low: dict[str, int],
) -> None:
    picks = picks[: len(base)]
    ops_t, ops_o = paired(picks, transposes)
    held(base, ops_t, ops_o, facts_of(low), limit=20)


# The examples of the issue and of the guide.

AT_LEAST_3 = sr.Facts().at_least("n", 3)


def view(layout: L.Layout, key: Any, facts: sr.Facts | None = AT_LEAST_3) -> L.Layout:
    return L.index(layout, key, facts=facts).unwrap()


def test_a_shift_is_safe_one_way() -> None:
    u = L.c_order(("n",))
    head, tail = view(u, slice(None, -1)), view(u, slice(1, None))
    assert L.in_place(head, tail, facts=AT_LEAST_3) == Known(True)
    assert L.in_place(tail, head, facts=AT_LEAST_3) == Known(False)
    two = sr.Facts().at_least("n", 2)
    assert L.in_place(view(u, slice(1, None), two), view(u, slice(None, -1), two), facts=two) == Unknown(
        "the loop in place is not proven safe;"
        " the step at 1 reads the element the step at 0 wrote if n-1 is at least 2",
        Known(False),
    )


def test_the_issue_example_against_numpy() -> None:
    u = np.zeros(6, dtype=np.int64)
    u[1:] = u[:-1] + 1
    assert u.tolist() == [0, 1, 1, 1, 1, 1]
    u = np.zeros(6, dtype=np.int64)
    for i in range(1, 6):
        u[i] = u[i - 1] + 1
    assert u.tolist() == [0, 1, 2, 3, 4, 5]


def test_more_than_one_axis() -> None:
    a = L.c_order(("n", "m"))
    f = sr.Facts().at_least("n", 4).at_least("m", 4)
    rows_down, rows_up = view(a, slice(1, None), f), view(a, slice(None, -1), f)
    assert L.in_place(rows_up, rows_down, facts=f) == Known(True)
    assert L.in_place(rows_down, rows_up, facts=f) == Known(False)
    right, left = view(a, (slice(None), slice(1, None)), f), view(a, (slice(None), slice(None, -1)), f)
    assert L.in_place(left, right, facts=f) == Known(True)
    assert L.in_place(right, left, facts=f) == Known(False)
    # One row down and one column left: the element read was written a row before.
    assert L.in_place(
        view(a, (slice(1, None), slice(None, -1)), f), view(a, (slice(None, -1), slice(1, None)), f), facts=f
    ) == Known(False)
    assert L.in_place(
        view(a, (slice(None, -1), slice(1, None)), f), view(a, (slice(1, None), slice(None, -1)), f), facts=f
    ) == Known(True)


def test_a_stretched_operand() -> None:
    a = L.c_order(("n", "m"))
    f = sr.Facts().at_least("n", 4).at_least("m", 4)
    # a[1:] = a[0]: the row read is never written.
    assert L.in_place(view(a, slice(1, None), f), view(a, 0, f), facts=f) == Known(True)
    # a[:] = a[0]: the second row reads the first, which is written by then.
    assert L.in_place(a, view(a, 0, f), facts=f) == Known(False)
    assert L.in_place(a, view(a, (slice(None), slice(0, 1)), f), facts=f) == Known(False)
    refused = L.in_place(a, view(a, slice(1, None), f), facts=f)
    assert isinstance(refused, Refused) and refused.refusal.kind == "broadcast-to"


def test_transposed_and_reversed() -> None:
    f = sr.Facts().at_least("n", 4)
    s = L.c_order(("n", "n"))
    t = L.transpose(s).unwrap()
    assert L.in_place(s, t, facts=f) == Known(False)
    assert L.in_place(t, t, facts=f) == Known(True)
    u = L.c_order(("n",))
    backward = view(u, slice(None, None, -1), f)
    assert L.in_place(u, backward, facts=f) == Known(False)
    # Backward, a shift is safe the other way round.
    assert L.in_place(view(backward, slice(None, -1), f), view(backward, slice(1, None), f), facts=f) == Known(True)
    assert L.in_place(view(backward, slice(1, None), f), view(backward, slice(None, -1), f), facts=f) == Known(False)


def test_short_loops() -> None:
    u = L.c_order(("n",))
    assert L.in_place(view(u, 2), view(u, slice(None, 1)), facts=AT_LEAST_3) == Known(True)
    assert L.in_place(view(u, slice(2, 2)), view(u, slice(None, 1)), facts=AT_LEAST_3) == Known(True)
    assert L.in_place(u, u) == Known(True)


def test_the_operand_broadcasts_as_an_assignment() -> None:
    u = L.c_order(("n",))
    # u[2] = u[:1] works in NumPy: an assignment drops leading axes of length 1.
    assert L.in_place(view(u, 2), view(u, slice(None, 1)), facts=AT_LEAST_3) == Known(True)
    assert L.in_place(view(u, 2), L.Layout(("k",), (1,))) == Unknown(
        "the operand has more axes than the target, so k must be 1", Known(False)
    )
    refused = L.in_place(view(u, 2), L.Layout((2,), (1,)))
    assert isinstance(refused, Refused) and refused.refusal.kind == "broadcast-to-rank"
    with np.testing.assert_raises(ValueError):
        np.arange(4)[2] = np.arange(4)[:2]


def test_a_target_that_holds_an_element_twice() -> None:
    twice = L.Layout((3,), (0,))
    assert L.in_place(twice, twice) == Known(False)
    assert isinstance(L.in_place(L.Layout(("n", "n"), (1, 1)), L.Layout(("n", "n"), (1, 1))), Unknown)


# Layouts of known sizes with any strides, made with `as_strided`: a stride
# of 0, or one that is a multiple of another within the axis, makes a target
# that holds an element twice, which NumPy's assignment writes in an order
# of its own.


def strided(rank: int) -> st.SearchStrategy[tuple[tuple[int, ...], tuple[int, ...], int]]:
    """A shape, strides and a margin past the least address, which the offset adds."""
    sizes = st.lists(st.integers(0, 3), min_size=rank, max_size=rank).map(tuple)
    steps = st.lists(st.integers(-3, 3), min_size=rank, max_size=rank).map(tuple)
    return st.tuples(sizes, steps, st.integers(0, 6))


def placed(shape: tuple[int, ...], strides: tuple[int, ...], margin: int) -> L.Layout:
    """The layout, with the offset that puts its least address at `margin`."""
    low = sum((d - 1) * s for d, s in zip(shape, strides, strict=True) if d and s < 0)
    return L.Layout(shape, strides, margin - low)


def made(buffer: np.ndarray[Any, Any], layout: L.Layout) -> np.ndarray[Any, Any]:
    offset = layout.offset
    assert isinstance(offset, int)
    strides = tuple(int(s) * buffer.itemsize for s in layout.strides)
    return as_strided(buffer[offset:], tuple(int(d) for d in layout.shape), strides)  # type: ignore[no-any-return]


def held_strided(target: L.Layout, operand: L.Layout) -> sr.Outcome[bool]:
    answer = L.in_place(target, operand)
    if not isinstance(answer, Known):
        return answer
    reach = [
        int(lay.offset) + sum((int(d) - 1) * int(s) for d, s in zip(lay.shape, lay.strides, strict=True) if s > 0)
        for lay in (target, operand)
    ]
    owner = np.arange(max(reach) + 1, dtype=np.int64)
    real_t, real_o = made(owner, target), made(owner, operand)
    reads = np.empty(real_t.shape, dtype=np.int64)
    reads[...] = real_o
    writes, reads = real_t.ravel(), reads.ravel()
    unsafe = read_after_write(writes, reads) or written_twice(writes, reads)
    where = f"target {L.text(target)}, operand {L.text(operand)}: {answer}"
    assert unsafe != answer.value, where + f", but unsafe is {unsafe}"
    if answer.value:
        buffer = owner.copy()
        t, o = made(buffer, target), made(buffer, operand)
        t[...] = 3 * o + 1
        assert np.array_equal(fused(owner, writes, reads), buffer), where
    return answer


def strided_pair(rank: int) -> st.SearchStrategy[Any]:
    """A target and an operand of one rank, and the axes the operand is stretched over."""
    return st.tuples(strided(rank), strided(rank), st.lists(st.booleans(), min_size=rank, max_size=rank))


@RUNS
@given(st.integers(1, 3).flatmap(strided_pair))
def test_in_place_of_strided_layouts(drawn: Any) -> None:
    (shape, steps_t, margin_t), (_, steps_o, margin_o), stretched = drawn
    # The operand has the target's shape, or 1 along the axes it is stretched over.
    shape_o = tuple(1 if s else d for d, s in zip(shape, stretched, strict=True))
    held_strided(placed(shape, steps_t, margin_t), placed(shape_o, steps_o, margin_o))


def test_a_target_that_writes_an_element_twice_from_two_elements() -> None:
    """Issue #148: element 2 of the target is at (0, 1) and at (2, 0), and the two steps read 7 and 10."""
    target, operand = L.Layout((3, 2), (1, 2), 0), L.Layout((3, 2), (2, 1), 6)
    assert L.overlap(target, operand) == Known(False)
    assert held_strided(target, operand) == Known(False)

    def views(b: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        return as_strided(b, (3, 2), (8, 16)), as_strided(b[6:], (3, 2), (16, 8))

    loop = np.arange(12, dtype=np.int64)
    t, o = views(loop)
    for i in range(3):
        for j in range(2):
            t[i, j] = 100 * o[i, j]
    real = np.arange(12, dtype=np.int64)
    t, o = views(real)
    t[...] = 100 * o
    assert (loop[2], real[2]) == (1000, 700)
    # The same with names: the pair needs both axes long enough.
    named = L.in_place(L.Layout(("n", "m"), (1, 2)), L.Layout(("n", "m"), (2, 1), "2*n*m"))
    assert named == Unknown(
        "the loop in place is not proven safe; the steps at (0, 1) and (2, 0) write one element"
        " from two different elements if n is at least 3 and m is at least 2",
        Known(False),
    )
    f = sr.Facts().at_least("n", 3).at_least("m", 2)
    assert L.in_place(L.Layout(("n", "m"), (1, 2)), L.Layout(("n", "m"), (2, 1), "2*n*m"), facts=f) == Known(False)
    # A stride of 0 along an axis the operand moves on.
    assert held_strided(L.Layout((3,), (0,)), L.Layout((3,), (1,), 4)) == Known(False)


def test_a_target_that_writes_an_element_twice_from_one_element() -> None:
    """Issue #148: where both writes of an element read one element, the order of the writes does not matter."""
    assert held_strided(L.Layout((3, 2), (1, 2)), L.Layout((3, 2), (0, 0), 20)) == Known(True)
    assert held_strided(L.Layout((3, 2), (1, 2)), L.Layout((3, 2), (1, 2), 20)) == Known(True)
    assert held_strided(L.Layout((3,), (0,)), L.Layout((1,), (0,), 4)) == Known(True)
    # A view of a C-order array holds each element once, even where a stride may be 0 at no element.
    assert L.in_place(L.c_order(("m", "m")), L.Layout(("m", "m"), ("m", 1), "m*m")) == Known(True)


def test_diophantine_in_place_reproducers() -> None:
    # 1D concrete disjoint (behind), same-step only, and non-first RAW.
    assert held_strided(L.Layout((2,), (3,), 1), L.Layout((2,), (2,), 0)) == Known(True)
    assert held_strided(L.Layout((3,), (3,), 0), L.Layout((3,), (2,), 1)) == Known(True)
    assert held_strided(L.Layout((4,), (3,), 1), L.Layout((4,), (2,), 0)) == Known(False)
    # 1D symbolic non-first RAW hazard.
    assert (
        L.in_place(L.Layout(("n",), (3,), 1), L.Layout(("n",), (2,), 0), facts=sr.Facts().at_least("n", 3))
        == Known(False)
    )
    # 2D coprime injective target and self-colliding target.
    assert held_strided(L.Layout((3, 2), (2, 3), 0), L.Layout((3, 2), (1, 1), 10)) == Known(True)
    assert held_strided(L.Layout((4, 3), (2, 3), 0), L.Layout((4, 3), (1, 0), 20)) == Known(False)
    # 2D block-decomposed reversed rows written from row 0.
    f = sr.Facts().at_least("n", 4).at_least("m", 4)
    a = L.c_order(("n", "m"))
    assert L.in_place(view(a, slice(None, None, -1), f), view(a, 0, f), facts=f) == Known(True)
    # Self-aliasing symbolic target becomes Known(False) once n >= 2.
    assert (
        L.in_place(L.Layout(("n", "n"), (1, 1)), L.Layout(("n", "n"), (1, 1)), facts=sr.Facts().at_least("n", 2))
        == Known(False)
    )
