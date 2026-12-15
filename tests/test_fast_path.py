"""The fast path for integer shapes gives the general path's answer, on the same inputs."""
from __future__ import annotations

import dataclasses
import itertools

from hypothesis import given
from hypothesis import strategies as st

import shaperules as sr
from shaperules import _context, dtypes, elementwise, indexing
from shaperules._libraries import NUMPY, Library
from shaperules._libraries.array_api_strict import ARRAY_API_STRICT
from shaperules._libraries.jax import JAX32
from shaperules._libraries.mlx import MLX
from shaperules._libraries.records import Decision, Indexing, IntRole, MaskAxis

from .oracle import concrete_shapes
from .test_shape_rules import RUNS, keys

# Sizes around the edges: 0, 1, equal and unequal sizes, and sizes that are
# not plain non-negative ints, which the fast path must hand on. A bool is no
# size the rules support: the gate refuses it before either path (#186).
odd_sizes = st.sampled_from([-1, "n", sr.ANY])
mixed_shapes = st.lists(st.one_of(st.integers(0, 4), odd_sizes), max_size=4).map(tuple)


def same(fast: object, general: object) -> None:
    assert fast == general, (fast, general)


def outcome(function: object, *args: object) -> object:
    try:
        return function(*args)  # type: ignore[operator]
    except (TypeError, ValueError) as error:
        return type(error)


@RUNS
@given(st.lists(st.one_of(concrete_shapes(max_rank=4), mixed_shapes), max_size=4))
def test_broadcast(operands: list[tuple[object, ...]]) -> None:
    same(outcome(sr.broadcast, *operands), outcome(elementwise.general_broadcast, *operands))


@RUNS
@given(st.lists(st.one_of(concrete_shapes(max_rank=4), mixed_shapes), max_size=4))
def test_broadcast_under_a_library_that_needs_a_shape(operands: list[tuple[object, ...]]) -> None:
    token = _context.LIBRARY.set(MLX)
    try:
        same(outcome(sr.broadcast, *operands), outcome(elementwise.general_broadcast, *operands))
    finally:
        _context.LIBRARY.reset(token)


@RUNS
@given(st.one_of(concrete_shapes(max_rank=4), mixed_shapes), st.one_of(concrete_shapes(max_rank=4), mixed_shapes))
def test_matmul(a: tuple[object, ...], b: tuple[object, ...]) -> None:
    same(outcome(sr.matmul, a, b), outcome(elementwise.general_matmul, a, b))


@RUNS
@given(st.one_of(concrete_shapes(), mixed_shapes), keys)
def test_index(shape: tuple[object, ...], key: object) -> None:
    same(outcome(sr.index, shape, key), outcome(indexing.general_index, shape, key))


# A profile unlike NumPy's in every indexing decision, torch's among them: the fast
# path must answer under it as the general path does.
OTHER = dataclasses.replace(
    NUMPY,
    name="other",
    indexing=Indexing(
        int_needs=lambda position: 1,
        negative_step=sr.Refusal("index-negative-step", "step must be greater than zero", "ValueError"),
        int_beside_arrays=IntRole.APPLIED_FIRST,
        mask_axis=MaskAxis.MUST_MATCH,
        several_ellipses=None,
        empty_axis_positions=Decision.REFUSE,
        written_positions=Decision.REFUSE,
        list_key=sr.Refusal("index-list", "a list is not a key", "TypeError"),
        scalar_bool_adjacency=False,
        empty_ellipsis_separates=True,
        masks_before_broadcast=True,
        empty_nested_list=sr.Refusal("index-float-list", "a list of empty lists is floats", "TypeError"),
        list_as_tuple=True,
        numpy_bool=False,
        max_key=None,
        max_index_arrays=None,
        lone_key_taken=True,
        zero_step_unknown="index: a step of 0 gives no answer here",
        negative_doubled=True,
        # NumPy's, so that the decisions of the masks are read: MLX's profile, which refuses them, is asked below.
        booleans=None,
        default_int_key=False,
        # NumPy's too, so that the fast path is taken: array-api-strict's profile, which refuses the keys the Array
        # API leaves out, is asked below.
        bool_items=None,
        sequence_items=None,
        every_axis=None,
        arrays_beside_integers=None,
        mask_alone=None,
        slice_bounds=None,
    ),
)


@RUNS
@given(st.one_of(concrete_shapes(), mixed_shapes), keys, st.sampled_from([OTHER, JAX32, MLX, ARRAY_API_STRICT]))
def test_index_under_another_library(shape: tuple[object, ...], key: object, profile: Library) -> None:
    token = _context.LIBRARY.set(profile)
    try:
        same(outcome(sr.index, shape, key), outcome(indexing.general_index, shape, key))
    finally:
        _context.LIBRARY.reset(token)


def test_a_negative_step_is_left_to_a_library_that_refuses_it() -> None:
    from shaperules import _fast

    assert _fast.index((5,), slice(None, None, -1)) == sr.Known((5,))
    assert _fast.index((5, 3), (..., slice(None, None, -1))) == sr.Known((5, 3))
    token = _context.LIBRARY.set(OTHER)
    try:
        assert _fast.index((5,), slice(None, None, -1)) is None
        assert _fast.index((5, 3), (..., slice(None, None, -1))) is None
        assert _fast.index((5,), slice(None, None, 2)) == sr.Known((3,))
        assert isinstance(sr.index((5,), slice(None, None, -1)), sr.Refused)
    finally:
        _context.LIBRARY.reset(token)


def test_index_hands_on_what_it_does_not_answer() -> None:
    from shaperules import _fast

    assert _fast.index((3, 4), (0, 0, 0)) is None  # too many indices
    assert _fast.index((3,), 3) is None  # out of bounds
    assert _fast.index((3,), (..., ...)) is None  # two ellipses
    assert _fast.index((3,), True) is None
    assert _fast.index([3], 0) is None
    assert _fast.index((3,), slice(None, None, 0)) is None
    assert _fast.index((5, 3), (..., slice(1, None))) == sr.Known((5, 2))


def test_index_is_left_to_a_library_that_refuses_the_keys_the_array_api_leaves_out() -> None:
    from shaperules import _fast

    token = _context.LIBRARY.set(ARRAY_API_STRICT)
    try:
        # Each would be answered under NumPy: a key that names fewer axes, and a slice past its axis.
        assert _fast.index((5, 3), 0) is None
        assert _fast.index((5,), slice(None, 9)) is None
        assert isinstance(sr.index((5, 3), 0), sr.Refused)
        assert isinstance(sr.index((5,), slice(None, 9)), sr.Refused)
        assert sr.index((5, 3), (0, ...)) == sr.Known((3,))
    finally:
        _context.LIBRARY.reset(token)


def test_ufunc_dtype_by_name_is_the_table() -> None:
    weak = [int, float, complex, bool]
    for name in dtypes.ufunc_names():
        arity = dtypes.ufunc_arity(name)
        assert arity is not None
        for args in itertools.product([*sr.DTYPES, *weak], repeat=arity[0]):
            answer = dtypes.ufunc_dtypes(name, *args)
            expected = sr.Known(answer.value[0]) if isinstance(answer, sr.Known) else answer
            if isinstance(answer, sr.Unknown) and isinstance(answer.likely, sr.Known):
                expected = sr.Unknown(answer.reason, sr.Known(answer.likely.value[0]))
            # Twice: the second answer comes from the fast path.
            assert sr.ufunc_dtype(name, *args) == expected
            assert sr.ufunc_dtype(name, *args) == expected
    # Operands that are not names are not kept: `True` would equal `1`.
    assert sr.ufunc_dtype("add", "int8", bool) == sr.Known("int8")
    assert sr.ufunc_dtype("add", "int8", 1) == sr.Known("int8")
    assert sr.ufunc_dtype("add", "int8", 1.0) == sr.Known("float64")
    assert isinstance(sr.ufunc_dtype("add", "int8", 300), sr.Refused)
