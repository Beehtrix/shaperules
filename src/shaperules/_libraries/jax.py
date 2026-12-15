"""JAX's profile, in its two modes: 32-bit (the default) and 64-bit (`jax_enable_x64`).

Every value is taken from the measurement of JAX 0.12.1, in
`tools/comparison.json` and on `docs/internals/other-libraries.md`, and
`tools/check_profile.py` holds the rules under this profile against JAX
itself on the comparison's grid. The two modes make the same decisions
about shapes: they differ in their element types, `jax32_types` and
`jax64_types`, and in the exceptions their element-type rules raise,
`raises.JAX32` and `raises.JAX64`.

Where JAX makes no choice of its own, the value is NumPy's, and where a
record's field is not read under JAX's other values (`Reduction.scalar_axis`
once every axis of an array with no axes is refused) it is NumPy's too, so
that the two profiles differ only where JAX does.

A JAX bug gets no value here. `x[None, False]` gives `(1, 0, 1)` where
NumPy gives `(1, 0, 2)`: under JAX the facade answers `Unknown` for a key
with a boolean scalar and `None` in place of `index`'s answer
(`shaperules._dialect.JAX_BUGS`), and `index` answers every other key.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType

from ..outcome import Refusal
from . import generated, raises
from .numpy import INDEXING as NUMPY_INDEXING
from .numpy import REDUCTIONS as NUMPY_REDUCTIONS
from .records import (
    Arguments,
    Axes,
    AxesSpelling,
    AxesTaken,
    CheckOrder,
    Decision,
    Empty,
    EmptyOperand,
    Functions,
    Indexing,
    IntRole,
    Joins,
    Library,
    PadNegative,
    Products,
    Promotion,
    Reduction,
    RepeatedAxisOrder,
    ScalarRepeat,
    SeveralAxes,
    SqueezeOther,
    Versions,
    ZeroDAxis,
)


def _clamped(position: int) -> int:
    """JAX clamps an integer out of range to the nearest end, so it needs one element, wherever it points."""
    return 1


INDEXING = Indexing(
    int_needs=_clamped,
    negative_step=None,
    # JAX gathers with the integers as positions beside the arrays, so they are clamped as theirs are.
    int_beside_arrays=IntRole.POSITION,
    mask_axis=NUMPY_INDEXING.mask_axis,
    several_ellipses=NUMPY_INDEXING.several_ellipses,
    # JAX gathers from an empty axis wherever the result holds no element, as NumPy before 2.3 did.
    empty_axis_positions=Decision.ACCEPT,
    written_positions=Decision.ACCEPT,
    list_key=Refusal(
        "index-list",
        "a list is not a key: index with a tuple, or with an array of the list's positions",
        "TypeError",
    ),
    # JAX decides whether the advanced indices stand together before it makes the boolean scalars arrays.
    scalar_bool_adjacency=False,
    # JAX checks every mask against its axes before it broadcasts the index arrays.
    empty_ellipsis_separates=True,
    masks_before_broadcast=True,
    # JAX makes a list of empty lists a float array; a flat `[]` it takes as integers.
    empty_nested_list=Refusal(
        "index-float-list",
        "a list of empty lists is an array of floats, which is not an index",
        "TypeError",
    ),
    # Refused whatever it holds, `list_key`.
    list_as_tuple=False,
    numpy_bool=False,
    max_key=None,
    max_index_arrays=None,
    lone_key_taken=False,
    zero_step_unknown=None,
    negative_doubled=False,
    booleans=None,
    default_int_key=True,
    bool_items=None,
    sequence_items=None,
    every_axis=None,
    arrays_beside_integers=None,
    mask_alone=None,
    slice_bounds=None,
)


def _reduction(name: str) -> Reduction:
    """JAX's record of one reduction: NumPy's, changed where JAX was measured to differ."""
    rule = NUMPY_REDUCTIONS[name]
    # JAX has none of NumPy 2.1 to 2.4's helper for several axes with one kept empty.
    rule = replace(rule, several_axes_empty_kept=Decision.ACCEPT)
    if name in QUANTILE_FAMILY:
        rule = replace(rule, keepdims_scalar_one=True)
    if name == "median":
        rule = replace(rule, empty=Empty.REFUSE)
    if name == "average":
        # NumPy divides by the count of an empty result and raises ZeroDivisionError; JAX answers.
        rule = replace(rule, empty=Empty.FINE)
    if name in ("nanargmax", "nanargmin"):
        # NumPy looks along the axes for NaN in a float array first; JAX raises TypeError for a tuple whatever the type.
        rule = replace(rule, axes=AxesTaken.ONE)
    return rule


QUANTILE_FAMILY = frozenset({"median", "nanmedian", "quantile", "nanquantile", "percentile", "nanpercentile"})
"""The reductions that give `(1,)` for `keepdims=True` on an array with no axes."""

REDUCTIONS = MappingProxyType({name: _reduction(name) for name in NUMPY_REDUCTIONS})

AXES = Axes(
    zero_d=ZeroDAxis.REFUSE,
    squeeze_other=SqueezeOther.REFUSE,
    check_order=CheckOrder.AXIS_FIRST,
    # `mean`, `std` and `var` raise IndexError for an axis out of range, the others ValueError.
    reduce_repeated_axis=RepeatedAxisOrder.RANGE_FIRST,
    moveaxis_alike=False,
    moveaxis_one_axis=False,
    # An axis out of range is ValueError, an axis named twice TypeError.
    transpose_repeated_axis=RepeatedAxisOrder.RANGE_FIRST,
    squeeze_repeated_axis=RepeatedAxisOrder.REPEATED_FIRST,
    squeeze_needs_an_axis=None,
)

JOINS = Joins(empty_1d_operand=EmptyOperand.JOINED, scalars_first=False, flat_axis=True)

PRODUCTS = Products(
    contracted_one_broadcasts=False,
    # JAX brings every axis into range before it looks for one named twice, or at the sizes. Both refusals name
    # `Exception` under JAX, whichever is met first.
    repeated_axis_out_of_range=RepeatedAxisOrder.RANGE_FIRST,
    vecdot_broadcasts_first=False,
    dot_vectors_only=False,
    outer_vectors_only=False,
    negative_count_refused=False,
    axes_spelling=AxesSpelling.PYTHON_INT_OR_PAIR,
    vecdot_pads=False,
)

FUNCTIONS = Functions(
    clip_needs_a_bound=False,
    expand_dims_one_axis=False,
    repeat_scalar_axis=ScalarRepeat.IGNORED,
    repeat_one_count=False,
    repeat_negative_refused=True,
    tile_negative_refused=True,
    diff_needs_an_axis=False,
    diff_axis_first=False,
    searchsorted_batched=False,
    pad_constant_only=False,
    pad_modes=None,
    pad_negative=PadNegative.ON_AXES,
    pad_single_widths=False,
    diff_ends_strict=False,
    broadcast_to_keeps_size=False,
    broadcast_needs_shapes=False,
    like_shape=True,
    int_as_shape=frozenset({"tile", "reshape", "broadcast_to", "broadcast"}),
)

VERSIONS = Versions(oldest=(0, 12), newest=(0, 12))


STATIC_AXES = frozenset({"nansum", "nanmean", "nanmax", "nanmin", "nanprod", "count_nonzero"})
"""The reductions JAX compiles with the axis as a static argument, hashed: a list or an array of axes is refused."""

# The arguments as the rules read them before NumPy's own readings were written down (#125), but for the axes of
# the reductions JAX hashes (#162).
ARGUMENTS = Arguments(
    several_axes=MappingProxyType({
        **{f"reduce_shape:{name}": SeveralAxes.STATIC for name in STATIC_AXES | QUANTILE_FAMILY},
    }),
    c_integers=None,
    int_as_axes=False,
    negative_size=False,
    pad_width_signed=False,
    keepdims_integer=frozenset(),
    keepdims_whole_unread=frozenset(),
    keepdims_after_range=frozenset(),
    keepdims_after_repeated=frozenset(),
    empty_in_c=frozenset(),
    ravel_axis=frozenset(),
    numpy_casts=False,
    declared_types=False,
)


def _jax(mode: str, exceptions: Mapping[tuple[str, str], str]) -> Library:
    return Library(
        name="jax",
        versions=VERSIONS,
        promotion=Promotion.KIND_ORDERED,
        types=generated.load(mode),
        indexing=INDEXING,
        reductions=REDUCTIONS,
        axes=AXES,
        joins=JOINS,
        products=PRODUCTS,
        functions=FUNCTIONS,
        # `jnp.result_type` makes no array of a Python int: the default integer, whatever the value.
        lone_int_by_value=False,
        numbers_alone_promoted=True,
        # Asked of the ufuncs, not of the products.
        bool_as_array=False,
        bool_refused_with_numbers=frozenset({"ufunc_dtypes"}),
        ints_converted_first=False,
        power_operator_before_2_3=False,
        # JAX refuses every operand with no axes of `matmul` and `vecdot`, as asked when its tables were made.
        products_refuse_no_axes_first=True,
        no_axes_beside_number_tabulated=False,
        can_cast_as_numpy="JAX",
        python_int_words=None,
        ints_in_object_arrays=False,
        # `jnp.negative` is the one `jnp.ufunc` of one input; JAX's other functions of one input are not ufuncs.
        methods_refused=frozenset({"negative"}),
        operand_axes={},
        arguments=ARGUMENTS,
        raises=exceptions,
    )


JAX32 = _jax("jax32", raises.JAX32)
"""JAX in its default mode, where an array holds at most 32 bits a number."""
JAX64 = _jax("jax64", raises.JAX64)
"""JAX with `jax_enable_x64` set."""
