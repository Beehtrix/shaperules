"""MLX's profile.

Every value is taken from the measurement of MLX 0.32.5 on its CPU
device, in `tools/comparison.json` and on
`docs/internals/other-libraries.md`, and `tools/check_profile.py` holds the
rules under this profile against MLX itself on the comparison's grid.

Names stay NumPy's: `amax` is `mx.max`, `deg2rad` is `mx.radians`, and the
call that stands for each NumPy function is the one the comparison's
adapter makes (`tools/libraries.py`). A NumPy reduction MLX has no
counterpart for, such as `nansum`, `average` or `quantile`, has no record
here, and the rules answer `Unknown` for it, as for a reduction they do
not cover.

Where MLX makes no choice of its own, the value is NumPy's, and where a
record's field is not read under MLX's other values (`Reduction.scalar_axis`
once every axis of an array with no axes is refused, `Indexing.mask_axis`
once no mask is taken) it is NumPy's too, so that the two profiles differ
only where MLX does. Where MLX decides as JAX or torch does, the value is
theirs: JAX's refusal of every axis of an array with no axes and its
`median` of an empty axis, torch's `clip` that needs a bound and its
`repeat` and `diff` of an array with no axes.

An MLX bug gets no value here. The facade answers `Unknown` for the calls
one breaks, in place of the rule's answer (`shaperules._dialect.MLX_BUGS`):
`vecdot` of operands of different ranks, `concatenate` of one operand,
`pad` in mode `"edge"` of an axis that may hold no element, and `median`
over no axes, `axis=()`, of an array with axes.
"""
from __future__ import annotations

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
    SqueezeOther,
    Versions,
    ZeroDAxis,
)

INDEXING = Indexing(
    # An integer in a tuple key, `a(3,)[5,]`, is checked as NumPy checks it: MLX slices the axis and squeezes it.
    int_needs=NUMPY_INDEXING.int_needs,
    negative_step=None,
    # Beside an index array, one of no axes too, MLX gathers: the integers and the arrays' positions are not
    # checked, and are refused on an axis of size 0 where the result holds an element.
    int_beside_arrays=IntRole.GATHERED,
    mask_axis=NUMPY_INDEXING.mask_axis,
    several_ellipses=NUMPY_INDEXING.several_ellipses,
    # Where it holds none, MLX refuses unless the slice it gathers holds no element, which it reads before some
    # slices of the key and after others: `a(0, 0)[array([0, 0])]` is `(2, 0)`, and `a(2, 0, 3)[:, array([0, 0]), :0]`
    # is refused. Not modelled: `Unknown`, likely refused.
    empty_axis_positions=Decision.DEPENDS,
    written_positions=Decision.ACCEPT,
    list_key=None,
    scalar_bool_adjacency=NUMPY_INDEXING.scalar_bool_adjacency,
    empty_ellipsis_separates=NUMPY_INDEXING.empty_ellipsis_separates,
    masks_before_broadcast=NUMPY_INDEXING.masks_before_broadcast,
    empty_nested_list=None,
    list_as_tuple=False,
    numpy_bool=True,
    max_key=None,
    max_index_arrays=None,
    # One integer or index array, not in a tuple, MLX takes: `a(1,)[2]` is `()`, and `a(0, 0)[[0, 1]]` refused.
    lone_key_taken=True,
    # `a(3,)[::0]` is `(0,)` on Apple silicon, and ends the process on x86-64.
    zero_step_unknown=(
        "index: mlx's slice divides by its step: a step of 0 gives an empty slice on Apple silicon and ends the "
        "process on x86-64"
    ),
    # `a(2, 3)[-4,]` is `(3,)`: -4 brought into range twice, as -4 + 2*2.
    negative_doubled=True,
    booleans=Refusal("index-boolean", "MLX takes no boolean index: no mask, and no bool", "ValueError"),
    default_int_key=False,
    bool_items=None,
    sequence_items=None,
    every_axis=None,
    arrays_beside_integers=None,
    mask_alone=None,
    slice_bounds=None,
)

_MISSING = frozenset({
    "average", "ptp", "percentile", "quantile", "nanargmax", "nanargmin", "nanmax", "nanmean", "nanmedian", "nanmin",
    "nanpercentile", "nanprod", "nanquantile", "nanstd", "nansum", "nanvar",
})
"""NumPy's reductions MLX has no counterpart for."""

_ANY_EMPTY = frozenset({"argmax", "argmin"})
"""The reductions MLX refuses for an array that holds no element, whatever the axes: `argmax(a(2, 0), axis=0)`."""


def _reduction(name: str) -> Reduction:
    """MLX's record of one reduction: NumPy's, changed where MLX was measured to differ."""
    rule = NUMPY_REDUCTIONS[name]
    # MLX has none of NumPy 2.1 to 2.4's helper for several axes with one kept empty.
    rule = replace(rule, several_axes_empty_kept=Decision.ACCEPT)
    if name == "median":
        rule = replace(rule, empty=Empty.REFUSE)
    if name in _ANY_EMPTY:
        rule = replace(rule, empty=Empty.REFUSE_ANY_EMPTY)
    return rule


REDUCTIONS = MappingProxyType({name: _reduction(name) for name in NUMPY_REDUCTIONS if name not in _MISSING})

AXES = Axes(
    zero_d=ZeroDAxis.REFUSE,
    squeeze_other=SqueezeOther.REFUSE,
    check_order=CheckOrder.SHAPES_FIRST,
    reduce_repeated_axis=RepeatedAxisOrder.RANGE_FIRST,
    moveaxis_alike=False,
    moveaxis_one_axis=True,
    transpose_repeated_axis=RepeatedAxisOrder.REPEATED_FIRST,
    # `squeeze` of `(0, 0, 1, 0)` by `(2, 2, 4)` raises `IndexError` for axis 4.
    squeeze_repeated_axis=RepeatedAxisOrder.RANGE_FIRST,
    squeeze_needs_an_axis=None,
)

JOINS = Joins(empty_1d_operand=EmptyOperand.JOINED, scalars_first=False, flat_axis=True)

PRODUCTS = Products(
    contracted_one_broadcasts=False,
    repeated_axis_out_of_range=RepeatedAxisOrder.RANGE_FIRST,
    vecdot_broadcasts_first=False,
    dot_vectors_only=False,
    outer_vectors_only=False,
    # `mx.tensordot(a, b, -1)` raises `ValueError`.
    negative_count_refused=True,
    # A pair of two ints, `(1, 0)`, is a `TypeError`.
    axes_spelling=AxesSpelling.ANY_INTEGERS_TWO_SEQUENCES,
    vecdot_pads=False,
)

FUNCTIONS = Functions(
    clip_needs_a_bound=True,
    expand_dims_one_axis=False,
    repeat_scalar_axis=ScalarRepeat.REFUSED,
    repeat_one_count=True,
    repeat_negative_refused=True,
    tile_negative_refused=True,
    diff_needs_an_axis=True,
    diff_axis_first=True,
    searchsorted_batched=False,
    pad_constant_only=False,
    pad_modes=frozenset({"constant", "edge"}),
    pad_negative=PadNegative.ON_AXES,
    pad_single_widths=False,
    diff_ends_strict=False,
    broadcast_to_keeps_size=False,
    # `mx.broadcast_shapes()` raises `ValueError`, and `mx.broadcast_shapes(3, (2, 1))` `RuntimeError`.
    broadcast_needs_shapes=True,
    like_shape=True,
    # `mx.tile` takes one count; `mx.reshape` and `mx.broadcast_to` refuse one size with `TypeError`.
    int_as_shape=frozenset({"tile"}),
)

VERSIONS = Versions(oldest=(0, 32), newest=(0, 32))

# The arguments as the rules read them before NumPy's own readings were written down (#125), as for JAX and torch.
ARGUMENTS = Arguments(
    several_axes=MappingProxyType({}),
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

MLX = Library(
    name="mlx",
    versions=VERSIONS,
    # `mx.result_type` folds its operands in the order given: `int64`, `uint64` and `float16` give `float32`, and
    # `int64`, `float16` and `uint64` `float16`.
    promotion=Promotion.LEFT_FOLD,
    types=generated.load("mlx"),
    indexing=INDEXING,
    reductions=REDUCTIONS,
    axes=AXES,
    joins=JOINS,
    products=PRODUCTS,
    functions=FUNCTIONS,
    # `mx.result_type` takes no Python number at all: the answer is read from `mx.array` of it, and refused.
    lone_int_by_value=False,
    numbers_alone_promoted=True,
    bool_as_array=False,
    bool_refused_with_numbers=frozenset(),
    ints_converted_first=False,
    power_operator_before_2_3=False,
    products_refuse_no_axes_first=False,
    no_axes_beside_number_tabulated=False,
    can_cast_as_numpy=None,
    python_int_words=None,
    ints_in_object_arrays=False,
    # MLX has no ufunc objects.
    methods_refused=frozenset(),
    operand_axes={},
    arguments=ARGUMENTS,
    raises=raises.MLX,
)
"""MLX, on its CPU device."""
