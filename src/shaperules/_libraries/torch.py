"""torch's profile.

Every value is taken from the measurement of torch 2.15.0 on the CPU, in
`tools/comparison.json` and on `docs/internals/other-libraries.md`, and
`tools/check_profile.py` holds the rules under this profile against torch
itself on the comparison's grid.

Names stay NumPy's: `concatenate` is `torch.cat`, `axis=` is `dim=`, and
the call that stands for each NumPy function is the one the comparison's
adapter makes (`tools/libraries.py`). Where torch has two functions for
one NumPy name, the name means torch's function of that name: `max` is
`torch.max`, which takes one dim, and `amax` is `torch.amax`. A NumPy
reduction torch has no counterpart for, such as `nanmax` or `ptp`, has no
record here, and the rules refuse it as they refuse a name they do not know.

Where torch makes no choice of its own, the value is NumPy's, and where a
record's field is not read under torch's other values
(`Reduction.scalar_axis` once an array with no axes takes an axis as one
of one element) it is NumPy's too, so that the two profiles differ only
where torch does.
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
    AxesTaken,
    CheckOrder,
    Decision,
    Empty,
    EmptyOperand,
    EmptyTuple,
    Functions,
    Indexing,
    IntRole,
    Joins,
    Library,
    MaskAxis,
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

INDEXING = Indexing(
    int_needs=NUMPY_INDEXING.int_needs,
    negative_step=Refusal("index-negative-step", "step must be greater than zero", "ValueError"),
    int_beside_arrays=IntRole.APPLIED_FIRST,
    mask_axis=MaskAxis.MUST_MATCH,
    several_ellipses=None,
    empty_axis_positions=Decision.REFUSE,
    written_positions=Decision.ACCEPT,
    list_key=None,
    scalar_bool_adjacency=True,
    empty_ellipsis_separates=False,
    masks_before_broadcast=False,
    empty_nested_list=None,
    # A list of fewer than 32 items that holds a sequence, a slice, `...`, `None` or a tensor is a tuple.
    list_as_tuple=True,
    numpy_bool=False,
    max_key=None,
    max_index_arrays=None,
    lone_key_taken=False,
    zero_step_unknown=None,
    negative_doubled=False,
    booleans=None,
    default_int_key=False,
    bool_items=None,
    sequence_items=None,
    every_axis=None,
    arrays_beside_integers=None,
    mask_alone=None,
    slice_bounds=None,
)

_ONE_AXIS = frozenset({"max", "min", "prod", "median", "nanmedian", "quantile", "nanquantile", "percentile",
                       "nanpercentile", "argmax", "argmin"})
"""The reductions whose torch function takes one dim, not a tuple."""

_EVERY_AXIS = frozenset({"sum", "nansum", "mean", "nanmean", "std", "var", "amax", "amin", "count_nonzero"})
"""The reductions that reduce every axis for `dim=()`; `any` and `all` reduce none."""

_NEEDS_ELEMENTS = frozenset({"max", "min", "amax", "amin", "argmax", "argmin"})
"""The reductions torch refuses over axes that hold no element."""

_ON_AN_AXIS = frozenset({"median", "nanmedian"})
"""The reductions torch refuses over an axis given that holds no element, and that give NaN over every axis."""

_ANY_EMPTY = frozenset({"quantile", "nanquantile", "percentile", "nanpercentile"})
"""The reductions torch refuses for an array that holds no element, whatever the axes."""

_KEEPDIMS_NEED_AN_AXIS = frozenset({"max", "min", "median", "nanmedian", "prod"})
"""The reductions whose torch function takes `keepdim` only beside `dim`."""

_RANGE_FIRST = frozenset({"sum", "any", "all", "mean", "nanmean", "amax", "amin", "count_nonzero"})
"""The reductions that bring every axis into range before they look for one named twice; `std`, `var` and
`nansum` look first, as torch's axes say."""

_NO_KEEPDIMS = frozenset({"count_nonzero"})
"""The reductions whose torch function has no `keepdim`."""

_MISSING = frozenset({"average", "nanargmax", "nanargmin", "nanmax", "nanmin", "nanprod", "nanstd", "nanvar", "ptp"})
"""NumPy's reductions torch has no counterpart for."""


def _reduction(name: str) -> Reduction:
    """torch's record of one reduction."""
    rule = NUMPY_REDUCTIONS[name]
    return replace(
        rule,
        axes=AxesTaken.ONE if name in _ONE_AXIS else AxesTaken.ANY,
        empty=(
            Empty.REFUSE if name in _NEEDS_ELEMENTS
            else Empty.REFUSE_ON_AN_AXIS if name in _ON_AN_AXIS
            else Empty.REFUSE_ANY_EMPTY if name in _ANY_EMPTY
            else Empty.FINE
        ),
        empty_tuple=EmptyTuple.ALL if name in _EVERY_AXIS else EmptyTuple.NONE,
        keepdims_scalar_one=False,
        keepdims_needs_an_axis=name in _KEEPDIMS_NEED_AN_AXIS,
        several_axes_empty_kept=Decision.ACCEPT,
        repeated_axis=RepeatedAxisOrder.RANGE_FIRST if name in _RANGE_FIRST else None,
        keepdims_taken=name not in _NO_KEEPDIMS,
    )


REDUCTIONS = MappingProxyType({name: _reduction(name) for name in NUMPY_REDUCTIONS if name not in _MISSING})

AXES = Axes(
    zero_d=ZeroDAxis.RANK_ONE,
    squeeze_other=SqueezeOther.IGNORE,
    check_order=CheckOrder.AXIS_FIRST,
    reduce_repeated_axis=RepeatedAxisOrder.REPEATED_FIRST,
    moveaxis_alike=True,
    moveaxis_one_axis=False,
    transpose_repeated_axis=RepeatedAxisOrder.REPEATED_FIRST,
    squeeze_repeated_axis=RepeatedAxisOrder.REPEATED_FIRST,
    squeeze_needs_an_axis=None,
)

JOINS = Joins(empty_1d_operand=EmptyOperand.DROPPED, scalars_first=True, flat_axis=False)

PRODUCTS = Products(
    contracted_one_broadcasts=True,
    repeated_axis_out_of_range=RepeatedAxisOrder.RANGE_FIRST,
    vecdot_broadcasts_first=True,
    dot_vectors_only=True,
    outer_vectors_only=True,
    negative_count_refused=True,
    axes_spelling=AxesSpelling.INT_OR_TWO_SEQUENCES,
    vecdot_pads=False,
)

FUNCTIONS = Functions(
    clip_needs_a_bound=True,
    expand_dims_one_axis=True,
    repeat_scalar_axis=ScalarRepeat.REFUSED,
    repeat_one_count=False,
    repeat_negative_refused=True,
    tile_negative_refused=False,
    diff_needs_an_axis=True,
    diff_axis_first=False,
    searchsorted_batched=True,
    pad_constant_only=True,
    pad_modes=None,
    pad_negative=PadNegative.CROPS,
    pad_single_widths=True,
    diff_ends_strict=True,
    broadcast_to_keeps_size=True,
    broadcast_needs_shapes=False,
    like_shape=True,
    int_as_shape=frozenset(),
)

VERSIONS = Versions(oldest=(2, 15), newest=(2, 15))

# The arguments as the rules read them before NumPy's own readings were written down (#125), and torch's parser,
# which reads each by the type its function declares (#162).
ARGUMENTS = Arguments(
    # torch's `int[]` takes a tuple or a list, never a range or an array.
    several_axes=MappingProxyType({
        rule: SeveralAxes.LIST
        for rule in ("reduce", "squeeze", "moveaxis", *(f"reduce_shape:{name}" for name in REDUCTIONS))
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
    declared_types=True,
)

TORCH = Library(
    name="torch",
    versions=VERSIONS,
    promotion=Promotion.LEFT_FOLD,
    types=generated.load("torch"),
    indexing=INDEXING,
    reductions=REDUCTIONS,
    axes=AXES,
    joins=JOINS,
    products=PRODUCTS,
    functions=FUNCTIONS,
    lone_int_by_value=True,
    numbers_alone_promoted=True,
    # Asked of every ufunc and product beside every input (#167, #188).
    bool_as_array=False,
    bool_refused_with_numbers=frozenset({"ufunc_dtypes", "product_dtype"}),
    # `add(2**64, 2**63)` raises `OverflowError`, `add(2**63, 2)` `RuntimeError` (#188).
    ints_converted_first=True,
    power_operator_before_2_3=False,
    products_refuse_no_axes_first=False,
    no_axes_beside_number_tabulated=False,
    can_cast_as_numpy=None,
    python_int_words=None,
    ints_in_object_arrays=False,
    methods_refused=frozenset(),
    operand_axes={},
    arguments=ARGUMENTS,
    raises=raises.TORCH,
)
"""torch, on the CPU."""
