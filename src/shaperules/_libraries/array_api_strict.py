"""array-api-strict's profile: the Array API standard and nothing more.

array-api-strict implements the standard, at the version it names, over
NumPy, and refuses what the standard does not specify where NumPy would
take it. Every value is taken from the measurement of array-api-strict
2.6.1, standard 2025.12, its default, in `tools/comparison.json` and on
`docs/internals/other-libraries.md`, and `tools/check_profile.py` holds the
rules under this profile against array-api-strict itself on the
comparison's grid. The standard's version is part of the answer: it is in
`VERSION` of the generated `array_api_strict_types.py`, and a profile of
another version would be another profile.

Names stay NumPy's: `concatenate` is `xp.concat`, `transpose` is
`xp.permute_dims`, `cumsum` is `xp.cumulative_sum`, and the call that stands
for each NumPy function is the one the comparison's adapter makes
(`tools/libraries.py`). A NumPy reduction the standard has no counterpart
for, such as `nanmax`, `median` or `quantile`, has no record here, and the
rules answer `Unknown` for it, as for a reduction they do not cover. A rule
of a function the standard does not have, such as `dot` or `pad`, is not
held (`shaperules._dialect.ARRAY_API_STRICT_NOT_HELD`).

array-api-strict runs NumPy underneath, so where it makes no choice of its
own the value is NumPy's, a choice that depends on NumPy's version
included (`Indexing.empty_axis_positions`). Its own choices are the
standard's: no bool, list or tuple in a key, every axis named or a `...`,
index arrays beside integers only, a mask only as the whole key, a slice's
bounds within its axis, `outer` of vectors, `vecdot` over a negative axis
of the operands padded to one rank, `squeeze` with its axes named, no
`shape=` in `zeros_like`, and `result_type` with an array or a type among
its operands. Its element types are the standard's, which has no
`float16` and promotes no integer with a float.
"""
from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

from ..outcome import Refusal
from . import generated, raises
from .numpy import ARGUMENTS as NUMPY_ARGUMENTS
from .numpy import INDEXING as NUMPY_INDEXING
from .numpy import NUMPY
from .numpy import REDUCTIONS as NUMPY_REDUCTIONS
from .records import Library, Promotion, Versions

_WHY = "the Array API"

INDEXING = replace(
    NUMPY_INDEXING,
    bool_items=Refusal(
        "index-bool", f"{_WHY} takes no bool as an index; a bool array with no axes is a mask", "IndexError"
    ),
    sequence_items=Refusal(
        "index-sequence", f"{_WHY} indexes by arrays, not by a list, a tuple or a range", "IndexError"
    ),
    every_axis=Refusal(
        "index-every-axis", f"{_WHY} asks for '...' where a key names fewer axes than the array has", "IndexError"
    ),
    arrays_beside_integers=Refusal(
        "index-arrays-beside", f"{_WHY} takes index arrays beside integers and None only", "IndexError"
    ),
    mask_alone=Refusal("index-mask-alone", f"{_WHY} takes a mask only as the whole key", "IndexError"),
    slice_bounds=Refusal(
        "index-slice-bounds", f"{_WHY} takes a slice whose start and stop are within its axis", "IndexError"
    ),
)

_MISSING = frozenset({
    "amax", "amin", "median", "average", "ptp", "percentile", "quantile", "nanargmax", "nanargmin", "nanmax",
    "nanmean", "nanmedian", "nanmin", "nanpercentile", "nanprod", "nanquantile", "nanstd", "nansum", "nanvar",
})
"""NumPy's reductions the standard has no counterpart for."""

REDUCTIONS = MappingProxyType({name: rule for name, rule in NUMPY_REDUCTIONS.items() if name not in _MISSING})

AXES = replace(
    NUMPY.axes,
    # `xp.squeeze(x, axis=None)` raises `ValueError`.
    squeeze_needs_an_axis=Refusal(
        "squeeze-no-axis", f"{_WHY}'s squeeze needs its axes named, not axis=None", "ValueError"
    ),
)

PRODUCTS = replace(
    NUMPY.products,
    # `xp.linalg.outer` of anything but two arrays of one axis raises `ValueError`.
    outer_vectors_only=True,
    vecdot_pads=True,
)

FUNCTIONS = replace(NUMPY.functions, like_shape=False)

VERSIONS = Versions(oldest=(2, 6), newest=(2, 6))

ARRAY_API_STRICT = Library(
    name="array-api-strict",
    versions=VERSIONS,
    # `xp.result_type` folds its arrays in the order given over a lattice in which the order makes no difference.
    promotion=Promotion.KIND_ORDERED,
    types=generated.load("array-api-strict"),
    indexing=INDEXING,
    reductions=REDUCTIONS,
    axes=AXES,
    joins=NUMPY.joins,
    products=PRODUCTS,
    functions=FUNCTIONS,
    # `xp.result_type` takes no Python number alone: it needs an array or an element type beside it.
    lone_int_by_value=False,
    numbers_alone_promoted=False,
    bool_as_array=False,
    # `xp.matmul(x, True)` raises as `xp.matmul(x, 1)` does: the products take no Python number.
    bool_refused_with_numbers=frozenset({"product_dtype"}),
    ints_converted_first=False,
    power_operator_before_2_3=False,
    products_refuse_no_axes_first=False,
    no_axes_beside_number_tabulated=False,
    can_cast_as_numpy=None,
    python_int_words=None,
    ints_in_object_arrays=False,
    methods_refused=frozenset(),
    operand_axes={},
    arguments=NUMPY_ARGUMENTS,
    raises=raises.ARRAY_API_STRICT,
)
"""array-api-strict, at the standard's version 2025.12."""
