"""NumPy's shape and dtype rules as a library.

Give a rule the shapes of the operands and it answers with the shape of
the result, without NumPy and without running anything. Sizes can be
integers or formulas over names, and every answer is one of three:

- `Known(value)`: the result, proven for every assignment of the names;
- `Refused(refusal)`: NumPy raises, for every assignment;
- `Unknown(reason, likely)`: it depends on sizes the rule was not told.

    >>> import shaperules as sr
    >>> sr.matmul((32, "n", 64), (64, 10)).value == sr.shape(32, "n", 10)
    True
    >>> sr.broadcast((3, 4), (5,)).refusal.kind
    'broadcast'
    >>> sr.fmt_shape(sr.reshape((2, "n"), (-1,)).value)
    '(2*n,)'
    >>> sr.fmt_shape(sr.matmul(("*B", "n", "k"), ("*B", "k", "m")).value)
    '(*B, n, m)'
"""
from __future__ import annotations

from importlib.metadata import version as _installed_version

from . import cases, dims, dtypes, facts, forms, functions, layout
from ._dialect import Dialect, library
from .adapters import Adapter, AdapterOp, AdapterStep, synthesize_adapter
from .axes import (
    arg_reduce,
    cumulative,
    expand_dims,
    moveaxis,
    normalize_axes,
    normalize_axis,
    reduce,
    reduce_shape,
    reduce_shape_names,
    squeeze,
    swapaxes,
    transpose,
)
from .cases import Case, Cases, Condition, Split
from .chains import requires
from .dims import (
    ANY,
    ANY_RUN,
    AnyDim,
    Dim,
    DimLike,
    Run,
    Shape,
    ShapeLike,
    Sizes,
    as_shape,
    dim,
    fmt,
    fmt_shape,
    fresh,
    is_known,
    parse,
    shape,
    substitute,
    substitute_shape,
    sym,
)
from .dtypes import (
    DTYPES,
    can_cast,
    product_dtype,
    reduce_dtype,
    result_type,
    ufunc_dtype,
    ufunc_dtypes,
)
from .elementwise import broadcast, broadcast_arrays, broadcast_pair, broadcast_to, clip, match_pair, matmul, where
from .facts import Facts
from .forms import Floor, Form, PolyForm
from .functions import FoundRule, argpartition, diff, function_shape, like, pad, partition, repeat, searchsorted, tile
from .graph import EdgeEdit, GraphRepair, StepEdit, repair_graph
from .indexing import IntArray, Mask, argwhere, flatnonzero, index, nonzero, slice_length
from .layout import Layout
from .matching import Bindings, match_shapes
from .outcome import (
    Doubt,
    Known,
    Outcome,
    Refusal,
    Refused,
    RuleError,
    ShapeRefused,
    ShapeUnknown,
    Unknown,
    UnsupportedArgument,
)
from .products import dot, inner, outer, tensordot, vecdot
from .repairs import Edit, Repair, repairs
from .reshaping import column_stack, concatenate, dstack, hstack, reshape, stack, vstack

__version__ = _installed_version("shaperules")

__all__ = [
    "ANY",
    "ANY_RUN",
    "DTYPES",
    "Adapter",
    "AdapterOp",
    "AdapterStep",
    "AnyDim",
    "Bindings",
    "Dim",
    "DimLike",
    "EdgeEdit",
    "Floor",
    "Form",
    "FoundRule",
    "GraphRepair",
    "Known",
    "Layout",
    "PolyForm",
    "Outcome",
    "Dialect",
    "Doubt",
    "Edit",
    "Facts",
    "Refusal",
    "Refused",
    "Repair",
    "RuleError",
    "Run",
    "Shape",
    "ShapeLike",
    "Sizes",
    "ShapeRefused",
    "ShapeUnknown",
    "StepEdit",
    "Unknown",
    "UnsupportedArgument",
    "arg_reduce",
    "as_shape",
    "broadcast",
    "broadcast_pair",
    "can_cast",
    "Case",
    "Cases",
    "cases",
    "Condition",
    "Split",
    "concatenate",
    "cumulative",
    "dim",
    "dims",
    "dot",
    "dtypes",
    "facts",
    "expand_dims",
    "fmt",
    "fmt_shape",
    "forms",
    "layout",
    "library",
    "fresh",
    "function_shape",
    "functions",
    "index",
    "inner",
    "is_known",
    "match_pair",
    "match_shapes",
    "matmul",
    "moveaxis",
    "normalize_axes",
    "normalize_axis",
    "outer",
    "parse",
    "product_dtype",
    "reduce",
    "reduce_shape",
    "reduce_shape_names",
    "reduce_dtype",
    "repairs",
    "repair_graph",
    "requires",
    "reshape",
    "result_type",
    "shape",
    "slice_length",
    "squeeze",
    "stack",
    "substitute",
    "substitute_shape",
    "swapaxes",
    "sym",
    "synthesize_adapter",
    "tensordot",
    "transpose",
    "ufunc_dtype",
    "ufunc_dtypes",
    "vecdot",
    "broadcast_arrays",
    "broadcast_to",
    "clip",
    "where",
    "argpartition",
    "diff",
    "like",
    "pad",
    "partition",
    "repeat",
    "searchsorted",
    "tile",
    "column_stack",
    "dstack",
    "hstack",
    "vstack",
    "IntArray",
    "Mask",
    "argwhere",
    "flatnonzero",
    "nonzero",
]
