"""The contract a library fills in: the decisions it makes, never a size.

A library answers questions about the fixed parts of a call: the integers
written in a key or an axis argument, and the function's name. It answers
with an enum member, an int, a frozen record or a refusal. It never sees a
symbolic size and never returns a `Dim`, a condition or an `Outcome`; the
engine (`dims`, `cases`, `_cases`, `_assemble`) does that work once for
every library, and `tests/test_library.py` stops a library module from
importing it.

No field has a default. A decision added to a record fails `mypy --strict`
until every library's profile chooses a value, so nothing is taken from
NumPy unseen.

These records hold the decisions NumPy's profile can state today, each of
which another library, or another NumPy version, makes differently, and
each library's own element types with the tables generated from it
(`ElementTypes`), and the exceptions it raises (`raises`). The fast paths
come with their own step. Which rules a library holds is not here: the
facade keeps it, as `Dialect.held`. See
`docs/internals/other-libraries-design.md`, Part 2.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from ..outcome import Refusal
from .codes import CASTINGS, NONE
from .elements import Dtypes


class Decision(Enum):
    """A yes or no a library makes, or that it makes on what the rule is not told."""

    ACCEPT = "accept"
    REFUSE = "refuse"
    DEPENDS = "depends"
    """On what the rule is not told, such as the library's version or the element type.

    The engine answers `Unknown`. Each field that takes this value says
    which answer the engine gives as the likely one.
    """


class IntRole(Enum):
    """What an integer beside index arrays in one key is."""

    ADVANCED = "advanced"
    """An advanced index like the arrays, placed by NumPy's rule for where the advanced axes go."""
    APPLIED_FIRST = "applied-first"
    """Applied before the arrays, which are then placed by that rule among the axes left.

    An index array of no axes is an integer here, as torch's 0-d index tensors are.
    """
    POSITION = "position"
    """An advanced index like the arrays, and a position like theirs, as JAX's integers are.

    Clamped to its axis, as `int_needs` 1 clamps an integer alone, and
    refused on an axis of size 0 only where the arrays' positions are
    (`Indexing.empty_axis_positions`). An index array of no axes is one too.
    Beside no array of some axes, an index array, a mask or a boolean
    scalar, they are integers: `a(0, 0)[array(0)]` is refused as `a(0, 0)[0]`.
    """
    GATHERED = "gathered"
    """Positions as under `POSITION`, beside any index array, one of no axes too, as MLX's integers are.

    MLX gathers every integer and index array of a key that holds an index
    array: `a(3,)[array(5),]` is `()`, and `a(0, 0)[array(0),]` is `(0,)`,
    the result holding no element. A key of integers alone is read by
    `Indexing.int_needs`.
    """


class MaskAxis(Enum):
    """Which axes a boolean mask in a key fits."""

    EMPTY_FITS_ANY = "empty-fits-any"
    """A mask of size 0 fits an axis of any size; any other must match."""
    MUST_MATCH = "must-match"


class AxesTaken(Enum):
    """How many axes a reduction takes."""

    ANY = "any"
    ONE = "one"
    """One int or None; a tuple is refused."""
    ONE_BY_DTYPE = "one-by-dtype"
    """One, but which exception a tuple that is not valid raises depends on the element type."""


class Empty(Enum):
    """What a reduction does when it holds no element."""

    FINE = "fine"
    REFUSE = "refuse"
    """The axes reduced must hold an element: a `ValueError`."""
    REFUSE_INDEX = "refuse-index"
    """The axes reduced must hold an element: an `IndexError`."""
    RESULT_ZERO_DIVISION = "result-zero-division"
    """The result must hold an element: a `ZeroDivisionError`."""
    REFUSE_ON_AN_AXIS = "refuse-on-an-axis"
    """The axes reduced must hold an element where an axis is given; over every axis, none gives NaN.

    torch's `median` and `nanmedian`: `median` of an array of shape `(0,)`
    is `()`, and over `dim=0` it is refused.
    """
    REFUSE_ANY_EMPTY = "refuse-any-empty"
    """The array must hold an element, whatever the axes reduced, as torch's `quantile` and `nanquantile`.

    `quantile` of `(0, 2)` over axis 1, which reduces two elements a row
    for no row, is refused.
    """


class EmptyTuple(Enum):
    """What `axis=()` reduces."""

    NONE = "none"
    ALL = "all"


class ZeroDAxis(Enum):
    """How an array with no axes takes an axis argument.

    Read by the reductions, `cumulative`, `squeeze`, `swapaxes` and
    `moveaxis`, where torch and JAX were measured to differ from NumPy for
    this reason. `repeat` and `diff` on such an array differ too, each in
    its own way: `Functions.repeat_scalar_axis` and
    `Functions.diff_needs_an_axis`.
    """

    PER_FUNCTION = "per-function"
    """As each function decides, as NumPy does.

    `Reduction.scalar_axis` for the reductions; `cumsum` takes 0 or -1 as
    one element, `squeeze` takes one of them alone, and `swapaxes` and
    `moveaxis` refuse them.
    """
    RANK_ONE = "rank-one"
    """As if it had one axis, so 0 and -1 are taken, alone or in a tuple, and the result has no axes."""
    REFUSE = "refuse"
    """Every axis refused."""


class SqueezeOther(Enum):
    """What `squeeze` does with an axis named whose size is not 1."""

    REFUSE = "refuse"
    IGNORE = "ignore"


class CheckOrder(Enum):
    """What a rule checks first when a call is wrong in its shapes and in its axis."""

    SHAPES_FIRST = "shapes-first"
    AXIS_FIRST = "axis-first"


class RepeatedAxisOrder(Enum):
    """Which refusal a call gets when an axis is named twice and one of its axes is out of range."""

    REPEATED_FIRST = "repeated-first"
    """Refused for the axis named twice."""
    RANGE_FIRST = "range-first"
    """The pairs of axes walked in order, so refused for the axis out of range, or for sizes before it that differ."""
    DEPENDS = "depends"
    """On the library's version: `Unknown`, likely refused for the axis named twice, as the newest version does."""


class EmptyOperand(Enum):
    """What a join does with an operand of shape `(0,)`."""

    JOINED = "joined"
    """Joined like any other operand, so its rank must match theirs."""
    DROPPED = "dropped"
    """Left out, whatever its rank against the others, before the axis is checked; none left gives `(0,)`."""


class AxesSpelling(Enum):
    """How `tensordot` reads its `axes`: which spellings of a count, or of a pair of axes, it takes."""

    ANY_INTEGERS = "any-integers"
    """Any integer as a count, and a pair of anything that holds integers, as NumPy reads them."""
    PYTHON_INT_OR_PAIR = "python-int-or-pair"
    """A count only as an `int`, not a bool or a NumPy integer, and a pair of two ints or of two lists or tuples.

    As JAX reads them; anything else is a `TypeError`.
    """
    INT_OR_TWO_SEQUENCES = "int-or-two-sequences"
    """A count as an `int`, a subclass of it or a bool, not a NumPy integer, and a pair only of two lists or tuples.

    As torch reads them: an `IntEnum` is a count. A pair of two ints,
    `(1, 0)`, is a `TypeError` in torch, which reads it as a list and a
    count; a list or tuple may hold NumPy integers, and no bool, which
    NumPy refuses too, and JAX takes.
    """
    ANY_INTEGERS_TWO_SEQUENCES = "any-integers-two-sequences"
    """Any integer as a count, as NumPy reads it, and a pair only of two sequences.

    As MLX reads them: an integer in the pair, `(1, 0)`, is a `TypeError`.
    """


class Promotion(Enum):
    """How several element types are promoted to one, from the promotion of two."""

    KIND_ORDERED = "kind-ordered"
    """Pair by pair over the types sorted by kind, as NumPy and JAX do.

    Complex first, then float, the integers and bool. This is the smallest type every operand casts to safely: `int8`,
    `uint8` and `float16` give `float16`.
    """
    LEFT_FOLD = "left-fold"
    """Pair by pair in the order given, as torch does.

    Over NumPy's promotion of two, `int8`, `uint8` and `float16` then give
    `float32`; torch's own, where an integer with a float gives the
    float's type, gives `float16` there.
    """


class ScalarRepeat(Enum):
    """How `repeat` takes an axis for an array with no axes."""

    ONE_AXIS = "one-axis"
    """As an array of one axis of one element, so 0 and -1 are taken and the result has one axis."""
    REFUSED = "refused"
    """Every axis refused."""
    IGNORED = "ignored"
    """Any integer taken, as if no axis were given."""


class PadNegative(Enum):
    """What `pad` does with a negative width."""

    REFUSED = "refused"
    """Refused wherever it is written, even for an array with no axes."""
    ON_AXES = "on-axes"
    """Refused where it falls on an axis, so an array with no axes takes it."""
    CROPS = "crops"
    """In mode `"constant"`, cuts the axis, and is refused where the cuts leave less than nothing.

    In the other modes it is refused where it falls on an axis.
    """


class SeveralAxes(Enum):
    """How a function takes several axes in one argument."""

    TUPLE = "tuple"
    """As a tuple only: a list or an array of axes raises `TypeError`, as NumPy's reductions written in C do."""
    LIST = "list"
    """As a tuple or a list, as NumPy's `normalize_axis_tuple` reads them: an array of axes raises `TypeError`."""
    ANY = "any"
    """As any sequence of integers, an array of them too."""
    STATIC = "static"
    """Hashed, as a static argument: a list or an array has no hash, and raises `ValueError`.

    JAX's reductions that it compiles with the axis as a static argument,
    `nansum`, `count_nonzero`, `median` and the quantiles among them, hash
    it first. Under a library that hashes the axes of any reduction, the
    axes of every reduction are only None, one integer that is not an
    array, or a tuple of them: no other form is supported there
    (`shaperules._gate.narrowing`), so the rules never meet one.
    """


@dataclass(frozen=True)
class Versions:
    """The versions of the library its profile was measured on, as (major, minor)."""

    oldest: tuple[int, int]
    newest: tuple[int, int]


@dataclass(frozen=True)
class Indexing:
    """The decisions of `index`."""

    int_needs: Callable[[int], int]
    """The least axis size an integer index at a position needs: 0 for a library that does not check.

    At most NumPy's, `position + 1` or `-position`: the fast path takes an
    integer NumPy takes without asking, and hands the rest to the rules.
    """
    negative_step: Refusal | None
    """The refusal of a slice with a negative step, or None where it is allowed."""
    int_beside_arrays: IntRole
    mask_axis: MaskAxis
    several_ellipses: Refusal | None
    """The refusal of a key with more than one `...`, or None where it is taken."""
    empty_axis_positions: Decision
    """Index arrays on an axis of size 0 when the result may hold no element. `DEPENDS`: likely refused."""
    written_positions: Decision
    """Positions written in a list of the key, out of bounds of an axis that has elements, when the result holds none.

    NumPy 2.1 and 2.2 let them pass, and 2.3 raises `IndexError`: `DEPENDS`,
    likely refused. torch reads no position when it picks no element, and
    JAX clamps every position into its axis.
    """
    list_key: Refusal | None
    """The refusal of a key that is a list, not a tuple, or None where it is an array of positions or a mask.

    A list inside a tuple is an array whatever this says.
    """
    scalar_bool_adjacency: bool
    """Whether a boolean scalar counts when deciding if the advanced indices stand together.

    NumPy counts it as an advanced index like any other. JAX decides with
    the integers and arrays alone, and where they stand together puts the
    result at the first advanced index, a boolean scalar included:
    `a(4, 5, 6)[:, array([0, 1]), :, True]` is `(4, 2, 6)` in JAX and
    `(2, 4, 6)` in NumPy, and `a(4, 5, 6)[:, 0, True, array([0, 1])]` is
    `(2, 4)` in JAX and `(4, 2)` in NumPy.
    """
    empty_ellipsis_separates: bool
    """Whether a `...` that stands for no axis keeps the advanced indices on either side of it apart.

    NumPy and JAX decide by the places in the key, so it does:
    `a(2, 3, 4)[:, i, ..., i]` is `(5, 2)` for `i` of 5 positions. torch
    decides by the axes of the array, where such a `...` is nothing, and
    gives `(2, 5)`.
    """
    masks_before_broadcast: bool
    """Whether a mask that does not fit its axes is refused before index arrays that do not broadcast.

    JAX checks the masks first: `a(2, 3)[array([0, 1, 1]), array([True, True])]`
    raises its `IndexError` for the mask. NumPy does too, and reads the
    integers beside the arrays after the masks and before it broadcasts:
    `a(1, 1, 1)[array([0, 0, 0]), 4, array([0, 0])]` is refused for the 4.
    Where True the rules check in that order, masks first; where False, as
    torch's profile says, unmeasured, the arrays are broadcast first, and
    the masks and integers checked in the order written.
    """
    empty_nested_list: Refusal | None
    """The refusal of a list in a key nested two deep or more and holding no number, or None where it is an array.

    JAX makes `[[], []]` a float array, which is no index; NumPy makes it
    an integer array of shape `(2, 0)`. A flat `[]` is an array for both.
    """
    list_as_tuple: bool
    """Whether a list as the whole key is read as a tuple where it holds a sequence, a slice, `...`, `None` or an array.

    torch keeps NumPy's reading from before 1.23 for a list of fewer than
    32 items: `x[[[0], [1]]]` is `x[[0], [1]]`, `(1,)` of `(5, 4)`, where
    NumPy reads one index array of shape `(2, 1)` and gives `(2, 1, 4)`.
    A list of integers or bools alone is an array of positions or a mask
    either way, and a list inside a tuple is an array.
    """
    numpy_bool: bool
    """Whether a NumPy bool scalar in a key is a bool, a mask with no axes, as a Python bool is.

    NumPy reads `np.True_` as `True`. torch refuses it with `IndexError` and
    JAX fails inside, so there the rule raises `TypeError`, as for any item
    that is not an index. A bool array with no axes, `np.array(True)`, is
    a mask with no axes in all three.
    """
    max_key: int | None
    """The most items a tuple key may hold, or None for any number.

    NumPy refuses a key of more than 128 items, twice its most axes, with
    `IndexError`, whatever the array: `index-too-many`. torch and JAX take
    any number. At least 64: the fast path answers a key of up to 64 items
    without reading this.
    """
    max_index_arrays: int | None
    """The most index arrays a key may hold, or None for any number.

    An array of positions or a list counts one, a mask one for each of its
    axes and a bool one; an integer none. NumPy takes 64, and 63 where the
    axes the index leaves besides them, its subspace, hold one element
    between them, as they do when there are none: `index-arrays`, an
    `IndexError`. torch and JAX take any number.
    """
    lone_key_taken: bool
    """Whether a key that is not a tuple, one integer or one index array, is read as MLX's `take` reads it.

    An integer out of range is not checked, and is refused on an axis of
    size 0, as `int_needs` 1 reads it: `a(1,)[2]` is `()`. An index array
    is refused on an axis of size 0 wherever it holds a position, as
    `empty_axis_positions` `REFUSE` reads it: `a(0, 0)[[0, 1]]`. The same
    item in a tuple, `a(1,)[2,]`, is read as the rest of the record says.
    """
    zero_step_unknown: str | None
    """Why a key with a slice of step 0, or of a step that may be 0, is `Unknown`; None where it is refused.

    NumPy, torch and JAX refuse a step of 0 with `ValueError`
    (`slice-step-zero`). MLX divides by the step: on Apple silicon the
    division gives 0, and `a(3,)[::0]` is `(0,)`, while on x86-64 it traps
    and the process ends (SIGFPE). A crash is not an answer, and the shape
    depends on the CPU, so the rules answer `Unknown` with this reason.
    """
    negative_doubled: bool
    """Whether a negative integer of a tuple key with no index array is brought into range twice, as MLX's is.

    MLX makes such an integer `i` of an axis of size `n` the slice
    `i + n : i + n + 1`, and the slice adds `n` again to a bound still
    negative. So `i` with `-2n <= i <= -n - 2` is taken as `i + 2n`:
    `a(2, 3)[-4,]` is `(3,)`, where NumPy refuses. `-n - 1` gives an empty
    slice, refused, and so does any `i` below `-2n`. An axis whose size is
    not known and may fall in that stretch is `Unknown`. A lone integer,
    not in a tuple, is a take (`lone_key_taken`), and beside an index
    array an integer is gathered (`int_beside_arrays`): neither is read so.
    """
    booleans: Refusal | None
    """The refusal of a key that holds a bool, a mask or a boolean scalar anywhere, or None where they are taken.

    MLX takes no boolean index: `a()[True]`, `x[array([True, False])]` and
    `x[None, False]` raise `ValueError`, before the key's other items are
    read.
    """
    default_int_key: bool
    """Whether each Python int of the key, alone or in a list, is made an array of the default integer first.

    JAX does, before it clamps the integers into their axes: one outside
    the range of `int32`, or of `int64` in its 64-bit mode, raises
    `OverflowError`, refused as `argument-overflow`. A NumPy integer
    keeps its own type, and a slice's bounds are read as they are.
    """
    bool_items: Refusal | None
    """The refusal of a Python bool anywhere in the key, or None where it is a mask with no axes.

    The Array API takes no bool as an index: array-api-strict refuses
    `a()[True]` and `x[None, False]` with `IndexError`, while a bool array
    with no axes, `Mask(())`, is a mask as in NumPy. A NumPy bool is not
    this field's: the facade refuses it as an item that is not an index
    before a rule reads the key. Read with `sequence_items`, item by item
    in the order written, before the rest of the key.
    """
    sequence_items: Refusal | None
    """The refusal of a list, a tuple or a range anywhere in the key, or None where each is an index array.

    The Array API indexes by arrays, not by Python sequences:
    array-api-strict refuses `x[[0, 1]]` and `x[0, [0, 1]]` with
    `IndexError`. `list_key`, read first, refuses a key that is a list
    for a reason of its own.
    """
    every_axis: Refusal | None
    """The refusal of a key with no `...` and no mask naming fewer axes than the array has; None where `:` fills them.

    NumPy indexes the axes a key does not name whole. The Array API asks
    for a `...` there: array-api-strict refuses `a(2, 3)[0]` and
    `a(2,)[None]` with `IndexError`. `None` names no axis.
    """
    arrays_beside_integers: Refusal | None
    """The refusal of an index array beside a slice, a `...` or a mask, or None where they are taken together.

    The Array API takes index arrays beside integers and `None` only:
    array-api-strict refuses `a(2, 3)[array([0, 1]), :]` with `IndexError`.
    An index array with no axes is one too.
    """
    mask_alone: Refusal | None
    """The refusal of a mask beside another item of the key, or None where they are taken together.

    The Array API takes a mask only as the whole key: array-api-strict
    refuses `a(2, 3)[mask(2,), ...]` with `IndexError`. It pairs the items
    of the key but `None` and `...` with the axes in turn, and checks a
    mask, and the bounds of a slice (`slice_bounds`), only where the item
    meets an axis: `a(2,)[0, 0, Mask(())]` reaches NumPy, which refuses
    it for too many indices.
    """
    slice_bounds: Refusal | None
    """The refusal of a slice whose start or stop is outside `-n` to `n` on an axis of size `n`; None where any is.

    The Array API leaves such a slice unspecified, and array-api-strict
    refuses it with `IndexError`: `a(3,)[:5]` and `a(3,)[-4:]`, where NumPy
    clips the bounds to the axis. A bound that is a size is held to the
    axis it slices: `Unknown` where it may fall outside.
    """


@dataclass(frozen=True)
class Reduction:
    """The decisions of one reduction, by its name."""

    axes: AxesTaken
    empty: Empty
    scalar_axis: Decision
    """`axis=0` or `-1` on an array with no axes, read where `Axes.zero_d` is `PER_FUNCTION`.

    `DEPENDS`: likely taken.
    """
    empty_tuple: EmptyTuple
    """Not read where `axes` refuses a tuple."""
    keepdims_scalar_one: bool
    """Whether `keepdims=True` on an array with no axes gives `(1,)` rather than `()`."""
    keepdims_needs_an_axis: bool
    """Whether `keepdims=True` is refused with no axis given, as torch's functions of one dim refuse it.

    `torch.max`, `torch.median` and `torch.prod` take `keepdim` only
    beside `dim`: `torch.max(t, dim=None, keepdim=True)` is a `TypeError`.
    """
    keepdims_taken: bool
    """Whether the function takes `keepdims` at all. Where it does not, `keepdims=True` has no counterpart: `Unknown`.

    torch's `count_nonzero` has no `keepdim`.
    """
    several_axes_empty_kept: Decision
    """Several axes, or none, reduced while an axis kept may be empty. `DEPENDS`: likely taken.

    Not read where `axes` refuses a tuple. Where `empty` refuses a result
    with no element, `ACCEPT` leaves that refusal, `REFUSE` puts this one
    first and `DEPENDS` is `Unknown` between the two.
    """
    repeated_axis: RepeatedAxisOrder | None
    """Which refusal comes first for this reduction, an axis named twice or one out of range; None: the library's.

    The library's is `Axes.reduce_repeated_axis`. torch's `sum` of `(2, 3)`
    over `(0, 0, 5)` raises for axis 5 and its `std` for axis 0 named
    twice. Not read where `axes` refuses a tuple, nor `DEPENDS`.
    """


@dataclass(frozen=True)
class Axes:
    """The axis decisions a library makes in every function."""

    zero_d: ZeroDAxis
    squeeze_other: SqueezeOther
    check_order: CheckOrder
    reduce_repeated_axis: RepeatedAxisOrder
    """In a reduction over several axes, which refusal comes first: the axis named twice, or one out of range.

    `RANGE_FIRST` brings every axis into range before it looks for one named
    twice, as NumPy and JAX do: `mean` of `(2,)` over `(-1, 0, 1)` raises
    `AxisError` in NumPy and `IndexError` in JAX there, for axis 1. torch
    walks the axes in turn, `REPEATED_FIRST`, for most reductions. Not
    `DEPENDS`.
    """
    moveaxis_alike: bool
    """Whether `moveaxis` refuses a source and destination of which one is one axis and the other a sequence.

    torch's `moveaxis` takes two ints or two sequences: `moveaxis(t, 0, (1,))`
    is a `TypeError`, checked before anything else. NumPy reads one axis as
    a sequence of one.
    """
    moveaxis_one_axis: bool
    """Whether `moveaxis` takes one axis each, an integer for `source` and one for `destination`, and no sequence.

    MLX's `moveaxis` refuses a sequence of axes with `TypeError`, before it
    reads anything else.
    """
    transpose_repeated_axis: RepeatedAxisOrder
    """In `transpose`, which refusal comes first: an axis named twice, or one out of range.

    `RANGE_FIRST` brings every axis into range before it looks for one named
    twice, as JAX does: `transpose` of `(3, 1, 2)` by `(0, 0, 5)` raises its
    `ValueError` for axis 5, where it raises `TypeError` for an axis named
    twice. NumPy looks for the axis named twice first, `REPEATED_FIRST`, and
    raises `ValueError` for it. Not `DEPENDS`.
    """
    squeeze_repeated_axis: RepeatedAxisOrder
    """In `squeeze`, which refusal comes first: an axis named twice, or one out of range.

    NumPy walks the axes in turn, `REPEATED_FIRST`: `squeeze` of
    `(0, 0, 1, 0)` by `(2, 2, 4)` raises `ValueError` for axis 2 named
    twice, as torch and JAX do. MLX brings every axis into range first,
    `RANGE_FIRST`, and raises `IndexError` for axis 4. Not `DEPENDS`.
    """
    squeeze_needs_an_axis: Refusal | None
    """The refusal of `squeeze` with no axis, `axis=None`, or None where it removes every axis of size 1.

    The Array API's `squeeze` needs its axes named: array-api-strict raises
    `ValueError` for `axis=None`, before it reads the array.
    """


@dataclass(frozen=True)
class Joins:
    """The decisions of `concatenate` and the stacks built on it.

    `diff` joins its `prepend` and `append` as NumPy does whatever the
    library, since torch's `diff` refuses a `(0,)` there.
    """

    empty_1d_operand: EmptyOperand
    scalars_first: bool
    """Whether `concatenate` refuses an operand with no axes wherever it stands, before it reads the axis.

    torch looks at every operand for no axes first. NumPy and JAX look at
    the first alone, then bring the axis into range for it, so in
    `concatenate([(3,), ()], 5)` they refuse the axis, and with an axis in
    range the later operand's rank, which differs from the first's.
    """
    flat_axis: bool
    """Whether `concatenate` takes `axis=None`, its operands flattened. Where not, it has no counterpart: `Unknown`.

    torch's `cat` has no `dim=None`.
    """


@dataclass(frozen=True)
class Products:
    """The decisions of the products: `tensordot` and its relatives."""

    contracted_one_broadcasts: bool
    """Whether a size of 1 summed by `tensordot` broadcasts against the other operand's, rather than being refused."""
    repeated_axis_out_of_range: RepeatedAxisOrder
    """`tensordot` with an axis named twice and one out of range.

    `RANGE_FIRST` walks the pairs of axes as it would with no axis named
    twice, each in range and then its sizes, as torch does, and so meets
    the axis out of range, or sizes before it that differ.
    """
    vecdot_broadcasts_first: bool
    """Whether `vecdot` broadcasts the operands whole and sums the axis of the result, as torch's does.

    Two operands of one axis each are then summed as `vdot` sums them, with
    their sizes equal whatever the axis. Otherwise it sums the axis of each
    operand, whose sizes must be equal, and broadcasts the other axes, as
    NumPy's does.
    """
    dot_vectors_only: bool
    """Whether `dot` takes only operands of one axis, as torch's does, rather than those of any rank."""
    outer_vectors_only: bool
    """Whether `outer` takes only operands of one axis, as torch's does, rather than flattening each."""
    negative_count_refused: bool
    """Whether `tensordot` refuses a negative count of axes, as torch's does, rather than summing over none."""
    axes_spelling: AxesSpelling
    """The spellings of `axes` `tensordot` takes; any other is a `TypeError`."""
    vecdot_pads: bool
    """Whether `vecdot` takes a negative axis only, and pads the shorter operand's shape with 1s in front first.

    As the Array API's `vecdot` does from its 2023.12 version: an axis of 0
    or more is refused, and so is one below `-max(1, rank)`, the larger
    rank, both `ValueError`. The two padded sizes at the axis must be
    equal, with no stretching of a 1, and the rest of the padded shapes
    broadcast: `vecdot(a(), a(1,), axis=-1)` is `()` and
    `vecdot(a(1,), a(1, 3), axis=-2)` is `(3,)`, where NumPy refuses an
    operand with no axes, or one with too few for the axis. Two operands
    with no axes are refused, `IndexError`. Where each operand has the
    axis among its own, the answer is NumPy's.
    """


@dataclass(frozen=True)
class Functions:
    """The decisions of single functions, such as `pad`, `diff`, `tile`, `repeat`, `reshape` and `broadcast_to`."""

    clip_needs_a_bound: bool
    """Whether `clip` refuses two bounds of None, as torch's `clamp` does, rather than returning the array."""
    expand_dims_one_axis: bool
    """Whether `expand_dims` takes one integer axis only, as torch's `unsqueeze` does, refusing any sequence."""
    repeat_scalar_axis: ScalarRepeat
    repeat_one_count: bool
    """Whether `repeat` takes one count only, refusing a sequence or an array of counts with `TypeError`, as MLX's does.

    Refused before anything else is read.
    """
    repeat_negative_refused: bool
    """Whether `repeat` refuses a negative count given alone even where no element reads it, on an empty axis.

    A count alone is an integer, not a sequence of one: torch and JAX take
    `[-1]` on an empty axis, as NumPy does, and refuse `-1` there.
    """
    tile_negative_refused: bool
    """Whether `tile` refuses a negative repetition even of an array that holds no element."""
    diff_needs_an_axis: bool
    """Whether `diff` refuses an array with no axes whatever `n` is, rather than returning it at 0.

    Such a library checks the array first, so a negative `n` is refused
    for the array too.
    """
    diff_axis_first: bool
    """Whether `diff` brings its axis into range before it reads `n`, and so even at `n` 0 or with `n` negative.

    MLX's `diff(a(3,), n=0, axis=5)` raises `IndexError`, where NumPy returns
    the array without reading the axis.
    """
    searchsorted_batched: bool
    """Whether `searchsorted` takes a sorted array of several axes, as torch's does.

    Its axes before the last must then be those of the values, which have
    as many axes; a sorted array of one axis takes values of any shape.
    """
    pad_constant_only: bool
    """Whether `pad` pads every axis only in mode `"constant"`, refusing the other modes.

    torch's `F.pad` pads every axis in its constant mode only; its other
    modes pad the last one to three axes of a batch of arrays.
    """
    pad_modes: frozenset[str] | None
    """The modes of NumPy's the library's `pad` has, or None for every one; a call in another answers `Unknown`.

    MLX's `pad` has `"constant"` and `"edge"`. A mode it does not have is
    no counterpart of NumPy's, as a call of a function it does not have.
    """
    pad_negative: PadNegative
    pad_single_widths: bool
    """Whether `pad` takes a sequence of one-element sequences, each one width for both sides of an axis.

    JAX takes only pairs there; NumPy broadcasts any shape of widths.
    """
    diff_ends_strict: bool
    """Whether `diff` takes `prepend` and `append` only with the array's own axes, and checks them even at `n` 0.

    torch does; NumPy and JAX broadcast one with no axes along the axis,
    and with `n` 0 return the array without reading them.
    """
    broadcast_to_keeps_size: bool
    """Whether -1 in `broadcast_to`'s target keeps the array's size at an axis it has, as torch's `expand` does.

    NumPy and JAX refuse any negative size in the target.
    """
    broadcast_needs_shapes: bool
    """Whether `broadcast` needs one shape at least, each a sequence, as MLX's `broadcast_shapes` does.

    MLX refuses `broadcast_shapes()` with `ValueError`, and an integer as
    a shape, a Python int too, with `RuntimeError`. NumPy, torch and JAX
    give `()` for no shape.
    """
    like_shape: bool
    """Whether `zeros_like` and its kin take `shape=`. Where not, a call with a shape has no counterpart: `Unknown`.

    The Array API's `zeros_like` takes the array's shape only.
    """
    int_as_shape: frozenset[str]
    """The rules of `tile`, `reshape`, `broadcast_to` and `broadcast` that take one integer where a shape is wanted.

    torch refuses it in every one with `TypeError`: its shape is a sequence,
    `(3,)`. MLX's `tile` takes one count, and its `reshape` and
    `broadcast_to` refuse one size with `TypeError`. A Python int is a
    shape of `broadcast` under every library but one that needs shapes
    (`broadcast_needs_shapes`), and this says whether a NumPy integer is
    one too.
    """


@dataclass(frozen=True)
class Arguments:
    """How the library reads the integer arguments of a call: axes, counts, sizes and positions.

    NumPy's readings were measured on NumPy 2.1 and 2.5, which agree on
    each. torch and JAX were measured to read many of these spellings
    otherwise, and each profile says where its rules read them as they did
    before these fields: the readings of those libraries are not modelled
    here beyond that.
    """

    several_axes: Mapping[str, SeveralAxes]
    """How each function takes several axes, by rule, keyed as `Library.raises` is. A rule missing takes `ANY`.

    NumPy's 20 reductions written in C (`sum`, `max`, `mean` and the rest),
    `reduce` and `squeeze` take a tuple only; `expand_dims` and `moveaxis`
    a tuple or a list; `transpose`, `median`, `quantile`, `percentile`,
    `average` and their `nan` forms any sequence. torch and JAX read any
    sequence as several axes, as the rules always did.
    """
    c_integers: Mapping[str, str] | None
    """Whether an axis must fit a C `int` and a count, a size or a position `intp`, refused as `argument-overflow`.

    The map names, by rule as `several_axes` keys it, the class NumPy
    raises for an axis past a C `int` that fits `intp`: `ValueError` for a
    function written in C, `OverflowError` for one written in Python, which
    is the class for a rule missing and for every integer past `intp`.
    None reads every Python int as it is, so a large axis is only out of
    range, as torch and JAX were measured to read one up to 2**63.
    """
    int_as_axes: bool
    """Whether `transpose` takes one integer as its axes, a sequence of one, as NumPy does; torch and JAX refuse it."""
    negative_size: bool
    """Whether `reshape` reads any negative size as the one it works out, as NumPy does, and not only -1.

    torch and JAX refuse a negative size other than -1; the rule raises
    `ValueError` for it there, as it did before.
    """
    pad_width_signed: bool
    """Whether `pad` takes widths only of a signed integer type and a mode only of its own.

    NumPy makes an array of `pad_width` and raises `TypeError` unless its
    type is a signed integer: a bool, an unsigned integer, an empty
    sequence or an integer past `int64` is refused. It raises `ValueError`
    for widths nested three deep and for a mode it does not have. Where
    False, the rule reads the widths as integers and answers `Unknown` for
    a mode it does not cover, as it did before.
    """
    keepdims_integer: frozenset[str]
    """The rules, keyed as `several_axes` keys them, whose `keepdims` the library converts to an integer.

    NumPy's reductions written in C, and those that pass `keepdims` on to
    them (`mean`, `std`, `var`, `average`, the `nan` ones but `nanmedian`
    and the quantiles), raise `TypeError` for `None`, a float, a text or a
    bool array with no axes, and from NumPy 2.3 for `np.True_`, and
    `OverflowError` for an integer that does not fit a C `int`. `median`,
    the quantiles and `argmax` read it by its truth. torch and JAX: none.
    """
    keepdims_whole_unread: frozenset[str]
    """The rules of `keepdims_integer` that, given no axis and a false `keepdims`, return before converting it.

    NumPy's `count_nonzero` counts the whole array where `axis is None and
    not keepdims`, so `keepdims=None` is taken there and refused over an
    axis. torch and JAX: none.
    """
    keepdims_after_range: frozenset[str]
    """The rules of `keepdims_integer` that bring each axis into range before they convert `keepdims`.

    NumPy's `mean`, `std`, `var`, `average`, `nanstd` and `nanvar` bring
    the axes into range in Python before the reduction in C converts
    `keepdims`, so an axis out of range or past a C `int` is refused
    before a `keepdims` that is not an integer, `np.True_` too, under
    every NumPy. The reductions written in C convert `keepdims` first.
    torch and JAX: none.
    """
    keepdims_after_repeated: frozenset[str]
    """The rules of `keepdims_after_range` that also look for an axis named twice before they convert `keepdims`.

    All of NumPy's but `mean`, which leaves that to the reduction in C,
    after `keepdims`. torch and JAX: none.
    """
    empty_in_c: frozenset[str]
    """The rules, keyed as `several_axes` keys them, that hand their axis and `keepdims` to a reduction written in C
    where the array holds no element.

    NumPy's `nanmedian`, `nanquantile` and `nanpercentile` return
    `np.nanmean(a, axis, keepdims=keepdims)` for an empty array, which
    reads both as `sum` does: several axes only as a tuple, an axis from
    2**31 a `ValueError`, and `keepdims` as an integer. Elsewhere they
    read them as `median` does. torch and JAX: none.
    """
    ravel_axis: frozenset[str]
    """The rules, keyed as `several_axes` keys them, that read the axis -2**31 as no axis, the array flattened.

    -2**31 is NumPy's `NPY_RAVEL_AXIS`: `argmax`, `argmin`, `cumsum`,
    `repeat`, `concatenate` and `argpartition` read it as `axis=None`;
    the rest find it out of range. torch and JAX: none.
    """
    numpy_casts: bool
    """Whether the counts, shapes, positions and keys are read through NumPy's own conversions.

    - `repeat` makes an `intp` array of its counts: a NumPy `uint64` given
      alone wraps around into `intp`, and an array refuses (`TypeError`)
      unless its type casts safely to `intp`: a `uint64` array does not.
    - `tile` returns the array where every repetition compares equal to 1,
      repeats an array that holds elements along each axis in turn, and
      only reshapes an empty one (`_numpy_tile`).
    - A list of positions from 2**63 to 2**64 - 1 is an array of `uint64`,
      whose positions wrap around into `intp`.
    - `diff` compares `n` with 0 before it reads the axis.
    - `reshape(None)` returns the array as it is.
    - A list in an index key is the array NumPy makes of it: integers beside
      a `uint64` make floats, which raise `IndexError`.
    - The 0-d arrays among `tensordot`'s axes are unhashable from NumPy 2.5.

    Where False, the rules read these as they did before: torch and JAX.
    Only the forms of [Supported arguments](../reference/arguments.md) are
    read: a float, a set or an object with only `__index__` raises
    `UnsupportedArgument` first.
    """
    declared_types: bool
    """Whether each argument is read by the type the library's function declares for it, as torch's parser does.

    One integer is a Python int or a NumPy integer, and several a tuple or
    a list of them, never a NumPy array; `keepdims` is a Python bool only.
    The gate refuses every other form with `UnsupportedArgument` under such
    a library (`shaperules._gate.narrowing`). Where several axes are taken,
    `several_axes` says how; one axis given as several is refused
    `axis-not-integer`, `TypeError`, as under every library. torch: True.
    """


def _profile(profiles: tuple[str, ...], profile_chars: str, char: str) -> str:
    """The profile a character names: by its place in `profile_chars`, and past them from U+0100 on."""
    index = profile_chars.find(char)
    if index < 0:
        index = ord(char) - 0x100
    if not 0 <= index < len(profiles):
        raise ValueError(f"{char!r} names none of the {len(profiles)} profiles")
    return profiles[index]


@dataclass(frozen=True, eq=False)
class IntValues:
    """What a library does with a Python int by its value, asked at the edges of every integer type.

    A ufunc is asked at each of `probes` for each operand that is a Python
    int, another Python int being 2. A profile holds the cells found, one
    after another; `cells` names, for each ufunc, one profile per Python
    int operand by its character in `profile_chars`, and past those by a
    character from U+0100 on (`profile`). See `_tables.py`.
    Compared and hashed by identity, and read-only, whatever mapping it
    was given.
    """

    probes: tuple[int, ...]
    profiles: tuple[str, ...]
    profile_chars: str
    cells: Mapping[str, str]
    result_type: str
    """`result_type(input, INT)`: one profile for each of the inputs, then one for a Python int alone.

    The int alone is asked as the type of the array the library makes of
    it: `np.asarray`, `torch.tensor`, `jnp.asarray`.
    """
    products: Mapping[str, str]
    """For each product, one profile per Python int operand, laid out as `cells` lays out a ufunc of two inputs."""
    operators: Mapping[str, str]
    """For each ufunc that has an operator, the operator's own row, laid out as the ufunc's in `cells`.

    `a ** 2` rather than `power(a, 2)`. A profile of `-` is an operator of
    Python numbers alone, which is Python's own.
    """

    def __post_init__(self) -> None:
        object.__setattr__(self, "cells", MappingProxyType(dict(self.cells)))
        object.__setattr__(self, "products", MappingProxyType(dict(self.products)))
        object.__setattr__(self, "operators", MappingProxyType(dict(self.operators)))

    def profile(self, char: str) -> str:
        """The profile a character of `cells`, `result_type` or `products` names."""
        return _profile(self.profiles, self.profile_chars, char)


@dataclass(frozen=True, eq=False)
class FloatValues:
    """What a library does with a Python float by its value, of the same form as `IntValues`.

    A ufunc is asked at each of `probes` for each operand that is a Python
    float, every other operand as in the tables. The probes are in order,
    -0.0 before 0.0, with nan last. Only torch's `pow` and `power` have a
    profile that is not the same at every probe.
    """

    probes: tuple[float, ...]
    profiles: tuple[str, ...]
    profile_chars: str
    cells: Mapping[str, str]
    operators: Mapping[str, str]
    """The operators' own rows, as `IntValues.operators`."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "cells", MappingProxyType(dict(self.cells)))
        object.__setattr__(self, "operators", MappingProxyType(dict(self.operators)))

    def profile(self, char: str) -> str:
        """The profile a character of `cells` names."""
        return _profile(self.profiles, self.profile_chars, char)


@dataclass(frozen=True, eq=False)
class ComplexValues:
    """What a library does with a Python complex by its value, of the same form as `IntValues`.

    A complex number has no order, so a value is looked up only at one of
    `probes`; any other answers by its profile where that is the same at
    every probe.
    """

    probes: tuple[complex, ...]
    profiles: tuple[str, ...]
    profile_chars: str
    cells: Mapping[str, str]
    operators: Mapping[str, str]
    """The operators' own rows, as `IntValues.operators`."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "cells", MappingProxyType(dict(self.cells)))
        object.__setattr__(self, "operators", MappingProxyType(dict(self.operators)))

    def profile(self, char: str) -> str:
        """The profile a character of `cells` names."""
        return _profile(self.profiles, self.profile_chars, char)


@dataclass(frozen=True, eq=False)
class ElementTypes:
    """A library's own element types, and its tables over them, generated from the library itself.

    Every cell is one code of `codes.CODES` per output, or a character of
    `codes` for a call that raises (the exception's class), a result that
    is not an array of a registered type (`#`), or a call the library has
    no counterpart for (`-`). A table of two inputs is laid out over
    `inputs`, the first input varying slowest.
    """

    version: str
    """The version of the library the tables were generated from."""
    names: tuple[str, ...]
    """The library's types, those it can create, in the order of the registry."""
    kinds: Mapping[str, tuple[str, int]]
    """Each type's kind (`b`, `i`, `u`, `f`, `c`) and size in bytes."""
    aliases: Mapping[str, str]
    """A type the library makes as another when asked for it: JAX's 32-bit mode makes `int64` as `int32`."""
    weak_default: Mapping[type, str]
    """The type of a Python `bool`, `int`, `float` or `complex` with no array to decide it."""
    inputs: tuple[str, ...]
    """What the tables are laid out over: `names`, then `py:int`, `py:float` and `py:complex`, then the 0-d inputs.

    A 0-d input, `0d:int64`, is an array of the type with no axes. A
    library has one for a type only where it changes a cell: torch reads a
    0-d tensor below every tensor with axes. Of any other type, and under
    NumPy and JAX of every type, a 0-d operand is read as an array of the
    type.
    """
    promotion: str
    """The promotion of two arrays, one code for each pair of `names`, the first varying slowest."""
    can_cast: str
    """The strictest of `castings` under which the library casts the first type to the second, laid out as `promotion`.

    Each cell is the rule's character in `codes.CASTINGS`, or `codes.NONE`
    where the library casts under none of them.
    """
    castings: tuple[str, ...]
    """The casting rules the library's `can_cast` takes, of NumPy's, from the strictest.

    NumPy's and JAX's take all five. torch's `can_cast` takes no rule: its
    one rule is read as the default, `"safe"`, and is torch's own.
    """
    weak: Mapping[type, str]
    """An array beside a Python number of each type: one code for each of `names`."""
    unary: Mapping[str, tuple[int, str]]
    """The ufuncs of one input, by NumPy's name: the number of outputs, and the cells over `inputs`."""
    binary: Mapping[str, tuple[int, str]]
    """The ufuncs of two inputs, laid out as `unary`."""
    reductions: Mapping[str, str]
    """The reductions, by NumPy's name: one cell for each of `names`."""
    methods: Mapping[str, str]
    """`reduce`, `accumulate` and `reduceat` of a ufunc of two inputs, where all three agree.

    One cell for each of `names`.
    """
    products: Mapping[str, str]
    """The products, by NumPy's name: one cell for each pair of `inputs`."""
    int_values: IntValues | None
    """What a Python int does by its value; None where that is not tabulated, and a Python int is in doubt."""
    float_values: FloatValues | None
    """What a Python float does by its value; None where that is not tabulated, and a float answers as its type."""
    complex_values: ComplexValues | None
    """What a Python complex does by its value; None where that is not tabulated, and it answers as its type."""
    operators: Mapping[str, str]
    """The operator of each ufunc that has one, `a + b` rather than `add(a, b)`, by the ufunc's NumPy name.

    One cell for each combination of `inputs`, laid out as the ufunc's own
    row, with one output. `-` where every operand is a Python number: the
    operator is then Python's own. A ufunc with no row here has no operator
    that was asked.
    """
    operators_reflect: bool
    """Whether an operator with a Python number on the left answers as its function of the operands swapped.

    Where the function refuses the number there, and a comparison as its
    reflection: torch's `1 < t` is `torch.gt(t, 1)`, where `torch.lt(1, t)`
    raises. It says how `operators` stands to `binary`; the rules read
    `operators` itself.
    """
    operators_apart: Mapping[str, Mapping[str, str]]
    """The cells of `operators` that neither the function nor, under `operators_reflect`, the swapped function gives.

    By the ufunc's name and the operands' inputs, `"py:complex, float16"`:
    torch's `1j / t` of a `float16` tensor, and its `~t` of a float tensor,
    a `TypeError` where `bitwise_not` raises `NotImplementedError`, a
    `RuntimeError`, the class its refusal names.
    """
    result_type_pairs: str
    """`result_type` of two operands, one cell for each pair of `inputs`; empty where there is no 0-d input.

    Read for a 0-d operand, which `promotion` and `weak` do not hold.
    """

    index: Mapping[str, int] = field(init=False, repr=False)
    """Each type's place in `names`."""
    input_index: Mapping[str, int] = field(init=False, repr=False)
    """Each input's place in `inputs`."""

    def __post_init__(self) -> None:
        count = len(self.names)
        if set(self.kinds) != set(self.names):
            raise ValueError("every type needs a kind and a size, and no other")
        if self.inputs[:count] != self.names:
            raise ValueError("the inputs start with the types")
        if any(name[:3] != "0d:" or name[3:] not in self.names for name in self.inputs[count + 3:]):
            raise ValueError("after the types and the three Python numbers, an input is the 0-d input of a type")
        if self.result_type_pairs and len(self.result_type_pairs) != len(self.inputs) ** 2:
            raise ValueError("result_type_pairs needs one cell for each pair of inputs")
        if len(self.promotion) != count * count or len(self.can_cast) != count * count:
            raise ValueError("the promotion and can_cast tables need one cell for each pair of types")
        if not self.castings or self.castings != tuple(c for c in CASTINGS if c in self.castings):
            raise ValueError(f"the casting rules are some of {tuple(CASTINGS)}, in that order, not {self.castings}")
        if not set(self.can_cast) <= {CASTINGS[c] for c in self.castings} | {NONE}:
            raise ValueError("a cell of can_cast is one of the library's casting rules, or none")
        if any(len(cells) != count for cells in self.weak.values()):
            raise ValueError("the weak table needs one cell for each type")
        tables = (
            "kinds", "aliases", "weak_default", "weak", "unary", "binary", "reductions", "methods", "products",
            "operators", "operators_apart",
        )
        for name in tables:
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "index", MappingProxyType({name: i for i, name in enumerate(self.names)}))
        object.__setattr__(self, "input_index", MappingProxyType({name: i for i, name in enumerate(self.inputs)}))


@dataclass(frozen=True, eq=False)
class Library:
    """One library's answers to every decision the rules leave to a library.

    A profile is one object, compared and hashed by identity, so a cache
    can be keyed by it. Its reductions are read-only, whatever mapping it
    was given.
    """

    name: str
    versions: Versions
    promotion: Promotion
    """How `result_type` promotes several arrays' element types from the promotion of two, `types.promotion`."""
    types: ElementTypes
    indexing: Indexing
    reductions: Mapping[str, Reduction]
    """By the reduction's NumPy name. A name missing here has no counterpart in the library."""
    axes: Axes
    joins: Joins
    products: Products
    functions: Functions
    lone_int_by_value: bool
    """Whether `result_type` of one Python int alone reads its value, as the array the library makes of it does.

    NumPy's `np.result_type(2**63)` is `uint64`, as `np.asarray(2**63)`
    is; torch's `result_type` takes no lone number, so the answer is the
    type of `torch.tensor` of it. JAX's `jnp.result_type` makes no array
    and gives the default integer whatever the value: False.
    """
    numbers_alone_promoted: bool
    """Whether `result_type` answers for Python numbers with no array or element type beside them.

    NumPy gives their default type, `result_type(1, 2.0)` `float64`. The
    Array API's `result_type` needs an array or an element type among its
    operands: array-api-strict raises `ValueError`, refused as
    `numbers-alone`. A library whose `result_type` takes no Python number
    at all, as MLX's, refuses them before this is read.
    """
    bool_as_array: bool
    """Whether a Python bool given as itself is read as an array of `bool`, which the tables answer for.

    NumPy's functions take `True` as `np.asarray(True)`. No other library
    was asked what it does with the value beside every input: where it
    refuses every Python number it refuses a bool too, where that was
    measured (`bool_refused_with_numbers`), and elsewhere the answer is
    `Unknown`.
    """
    bool_refused_with_numbers: frozenset[str]
    """The rules where the library refuses a Python bool in each place it refuses a Python int, a float and a complex.

    By the rule's public name: `"ufunc_dtypes"` (`ufunc_dtype` with it)
    and `"product_dtype"`. The class is the one measured for a Python int
    in that place, of which the bool's is the same or a subclass. torch was
    asked for every ufunc and every product, beside every input, a 0-d one
    included: `atan2(t, True)` and `matmul(t, True)` raise `TypeError` as
    `atan2(t, 1)` and `matmul(t, 1)` do. JAX's ufuncs are read so too;
    its products were not asked.
    """
    ints_converted_first: bool
    """Whether a ufunc makes an array of each Python int before it runs, so that one that does not fit refuses the call.

    Whatever the other operands are: NumPy's `np.power(2**63, -1)` raises
    `OverflowError` and never reaches the negative power, and torch's
    `add(2**64, 2**63)` raises `OverflowError` where `add(2**63, 2)`
    raises `RuntimeError`. JAX was not asked: its answer is read from the
    cells of each int alone.
    """
    power_operator_before_2_3: bool
    """Whether the versions the tables describe include NumPy 2.1 and 2.2, whose `**` read an exponent's value.

    `dtypes._power_before_2_3` answers `Unknown` where those versions gave
    another type than the tables' newest one.
    """
    products_refuse_no_axes_first: bool
    """Whether `matmul` and `vecdot` refuse an operand with no axes before anything else, as JAX was asked.

    Beside an array of any type, another 0-d array, a Python number or a
    Python bool, and for element types it has no loop for. The one refusal
    before it is of a Python int the library cannot make. A library whose
    tables hold a 0-d input, as torch's do, reads the cell instead.
    """
    no_axes_beside_number_tabulated: bool
    """Whether `matmul` and `vecdot` of an operand with no axes beside a Python number refuse as the tables hold.

    NumPy's order of refusals is in its tables; another library's was not
    asked, and the answer there is `Unknown`.
    """
    can_cast_as_numpy: str | None
    """The library as a refusal of `can_cast` names it, where its `can_cast` reads its arguments as NumPy 2's does.

    The target first, then the casting rule, then the source, refusing a
    Python number given as itself: `"NumPy 2"` and `"JAX"`. None where
    `can_cast` reads them otherwise, as torch's, which takes no rule.
    """
    python_int_words: str | None
    """The library's own words for what a Python int alone is made by its value, or None to list the types it gives.

    NumPy's: `"int64, or uint64 or an object from 2**63"`.
    """
    ints_in_object_arrays: bool
    """Whether the library holds a Python int that no integer type holds in an array of objects, as NumPy does."""
    methods_refused: frozenset[str]
    """The ufuncs whose `reduce`, `accumulate` and `reduceat` the library refuses for every array.

    By NumPy's name: those the library has as ufunc objects that are not
    of two inputs and one output, which raise `ValueError` whatever the
    array. NumPy's are all its ufuncs of one input, and `divmod` and the
    others of two outputs; JAX's is `negative`, the one `jnp.ufunc` of
    one input. torch has no ufunc objects. A registered ufunc, a NumPy
    ufunc, is refused by its own number of inputs and outputs.
    """
    operand_axes: Mapping[str, int]
    """The most axes an operand of a rule may have, where the library takes fewer there than in its arrays.

    By the rule's public name. NumPy's `dot`, `inner`, `broadcast_shapes`
    and `broadcast_arrays` go through its old iterator of 32 operands and
    refuse an operand of more than 32 axes with `RuntimeError`, where
    `add` and `matmul` take 64. A `Dialect` holds it only with a
    `max_axes`, as it holds NumPy's other limits (`_dialect._operands_within`).
    Not measured under torch and JAX: none.
    """
    arguments: Arguments
    raises: Mapping[tuple[str, str], str] | None
    """The exception the library raises for a refusal, by the rule and the refusal's kind, or None for NumPy's own.

    Inside the rules a refusal names NumPy's exception; the facade relabels
    it from this map (`shaperules._raises.relabel`). A rule is named as it
    is public, a reduction as `reduce_shape:` and its name. A pair the map
    lacks, never measured, is relabelled `Exception`. None keeps the names
    the rules give, which are NumPy's. The maps are generated:
    `_libraries.raises`.
    """

    dtypes: Dtypes = field(init=False, repr=False)
    """The library's element types under the names `shaperules.dtypes` gives NumPy's: `DTYPE_INFO`, `promote`, ..."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "reductions", MappingProxyType(dict(self.reductions)))
        object.__setattr__(self, "operand_axes", MappingProxyType(dict(self.operand_axes)))
        if self.raises is not None:
            object.__setattr__(self, "raises", MappingProxyType(dict(self.raises)))
        object.__setattr__(self, "dtypes", Dtypes(self.types, self.promotion is Promotion.KIND_ORDERED))
