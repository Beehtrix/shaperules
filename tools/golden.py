"""Record every public rule's full answer on fixed grids of calls: the golden capture.

The rules are to be restructured so that NumPy is one library among
several (see `docs/internals/other-libraries-design.md`, "NumPy first").
That restructuring must change nothing, down to the messages, the likely
readings and the cases. The property tests check that answers are sound,
not what they say, so this capture is the proof: `tests/test_golden.py`
recomputes it and compares it with the committed file line by line.

Each call is one line, `call -> answer`. For a `Known` or a `Refused` the
answer is its repr, which holds every field of the refusal. For an
`Unknown` it is the repr, then `doubts`, `partial` and `str(cases)`, with
the cases forced. A call that raises is recorded as the exception's class
and message.

Two grids, by group:

- concrete: every shape of rank 0 to 3 with sizes 0 to 3, fixed lists of
  axis, key and count arguments per rule, and the element types and
  Python numbers for the `dtypes` functions;
- symbolic: shapes over `n`, `n+1`, `2*n`, `m`, with and without facts,
  and with a run of axes `*B`.

Left out: `dtypes.ufunc_table` and `functions.find_rule`, which ask NumPy
at run time, and the helpers of `dims`, `forms`, `cases` and `facts`,
which return sizes, forms and conditions, not answers.

Run `uv run python tools/golden.py` to write `tests/golden/numpy.json.gz`
again, and `--check` to compare without writing. The file is gzipped
JSON: one list of lines per group.
"""
from __future__ import annotations

import gzip
import itertools
import json
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import shaperules as sr
from shaperules import dtypes, functions, layout
from shaperules.chains import Chain, Ref, Step

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "golden" / "numpy.json.gz"
REGENERATE = "uv run python tools/golden.py"

# A call: its text, and what makes it.
Call = tuple[str, Callable[[], object]]

# --- the grids ----------------------------------------------------------

SIZES = (0, 1, 2, 3)
CONCRETE: tuple[tuple[int, ...], ...] = tuple(s for r in range(4) for s in itertools.product(SIZES, repeat=r))
"""Every shape of rank 0 to 3 with sizes 0 to 3: 85 shapes."""

SMALL: tuple[tuple[int, ...], ...] = tuple(s for s in CONCRETE if len(s) <= 2)
"""The shapes of rank 0 to 2: 21 shapes, for rules of three operands or long argument lists."""

PAIRS = tuple(itertools.product(CONCRETE, repeat=2))
"""Every pair of concrete shapes: 7,225 pairs."""

SMALL_PAIRS = tuple(itertools.product(SMALL, repeat=2))
"""Every pair of shapes of rank 0 to 2: 441 pairs."""

MIXED_PAIRS = tuple((a, b) for a, b in PAIRS if max(len(a), len(b)) <= 2 or min(len(a), len(b)) <= 1)
"""The pairs of shapes of rank 2 at most, and of a shape of rank 3 with one of rank 1 at most: 1,081 pairs."""

SYMBOLS: tuple[int | str, ...] = (1, 3, "n", "n+1", "2*n", "m")
SYMBOLIC: tuple[tuple[int | str, ...], ...] = tuple(
    s for r in range(3) for s in itertools.product(SYMBOLS, repeat=r) if any(isinstance(d, str) for d in s)
)
"""Shapes of rank 1 and 2 over the symbols with at least one name: 36 shapes."""

RUNS: tuple[tuple[int | str, ...], ...] = (("*B",), ("*B", "n"), ("*B", 3), ("*B", "n", 3), ("*B", 1, "m"), (3, "*B"))
"""Shapes with a run of axes."""

NAMED = SYMBOLIC + RUNS
NAMED_PAIRS = tuple(itertools.product(NAMED + ((), (3,), (1, 3)), repeat=2))
"""Pairs over the symbolic shapes, the shapes with runs, and three concrete shapes to meet them."""

FEW: tuple[tuple[int | str, ...], ...] = (
    ("n",), ("n+1",), ("2*n",), ("m",), (1, "n"), (3, "n"), ("n", 3), ("n", 1), ("n", "n"), ("n", "m"), ("m", "n"),
    ("2*n", "n+1"),
)
"""A few symbolic shapes, for the calls that would be too many over all of them."""

FEW_NAMED = FEW + RUNS[:3] + ((), (3,), (1, 3))
FEW_NAMED_PAIRS = tuple(itertools.product(FEW_NAMED, repeat=2))
"""Pairs over fewer symbolic shapes, for the rules beyond the core ones: 324 pairs."""

FACTS = sr.Facts().at_least("n", 2).at_least("m", 1)
"""Facts that settle some of the symbolic grid's doubts."""

AXES: tuple[object, ...] = (None, 0, 1, -1, 2, 3, -4, (), (0, 1), (0, 0), (-1, 0))
DIMS: tuple[int | str, ...] = (0, 1, 2, 3, "n", "n+1", "2*n", "m")
SLICES = (
    slice(None),
    slice(1, None),
    slice(None, 2),
    slice(None, None, -1),
    slice(None, None, 2),
    slice(1, -1),
    slice(0, 0),
    slice(-2, None),
    slice(3, 1, -1),
    slice(None, None, 3),
)

# Element types and Python numbers for the dtypes functions.
NAMES: tuple[object, ...] = (*dtypes.DTYPES, "float128")
SCALARS: tuple[object, ...] = (bool, int, float, complex, True, 0, -1, 300, 2**63, -(2**63) - 1, 1.5, 1j)
OPERANDS = NAMES + SCALARS


def text(value: object) -> str:
    """A value as a call shows it: Python types by name, so a repr never holds an address."""
    if isinstance(value, type):
        return value.__name__
    if isinstance(value, str):
        return repr(value)
    if isinstance(value, tuple):
        inner = ", ".join(text(v) for v in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if isinstance(value, list):
        return "[" + ", ".join(text(v) for v in value) + "]"
    return repr(value)


def call(name: str, function: Callable[..., object], *args: object, **kwargs: object) -> Call:
    shown = [text(a) for a in args] + [f"{k}={text(v)}" for k, v in kwargs.items()]
    return f"{name}({', '.join(shown)})", lambda: function(*args, **kwargs)


def answer(result: object) -> str:
    """The full answer: the repr, and for an `Unknown` its doubts, partial reading and cases."""
    if isinstance(result, sr.Unknown):
        cases = result.cases
        return f"{result!r} doubts={result.doubts!r} partial={result.partial!r} cases={cases!s}"
    return repr(result)


def run(made: Call) -> tuple[str, str]:
    """The call's text and its full answer, or the exception it raises."""
    label, make = made
    try:
        got = answer(make())
    except (ValueError, TypeError, IndexError, KeyError) as error:
        got = f"raises {type(error).__name__}: {error}"
    return label, got


# --- the groups ---------------------------------------------------------


def each_shape(shapes: Iterable[Any], *with_facts: bool) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Each shape with no keywords, and with the facts where asked."""
    for s in shapes:
        yield s, {}
        if with_facts and with_facts[0]:
            yield s, {"facts": FACTS}


def one_shape(name: str, function: Callable[..., object], shapes: Sequence[Any], arguments: Sequence[tuple[Any, ...]],
              with_facts: bool = False) -> Iterator[Call]:
    for s, extra in each_shape(shapes, with_facts):
        for args in arguments:
            yield call(name, function, s, *args, **extra)


def axes_rules(shapes: Sequence[Any], named: bool) -> Iterator[Call]:
    keep = ((False,), (True,))
    yield from one_shape("reduce", sr.reduce, shapes, [(a, k[0]) for a in AXES for k in keep], named)
    for s in shapes:
        for a in (None, 0, -1, (0, 1)):
            yield call("reduce", sr.reduce, s, a, needs_elements=True)
            yield call("reduce", sr.reduce, s, a, scalar_axis=False)
    names = sr.reduce_shape_names() + ("nope",)
    for s in shapes:
        for n in names:
            for a in (None, 0, -1, (0, 1)):
                yield call("reduce_shape", sr.reduce_shape, n, s, a)
            yield call("reduce_shape", sr.reduce_shape, n, s, None, True)
    yield from one_shape(
        "arg_reduce", sr.arg_reduce, shapes, [(a, k) for a in (None, 0, 1, -1, 3, -4) for k in (False, True)], named
    )
    yield from one_shape("cumulative", sr.cumulative, shapes, [(a,) for a in (None, 0, 1, -1, 3, -4)], named)
    yield from one_shape(
        "expand_dims", sr.expand_dims, shapes, [(a,) for a in (0, 1, -1, 3, 4, -5, (0, 1), (0, 0), (0, -1), ())], named
    )
    moves = [(0, -1), (-1, 0), (0, 3), ((0, 1), (1, 0)), ((0, 1), (0,)), ((0, 0), (1, 2)), ((), ())]
    yield from one_shape("moveaxis", sr.moveaxis, shapes, moves, named)
    yield from one_shape("squeeze", sr.squeeze, shapes, [(a,) for a in (None, 0, 1, -1, 3, (0, 1), (0, 0), ())], named)
    swaps = [(0, 1), (0, -1), (1, 3), (-4, 0), (0, 0)]
    yield from one_shape("swapaxes", sr.swapaxes, shapes, swaps, named)
    perms = [(None,), ((),), ((0,),), ((1, 0),), ((2, 0, 1),), ((0, 0),), ((0, 1, 3),), ((-1, 0),)]
    yield from one_shape("transpose", sr.transpose, shapes, perms, named)


def normalize() -> Iterator[Call]:
    for rank in range(4):
        for a in (0, 1, -1, 2, 3, -3, -4):
            yield call("normalize_axis", sr.normalize_axis, a, rank)
        for a in AXES:
            yield call("normalize_axes", sr.normalize_axes, a, rank)


def core_pairs(pairs: Sequence[tuple[Any, Any]], named: bool) -> Iterator[Call]:
    """The three rules of two shapes that most others build on, with the facts where `named`."""
    extras: list[dict[str, Any]] = [{}, {"facts": FACTS}] if named else [{}]
    for a, b in pairs:
        for extra in extras:
            yield call("broadcast", sr.broadcast, a, b, **extra)
            yield call("matmul", sr.matmul, a, b, **extra)
            yield call("concatenate", sr.concatenate, [a, b], 0, **extra)


def other_pairs(pairs: Sequence[tuple[Any, Any]]) -> Iterator[Call]:
    """The other rules of two shapes, and the core ones with other arguments."""
    for a, b in pairs:
        yield call("broadcast_arrays", sr.broadcast_arrays, a, b)
        yield call("dot", sr.dot, a, b)
        yield call("broadcast_to", sr.broadcast_to, a, b)
        yield call("inner", sr.inner, a, b)
        yield call("outer", sr.outer, a, b)
        for axis in (-1, 0):
            yield call("vecdot", sr.vecdot, a, b, axis)
        for axis in (1, -1, None):
            yield call("concatenate", sr.concatenate, [a, b], axis)
        for axis in (0, 1, -1):
            yield call("stack", sr.stack, [a, b], axis)
        yield call("column_stack", sr.column_stack, [a, b])
        yield call("dstack", sr.dstack, [a, b])
        yield call("hstack", sr.hstack, [a, b])
        yield call("vstack", sr.vstack, [a, b])
        yield call("clip", sr.clip, a, b, None)
        yield call("searchsorted", sr.searchsorted, a, b)
        yield call("where", sr.where, a, b, ())


def small_pair_rules(pairs: Sequence[tuple[Any, Any]]) -> Iterator[Call]:
    for a, b in pairs:
        for axes in (0, 1, 2, ([0], [0]), ([1], [0]), ([-1], [0]), ([0, 1], [0, 1]), ([0], [0, 1])):
            yield call("tensordot", sr.tensordot, a, b, axes)
        yield call("where", sr.where, (), a, b)
        yield call("clip", sr.clip, a, None, b)
        yield call("clip", sr.clip, a, b, b)
        yield call("broadcast", sr.broadcast, a, b, (1,))
        yield call("concatenate", sr.concatenate, [a, b, a], 0)
        yield call("stack", sr.stack, [a, b, a], 0)
        for f in sr.functions.function_names():
            yield call("function_shape", sr.function_shape, f, a, b)
        yield call("function_shape", sr.function_shape, "numpy.take", a, b, settings={"axis": 1})
        yield call("function_shape", sr.function_shape, "numpy.append", a, b, settings={"axis": 1})


def single_rules(shapes: Sequence[Any], named: bool) -> Iterator[Call]:
    for s, extra in each_shape(shapes, named):
        yield call("broadcast", sr.broadcast, s, **extra)
        yield call("broadcast_arrays", sr.broadcast_arrays, s, **extra)
        yield call("concatenate", sr.concatenate, [s], 0, **extra)
        yield call("stack", sr.stack, [s], 0, **extra)
        yield call("clip", sr.clip, s, None, None, **extra)
        for target in (0, 3, -1, ("n-1",)):
            yield call("broadcast_to", sr.broadcast_to, s, target, **extra)
    yield call("broadcast", sr.broadcast)
    yield call("concatenate", sr.concatenate, [], 0)
    yield call("stack", sr.stack, [], 0)


RESHAPES: tuple[object, ...] = (
    *(-1, 0, 6, (), (-1,), (1,), (0,), (2, -1), (-1, -1), (3, 4)),
    *((2, 2, -1), (-1, 0), (1, -1, 1), ("n", -1), ("n", 2, -1), ("2*n",), (-2,)),
    # A size that may be negative, read as -1 where it is (#147).
    *(("n-1",), ("n-1", 2), (0, "n-1")),
)


def reshaping_rules(shapes: Sequence[Any], named: bool) -> Iterator[Call]:
    yield from one_shape("reshape", sr.reshape, shapes, [(r,) for r in RESHAPES], named)
    for s, extra in each_shape(shapes, named):
        for n in (0, 1, 2, -1):
            for axis in (-1, 0, 3):
                yield call("diff", sr.diff, s, n, axis, **extra)
        yield call("diff", sr.diff, s, 1, -1, (1,), None, **extra)
        yield call("diff", sr.diff, s, 1, 0, None, (2, 3), **extra)
        yield call("diff", sr.diff, s, 1, -1, (), (), **extra)
        for new in (None, (2, 3), 3, (), "n"):
            yield call("like", sr.like, s, new, **extra)
        widths = (0, 1, (1, 2), ((1, 2),), ((1, 2), (0, 0)), ((0, 1), (1, 0), (2, 2)), -1, ((1, 2, 3),))
        widths += ("k", ((0, "k"),))
        for width in widths:
            yield call("pad", sr.pad, s, width, **extra)
        for mode in ("reflect", "wrap", "edge", "symmetric", "maximum", "nope"):
            yield call("pad", sr.pad, s, 1, mode, **extra)
        for reps in (0, 2, -1, (1, 2), (1, 2, 3), (), "k", ("k", 2)):
            yield call("tile", sr.tile, s, reps, **extra)
            for axis in (None, 0, -1, 3):
                yield call("repeat", sr.repeat, s, reps, axis, **extra)
        for kth in (0, 2, -1, -3, (0, 2), [], True, 1.5):
            for axis in (-1, 0, None, 3):
                yield call("partition", sr.partition, s, kth, axis, **extra)
                yield call("argpartition", sr.argpartition, s, kth, axis, **extra)


def keys(rank_hint: int) -> list[object]:
    """Index keys: integers, slices, None, Ellipsis, masks and integer arrays."""
    found: list[object] = [0, 1, -1, 3, -4, None, Ellipsis, True, False, *SLICES[:9]]
    found += [(0, 0), (0, ..., 0), (..., 0), (None, ...), (slice(1, 3), ..., None), (..., ...), (0, 0, 0, 0)]
    found += [(slice(None), None, 0), (None, None, None, 1)]
    found += [slice(None, None, 0), (1, slice(None, None, 0)), (sr.IntArray((2,)), slice(None, None, 0))]
    found += [sr.Mask((2,), "k"), sr.Mask((2, 3), "k"), sr.Mask((), "k"), sr.Mask((3,), 2), (0, sr.Mask((3,), "k"))]
    found += [sr.IntArray((2,)), sr.IntArray((0,)), sr.IntArray((2, 3)), (sr.IntArray((2,)), sr.IntArray((3, 1)))]
    found += [(sr.IntArray((2,)), slice(None), sr.IntArray((2,))), (slice(None), sr.IntArray((4,)))]
    found += [[0, 1], [[0], [1]], [True, False], (0, [1, 2]), 1.5, "a"]
    return found


def indexing_rules(shapes: Sequence[Any], named: bool) -> Iterator[Call]:
    yield from one_shape("index", sr.index, shapes, [(k,) for k in keys(0)], named)
    for d in DIMS:
        for s in SLICES:
            yield call("slice_length", sr.slice_length, d, s)
    for s in shapes:
        if any(isinstance(d, str) and d.startswith("*") for d in s):
            continue
        for length in ("k", 0, 1):
            try:
                mask = sr.Mask(s, length)
            except ValueError:
                continue
            for f in (sr.argwhere, sr.flatnonzero, sr.nonzero):
                yield call(f.__name__, f, mask)


def layouts(shapes: Sequence[Any]) -> list[sr.Layout]:
    found: list[sr.Layout] = []
    for s in shapes:
        found += [layout.c_order(s), layout.f_order(s)]
        rank = len(s)
        if rank:
            found.append(sr.Layout(s, (0,) * rank))
            found.append(sr.Layout(s, tuple(-1 if i == rank - 1 else 7 for i in range(rank)), 20))
            found.append(sr.Layout(s, tuple(1 for _ in range(rank))))
    unique = {repr(lay): lay for lay in found}
    return list(unique.values())


LAYOUT_KEYS = (0, -1, slice(None, None, -1), slice(1, None), (Ellipsis, 0), None, (slice(None), slice(None, None, 2)))


def layout_rules(shapes: Sequence[Any]) -> Iterator[Call]:
    plain = [s for s in shapes if not any(isinstance(d, str) and d.startswith("*") for d in s)]
    every = layouts(plain)
    for lay in every:
        yield call("layout.c_contiguous", layout.c_contiguous, lay)
        yield call("layout.f_contiguous", layout.f_contiguous, lay)
        yield call("layout.ravel", layout.ravel, lay)
        for r in RESHAPES[:10]:
            yield call("layout.reshape", layout.reshape, lay, r)
        for a in (0, -1, 3, (0, 1)):
            yield call("layout.expand_dims", layout.expand_dims, lay, a)
        for a in (None, 0, -1, (0, 1)):
            yield call("layout.squeeze", layout.squeeze, lay, a)
        for src, dst in ((0, -1), (-1, 0), (0, 3)):
            yield call("layout.moveaxis", layout.moveaxis, lay, src, dst)
        for a1, a2 in ((0, 1), (0, -1), (0, 3)):
            yield call("layout.swapaxes", layout.swapaxes, lay, a1, a2)
        for p in (None, (1, 0), (2, 0, 1), (0, 0)):
            yield call("layout.transpose", layout.transpose, lay, p)
        for k in LAYOUT_KEYS:
            yield call("layout.index", layout.index, lay, k)
    # Pairs of layouts, over the shapes of rank 2 at most.
    small = layouts([s for s in plain if len(s) <= 1] + [s for s in plain if len(s) == 2][:12])
    for a, b in itertools.product(small, repeat=2):
        yield call("layout.overlap", layout.overlap, a, b)
        yield call("layout.in_place", layout.in_place, a, b)


def repair_rules(pairs: Sequence[tuple[Any, Any]]) -> Iterator[Call]:
    for a, b in pairs:
        for rule in ("broadcast", "matmul", "concatenate", "stack"):
            yield call("repairs", sr.repairs, rule, [a, b])
        yield call("repairs", sr.repairs, "broadcast", [a, b], expect=b)
        yield call("repairs", sr.repairs, "concatenate", [a, b], axis=1)
    yield call("repairs", sr.repairs, "nope", [(1,), (2,)])


def chain_rules() -> Iterator[Call]:
    mlp = Chain(
        inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
        steps=[
            Step("matmul", Ref("x"), Ref("w")),
            Step("broadcast", Ref(0), Ref("bias")),
            Step("reduce_shape", "max", Ref(1), axis=-1),
        ],
    )
    yield call("requires", sr.requires, mlp)
    yield call("requires", sr.requires, mlp, facts=sr.Facts().at_least("h", 2))
    yield call("requires", sr.requires, Chain({"x": ("n", "m")}, [Step("squeeze", Ref("x"))]), expect=(3,))
    opened = Chain({"x": ("n", "k")}, [Step("index", Ref("x"), 0), Step("reshape", Ref(0), ("m", -1))])
    yield call("requires", sr.requires, opened)
    view_flat = Chain({"x": ("m", "n")}, [Step("transpose", Ref("x")), Step("reshape", Ref(0), (-1,))])
    yield call("requires", sr.requires, view_flat, no_copy=True)
    yield call("synthesize_adapter", sr.synthesize_adapter, ("B", "T", "H*D"), expect=("B", "H", "T", "D"))
    yield call("synthesize_adapter", sr.synthesize_adapter, ("B", "H", "T", "D"), expect=("B", "T", "H*D"))
    broken_attn = Chain(
        {"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    yield call("repair_graph", sr.repair_graph, broken_attn, expect=("B", "H", "T", "K"))


def dtype_rules() -> Iterator[Call]:
    for a in OPERANDS:
        yield call("dtypes.canonical", dtypes.canonical, a)
        yield call("result_type", sr.result_type, a)
        for b in OPERANDS:
            yield call("result_type", sr.result_type, a, b)
            yield call("can_cast", sr.can_cast, a, b)
    for a, b in itertools.product(dtypes.DTYPES, repeat=2):
        for casting in ("no", "equiv", "same_kind", "unsafe"):
            yield call("can_cast", sr.can_cast, a, b, casting)
    yield call("result_type", sr.result_type)
    for a, b, c in itertools.product(dtypes.DTYPES, repeat=3):
        yield call("result_type", sr.result_type, a, b, c)
    for a, b in itertools.product(dtypes.DTYPES, repeat=2):
        yield call("dtypes.promote", dtypes.promote, a, b)
    for a, b, c in itertools.product(dtypes.DTYPES, repeat=3):
        yield call("dtypes.promote_all", dtypes.promote_all, (a, b, c))
    yield call("dtypes.promote_all", dtypes.promote_all, ())
    for scalar in (bool, int, float, complex):
        for b in dtypes.DTYPES:
            yield call("dtypes.promote_weak", dtypes.promote_weak, scalar, b)
    for kind in "biufc":
        for bits in (8, 16, 32, 64, 128, 12):
            yield call("dtypes.kind_bits_name", dtypes.kind_bits_name, kind, bits)
    for name in dtypes.reduction_names() + ("nope",):
        for a in NAMES:
            yield call("reduce_dtype", sr.reduce_dtype, name, a)
    for name in dtypes.product_names() + ("nope",):
        for a in OPERANDS:
            for b in OPERANDS:
                yield call("product_dtype", sr.product_dtype, name, a, b)


def ufunc_rules(binary: bool) -> Iterator[Call]:
    for name in dtypes.ufunc_names():
        arity = dtypes.ufunc_arity(name)
        assert arity is not None
        if (arity[0] == 2) != binary:
            continue
        yield call("dtypes.ufunc_arity", dtypes.ufunc_arity, name)
        if arity[0] == 1:
            for a in OPERANDS:
                yield call("ufunc_dtypes", sr.ufunc_dtypes, name, a)
                yield call("ufunc_dtype", sr.ufunc_dtype, name, a)
            yield call("ufunc_dtype", sr.ufunc_dtype, name, "int8", "int8")
        else:
            for a in OPERANDS:
                for b in OPERANDS:
                    yield call("ufunc_dtypes", sr.ufunc_dtypes, name, a, b)
                    yield call("ufunc_dtype", sr.ufunc_dtype, name, a, b)
                yield call("dtypes.ufunc_method_dtype", dtypes.ufunc_method_dtype, name, a)
            yield call("ufunc_dtype", sr.ufunc_dtype, name, "int8")
    if not binary:
        yield call("ufunc_dtype", sr.ufunc_dtype, "nope", "int8")
        yield call("dtypes.ufunc_method_dtype", dtypes.ufunc_method_dtype, "sin", "int8")
        yield call("dtypes.ufunc_arity", dtypes.ufunc_arity, "nope")


def found_rules() -> Iterator[Call]:
    for name in functions.function_names() + ("nope",):
        yield call("functions.found_rules", functions.found_rules, name)
    yield call("functions.function_names", functions.function_names)
    yield call("reduce_shape_names", sr.reduce_shape_names)
    yield call("dtypes.ufunc_names", dtypes.ufunc_names)
    yield call("dtypes.reduction_names", dtypes.reduction_names)
    yield call("dtypes.product_names", dtypes.product_names)


def dim_pairs() -> Iterator[Call]:
    for a, b in itertools.product(DIMS, repeat=2):
        for extra in ({}, {"facts": FACTS}):
            yield call("broadcast_pair", sr.broadcast_pair, a, b, **extra)
            yield call("match_pair", sr.match_pair, a, b, **extra)


GROUPS: dict[str, Callable[[], Iterable[Call]]] = {
    "concrete/axes": lambda: axes_rules(CONCRETE, False),
    "concrete/normalize": normalize,
    "concrete/pairs": lambda: core_pairs(PAIRS, False),
    "concrete/other-pairs": lambda: other_pairs(MIXED_PAIRS),
    "concrete/small-pairs": lambda: small_pair_rules(SMALL_PAIRS),
    "concrete/single": lambda: single_rules(CONCRETE, False),
    "concrete/reshaping": lambda: reshaping_rules(CONCRETE, False),
    "concrete/indexing": lambda: indexing_rules(CONCRETE, False),
    "concrete/layout": lambda: layout_rules(CONCRETE),
    "concrete/repairs": lambda: repair_rules(SMALL_PAIRS),
    "dtypes/scalar": dtype_rules,
    "dtypes/unary-ufuncs": lambda: ufunc_rules(False),
    "dtypes/binary-ufuncs": lambda: ufunc_rules(True),
    "functions": found_rules,
    "symbolic/dims": dim_pairs,
    "symbolic/axes": lambda: axes_rules(NAMED, True),
    "symbolic/pairs": lambda: core_pairs(NAMED_PAIRS, True),
    "symbolic/other-pairs": lambda: other_pairs(FEW_NAMED_PAIRS),
    "symbolic/small-pairs": lambda: small_pair_rules(tuple(itertools.product(FEW + ((), (3,)), repeat=2))),
    "symbolic/single": lambda: single_rules(NAMED, True),
    "symbolic/reshaping": lambda: reshaping_rules(NAMED, True),
    "symbolic/indexing": lambda: indexing_rules(NAMED, True),
    "symbolic/layout": lambda: layout_rules(SYMBOLIC),
    "symbolic/repairs": lambda: repair_rules(tuple(itertools.product(FEW + RUNS[:3] + ((3,),), repeat=2))),
    "symbolic/chains": chain_rules,
}
"""The calls, by group. A group is one test, so the groups run in parallel."""


def capture(group: str) -> list[tuple[str, str]]:
    """Every call of a group and its answer, in the group's order."""
    lines = [run(made) for made in GROUPS[group]()]
    labels = [label for label, _ in lines]
    if len(set(labels)) != len(labels):
        twice = sorted({label for label in labels if labels.count(label) > 1})
        raise AssertionError(f"group {group} makes a call twice: {twice[:3]}")
    return lines


def capture_all() -> dict[str, list[tuple[str, str]]]:
    return {group: capture(group) for group in GROUPS}


def encode(groups: dict[str, list[tuple[str, str]]]) -> bytes:
    """The answers of each group, as its distinct answers and the index of each call's answer among them.

    The calls themselves are not stored: the grids make them again, in the
    same order. Storing each distinct answer once makes the file a third
    smaller than gzip alone does.
    """
    stored: dict[str, dict[str, list[Any]]] = {}
    for group, lines in groups.items():
        distinct = sorted({got for _, got in lines})
        where = {got: i for i, got in enumerate(distinct)}
        stored[group] = {"answers": distinct, "calls": [where[got] for _, got in lines]}
    text = json.dumps(stored, indent=0, sort_keys=True, ensure_ascii=True) + "\n"
    return gzip.compress(text.encode(), compresslevel=9, mtime=0)


def load(path: Path = GOLDEN) -> dict[str, list[str]]:
    """The recorded answers of each group, one per call, in the group's order."""
    stored: dict[str, dict[str, list[Any]]] = json.loads(gzip.decompress(path.read_bytes()))
    return {group: [held["answers"][i] for i in held["calls"]] for group, held in stored.items()}


def differences(group: str, held: list[str], got: list[tuple[str, str]], limit: int = 5) -> list[str]:
    """The first calls whose answer is not the recorded one."""
    found: list[str] = []
    if len(held) != len(got):
        found.append(f"{group}: {len(got)} calls, but {len(held)} were recorded: the grid changed")
    for (label, now), was in zip(got, held, strict=False):
        if now != was and len(found) < limit:
            found.append(f"{group}: {label}\n  was: {was}\n  now: {now}")
    return found


def main(argv: Sequence[str]) -> int:
    if argv[:1] == ["--show"]:
        for group in argv[1:] or list(GROUPS):
            for label, got in capture(group):
                print(f"{label} -> {got}")
        return 0
    groups = capture_all()
    count = sum(len(lines) for lines in groups.values())
    if argv[:1] == ["--check"]:
        held = load()
        found = [d for g in sorted(set(groups) | set(held)) for d in differences(g, held.get(g, []), groups.get(g, []))]
        if found:
            print("\n".join(found[:10]))
            print(f"the capture differs; if the change is meant, run `{REGENERATE}`")
            return 1
        print(f"{count:,} calls, as recorded")
        return 0
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    data = encode(groups)
    GOLDEN.write_bytes(data)
    print(f"wrote {count:,} calls in {len(groups)} groups to {GOLDEN.relative_to(ROOT)}: {len(data):,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
