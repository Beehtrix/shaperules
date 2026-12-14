"""The fast path: answers for shapes whose every size is an integer.

With integer sizes a shape rule is never `Unknown`, and most calls are
valid. The functions here build the `Known` answer directly, with no forms
and no per-axis answers, and return None for anything else: a size that is
not a plain `int`, a call NumPy refuses, a negative step in an index under
a library that refuses one, or any index under a library that refuses the
keys the Array API leaves out, the places where libraries differ here. The caller then takes the
general path, which gives the same answer for every input the fast path
answers (the tests hold the two to each other) and builds the refusal with
its message.
"""
from __future__ import annotations

from typing import Any

from . import _slices
from ._context import LIBRARY
from .outcome import Known

# The shapes NumPy refuses are left to the general path, so nothing here
# raises or refuses.


def ints(shape: object) -> bool:
    """Whether a shape is a tuple of non-negative plain integers."""
    if type(shape) is not tuple:
        return False
    for d in shape:
        if type(d) is not int or d < 0:
            return False
    return True


def broadcast(shapes: tuple[Any, ...]) -> Known[tuple[int, ...]] | None:
    """`broadcast` of integer shapes, or None."""
    if len(shapes) == 2:
        out = pair(shapes[0], shapes[1])
        return None if out is None else Known(out)
    for shape in shapes:
        if not ints(shape):
            return None
    rank = max([len(s) for s in shapes], default=0)
    found = [1] * rank
    for shape in shapes:
        offset = rank - len(shape)
        for i, d in enumerate(shape, offset):
            have = found[i]
            if d != have:
                if have == 1:
                    found[i] = d
                elif d != 1:
                    return None
    return Known(tuple(found))


def pair(a: Any, b: Any) -> tuple[int, ...] | None:
    """The broadcast of two integer shapes, or None."""
    if type(a) is not tuple or type(b) is not tuple:
        return None
    if a == b:
        # Both are checked: `(1,) == (True,)` and `(1,) == (1.0,)`.
        return a if ints(a) and ints(b) else None
    if len(a) < len(b):
        a, b = b, a
    lead = len(a) - len(b)
    out = list(a[:lead])
    for d in out:
        if type(d) is not int or d < 0:
            return None
    for x, y in zip(a[lead:], b, strict=True):
        if type(x) is not int or type(y) is not int or x < 0 or y < 0:
            return None
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            return None
    return tuple(out)


def matmul(a: object, b: object) -> Known[tuple[int, ...]] | None:
    """`matmul` of integer shapes, or None."""
    if not ints(a) or not ints(b):
        return None
    left: tuple[int, ...] = a  # type: ignore[assignment]
    right: tuple[int, ...] = b  # type: ignore[assignment]
    if not left or not right:
        return None
    rows = (1,) + left if len(left) == 1 else left
    columns = right + (1,) if len(right) == 1 else right
    if rows[-1] != columns[-2]:
        return None
    if len(rows) == 2 and len(columns) == 2:
        out: tuple[int, ...] = ()
    else:
        found = pair(rows[:-2], columns[:-2])
        if found is None:
            return None
        out = found
    if len(left) > 1:
        out += (rows[-2],)
    if len(right) > 1:
        out += (columns[-1],)
    return Known(out)


def index(shape: object, key: object) -> Known[tuple[int, ...]] | None:
    """`index` of an integer shape by integers, slices of integers, `None` and `...`, or None."""
    if not ints(shape):
        return None
    indexing = LIBRARY.get().indexing
    if indexing.every_axis is not None or indexing.slice_bounds is not None:
        # The Array API refuses a key that leaves axes out or slices past an axis: the general path reads it.
        return None
    sizes: tuple[int, ...] = shape  # type: ignore[assignment]
    items = key if type(key) is tuple else (key,)
    if len(items) > _LONG_KEY:
        # The general path holds a key to the library's most items: NumPy's is 128.
        return None
    found = _index_in_one_pass(sizes, items)
    if found is not _ELLIPSIS:
        return found  # type: ignore[return-value]
    consuming = 0
    ellipsis = False
    for item in items:
        kind = type(item)
        if kind is slice:
            if not (_bound(item.start) and _bound(item.stop) and _bound(item.step)) or item.step == 0:
                return None
            if item.step is not None and item.step < 0 and LIBRARY.get().indexing.negative_step is not None:
                return None
            consuming += 1
        elif kind is int:
            consuming += 1
        elif item is Ellipsis:
            if ellipsis:
                return None
            ellipsis = True
        elif item is not None:
            return None
    if consuming > len(sizes):
        return None
    out: list[int] = []
    axis = 0
    for item in items:
        if item is None:
            out.append(1)
        elif item is Ellipsis:
            skipped = len(sizes) - consuming
            out.extend(sizes[axis:axis + skipped])
            axis += skipped
        elif type(item) is slice:
            out.append(_slices.slice_count(sizes[axis], item))
            axis += 1
        else:
            size = sizes[axis]
            if not -size <= item < size or not -_INT32 <= item < _INT32:
                return None
            axis += 1
    out.extend(sizes[axis:])
    return Known(tuple(out))


_INT32 = 2**31
"""An integer of the key the fast path answers fits `int32`: JAX refuses a Python int past its default integer."""

_LONG_KEY = 64
"""The most items of a key the fast path answers; at most the least `Indexing.max_key` of any library."""


def _bound(value: object) -> bool:
    return value is None or type(value) is int


_ELLIPSIS = object()


def _index_in_one_pass(sizes: tuple[int, ...], items: tuple[Any, ...]) -> Known[tuple[int, ...]] | object | None:
    """`index` with no `...` in the key, where the items take the axes from the first.

    `_ELLIPSIS` when the key holds a `...`, for the two passes it needs.
    """
    out: list[int] = []
    axis = 0
    rank = len(sizes)
    for item in items:
        kind = type(item)
        if kind is slice:
            if axis == rank:
                return None
            start, stop, step = item.start, item.stop, item.step
            if not (start is None or type(start) is int) or not (stop is None or type(stop) is int):
                return None
            size = sizes[axis]
            axis += 1
            if step is None:
                # The common slice, worked out here: `slice.indices` and a
                # range cost more than the rest of the call.
                low = 0 if start is None else (max(start + size, 0) if start < 0 else min(start, size))
                high = size if stop is None else (max(stop + size, 0) if stop < 0 else min(stop, size))
                out.append(high - low if high > low else 0)
            elif type(step) is int and step != 0:
                # The one branch where libraries differ: torch refuses every negative step.
                if step < 0 and LIBRARY.get().indexing.negative_step is not None:
                    return None
                out.append(_slices.slice_count(size, item))
            else:
                return None
        elif kind is int:
            if axis == rank:
                return None
            size = sizes[axis]
            if not -size <= item < size or not -_INT32 <= item < _INT32:
                return None
            axis += 1
        elif item is None:
            out.append(1)
        elif item is Ellipsis:
            return _ELLIPSIS
        else:
            return None
    out.extend(sizes[axis:])
    return Known(tuple(out))
