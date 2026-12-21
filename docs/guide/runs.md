# Runs of axes

Most library code is written for any number of leading axes: a batch of matrices, a stack of images, `p[..., k]`. A shape says so with a run of axes. `("*B", "n", 3)` is some axes, then `n`, then 3, and a rule's answer for it holds for every number of leading axes:

```python
>>> import shaperules as sr
>>> sr.fmt_shape(sr.matmul(("*B", "n", 64), (64, 10)).unwrap())
'(*B, n, 10)'

```

!!! note "Runs are a trial"

    These rules take runs: `broadcast`, `broadcast_to`, `broadcast_arrays`, `where`, `clip`, `matmul`, `dot`, `inner`, `outer`, `vecdot`, `tensordot`, the reductions `reduce`, `reduce_shape` and `arg_reduce`, `index` with `...`, the axis movers `swapaxes`, `moveaxis` and `expand_dims`, `stack` and `concatenate`. Every other rule answers `Unknown` for now, and says so. The design and what comes next are in [Runs of axes: design](../internals/runs.md).

## Writing a run

`B` names a tuple of sizes of any length, zero included. Like a size name, it stands for the same tuple wherever it appears. Two shapes that hold `*B` have the same leading axes.

A run is written `"*B"` in a shape, or as `sr.Run("B")`. Shapes written as text take the same spelling, and `fmt_shape` prints it:

```python
>>> s = sr.as_shape("*B, n, 3")
>>> s[0]
Run('B')
>>> sr.fmt_shape(s)
'(*B, n, 3)'
>>> sr.as_shape((sr.Run("B"), "n", 3)) == s
True

```

A shape holds at most one run. With two, nothing after the first has a fixed place, and PEP 646 allows one for the same reason:

```python
>>> sr.as_shape("*A, *B")
Traceback (most recent call last):
...
ValueError: a shape holds at most one run of axes: (*A, *B)

```

`ANY_RUN`, written `"*?"`, is a run nothing is known about: the `ANY` of runs, as a type checker holds `tuple[Any, ...]`. Each one may be any tuple, so two of them are never taken for the same axes.

```python
>>> sr.fmt_shape(sr.broadcast(("*?", 3), (3,)).unwrap())
'(*?, 3)'
>>> isinstance(sr.broadcast(("*?", 3), ("*?", 3)), sr.Unknown)
True

```

## Which axes are settled

An axis is settled when it falls in the sizes written before the run, counted from the front, or in those after it, counted from the back. In `(m, *B, n)` axis 0 is `m` and axis -1 is `n` for every length of `B`. Axis 1 and axis -2 are not: each is a size of `B`, or the other written size when `B` is empty.

A rule that needs only settled axes answers as it does without a run. One that needs an axis that is not settled answers `Unknown`, and says which:

```python
>>> sr.reduce(("*B", "n"), axis=-1)
Known(value=(Run('B'),))
>>> sr.reduce(("*B", "n"), axis=0).reason
"reduce: axis 0 of (*B, n) falls in its run, or moves with the run's length"

```

## The rules that take runs

### broadcast

Shapes align at their last axis, so the sizes after a run line up with the other shapes' last sizes. One run lines up with itself when every shape that holds it has as many sizes after it. A shape with no run is stretched along it, and so is a shape whose extra leading axes are all 1:

```python
>>> sr.fmt_shape(sr.broadcast(("*B", "n"), ("*B", 1)).unwrap())
'(*B, n)'
>>> sr.fmt_shape(sr.broadcast(("*B", "n"), ("n",)).unwrap())
'(*B, n)'

```

Where a run meets a size, another run, or itself at other axes, the rank of the result is not known and the answer is `Unknown`. Its doubt names the first axis, from the back, where the sizes may not agree:

```python
>>> answer = sr.broadcast(("*B",), ("*B", "k"))
>>> [d.axis for d in answer.doubts]
[-1]
>>> sr.broadcast(("*B", "n"), ("*C", "n")).reason
'shapes (*B, n) (*C, n): the runs are not one, so the rank of the result is not known; at axis -2, a size of *B and a size of *C must be equal or 1'

```

The sizes before a run line up only when the shapes hold the same run with as many sizes after it. Then they are compared as any sizes are:

```python
>>> sr.broadcast((2, "*B", "n"), (3, "*B", "n")).refusal.message
'shapes (2, *B, n) (3, *B, n) do not broadcast: they disagree before the run *B'

```

### matmul

An operand whose last two axes come after its run is a stack of matrices for every length of the run. The leading axes broadcast as `broadcast` does:

```python
>>> sr.fmt_shape(sr.matmul(("*B", "n", "k"), ("*B", "k", "m")).unwrap())
'(*B, n, m)'
>>> sr.fmt_shape(sr.matmul(("*B", "n", "k"), ("k",)).unwrap())
'(*B, n)'
>>> sr.fmt_shape(sr.matmul(("*B", "k"), ("k",)).unwrap())
'(*B,)'
>>> sr.fmt_shape(sr.matmul(("*B", "k"), ("k", "m")).unwrap())
'(*B, m)'

```

A left operand with one axis after its run paired with a 1D or 2D right operand without a run has the same result shape at every length of `B`, empty included, so both are proven directly. NumPy checks that each operand has an axis, and then the sizes multiplied, before it reads the leading axes, so an operand with no axes, or a last axis of `a` and a last-but-one of `b` that are settled around the runs and never equal, is refused at every length:

```python
>>> sr.matmul(("*B", 3), ()).refusal.kind
'matmul-scalar'
>>> sr.matmul(("*B", 1), (2,)).refusal.kind
'matmul-core'

```

### dot, inner, vecdot and tensordot

Each is answered where the sizes it sums are settled: after the run, before it, or in an operand with none. Then they are summed at every length of the run, and refused if they never fit:

```python
>>> sr.dot(("*B", 3), (4, 5)).refusal.kind
'dot-core'
>>> sr.fmt_shape(sr.dot(("*B", 3), (3, 5)).unwrap())
'(*B, 5)'
>>> sr.fmt_shape(sr.vecdot(("*B", 3), (3,)).unwrap())
'(*B,)'
>>> sr.fmt_shape(sr.tensordot(("*B", 3), (3, 4), 1).unwrap())
'(*B, 4)'

```

`dot` sums the last-but-one axis of `b`, which must then come after its run, as two axes after it settle. An axis summed that could fall in the run, or be out of range while the run is short, gives `Unknown`, unless the other axis of the same pair is out of range at every length: `tensordot(("*B",), (), 1)` is refused, `IndexError` whatever the run. `dot`, `inner` and `tensordot` keep the other axes of both operands, so with a run in each the result would hold two runs. It is `Unknown`, once the summed sizes fit. `vecdot` broadcasts the other axes, runs included, as `broadcast` does:

```python
>>> sr.dot(("*B", 3), ("*B", 3, 5)).reason
'dot: the result would hold the runs of both (*B, 3) and (*B, 3, 5), and a shape holds one at most'
>>> sr.fmt_shape(sr.vecdot(("*B", "n", 3), ("*B", 1, 3)).unwrap())
'(*B, n)'

```

### broadcast_to

The sizes after a run are counted from the back, so the array's meet the target's as they do without one, and a size that never stretches there is refused at every length of the run. A size of the array that reaches the target's run fits it only as a 1, and the array's own run fits the target when the target holds the same run with as many axes after it:

```python
>>> sr.broadcast_to((4,), ("*Ts", 3)).refusal.kind
'broadcast-to'
>>> sr.fmt_shape(sr.broadcast_to((3,), ("*Ts", 3)).unwrap())
'(*Ts, 3)'
>>> sr.fmt_shape(sr.broadcast_to(("*B", 1), ("k", "*B", 3)).unwrap())
'(k, *B, 3)'
>>> [(d.axis, sr.fmt(d.sizes[0]), sr.fmt(d.sizes[1])) for d in sr.broadcast_to((2, 3), ("*Ts", 3)).doubts]
[(-2, '2', '*Ts')]

```

Elsewhere, such as a run of the array that must stretch to sizes of the target, the answer is `Unknown`, most likely the target.

### outer

`outer` flattens both operands. The number of elements of a shape with a run is a product over the run's sizes, which is no size, so the answer is `Unknown` with the rank: `outer(("*Ts", 3), (4,))` is most likely `(?, 4)`. A size of 0 beside the run makes it `Known`, as `(0, 4)`.

### The reductions

`reduce`, `reduce_shape` and `arg_reduce` take settled axes, and `axis=None`, which leaves no axes. With `keepdims=True` the run is kept as it is when its own axes are not reduced:

```python
>>> sr.fmt_shape(sr.reduce(("*B", "n"), axis=-1, keepdims=True).unwrap())
'(*B, 1)'
>>> sr.reduce_shape("sum", ("*B", "n"))
Known(value=())

```

### index

Items before `...` take the axes before the run, and items after it take the axes after the run, counted from the back. `None` adds an axis either side:

```python
>>> sr.index(("*B", "n + 1"), (..., 0))
Known(value=(Run('B'),))
>>> sr.fmt_shape(sr.index(("*B",), (..., None)).unwrap())
'(*B, 1)'
>>> isinstance(sr.index(("*B", "n"), 0), sr.Unknown)
True

```

Index arrays and masks take axes the same way, before the run or after it, and their result goes where it would without the run: in their place when they stand together, in front when anything separates them, `...` included:

```python
>>> sr.fmt_shape(sr.index((7, "*B"), sr.IntArray(("k",))).unwrap())
'(k, *B)'
>>> sr.fmt_shape(sr.index(("*B", 5, 5), (..., sr.IntArray((3,)), [0, 1, 2])).unwrap())
'(*B, 3)'
>>> isinstance(sr.index(("*B", 5, 5), (sr.IntArray((3,)), [0, 1, 2])), sr.Unknown)
True

```

The last key has no `...`, so it takes its axes from the front of `(*B, 5, 5)`, which are in the run when the run is long enough: the answer depends on the run's length.

### The axis movers

`swapaxes`, `moveaxis` and `expand_dims` take settled axes, and put new or moved axes at settled places of the result. `transpose` reverses or reorders the run itself, which has no spelling, so it answers `Unknown`. It still refuses too few axes for the sizes written:

```python
>>> sr.fmt_shape(sr.moveaxis(("*B", "n"), -1, 0).unwrap())
'(n, *B)'
>>> sr.fmt_shape(sr.swapaxes(("*B", "n", "k"), -1, -2).unwrap())
'(*B, k, n)'
>>> sr.fmt_shape(sr.expand_dims(("*B", "n"), -1).unwrap())
'(*B, n, 1)'
>>> isinstance(sr.transpose(("*B", "n")), sr.Unknown)
True

```

### stack and concatenate

`stack` and `concatenate` take shapes that hold one run at the same place, with as many sizes after it, and a settled axis:

```python
>>> joined = [("*B", "n"), ("*B", "n")]
>>> sr.fmt_shape(sr.stack(joined, axis=0).unwrap())
'(2, *B, n)'
>>> sr.fmt_shape(sr.stack(joined, axis=-1).unwrap())
'(*B, n, 2)'
>>> sr.fmt_shape(sr.concatenate([("*B", "n"), ("*B", "m")], axis=-1).unwrap())
'(*B, m+n)'

```

Shapes that hold the same run with a different number of other axes differ in rank whatever the run holds, so NumPy raises for every length of it, and the rules refuse as they do for known ranks:

```python
>>> sr.concatenate([("*B", "k"), ("*B",)], axis=-1).refusal.kind
'join-rank'
>>> sr.stack([("*B", "k"), ("*B",)], axis=-1).refusal.kind
'stack-mismatch'

```

NumPy reads the first array's axes before it compares the ranks, so where the first array has no axes while its run is empty, or the axis is out of range for it while its run is short, NumPy raises another error there, and the answer is `Unknown`, most likely the refusal of the ranks: `concatenate([("*B", 3), ("*B", 3, 1)], axis=1)` is out of range at an empty run. The axis movers and `broadcast_to` answer the same way where the run's length decides which of two refusals is raised: `expand_dims(("*B", 3), (0, 0, 9))` is out of range for a run of up to 5 axes and names axis 0 twice beyond it, and `broadcast_to(("*B", 0, 5), (1, 1))` has more axes than the target at every run that is not empty and a size that never stretches at an empty one. An axis named twice in `moveaxis`'s `source` is refused for that first, at every length of the run.

## A run can be empty

A run can have no axes, as a name can be 0. So `broadcast(("*B",), (1,))` is `(*B,)` only when `B` has an axis, and `(1,)` when it has none: not a proof, for the same kind of reason `a[0]` is not. The fact `rank_at_least` makes it one:

```python
>>> sr.broadcast(("*B",), (1,)).likely
Known(value=(Run('B'),))
>>> f = sr.Facts().rank_at_least("B", 1)
>>> f
Facts(len(*B) >= 1)
>>> sr.broadcast(("*B",), (1,), facts=f)
Known(value=(Run('B'),))

```

## Rules that do not take runs yet

Every other rule answers `Unknown` for a shape with a run, and says so: `transpose`, which would reorder the run, `reshape`, `squeeze`, `cumulative`, `hstack`, `vstack`, `dstack`, `column_stack`, `like`, `pad`, `diff`, `tile`, `repeat`, `searchsorted`, `partition` and `argpartition`. None gives a wrong answer for one:

```python
>>> sr.reshape(("*B", "n"), (-1,)).reason
'reshape does not take a run of axes yet: (*B, n)'

```

`Layout`, `c_order`, `f_order`, `IntArray` and `Mask` raise `dims.RunNotModelled`, a `ValueError`, for a shape with a run.

## For a client

A shape in a `Known` answer holds a `Run` only when one was passed in. A client that passes runs and walks a shape checks each entry with `isinstance(d, sr.Run)` before it takes it for a size. `dims.ranked(shape)` reads a shape that must have none and raises `RunNotModelled` otherwise. `dims.run_at` and `dims.run_names` say where a shape's run is and what it is called.

To check an answer against a real array, give each run its sizes:

```python
>>> sr.substitute_shape(sr.as_shape("*B, n"), {"n": 4}, runs={"B": (2, 3)})
(2, 3, 4)
>>> f.holds({}, runs={"B": ()})
False

```

## Next

- [Repairs](repairs.md#the-forgotten-npnewaxis): the axis forgotten beside a run, found as an edit.
- [Facts about names](facts.md): `rank_at_least`, with the other facts.
- [Runs of axes: design](../internals/runs.md): how a rule reads a run, and what comes after the trial.
