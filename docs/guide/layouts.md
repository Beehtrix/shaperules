# Layouts

A shape says what an array holds. A layout says where each element lies in memory: a client that plans loops before the arrays exist, or that wants to know whether a call copies, needs that too. The module `shaperules.layout` follows a layout through the calls that make views, with the same three answers as the shape rules.

| Question | Ask |
|---|---|
| Where does each element of a view lie? | [`index`, `transpose`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`](#views) |
| Is the array contiguous? | [`c_contiguous`, `f_contiguous`](#contiguity) |
| Does a reshape give a view or a copy? | [`reshape`, `ravel`](#reshape-a-view-or-a-copy) |
| Do two views share an element? | [`overlap`](#overlap) |
| Can a loop write its result over an operand? | [`in_place`](#loops-in-place) |

Each takes [`facts=`](facts.md), and sizes that are names: the answers hold for arrays that do not exist yet.

```python
>>> import shaperules as sr
>>> from shaperules import layout

```

## A layout

A [`Layout`][shaperules.layout.Layout] is a shape, one stride per axis and an offset. All three count elements, not bytes, and all are sizes, so they can be formulas over names. A stride can be negative, as the stride of an axis reversed is, given as an integer or as text: `-2`, `"-2"` and `"-m-1"` are strides, and what `layout.text` prints reads back. The element at index $(i, j)$ lies in the buffer at

$$\text{offset} + i \cdot \text{strides}_0 + j \cdot \text{strides}_1.$$

[`c_order(shape)`][shaperules.layout.c_order] is the layout of a new array: `np.zeros`, `np.empty`, `np.arange(...).reshape(...)`, and every copy NumPy makes. `f_order` is the Fortran one.

```python
>>> a = layout.c_order(("n", 4))
>>> layout.text(a)
'shape (n, 4), strides (4, 1), offset 0'

```

A layout claims where each element lies, and nothing else. The stride of an axis of length 1 is never used to find an element, and neither is anything about an array with no elements. NumPy gives those values that depend on how the array was made, and they are not part of an answer.

`Layout(...)` and every public function in `shaperules.layout` validate their arguments through the same exact-type gate as the shape rules ([Supported arguments](../reference/arguments.md)): shapes, strides, offsets, axes and index keys require supported types and integer bounds (`[-2**63, 2**63 - 1]` for sizes, strides, offsets and indices; `[-2**31, 2**31 - 1]` for axes), and unsupported forms such as NumPy arrays, `np.uint64`, `np.bool_` or `__index__` objects raise `sr.UnsupportedArgument` (or `TypeError` in `Layout(...)`).

## Views

Basic indexing and the calls that move axes give views: the same buffer, another layout.

| Rule | NumPy |
|---|---|
| `layout.index(a, key)` | `a[key]` for integers, slices, `None` and `...` |
| `layout.transpose(a, axes)` | `np.transpose`, `a.T` |
| `layout.swapaxes(a, i, j)` | `np.swapaxes` |
| `layout.moveaxis(a, source, destination)` | `np.moveaxis` |
| `layout.expand_dims(a, axis)` | `np.expand_dims`, `a[None]` |
| `layout.squeeze(a, axis)` | `np.squeeze` |

```python
>>> layout.text(layout.transpose(a).unwrap())
'shape (4, n), strides (1, 4), offset 0'
>>> layout.text(layout.index(a, (slice(None, None, -1), 2)).unwrap())
'shape (n,), strides (-4,), offset 4*n-2'

```

Each answers as its shape rule does where NumPy raises, and `Unknown` where the shape rule does. A slice can also leave where its first element lies in doubt: `a[-5:]` starts at `n - 5` only when `n` is at least 5.

An array, a mask or a bool in the key makes a copy, which has no layout in the buffer, so `index` raises `TypeError` for it: an array of no axes such as `np.array(1)` is an index array, and `True` is a mask of no axes. When an integer indexes every axis, NumPy gives the element itself, not a view. The answer is then a layout of shape `()` whose offset is where that element lies.

## Contiguity

[`c_contiguous(a)`][shaperules.layout.c_contiguous] and [`f_contiguous(a)`][shaperules.layout.f_contiguous] are `a.flags.c_contiguous` and `a.flags.f_contiguous`. An array with no elements is contiguous, and the axes of length 1 are skipped, as NumPy does. A transposed matrix is not C-contiguous unless one of its sizes is 1:

```python
>>> t = layout.transpose(a).unwrap()
>>> layout.c_contiguous(t)
Unknown(reason='the stride 4 must be 1 or the size n must be 1; the stride 1 must be n or the size 4 must be 1', likely=Known(value=False))
>>> layout.c_contiguous(t, facts=sr.Facts().at_least("n", 2))
Known(value=False)
>>> layout.f_contiguous(t)
Known(value=True)

```

## Reshape: a view or a copy

[`reshape(a, newshape)`][shaperules.layout.reshape] says what `np.reshape` gives, in C order: a view of the same buffer, or a copy in a new one. The answer is a [`Reshaped`][shaperules.layout.Reshaped]: whether it is a view, and its layout. A contiguous array always gives a view:

```python
>>> layout.reshape(a, (2, -1)).unwrap().view
True

```

Otherwise it follows NumPy's procedure. The old and new axes are matched in groups whose sizes multiply to the same number. The old axes of each group must lie as they would in C order, and then the new axes take their strides from them. Every other second row of a `(6, 4)` array can be split, but not flattened:

```python
>>> b = layout.index(layout.c_order((6, 4)), slice(None, None, 2)).unwrap()
>>> layout.text(b)
'shape (3, 4), strides (8, 1), offset 0'
>>> layout.text(layout.reshape(b, (3, 2, 2)).unwrap().layout)
'shape (3, 2, 2), strides (8, 2, 1), offset 0'
>>> layout.reshape(b, (12,)).unwrap().view
False

```

Whether a size is 1 changes which axes NumPy works with, so a name that may be 1 leaves the answer `Unknown`. Its likely reading is the answer when every name is at least 2, and a [fact](facts.md) makes it a proof:

```python
>>> layout.ravel(t).likely.value.view
False
>>> layout.ravel(t, facts=sr.Facts().at_least("n", 2)).unwrap().view
False

```

[`ravel(a)`][shaperules.layout.ravel] is not `reshape(a, -1)`. NumPy's `ravel` keeps the buffer only when the array is C-contiguous, as `c_contiguous` says, and copies every other array, even one that `reshape` flattens into a view: every other element of a vector, a reversed axis, or an axis broadcast with stride 0.

```python
>>> evens = layout.index(layout.c_order((10,)), slice(None, None, 2)).unwrap()
>>> layout.reshape(evens, (-1,)).unwrap().view
True
>>> layout.ravel(evens).unwrap().view
False

```

When `c_contiguous`, `f_contiguous`, `ravel`, `reshape`, `index` or `squeeze` answers `Unknown` because a size may be 0, 1, or past a slice bound, its [`.cases`](answers.md#the-cases) split the sizes into exact branches. Inside `.cases` of `reshape` and `ravel`, a branch that copies is marked `Refused` with kind `reshape-copies` (whereas a proven copy returned directly from the rule is `Known(Reshaped(view=False, ...))`), which lets [`sr.requires(..., no_copy=True)`](requires.md#no-copy) drop copying paths alongside raising ones:

```python
>>> t_mn = layout.transpose(layout.c_order(("m", "n"))).unwrap()
>>> for case in layout.c_contiguous(t_mn).cases.expanded():
...     print(case.when, "->", case.then)
n == 0 or m == 0 or m == 1 or n == 1 -> Known(value=True)
n >= 2 and m >= 2 -> Known(value=False)
>>> print(layout.reshape(t_mn, (-1,)).cases.valid)
n <= 1 or m <= 1

```

## Overlap

[`overlap(a, b)`][shaperules.layout.overlap] says whether two layouts over one buffer share an element: `np.shares_memory`, for arrays that do not exist yet. A client that fuses a write into its target needs `Known(False)` first. NumPy computes `u[1:] = u[:-1] + 1` as if the right side were finished before the write: from zeros it gives `[0, 1, 1, 1, 1, 1]`, where one pass that reads and writes as it goes gives `[0, 1, 2, 3, 4, 5]`.

A layout does not say which buffer it is over, so the caller vouches that the two are over the same one.

| Layouts over a buffer of `n` elements, `n >= 3` | Answer | Why |
|---|---|---|
| `u[::2]`, `u[1::2]` | `Known(False)` | The offsets differ by 1 and both strides are 2 |
| `u[:3]`, `u[3:]` | `Known(False)` | The ranges of offsets are apart |
| `a[0]`, `a[1]` of an `(n + 2, m)` array | `Known(False)` | The same, with `m` in the offsets |
| `u[1:-1]`, `u[:-2]` | `Unknown`, likely `True` | They share nothing while `n < 4` |
| the same with `at_least("n", 4)` | `Known(True)` | The element at offset 1 is in both |
| a layout and itself, with a size that can be 0 | `Unknown`, likely `True` | An empty view shares nothing |

A slice of an axis of size `n` has a layout only once `n` is long enough, so the views below are taken with `n` at least 3:

```python
>>> f = sr.Facts().at_least("n", 3)
>>> u = layout.c_order(("n",))
>>> def view(key):
...     return layout.index(u, key, facts=f).unwrap()
>>> layout.overlap(view(slice(None, None, 2)), view(slice(1, None, 2)), facts=f)
Known(value=False)
>>> layout.overlap(view(slice(None, 3)), view(slice(3, None)), facts=f)
Known(value=False)
>>> rows = layout.c_order(("n + 2", "m"))
>>> layout.overlap(layout.index(rows, 0).unwrap(), layout.index(rows, 1).unwrap())
Known(value=False)

```

Two fast proofs give `Known(False)`: apart offset ranges (`u[:3]` and `u[3:]`), or a stride divisor separating the first offsets (`u[::2]` and `u[1::2]`, or columns `a[:, 0]` and `a[:, 1]` with stride `m`). Beyond those, a bounded linear Diophantine solver (extended Euclidean algorithm with parameter interval intersection, contiguous axis coalescing, and modular block decomposition along a shared stride unit) proves disjointness and non-first collisions for 1D and symbolic-stride views such as `Layout((2,), (2,), 0)` against `Layout((2,), (3,), 1)`, `u[1::2]` against `u[::3]`, `a[::2]` against `a[1::2]`, and `a[:, ::2]` against `a[:, 1::2]`. Remaining integer-stride layouts with at most 8 total active axes fall back to a gated Z3 QF_LIA check.

`Known(True)` needs a proven element in both, either from the first element of one layout, from the 1D Diophantine solver, from block decomposition, or from a minimal-index witness verified universally with Z3. Anything else is `Unknown`, and the reason says which element would settle it:

```python
>>> inner, left = view(slice(1, -1)), view(slice(None, -2))
>>> layout.overlap(inner, left, facts=f)
Unknown(reason='the layouts are not proven apart; the element at offset 1 is in both if n-2 is at least 2', likely=Known(value=True))
>>> layout.overlap(inner, left, facts=sr.Facts().at_least("n", 4))
Known(value=True)
>>> layout.overlap(u, u)
Unknown(reason='the layouts are not proven apart; the element at offset 0 is in both if n is at least 1', likely=Known(value=True))

```

The likely reading of an `Unknown` here is always `True`. It is the safe one for a client deciding whether to copy, not a claim that the views meet: pairs the proofs miss are `Unknown` too, however large the sizes. [Layouts: design](../internals/layouts.md#what-the-proofs-miss) lists what remains outside the solver.

## Loops in place

When a target and an operand do overlap, a client may still fuse the write, if the loop never reads an element after writing it. [`in_place(target, operand)`][shaperules.layout.in_place] answers that for a loop in C order over the target: one step per element of the target, each reading the operand's element and then writing the target's. That loop gives NumPy's result unless some step reads what an earlier step wrote. It is the dependence test of a loop compiler. A target that holds an element twice, as `as_strided` can make, also breaks it when the two steps that write the element read two different ones: NumPy's assignment walks such a target in the order of its addresses, so the write it leaves need not be the loop's.

| Over a buffer `u` of `n` elements, `n >= 3` | Answer | Why |
|---|---|---|
| `u[:-1] = u[1:] + 1` | `Known(True)` | Each step reads the element after the one it writes |
| `u[1:] = u[:-1] + 1` | `Known(False)` | Each step reads what the step before it wrote |
| the same with `n` only at least 2 | `Unknown`, likely `False` | With `n = 2` there is one step |
| `u[:] = u + 1` | `Known(True)` | Each step reads the element it writes |
| `u[1:] = u[0]` | `Known(True)` | The element read is never written |
| `u[:] = u[0]` | `Known(False)` | The second step reads what the first wrote |
| `u[:] = u[::-1]` | `Known(False)` | The last step reads what the first wrote |

```python
>>> head, tail = view(slice(None, -1)), view(slice(1, None))
>>> layout.in_place(head, tail, facts=f)
Known(value=True)
>>> layout.in_place(tail, head, facts=f)
Known(value=False)
>>> layout.in_place(tail, layout.index(u, 0, facts=f).unwrap(), facts=f)
Known(value=True)
>>> layout.in_place(u, view(slice(None, None, -1)), facts=f)
Known(value=False)

```

The operand is broadcast to the target's shape as an assignment broadcasts its right side, so `u[0]` above is read at every step. An operand that never broadcasts is `Refused`, as NumPy's assignment raises:

```python
>>> layout.in_place(tail, u, facts=f).refusal.kind
'broadcast-to'

```

`Known(True)` has these proofs. The loop has at most one step. The two share no element, as `overlap` proves, and the target holds each element once, or two steps that write one element read one element. Each step reads the element it writes. The target's elements rise in the buffer in C order, and each step reads at or past the element it writes, as for `u[:-1] = u[1:]`; or they fall, and it reads at or before. Or the operand's strides are the target's, and the first axis on which a step and the step that writes what it reads differ says the reader comes first; that covers views whose axes run in opposite directions, such as rows reversed and columns not.

`Known(False)` needs a step named that reads what an earlier step wrote, or two steps named that write one element from two, for every assignment. When the fast checks leave `in_place` undecided, it reuses the same Diophantine solver (with `i < j`), exact 2D GCD target injectivity/self-collision, block decomposition (solving cases like `a[::-1] = a[0]`), and a gated Z3 QF_LIA check for integer-stride layouts of active rank at most 4. Anything else is `Unknown`, and the reason names the pair of steps that would settle it:

```python
>>> two = sr.Facts().at_least("n", 2)
>>> short_head = layout.index(u, slice(None, -1), facts=two).unwrap()
>>> short_tail = layout.index(u, slice(1, None), facts=two).unwrap()
>>> layout.in_place(short_tail, short_head, facts=two)
Unknown(reason='the loop in place is not proven safe; the step at 1 reads the element the step at 0 wrote if n-1 is at least 2', likely=Known(value=False))

```

The likely reading of an `Unknown` here is always `False`, the safe one for a client deciding whether to fuse: it copies the operand, or keeps the two loops apart. [Layouts: design](../internals/layouts.md#loops-in-place) lists the pairs the proofs miss.

A client with several operands asks about each. The loop order is C order over the target; other orders are not covered yet.

## Not yet covered

Loops in an order other than C order over the target, the layout of an element-wise result (`order="K"`), reshaping in Fortran order, and strides in bytes are not covered yet. A shape with a [run of axes](runs.md) has no layout: `c_order` and `f_order` raise `dims.RunNotModelled` for one. [Layouts: design](../internals/layouts.md) says how they would fit.

## Next

- [Facts about names](facts.md): the bounds that turn an `Unknown` here into a proof.
- [Writing a client](clients.md): a lazy array layer, the kind of client that asks whether a write can be fused.
- [API reference](../reference/api.md#layouts): each function of `shaperules.layout`.
