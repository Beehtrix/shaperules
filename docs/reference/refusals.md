# Refusals

A `Refused` answer carries a `Refusal`. `kind` is a stable identifier of the check that failed, `message` is the reason in words, and `raises` is the name of the exception the library raises for the call, NumPy's unless the rules answer for another library ([Under torch and JAX](#under-torch-and-jax)). A refusal about one axis also carries `axis`, and one about sizes that never fit carries them as `sizes` ([Reading a refusal](#reading-a-refusal)).

This page lists every `kind` shaperules can return. A kind is safe to branch on. A message is written by shaperules, is not NumPy's message, and may be reworded between versions.

An argument of a form that [Supported arguments](arguments.md) does not list is turned away before any of these checks: the rule raises `sr.UnsupportedArgument`, a `TypeError`, and returns no `Refused`.

When a call violates a single rule, `shaperules` returns `Refused` with that rule's `kind` and the library's exception class in `raises`. When a call violates two or more rules at once, `shaperules` returns `Refused` for one of them without promising which fault the library checks first (or which of their exception classes wins).

`measured`, keyword-only, is True where `raises` was read from a cell of the library's measured tables rather than given by the rule; it is left out of the repr and of equality.

`AxisError` is `numpy.exceptions.AxisError`, a subclass of both `ValueError` and `IndexError`.

The Raises column is NumPy's, apart from `no-promotion` and `int-value`, refusals NumPy never makes, whose column names torch's, JAX's and MLX's classes, the kinds only array-api-strict's profile gives, whose column names array-api-strict's, and the `match-` kinds of [Matching shapes](#matching-shapes), which are shaperules' own.

## Under torch and JAX

Under torch or JAX ([#31](https://github.com/sofeikov/shaperules/issues/31)), `raises` names the class that library raises instead. Neither has `AxisError`, torch raises `RuntimeError` for most of what NumPy calls `ValueError`, and one kind raises different classes in different rules. The rules still refuse with NumPy's names inside, and the answer is relabelled once the rule returns, from a map generated from the measurement of each library and keyed by the rule and the kind: `concatenate`'s `axis-out-of-range` is `IndexError` under torch and `ValueError` under JAX.

Where one rule and kind raised several classes, `raises` names the narrowest class they all derive from, down to `Exception`: torch's `quantile` raises `IndexError` or `RuntimeError` for an axis out of range, so `reduce_shape("quantile", ...)` names `Exception` there, where `reduce_shape("sum", ...)` names `IndexError`. A rule and kind that were never measured name `Exception` too.

The element-type rules that read a library's tables are finer: torch's ufuncs raise `RuntimeError` for some types and `TypeError` for others, so their map holds `AS_MEASURED` for `no-loop`, and `raises` names the class the library raised for these very element types, read from the cell of its generated tables, with `Refusal.measured` set. A refusal for the value of a Python number, `int-overflow`, `negative-power` or `int-value`, is read from a cell the same way: the cell of the library's tables by value. A `no-loop` refusal of those rules not read from a cell names `Exception`.

A refusal stays a refusal whatever the class, since the call still raises.

## Broadcasting and the products

| Kind | Raises | Answered by | Meaning |
|---|---|---|---|
| `broadcast` | `ValueError` | `broadcast`, `broadcast_pair`, `broadcast_arrays`, `where`, `clip` | Along one axis, two sizes are never equal and neither can be 1. |
| `clip-bounds` | `ValueError` | `clip`, under a library whose `clip` needs a bound; NumPy never does | Both bounds are None. |
| `mismatch` | `ValueError` | `match_pair` | Two sizes that must be equal never are. |
| `matmul-scalar` | `ValueError` | `matmul`, `product_dtype` | An operand has no axes. NumPy's matrix product takes no scalars. |
| `matmul-core` | `ValueError` | `matmul` | The last axis of the first operand never equals the last-but-one of the second. |
| `matmul-batch` | `ValueError` | `matmul` | The axes before the last two do not broadcast. |
| `dot-core` | `ValueError` | `dot` | The last axis of the first operand never equals the last-but-one of the second, or the only axis of the second. |
| `dot-vectors` | `ValueError` | `dot`, under a library whose `dot` takes only vectors; NumPy never does | An operand does not have exactly one axis. |
| `inner-core` | `ValueError` | `inner` | The last axes of the two operands are never equal. |
| `outer-vectors` | `ValueError` | `outer`, under a library whose `outer` takes only vectors; NumPy never does | An operand does not have exactly one axis. |
| `tensordot-size` | `ValueError` | `tensordot` | Two sizes summed together are never equal, and, under a library where a size of 1 summed broadcasts, neither is 1; or no value of the names makes every pair summed equal at once, as for `(n, n)` summed against `(2, 3)`. |
| `tensordot-axes` | `ValueError` | `tensordot` | The two lists of axes have different lengths, or an axis is named twice; or, under a library that refuses one, the count is negative. Under a library that takes fewer spellings of `axes`, as torch, JAX and MLX do, one it does not take, such as the pair of two ints `(1, 0)`, which MLX refuses; that refusal names `Exception`, since JAX raises `TypeError` and torch `RuntimeError` for `np.int64(1)`. A sequence of axes that is not a pair is no form the rules support ([Supported arguments](arguments.md)). |
| `vecdot-scalar` | `ValueError` | `vecdot`, `product_dtype` | An operand has no axes. A library whose `vecdot` broadcasts first takes one. Under array-api-strict, whose `vecdot` pads the operands to one rank, both have none, and it raises `IndexError` (`Products.vecdot_pads`). |
| `vecdot-axis` | `ValueError` | `vecdot`, under a library whose `vecdot` takes a negative axis only, as the Array API's does; NumPy never does | The axis is 0 or more: `vecdot((3,), (3,), axis=0)` under array-api-strict. An axis below `-max(1, rank)`, the larger rank of the two operands padded to one rank, is `axis-out-of-range`. |
| `vecdot-core` | `ValueError` | `vecdot` | The two sizes summed over are never equal. Under a library that broadcasts first, only two operands of one axis each are summed so. |
| `vecdot-batch` | `ValueError` | `vecdot` | The other axes do not broadcast; under a library that broadcasts first, the operands do not. |
| `broadcast-to` | `ValueError` | `broadcast_to` | A size of the array is never 1 and never the target's. |
| `broadcast-to-rank` | `ValueError` | `broadcast_to` | The array has more axes than the target. |
| `broadcast-to-negative` | `ValueError` | `broadcast_to` | The target has a negative size, or a size negative whatever its names are. Under a library that keeps the array's size for `-1`, as torch's `expand` does, a `-1` at an axis the array has not, or another negative size. A size that may be negative, such as `n - 1`, answers `Unknown`, unless the call is refused where the size is not negative: `broadcast_to((0, 0), ("n-1",))` is refused for its ranks at every `n`, as `reshape` is for its sizes. |
| `broadcast-no-shape` | `ValueError` | `broadcast`, under a library whose `broadcast_shapes` needs a shape, as MLX's does; NumPy never does | No shape was given: NumPy gives `()`. |
| `broadcast-int-shape` | `RuntimeError` | `broadcast`, under a library whose `broadcast_shapes` needs a shape, as MLX's does; NumPy never does | An integer stands for a shape, a Python int too: MLX's `broadcast_shapes(3, (2, 1))` raises `std::bad_cast`. |

## Axes

| Kind | Raises | Answered by | Meaning |
|---|---|---|---|
| `axis-out-of-range` | `AxisError`; `IndexError` from `tensordot` | `diff`, `repeat`, `partition`, `argpartition`, `reduce`, `reduce_shape`, `arg_reduce`, `cumulative`, `transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`, `concatenate`, `stack`, `vecdot`, `tensordot`, `normalize_axis`, `normalize_axes` | An axis is not in the range the number of axes allows. |
| `axis-repeated` | `ValueError` | `reduce`, `reduce_shape`, `transpose`, `moveaxis`, `squeeze`, `expand_dims`, `normalize_axes` | The same axis is named twice. `squeeze` under MLX brings every axis into range first, so an axis out of range among them is `axis-out-of-range` (`Axes.squeeze_repeated_axis`). |
| `argument-overflow` | `OverflowError` | `tile`, `reshape`, `broadcast_to`, `like`; never under torch, and under JAX only `index` | An integer does not fit the type the library converts it to. Control integers outside `[-2**31, 2**31 - 1]` (for axes, ranks and `diff.n`) or `[-2**63, 2**63 - 1]` (for sizes, counts, widths, `kth` and indices) are turned away at the gate with `sr.UnsupportedArgument` ([Supported arguments](arguments.md)). What remains is a size of `reshape`, `broadcast_to` or `like` written as text past `intp`, a product of `tile` on an empty array past `intp`, or, under JAX, a Python `int` in an index key outside the mode's default integer (`int32`, or `int64` with x64). |
| `axis-not-integer` | `TypeError` | `arg_reduce`, `reduce_shape`, `squeeze`, `expand_dims`, `cumulative`, `swapaxes`, `concatenate`, `stack`, `diff`, `repeat`, `partition`, `argpartition`, `vecdot` | `argmax`, `argmin`, `nanargmax` and `nanargmin` were given a tuple of axes; they take one. `squeeze` was given a list where NumPy takes only a tuple. A function that takes one axis (`cumulative`, `swapaxes`, `concatenate`, `stack`, `diff`, `repeat`, `partition`, `argpartition`, `vecdot`) was given a tuple or a list. Under a library whose `expand_dims` takes one axis (torch), `expand_dims` was given a sequence of axes. Lists of axes in `reduce` and `reduce_shape` under NumPy and JAX, and all arrays, floats, sets and `__index__` objects everywhere, raise `sr.UnsupportedArgument` instead ([Supported arguments](arguments.md)). |
| `reduce-empty` | `ValueError` | `reduce` with `needs_elements=True`, `reduce_shape`, `arg_reduce` | The axes reduced hold no element, and the reduction has no value for an empty input. |
| `average-empty` | `ZeroDivisionError` | `reduce_shape` for `average` | The result has no elements, and `np.average` divides by their number. |
| `quantile-empty` | `IndexError` | `reduce_shape` for `quantile` and `percentile` | The axes reduced hold no element. |
| `reduce-empty-array` | `ValueError` | `reduce_shape`, and `arg_reduce` where every arg reduction needs one, under a library whose reduction needs an element whatever the axes; NumPy never does | The array holds no element: torch's `quantile` refuses an empty tensor over any axis, and MLX's `argmax` and `argmin` an empty array. |
| `keepdims-no-axis` | `TypeError` | `reduce_shape`, under a library whose reduction takes `keepdims` only beside an axis; NumPy never does | `keepdims=True` with no axis, which `torch.max(t, keepdim=True)` refuses. |
| `reduce-empty-kept` | `ValueError` | `reduce_shape`, under a library that refuses it; NumPy never does | Several axes, or none, are reduced and an axis kept has size 0. |
| `transpose-count` | `ValueError` | `transpose` | The number of axes given is not the number of axes of the array. |
| `moveaxis-count` | `ValueError` | `moveaxis` | `source` and `destination` name different numbers of axes. |
| `moveaxis-alike` | `TypeError` | `moveaxis`, under a library whose `moveaxis` takes one axis each or a sequence each; NumPy never does | One of `source` and `destination` is one axis and the other a sequence. |
| `moveaxis-one-axis` | `TypeError` | `moveaxis`, under a library whose `moveaxis` takes one axis each, as MLX's does; NumPy never does | `source` or `destination` is a sequence. |
| `squeeze-size` | `ValueError` | `squeeze` | An axis named for removal has a size that is never 1. |
| `squeeze-no-axis` | `ValueError` | `squeeze`, under a library whose `squeeze` needs its axes named, as the Array API's does; NumPy never does | No axis was given, `axis=None`. It is refused before the shape's sizes are read (`Axes.squeeze_needs_an_axis`). |

NumPy compares the shapes of the arrays of `stack` before it looks at the axis. When the axis is out of range and the shapes are not proven equal, NumPy raises either `ValueError` for the shapes or `AxisError` for the axis, depending on the sizes, and the answer is `Unknown`. Its likely reading is the refusal of the shapes, which NumPy raises wherever the sizes in doubt differ.

`tensordot` raises `IndexError` for an axis out of range, not `AxisError`: it indexes the shape with the axis. Its `axis-out-of-range` carries `IndexError`.

## Reshaping and joining

| Kind | Raises | Answered by | Meaning |
|---|---|---|---|
| `reshape-size` | `ValueError` | `reshape` | The number of elements never matches the shape asked for, or `-1` has no one value. Under a library that reads only `-1` as the size to work out, as torch and JAX do, a negative size other than `-1`. |
| `reshape-two-unknowns` | `ValueError` | `reshape` | More than one size of the new shape is `-1`. |
| `reshape-copies` | `ValueError` | `layout.reshape`, `layout.ravel` (inside `Unknown.cases`) | The reshape or ravel cannot keep the buffer and must copy. Used inside `.cases` so `requires(..., no_copy=True)` drops copying paths; a proven copy returned directly from `layout.reshape` or `layout.ravel` is `Known(Reshaped(view=False, ...))`. |
| `shape-not-a-tuple` | `TypeError` | `tile`, `reshape`, `broadcast_to`, under a library that takes no integer as a shape; NumPy never does | The shape, or the repetitions, are one integer where a sequence is wanted: torch's `torch.tile(t, 3)`. |
| `join-empty` | `ValueError` | `concatenate`, `stack`, the stacks, `diff` | No array was given. |
| `join-scalar` | `ValueError` | `concatenate` | The first array has no axes and so cannot be concatenated; under torch, any array. A later array with no axes under NumPy or JAX has another rank than the first, `join-rank`. |
| `join-rank` | `ValueError` | `concatenate`, the stacks, `diff` | The arrays have different numbers of axes. |
| `join-mismatch` | `ValueError` | `concatenate`, the stacks, `diff` | The arrays differ along an axis that is not the one joined. |
| `stack-mismatch` | `ValueError` | `stack` | The arrays do not all have one shape. |
| `negative-size` | `ValueError` | `like`, `tile`, `repeat` | A size, repetition or count is negative, where NumPy reads it; under a library that refuses one wherever it is written, for an empty array or axis too. |
| `pad-width` | `ValueError` | `pad` | A width is negative, or the widths do not fit the number of axes. `TypeError` where the widths are an unsigned NumPy integer scalar (`np.uint8`–`np.uint32`), which NumPy rejects as not a signed integer type. Under a library that takes only pairs, a sequence of one-element sequences; under one that checks a width only on an axis, a negative width on an array with axes; under one whose constant mode crops, negative widths that cut an axis below 0. Ragged sequences, empty sequences and NumPy arrays raise `sr.UnsupportedArgument`. |
| `pad-mode` | `ValueError` | `pad` | A mode NumPy's `pad` does not have, such as `"foo"`; under torch and JAX such a mode is `Unknown`. Under a library whose `pad` pads every axis only in mode `"constant"`, a mode other than `"constant"`. |
| `pad-empty-axis` | `ValueError` | `pad` | An axis with no element is padded, in a mode other than `"constant"` and `"empty"`. |
| `diff-order` | `ValueError` | `diff` | `n` is negative. NumPy returns the array for an `n` of 0 before it reads the axis. |
| `diff-ends` | `ValueError` | `diff`, under a library that takes `prepend` and `append` only with the array's axes; NumPy never does | `prepend` or `append` has another number of axes than the array, none included. |
| `diff-scalar` | `ValueError` | `diff` | The array has no axes, and `n` is positive; under a library whose `diff` needs an axis, whatever `n` is, a negative `n` included. |
| `repeat-count` | `ValueError` | `repeat` | The number of counts is neither 1 nor the size of the axis. |
| `repeat-one-count` | `TypeError` | `repeat`, under a library whose `repeat` takes one count, as MLX's does; NumPy never does | The counts are a sequence or an array. It is read before the array and the axis. |
| `searchsorted-rank` | `ValueError` | `searchsorted` | The sorted array does not have exactly one axis; under a library that takes a batch of sorted arrays, it has none, or the values have another number of axes. |
| `searchsorted-batch` | `ValueError` | `searchsorted`, under a library that takes a batch of sorted arrays; NumPy never does | An axis before the last of the sorted array is never the size of the values' axis there. |
| `kth-out-of-bounds` | `ValueError` | `partition`, `argpartition` | An index of `kth` is outside the axis, for an array that holds an element. `axis` is the axis as written, None for `axis=None`, and `sizes` is the size of the axis, or of the flattened array, then the index, as written: the first, in the order written, outside the axis at every size the refusal covers. |
| `kth-not-integer` | `TypeError` | `partition`, `argpartition` | `kth` is an empty sequence, which NumPy makes a float array of. |

## Indexing

| Kind | Raises | Answered by | Meaning |
|---|---|---|---|
| `index-out-of-bounds` | `IndexError` | `index` | An integer index is outside its axis for every assignment, an array of positions picks an element of an axis of size 0, or a position of a list or tuple written in the key is outside its axis where the advanced indices pick an element. NumPy 2.1 and 2.2 let a written position out of bounds pass when the result has no elements, so there the answer is `Unknown`, likely this refusal; torch always lets it pass there (`Indexing.written_positions`). MLX takes a negative integer `i` of a tuple key with no index array, on an axis of size `n`, as `i + 2n` where `-2n <= i <= -n - 2`, so `index((2, 3), (-4,))` is `(3,)` under MLX; an axis that may fall in that stretch is `Unknown` (`Indexing.negative_doubled`). For a written list the refusal names the first position out of bounds, in the order written, and `sizes` holds the size of the axis and that position; NumPy reads the positions of each array in turn, in the order the key writes them, so `index((1, 0), ([5, 0], [0]))` names axis 0. `axis` is the axis as the message counts it, and `sizes` is the size of the axis, then the integer as written; for an array of positions, the size alone. |
| `index-too-many` | `IndexError` | `index` | The key names more axes than the array has, or, under NumPy, is a tuple of more than 128 items, twice its most axes, whatever the array (`Indexing.max_key`). |
| `index-arrays` | `IndexError` | `index`, under NumPy; torch and JAX take any number | The key holds more than 64 index arrays, or 64 where the axes the index leaves besides them, its subspace, hold one element between them, as they do on an array with no axes: `index((), (True,) * 64)` (`Indexing.max_index_arrays`). An array of positions or a list counts one, a mask one for each of its axes, a bool one, an integer none; a mask alone in the key with as many axes and elements as the array is one index, and counts none. Where the axes left may hold one element, as `(n,)` does, the answer is `Unknown`. A slice of step 0 is refused first, as NumPy reads the steps before it counts the arrays. |
| `index-ellipsis` | `IndexError` | `index` | The key holds more than one `...`. |
| `index-mask-shape` | `IndexError` | `index` | An axis of a mask is neither 0 nor the size of the axis it covers. |
| `index-broadcast` | `IndexError` | `index` | The arrays, masks and integers of an advanced index do not broadcast together. NumPy checks the masks against their axes and the integers against theirs first, so a mask that does not fit or an integer out of bounds is the refusal. Where the sizes may not broadcast, the likely refusal is this one too. |
| `slice-step-zero` | `ValueError` | `index` | A slice of the key has a step of 0. NumPy reads the masks first, then the integers and the steps in the order written, and the arrays last: an integer out of bounds before the slice is `index-out-of-bounds`, and where it may be, the answer is `Unknown`. A step that is a size, such as `k`, is 0 at one size only: before a refusal it makes the answer `Unknown`, likely that refusal, with this one where `k == 0`. `slice_length` raises `ValueError` for a step of 0 instead, as Python's `slice.indices` does. Under MLX a step of 0, or one that may be 0, is `Unknown`: MLX divides by the step, which gives an empty slice on Apple silicon and ends the process on x86-64 (`Indexing.zero_step_unknown`). |
| `index-negative-step` | `ValueError` | `index`, under a library that refuses a negative step; NumPy never does | A slice of the key has a negative step: torch's tensors take none, and `torch.flip` reverses an axis. |
| `index-boolean` | `ValueError` | `index`, under a library that takes no boolean index, as MLX does; NumPy never does | The key holds a mask, a list of bools or a bool. It is read before every other item of the key. |
| `index-list` | `TypeError` | `index`, under a library that takes no list as a key; NumPy never does | The key is a list. Index with a tuple, or with an array of the list's positions. |
| `index-bool` | `IndexError` | `index`, under a library that takes no Python bool as an index, as the Array API does; NumPy never does | The key holds `True` or `False`. A bool array with no axes, `Mask(())`, is a mask as in NumPy. It is read item by item before the rest of the key, with `index-sequence` (`Indexing.bool_items`). |
| `index-sequence` | `IndexError` | `index`, under a library that indexes by arrays only, as the Array API does; NumPy never does | The key is a list, or holds a list, a tuple or a range. Index with an `IntArray` (`Indexing.sequence_items`). |
| `index-every-axis` | `IndexError` | `index`, under a library that asks for `...` where a key leaves axes out, as the Array API does; NumPy never does | The key holds no `...` and no mask, and names fewer axes than the array has: `index((2, 3), (0,))`; write `(0, ...)`. `None` names no axis. Where a run leaves the number of axes open, the answer is `Unknown` (`Indexing.every_axis`). |
| `index-arrays-beside` | `IndexError` | `index`, under a library that takes index arrays beside integers and `None` only, as the Array API does; NumPy never does | The key holds an index array, one of no axes too, beside a slice, a `...` or a mask (`Indexing.arrays_beside_integers`). |
| `index-mask-alone` | `IndexError` | `index`, under a library that takes a mask only as the whole key, as the Array API does; NumPy never does | A mask stands beside another item of the key. array-api-strict pairs the items but `None` and `...` with the axes in turn and checks a mask only where it meets one, so a mask past the last axis reaches NumPy's own checks (`Indexing.mask_alone`). |
| `index-slice-bounds` | `IndexError` | `index`, under a library that refuses a slice past its axis, as array-api-strict does; NumPy never does | A slice's start or stop is outside `-n` to `n` on its axis of size `n`, where NumPy clips it: `index((3,), slice(None, 5))`. Where the size is a name the bound may pass, the answer is `Unknown`, likely NumPy's (`Indexing.slice_bounds`). |
| `nonzero-scalar` | `ValueError` | `nonzero` | The mask has no axes. |

## Element types

| Kind | Raises | Answered by | Meaning |
|---|---|---|---|
| `no-loop` | `TypeError`; under torch or JAX the class measured for these types (`AS_MEASURED`) | `ufunc_dtype`, `ufunc_dtypes`, `reduce_dtype`, `product_dtype`, `ufunc_method_dtype` | NumPy has no loop of the ufunc, or no definition of the reduction, for these element types. |
| `ufunc-method` | `ValueError` | `ufunc_method_dtype`, under NumPy and JAX, and for a registered ufunc | The ufunc is not of two inputs and one output, so it has no `reduce`, `accumulate` or `reduceat`: `np.divmod.reduce`, `np.negative.reduce` and `jnp.negative.reduce` raise for every array. Under JAX it names `Exception`, since JAX's class was not measured; under torch, which has no ufunc objects, the answer is `Unknown`. |
| `int-overflow` | `OverflowError`, under every library | `ufunc_dtype`, `ufunc_dtypes`, `product_dtype`, and `result_type` under torch or JAX | A Python int given by its value does not fit the type the library casts it to: `np.uint8(1) + 300`. Each library has its own window: torch wraps an int that fits int64 into an integer array's type and refuses one from 2**64, and JAX refuses one outside its default integer, `int32` or `int64` by its mode. |
| `negative-power` | `ValueError`; `RuntimeError` under torch, `TypeError` under JAX | `ufunc_dtype`, `ufunc_dtypes` | An integer to a negative integer power, given by its value. |
| `int-value` | the class measured for the value (`AS_MEASURED`): `RuntimeError` under torch, `ValueError` for a Python int alone | `ufunc_dtype`, `ufunc_dtypes`, `result_type`, under a library that refuses a Python number by its value in some other way; NumPy never does, nor JAX | The library refuses the call for the value of a Python number, and not as one of the kinds above: torch's `power` of an `int8` array to 128, of a `float16` array to the Python float `1e300`, and its sum of a `bool` array and 2**63. |
| `no-promotion` | `RuntimeError` under torch, `ValueError` under JAX and MLX, `TypeError` under array-api-strict | `result_type`, under a library whose promotion refuses some types; NumPy never does | The library promotes no type from these element types: torch refuses `uint16` with `int8`, JAX a `float8` type with `float16`, and array-api-strict an integer with a float. MLX's `result_type` promotes no Python number, alone or beside a type, and takes arrays and element types only. |
| `numbers-alone` | `ValueError` | `result_type`, under a library whose `result_type` needs an array or an element type among its operands, as the Array API's does; NumPy never does | Every operand is a Python number, as itself or as its type: `result_type(1, 2.0)` (`Library.numbers_alone_promoted`). |
| `casting-rule` | `ValueError` | `can_cast`, under NumPy and JAX | The casting rule is not one of NumPy's five, `"no"`, `"equiv"`, `"safe"`, `"same_kind"` and `"unsafe"`. Under JAX it names `Exception`; under torch, whose `can_cast` takes no rule, the answer is `Unknown`. A non-`str` casting argument raises `sr.UnsupportedArgument`. |
| `cast-python-number` | `TypeError` | `can_cast`, under NumPy and JAX | The source or the target is a Python number given as itself, `1`, `1.5` or `True`: NumPy 2's `can_cast` takes none, since its answer used to depend on the value, and nor does JAX's. Under JAX it names `Exception`; under torch the answer is `Unknown`. |

## Limits

Refused only by a `Dialect` made with a limit, `sr.library(name, max_axes=...)` or `max_size=...` ([#126](https://github.com/sofeikov/shaperules/issues/126)). With none, the default, and from the module functions, a result past a library's limits is answered. The limit is checked once the rule returns, on a `Known` shape or size alone; an `Unknown`, its likely reading included, is left as it is. The `repairs` of such a `Dialect` keep only the repairs whose result passes its limits. Under torch and JAX these kinds were not measured, and `raises` names `Exception`.

| Kind | Raises | Answered by | Meaning |
|---|---|---|---|
| `too-many-axes` | `ValueError`; `IndexError` from `index` and `stack`; `RuntimeError` for an operand of `dot`, `inner`, `broadcast` and `broadcast_arrays` | every rule that answers a shape, under `max_axes` | The result has more axes than `max_axes`. A run of axes counts as none, so a shape with one is refused only where its other axes are already too many. A `Known` with a run is answered as if the run were short enough, so where its rank may pass the limit it is not proved: `expand_dims(("*B",) + (1,) * 63, 0)` is `Known` under `max_axes=64`, and NumPy refuses it at every run that is not empty. NumPy's limit is 64. Under NumPy's limits `dot`, `inner`, `broadcast` and `broadcast_arrays` also refuse an operand of more than 32 axes, as `RuntimeError`, which NumPy's `dot`, `inner`, `broadcast_shapes` and `broadcast_arrays` raise; NumPy's limit there is 32 whatever `max_axes` is. |
| `size-too-large` | `ValueError` | every rule that answers a shape or a size, under `max_size` | A size of the result, or the product of its sizes other than 0, is larger than `max_size`: NumPy multiplies the sizes other than 0, so a result with no element is refused too. No size that is a formula is checked by its value at each assignment: it is held by its least value, so `n + 11` is refused under `max_size=10` and `n` is not, and a size that may be 0 counts as 1 in the product, a run of axes as none. NumPy's limit is `2**63 - 1` on a 64-bit platform; an array it allocates is held to its bytes too, the product times the size of one element ([Clients](../guide/clients.md#library-limits)). |

```python
>>> import shaperules as sr
>>> np64 = sr.library("numpy", max_axes=64, max_size=2**63 - 1)
>>> np64.expand_dims((1,) * 64, 0).refusal.kind
'too-many-axes'
>>> np64.index((1,) * 64, None).refusal.raises
'IndexError'
>>> np64.broadcast((2**62,), (2**62, 1)).refusal.kind
'size-too-large'
>>> sr.broadcast((2**62,), (2**62, 1))
Known(value=(4611686018427387904, 4611686018427387904))

```

## Found rules

A rule found by calling the function is evidence and not a proof, so this kind is never the answer itself: it is the `likely` reading of an `Unknown`.

| Kind | Raises | Answered by | Meaning |
|---|---|---|---|
| `found` | the exception the function raised | `function_shape` | The sizes are among those the function raised for when its rule was found: two sizes that must be equal are not, or the sizes fall in a pattern where it raised. |

## Matching shapes

Given by `match_shapes` ([Matching shapes](../guide/matching.md)), which matches symbolic shapes against concrete ones. These refusals are shaperules' own: no library raises them, and `raises` is `ValueError`, the class a runtime checker would raise. Each message starts with the operand's name, and with its axis for a refusal about one axis. `axis` is that axis of the concrete shape, counted from the front, and `sizes` is the size expected and the size found: an integer where the pattern's size is evaluated, the formula with its bound names written as their sizes where it is solved.

| Kind | Raises | Answered by | Meaning |
|---|---|---|---|
| `match-rank` | `ValueError` | `match_shapes` | A shape has another number of axes than its pattern, or, for a pattern with a run of axes, fewer than the pattern's other axes. `axis` is None and `sizes` holds the pattern's number of axes, or its fewest, and the shape's. |
| `match-size` | `ValueError` | `match_shapes` | A size is not the integer of the pattern; or not its formula, evaluated under the names bound; or no sizes of the names left can give it, as `a + b + 2` is never 1; or two axes whose formula is the same once the names bound are written as their sizes have two sizes. |
| `match-name` | `ValueError` | `match_shapes` | A size is not the size its name was bound to: at an earlier axis, in an earlier operand, or by `known`. |
| `match-divisible` | `ValueError` | `match_shapes` | A formula of one name not yet bound, `a*n + c`, is solved, and the size less `c` is not a multiple of `a`: 5 is not `2*c`. |
| `match-negative` | `ValueError` | `match_shapes` | A formula is negative under the names bound, as `n - 1` is at `n = 0`, or one solved for its name gives a negative size, as `n + 1` does for 0. |
| `match-run` | `ValueError` | `match_shapes` | A named run of axes takes other axes than those it was bound to, in an earlier operand or by `known_runs`. `axis` is None and `sizes` holds the two tuples. |
| `match-facts` | `ValueError` | `match_shapes` with `facts` | The bindings break the facts, as `Facts.holds` checks them. `axis` is None and `sizes` is empty. |

```python
>>> import shaperules as sr
>>> pattern = {"x": ("batch", "2*c"), "w": ("c", "out")}
>>> refused = [
...     sr.match_shapes(pattern, {"x": (8,), "w": (3, 16)}),
...     sr.match_shapes({"x": (3, "n")}, {"x": (4, 1)}),
...     sr.match_shapes(pattern, {"x": (8, 4), "w": (3, 16)}),
...     sr.match_shapes(pattern, {"x": (8, 5), "w": (3, 16)}),
...     sr.match_shapes({"x": ("n + 1",)}, {"x": (0,)}),
...     sr.match_shapes({"x": ("*B", "n"), "y": ("*B",)}, {"x": (2, 3), "y": (3,)}),
...     sr.match_shapes({"x": ("n",)}, {"x": (0,)}, facts=sr.Facts().at_least("n", 1)),
... ]
>>> for answer in refused:
...     print(f"{answer.refusal.kind:17}{answer.refusal.raises:12}{answer.refusal.message}")
match-rank       ValueError  x: (8,) has 1 axis, (batch, 2*c) has 2
match-size       ValueError  x axis 0: 4 is not 3
match-name       ValueError  w axis 0: 3 is not c, with c = 2 from x axis 1
match-divisible  ValueError  x axis 1: 5 is not 2*c for any size c: c would be 5/2
match-negative   ValueError  x axis 0: 0 is not n+1 for any size n: n would be -1
match-run        ValueError  y: *B is (3,), not (2,) from x
match-facts      ValueError  n = 0 from x axis 0 breaks Facts(n >= 1)

```

## One example of each

Each call below gets the refusal named on its line. The test suite runs this block, so the list cannot drift from the code without a failure.

```python
>>> import shaperules as sr

>>> refused = [
...     sr.broadcast((3, 4), (5,)),
...     sr.match_pair("n", "n + 1"),
...     sr.matmul((), (3, 4)),
...     sr.matmul((2, 3), (4, 5)),
...     sr.matmul((2, 3, "n"), (4, "n", 5)),
...     sr.reduce((4, 5), axis=2),
...     sr.reduce((4, 5), axis=(0, 0)),
...     sr.arg_reduce((4, 5), axis=(0, 1)),
...     sr.reduce((0, 5), axis=0, needs_elements=True),
...     sr.reduce_shape("average", (0, 5), axis=1),
...     sr.reduce_shape("quantile", (0, 5), axis=0),
...     sr.transpose((4, 5), (0,)),
...     sr.moveaxis((4, 5, 6), (0, 1), 2),
...     sr.squeeze((1, 5), axis=1),
...     sr.reshape((6,), (4,)),
...     sr.reshape((6,), (-1, -1)),
...     sr.concatenate([]),
...     sr.concatenate([(), ()]),
...     sr.concatenate([(3, 4), (3,)]),
...     sr.concatenate([(3, 4), (3, 5)]),
...     sr.stack([(3, 4), (3, 5)]),
...     sr.index((3, 4), 5),
...     sr.index((3, 4), (0, 0, 0)),
...     sr.index((3, 4), (..., ...)),
...     sr.index((3, 4), sr.Mask((3, 5))),
...     sr.index((3, 4), (sr.IntArray((2,)), sr.IntArray((3,)))),
...     sr.index((), (True,) * 64),
...     sr.index((3, 4), slice(None, None, 0)),
...     sr.nonzero(sr.Mask(())),
...     sr.ufunc_dtype("subtract", "bool", "bool"),
...     sr.ufunc_dtype("add", "uint8", 300),
...     sr.ufunc_dtype("power", "int64", -1),
... ]

>>> for answer in refused:
...     print(f"{answer.refusal.kind:22}{answer.refusal.raises}")
broadcast             ValueError
mismatch              ValueError
matmul-scalar         ValueError
matmul-core           ValueError
matmul-batch          ValueError
axis-out-of-range     AxisError
axis-repeated         ValueError
axis-not-integer      TypeError
reduce-empty          ValueError
average-empty         ZeroDivisionError
quantile-empty        IndexError
transpose-count       ValueError
moveaxis-count        ValueError
squeeze-size          ValueError
reshape-size          ValueError
reshape-two-unknowns  ValueError
join-empty            ValueError
join-scalar           ValueError
join-rank             ValueError
join-mismatch         ValueError
stack-mismatch        ValueError
index-out-of-bounds   IndexError
index-too-many        IndexError
index-ellipsis        IndexError
index-mask-shape      IndexError
index-broadcast       IndexError
index-arrays          IndexError
slice-step-zero       ValueError
nonzero-scalar        ValueError
no-loop               TypeError
int-overflow          OverflowError
negative-power        ValueError

>>> sr.function_shape("numpy.convolve", (0,), (5,)).likely.refusal.kind
'found'

```

The case of `stack` described above:

```python
>>> sr.stack([("n", 3), ("n", 3)], axis=5).refusal.raises
'AxisError'
>>> sr.stack([("n", 3), ("m", 3)], axis=5).likely.refusal.kind
'stack-mismatch'

```

## Reading a refusal

```python
>>> answer = sr.squeeze((1, 5), axis=1)
>>> answer.refusal.kind
'squeeze-size'
>>> print(answer.refusal)
squeeze: axis 1 of (1, 5) has size 5, not 1

```

A refusal about one axis also carries that axis, for a caller that writes its own message. What it is depends on the kind:

- For `axis-out-of-range` and `axis-repeated` it is the axis as the caller wrote it.
- For `squeeze-size` it is the index of the axis whose size is not 1.
- For `broadcast`, `join-mismatch` and `stack-mismatch` it is the axis where the sizes disagree, and `sizes` holds the two sizes. Where `concatenate` is refused at every size but the sizes at an earlier axis may differ, it is that earlier axis, which NumPy names wherever they differ: `concatenate([("n", 1, 0), (2, 1, 1)], axis=1)` names axis 0, and its message says that at `n = 2` NumPy names axis 2.
- For `matmul-batch` and `vecdot-batch` it is the axis where the sizes disagree, counted from the end of the leading axes, the ones that broadcast: -1 is the last of them, not the last axis of an operand, which is a core axis. `sizes` holds the two sizes. Under a library whose `vecdot` broadcasts first, `vecdot-batch` counts from the end of the operands. Where the sizes disagree before a run of axes the axis is None.
- For `broadcast-to` it is the axis of the target, counted from its end, and `sizes` holds the array's size there and the target's.
- For `pad-empty-axis` it is the axis with no element, and for `pad-width` under a library whose constant mode crops, the axis cut below 0.
- For `kth-out-of-bounds` it is the axis as written, or None for `axis=None`, and `sizes` holds the size of that axis, or of the flattened array, and the index of `kth` that falls outside it, as written: `(5, -6)` for a kth of -6, which NumPy's message gives as -1. With several out of bounds it is the first in the order written that is out of bounds at every size the refusal covers. With known sizes that is the index NumPy's message names. With a named size NumPy may name an earlier one at some sizes: the cases of `partition(("n",), (1, 3))` refuse `1 <= n <= 3` with kth 3, and NumPy names kth 1 at `n = 1`.
- For `index-mask-shape` it is the axis the mask does not fit, and `sizes` holds the mask's size and the axis's.
- For `match-size`, `match-name`, `match-divisible` and `match-negative` it is the axis of the concrete shape, counted from the front, and `sizes` holds the size expected and the size found ([Matching shapes](#matching-shapes)).
- For `index-out-of-bounds` it is the axis as the message counts it: from the front, or from the back (-1 is the last) for an item after `...` on a shape with a run of axes. `sizes` holds the size of the axis and the integer as written, `(5, -6)` for an index of -6 on an axis of size 5, or the size alone for an array of positions on an axis of size 0, whose values are not known.

For every other kind the axis is `None`.

```python
>>> sr.reduce((4, 5), axis=(0, -3)).refusal.axis
-3
>>> sr.transpose((4, 5), (1, 1)).refusal.axis
1
>>> sr.squeeze((4, 1, 5), axis=-1).refusal.axis
2
>>> refusal = sr.broadcast((2, 3), (4, 1)).refusal
>>> refusal.axis, refusal.sizes
(-2, (2, 4))
>>> refusal = sr.concatenate([(2, 3), (2, 4)]).refusal
>>> refusal.axis, refusal.sizes
(1, (3, 4))
>>> sr.matmul((2, 3), (4, 5)).refusal.sizes
(3, 4)
>>> refusal = sr.matmul((2, 2, 4, 5), (3, 5, 6)).refusal
>>> refusal.kind, refusal.axis, refusal.sizes
('matmul-batch', -1, (2, 3))
>>> refusal = sr.broadcast_to((3,), (1,)).refusal
>>> refusal.axis, refusal.sizes
(-1, (3, 1))
>>> sr.pad((0, 3), 1, mode="edge").refusal.axis
0
>>> refusal = sr.partition((4, 5), (1, 7)).refusal
>>> refusal.axis, refusal.sizes
(-1, (5, 7))
>>> refusal = sr.index((3, 4, 5), (..., 7)).refusal
>>> refusal.axis, refusal.sizes
(2, (5, 7))
>>> refusal = sr.index(("*B", 4), (..., -5)).refusal
>>> refusal.axis, refusal.sizes
(-1, (4, -5))
>>> refusal = sr.index((0, 3), sr.IntArray((2,))).refusal
>>> refusal.axis, refusal.sizes
(0, (0,))
>>> sr.reshape((6,), (4,)).refusal.axis is None
True

```

`unwrap` turns a refusal into a `ShapeRefused` exception that carries it. See [The three answers](../guide/answers.md#unwrap-and-best).
