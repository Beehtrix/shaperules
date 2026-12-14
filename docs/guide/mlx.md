# MLX

The module functions answer for NumPy. `sr.library("mlx")` returns the same rules, under the same names and signatures, answering for MLX: its shapes, its element types and the exceptions it raises. MLX need not be installed. The rules read what was measured of MLX 0.32.5 on its CPU device, and CI holds them against MLX whenever a rule or a table changes.

```python
>>> import shaperules as sr
>>> mlx = sr.library("mlx")
>>> sr.fmt_shape(mlx.matmul((32, "n", 64), (64, 10)).unwrap())
'(32, n, 10)'
>>> mlx
shaperules.library('mlx')

```

Keep one and call it as you call the module. Asking again returns the same object. MLX takes no setting the rules read. It answers for the CPU device, the one MLX was measured on, the one CI's runners have and the one with `float64`; the rules take no `device=`, since no other device was measured.

MLX is lazy: a call gives an array with its shape and element type and computes nothing until the array is evaluated. The measurement never evaluated one, so the rules answer what MLX checks when a call is made; when the measurement was written, every cell of its element types was also asked evaluated, and none changed. An index MLX does not check, below, gives an array whose values are undefined.

This page covers how NumPy's names map to MLX, which rules answer for it, where its answers differ from NumPy's, the exceptions it raises and the calls kept from their rule because MLX has a bug there.

## NumPy's names, MLX's answers

Each rule keeps NumPy's name and arguments, and MLX keeps most of them too, `axis=` among them. The answer is what MLX's counterpart does:

| Ask the rule | For MLX's |
|---|---|
| `amax` and `amin` | `mx.max` and `mx.min` |
| `deg2rad` and `rad2deg` | `mx.radians` and `mx.degrees` |
| `divmod` | `mx.divmod`, whose list is taken as a tuple |

## What it answers for

`mlx.held` names the rules that answer for MLX: 45 of the 59, every rule whose property tests pass with MLX as the oracle, the element-type rules, whose tables CI asks of MLX again, and the helpers that return a plain value, such as `normalize_axis`. A rule MLX does not hold answers `Unknown`, with a reason that says why, never an exception:

```python
>>> len(mlx.held)
45
>>> print(mlx.dot((3,), (3,)).reason)
dot does not answer for mlx: MLX has no dot
>>> print(mlx.partition((5,), 2).reason)
partition does not answer for mlx: MLX's partition takes one kth only, and checks it against the axis even of an empty array

```

- `dot`, `hstack`, `vstack`, `dstack` and `column_stack`: MLX has no such function.
- `argwhere`, `nonzero` and `flatnonzero`: a result whose shape is read from the values is not in MLX.
- `partition` and `argpartition`: MLX's `kth` must be one integer, and is checked against the axis even of an empty array.
- `broadcast_pair`, `match_pair`, `slice_length` and `function_shape`: no property test checks them against MLX yet. `function_shape` answers from rules found by calling NumPy.

Of NumPy's reductions, MLX has no `average`, `ptp`, `percentile` or `quantile`, and none of the reductions that skip NaNs: `reduce_shape` answers `Unknown` for them. It has no 21 of NumPy's ufuncs either, among them `cbrt`, `copysign`, `exp2`, `fmod`, `hypot` and `signbit`, and `diff` takes no `prepend` or `append`.

```python
>>> print(mlx.reduce_shape("average", (2, 3), 0).reason)
reduction 'average' is not covered

```

## Where MLX differs from NumPy

The answer is MLX's wherever the two differ. These are the main differences, each measured call by call on [Other libraries: measured](../internals/other-libraries.md#mlx).

### Indexing

- **No boolean index.** A mask or a boolean scalar anywhere in a key is refused, `ValueError`, before the rest of the key is read.
- **An integer or an index array alone is not checked.** As the whole key, a position out of range is taken, `x[7]` of an array of 5 elements, and the values of the result are undefined. It is refused only on an empty axis. In a tuple an integer is checked as NumPy checks it, and an integer beside index arrays is gathered like the arrays' positions, unchecked.
- **A negative integer of a tuple is brought into range twice**, with no index array in the key: on an axis of size `n`, an integer `i` with `-2n <= i <= -n - 2` is taken as `i + 2n`, so `x[-4,]` of `(2, 3)` is `(3,)` where NumPy refuses. An axis whose size may fall in that stretch answers `Unknown`.
- **A slice of step 0 answers `Unknown`.** MLX divides by the step: on Apple silicon the slice is empty, and on x86-64 Linux the process ends with SIGFPE ([#249](https://github.com/sofeikov/shaperules/issues/249)). No answer holds on every CPU.
- **Positions on an empty axis** are taken only where the slice they gather holds no element, and MLX reads some slices of the key before the gather and others after, so such a key answers `Unknown`.

```python
>>> mlx.index((5,), sr.Mask((5,))).refusal.kind
'index-boolean'
>>> mlx.index((5,), True).refusal.raises
'ValueError'
>>> mlx.index((5,), 7)
Known(value=())
>>> sr.index((5,), 7).refusal.kind
'index-out-of-bounds'
>>> mlx.index((0,), 0).refusal.kind
'index-out-of-bounds'
>>> mlx.index((2, 3), (-4,))
Known(value=(3,))
>>> print(mlx.index((3,), slice(None, None, 0)).reason)
index: mlx's slice divides by its step: a step of 0 gives an empty slice on Apple silicon and ends the process on x86-64

```

### Axes and reductions

- **An array with no axes takes no axis.** Every reduction, `cumsum`, `squeeze`, `repeat` and `diff` refuse axis 0 or -1 of a 0-d array, where NumPy takes it; `diff` checks the axis even with `n=0`.
- **`squeeze` brings every axis into range first**, so an axis out of range is refused before an axis named twice.
- **Empty input.** `median` refuses an empty axis, and `argmax` and `argmin` refuse any empty array, over an axis that is not empty too.
- **One axis in `moveaxis`**: a sequence of axes is refused, `TypeError`.

```python
>>> mlx.reduce_shape("sum", (), 0).refusal.raises
'IndexError'
>>> sr.reduce_shape("sum", (), 0)
Known(value=())
>>> mlx.reduce_shape("argmax", (2, 0), 0).refusal.kind
'reduce-empty-array'
>>> sr.reduce_shape("argmax", (2, 0), 0)
Known(value=(0,))
>>> mlx.moveaxis((2, 3), (0, 1), (1, 0)).refusal.kind
'moveaxis-one-axis'

```

### Single functions and products

- **`clip`** needs a bound, and **`repeat`** takes one count, a sequence of counts refused with `TypeError`.
- **`tile` and `repeat`** refuse a negative count on an empty array too.
- **`pad`** takes modes `"constant"` and `"edge"` only, another mode answering `Unknown`, and widths in pairs. A 0-d array takes a negative width, where NumPy refuses it.
- **Shapes asked for.** `reshape` and `broadcast_to` take no single integer as a shape, and `broadcast` needs one shape at least and takes no integer as one.
- **`tensordot`'s `axes`**: any integer is a count, a negative count is refused, and a pair must be of two sequences, so `(1, 0)` is refused.

```python
>>> mlx.clip((3,), None, None).refusal.kind
'clip-bounds'
>>> mlx.repeat((2,), [1, 2]).refusal.kind
'repeat-one-count'
>>> print(mlx.pad((3,), 1, mode="reflect").reason)
pad: mlx's pad has no mode 'reflect'
>>> mlx.reshape((6,), 6).refusal.kind
'shape-not-a-tuple'
>>> mlx.broadcast().refusal.kind
'broadcast-no-shape'
>>> mlx.tensordot((2, 3), (3, 2), (1, 0)).refusal.kind
'tensordot-axes'

```

### Element types

MLX's defaults are 32-bit and it has no `complex128`. A Python int alone is `int32`, and a Python float `float32`. Where NumPy gives `float64` from an `int32` or `int64` beside a `float32`, or from a `uint64` beside a signed int, MLX gives `float32`, and `complex64` where NumPy gives `complex128`, as for a `complex64` beside a `float64`. `mean` of an int is `float32`, `sum` of an `int8` is `int32`, and `argmax` and `argmin` give `uint32`. `float16` is not widened by an int: `int32` with `float16` is `float16`. MLX has `bfloat16` and `float64`, 14 types in all.

```python
>>> mlx.result_type("int64", "float32")
Known(value='float32')
>>> sr.result_type("int64", "float32")
Known(value='float64')
>>> mlx.ufunc_dtype("true_divide", "int32", "int32")
Known(value='float32')
>>> mlx.ufunc_dtype("add", "int32", "float16")
Known(value='float16')
>>> mlx.reduce_dtype("argmax", "float32")
Known(value='uint32')
>>> "complex128" in mlx.dtypes.DTYPES, "bfloat16" in mlx.dtypes.DTYPES
(False, True)

```

`result_type` folds its operands in the order given, so the order can change the answer: `int64`, `uint64` and `float16` give `float32`, and `int64`, `float16` and `uint64` give `float16`. It takes arrays and element types only, and refuses a Python number, `no-promotion`.

```python
>>> mlx.result_type("int64", "uint64", "float16"), mlx.result_type("int64", "float16", "uint64")
(Known(value='float32'), Known(value='float16'))
>>> mlx.result_type("int8", 1).refusal.kind
'no-promotion'

```

**Products.** `matmul`, `inner` and `tensordot` take floats only: of two integer or boolean arrays they are refused, `ValueError`. `outer` and `vecdot` take them.

```python
>>> mlx.product_dtype("matmul", "int32", "int32").refusal.raises
'ValueError'
>>> mlx.product_dtype("vecdot", "int32", "int32")
Known(value='int32')

```

**Python ints by value.** A Python int must fit the array's type, in a comparison too: `add` of an `int8` array and 300 is refused, `int-value`, where NumPy raises `OverflowError`, and `equal` of the same, where NumPy gives `bool`. An int past `int64` is refused everywhere, `RuntimeError`. `-1` is taken beside a `uint64` and refused beside a `uint8`. Given as the type `int`, the answer is `Unknown` wherever some value would be refused, with the answer for one that fits as its likely reading.

```python
>>> mlx.ufunc_dtype("add", "int8", 127)
Known(value='int8')
>>> mlx.ufunc_dtype("equal", "int8", 300).refusal.kind
'int-value'
>>> mlx.ufunc_dtype("add", "int8", 2**64).refusal.raises
'RuntimeError'
>>> mlx.ufunc_dtype("add", "uint64", -1)
Known(value='uint64')

```

**Operators.** The bitwise and shift operators refuse a Python int on the left, `1 & a`, with `TypeError`, where the functions take it. `operator=True` on `ufunc_dtype` and `ufunc_dtypes` asks for the operator.

```python
>>> mlx.ufunc_dtype("bitwise_and", 1, "int8")
Known(value='int8')
>>> mlx.ufunc_dtype("bitwise_and", 1, "int8", operator=True).refusal.raises
'TypeError'

```

**Complex where NumPy has no loop.** `floor_divide`, `deg2rad` and others of `complex64` give `complex64` where NumPy refuses, and `can_cast` calls 15 casts safe that NumPy does not, `int32` to `float32` among them. MLX has no ufunc objects, so `ufunc_method_dtype` answers `Unknown`.

```python
>>> mlx.can_cast("int32", "float32", "safe"), sr.can_cast("int32", "float32", "safe")
(Known(value=True), Known(value=False))

```

## The exceptions

A refusal names the class MLX raises for the call, not NumPy's. MLX has no `AxisError`, and one kind of refusal raises different classes in different functions: an axis out of range is `IndexError` from `concatenate`, where NumPy raises `AxisError`. Where the measured calls of one rule and kind raised several classes, the refusal names the narrowest class they all derive from, down to `Exception`, so catching the named class always catches what MLX raises. A rule and kind never measured name `Exception` too.

```python
>>> mlx.concatenate([(2, 3), (2, 3)], axis=2).refusal.raises
'IndexError'
>>> sr.concatenate([(2, 3), (2, 3)], axis=2).refusal.raises
'AxisError'

```

[Refusals](../reference/refusals.md) lists every kind, and [Other libraries: measured](../internals/other-libraries.md#exceptions) the classes MLX raised for each rule and kind.

## MLX's bugs

Where MLX has a bug, the answer is `Unknown`, naming MLX and the bug, in place of the rule's answer; NumPy's answer would not be MLX's, and MLX's is not one to rely on. Every other call of the same rule answers.

```python
>>> print(mlx.concatenate([(2,)], axis=3).reason)
mlx returns one operand as it is, reading neither the axis nor the operand's axes

```

`mlx.bugs` holds the four, each under the rule it is kept from:

- **`vecdot`**: operands of different ranks. MLX does not move the axis to the end of each operand: it reads the axis from the front of each, then broadcasts the operands as they are. With the ranks equal it answers as NumPy does.
- **`concatenate`**: one operand, which MLX gives back as it is, the axis unchecked: `concatenate([a(2,)], axis=3)` is `(2,)`.
- **`pad`**: mode `"edge"` of an axis that may hold no element, padded on one side only, by an edge it does not have.
- **`reduce_shape`**: `median` over no axes, `axis=()`, of an array with axes, which MLX refuses where every other reduction takes it as no axes.

## Answers left `Unknown` by design

A few calls answer `Unknown` for known sizes, by MLX's own behaviour rather than for want of a rule:

- A slice of step 0, which gives an empty slice on Apple silicon and ends the process on x86-64 Linux.
- Positions on an empty axis, which MLX takes or refuses by the order it reads the key's slices in.
- `pad` in a mode MLX has not.
- The nameless `reduce` and `arg_reduce` where the reductions they stand for differ under MLX: ask `reduce_shape` by name.

## Limits

`sr.library("mlx", max_axes=..., max_size=...)` refuses a `Known` result of more axes, or of more elements, than the limits given, as every library does ([Writing a client](clients.md#library-limits)). MLX was not measured for them, so those refusals name `Exception`.

```python
>>> small = sr.library("mlx", max_axes=8)
>>> small.expand_dims((1,) * 8, 0).refusal.kind
'too-many-axes'
>>> small.expand_dims((1,) * 8, 0).refusal.raises
'Exception'

```

## Not covered

What is not modelled for NumPy is not modelled for MLX either ([Limitations](../internals/limitations.md)). Beyond that:

- MLX's own functions with no NumPy counterpart, and its arguments that NumPy does not take, have no rule: the rules keep NumPy's names and keywords.
- Devices other than the CPU, where nothing was measured.
- The rules were measured against MLX 0.32.5 on the CPU. A later MLX is compared weekly, and a difference there is fixed by measuring again.
- `concatenate` of runs of axes whose ranks differ, where the axis is out of range while the run is short: the likely reading of the `Unknown` is `join-rank`, `ValueError`, where MLX raises `IndexError` for the axis ([#250](https://github.com/sofeikov/shaperules/issues/250)).

## Next

- [JAX](jax.md): the same rules answering for JAX, in its two modes.
- [torch](torch.md): the same rules answering for torch.
- [array-api-strict](array-api-strict.md): the same rules answering for the Array API standard and nothing more.
- [Element types](dtypes.md): the functions the tables answer through.
- [Other libraries: measured](../internals/other-libraries.md#mlx): every decision in which MLX differs, with the calls that show it.
