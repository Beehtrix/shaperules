# torch

The module functions answer for NumPy. `sr.library("torch")` returns the same rules, under the same names and signatures, answering for torch: its shapes, its element types and the exceptions it raises. torch need not be installed. The rules read what was measured of torch 2.15 on the CPU, and CI holds them against torch whenever a rule or a table changes.

```python
>>> import shaperules as sr
>>> torch = sr.library("torch")
>>> sr.fmt_shape(torch.matmul((32, "n", 64), (64, 10)).unwrap())
'(32, n, 10)'
>>> torch
shaperules.library('torch')

```

Keep one and call it as you call the module. Asking again returns the same object. torch takes no setting the rules read.

This page covers how NumPy's names map to torch, which rules answer for it, where its answers differ from NumPy's and the exceptions it raises.

## NumPy's names, torch's answers

Each rule keeps NumPy's name and arguments. The answer is what torch's counterpart does:

| Ask the rule | For torch's |
|---|---|
| `concatenate` | `cat` |
| `expand_dims` | `unsqueeze` |
| `clip` | `clamp` |
| `repeat` | `repeat_interleave` |
| `argwhere` | `nonzero` |
| `axis=` | `dim=` |

Translating torch's spelling to NumPy's is the caller's work, as is reading a NumPy function that torch has under another meaning: torch's `nonzero` is NumPy's `argwhere`, so ask `argwhere`.

## What it answers for

`torch.held` names the rules that answer for torch: 51 of the 59, every rule whose property tests pass with torch as the oracle, the element-type rules, whose tables CI asks of torch again, and the helpers that return a plain value, such as `normalize_axis`. A rule torch does not hold answers `Unknown`, with a reason that says why, never an exception:

```python
>>> len(torch.held)
51
>>> print(torch.partition((5,), 2).reason)
partition does not answer for torch: torch has no partition
>>> print(torch.slice_length(5, slice(1, None)).reason)
slice_length is not checked against torch yet

```

- `partition`, `argpartition` and `flatnonzero`: torch has no such function.
- `nonzero`: torch's `nonzero` is NumPy's `argwhere`, and its `nonzero(as_tuple=True)` takes a tensor with no axes, which NumPy refuses.
- `broadcast_pair`, `match_pair`, `slice_length` and `function_shape`: no property test checks them against torch yet. `function_shape` answers from rules found by calling NumPy.

Of NumPy's reductions, torch has no `average`, `ptp`, `nanmax`, `nanmin`, `nanargmax`, `nanargmin`, `nanprod`, `nanstd` or `nanvar`: `reduce_shape` answers `Unknown` for them.

## Where torch differs from NumPy

The answer is torch's wherever the two differ. These are the main differences, each measured call by call on [Other libraries: measured](../internals/other-libraries.md#the-decisions).

### Indexing

- **A slice with a negative step is refused**, `ValueError`: torch's tensors take none, and `torch.flip` reverses an axis.
- **An integer beside index arrays is applied first**, so it removes its axis and takes no part in where the arrays' result goes.
- **Several `...` are taken**, and the answer is then `Unknown`.
- **Whether index arrays stand together is decided by the tensor's axes**, so a `...` that stands for no axis does not keep them apart: `(2, 3, 4)[:, i, ..., i]` is `(2, 5)` for `i` of 5 positions, where NumPy gives `(5, 2)`.
- **A tuple key is counted before it is read**, so too many indices are refused before a negative step.
- **A flat list of integers or bools is an array of positions or a mask**, as in NumPy; nested or empty lists raise `sr.UnsupportedArgument` ([Supported arguments](../reference/arguments.md)).

```python
>>> torch.index((5,), slice(None, None, -1)).refusal.kind
'index-negative-step'
>>> sr.index((5,), slice(None, None, -1))
Known(value=(5,))
>>> print(torch.index((2, 3, 4), (..., 0, ...)).reason)
an index with several '...' is taken, and which axes each stands for is not modelled
>>> torch.index((5, 4), [0, 1])
Known(value=(2, 4))

```

### Axes

- **A tensor with no axes has one** for every `dim` argument: `dim` 0 or -1 is taken in every function but `repeat_interleave` and `tensordot`, which refuse it as the rules do, and the result keeps no axis.
- **`squeeze` of an axis whose size is not 1 leaves it**, where NumPy refuses.
- **`concatenate` drops an operand of shape `(0,)`**, whatever the others' axes, as `torch.cat` does. `axis=None` has no counterpart in `torch.cat` and answers `Unknown`.
- **Arguments read by their declared type.** Across every library, NumPy arrays, `np.uint64`, `np.bool_` and out-of-range control integers raise `sr.UnsupportedArgument` ([Supported arguments](../reference/arguments.md#under-torch-and-jax)). Under torch, `transpose` takes no single integer (only `None` or a sequence of axes), `broadcast` takes only a Python `int` (not a NumPy integer scalar) for a single-axis shape, and reductions still accept a `list` of axes alongside a `tuple`. A sequence where one axis is taken is refused with `TypeError`, as under NumPy.

```python
>>> torch.reduce_shape("mean", (), 0)
Known(value=())
>>> sr.reduce_shape("mean", (), 0).refusal.raises
'AxisError'
>>> torch.squeeze((2, 3), 1)
Known(value=(2, 3))
>>> sr.squeeze((2, 3), 1).refusal.kind
'squeeze-size'
>>> torch.concatenate([(0,), (2, 3)], axis=0)
Known(value=(2, 3))

```

### Reductions

- **One axis, not a tuple**, for `max`, `min`, `prod`, `median`, the quantile family, `argmax` and `argmin`. `max`, `min`, `median` and `prod` take `keepdims` only beside an axis, and `count_nonzero` takes no `keepdims`: `keepdims=True` answers `Unknown`.
- **`axis=()`** is every axis for `sum`, `mean`, `std`, `var` and a few more, and no axis for `any` and `all`; the reductions of one axis refuse it.
- **Empty input.** `median` refuses an empty axis given, and the quantile family an empty tensor over any axis.
- **The nameless `reduce`** answers `Unknown` where the reductions differ: a tuple of axes, `axis=()`, and `keepdims=True`, which `count_nonzero` does not take. Ask `reduce_shape` by name.

```python
>>> torch.reduce_shape("max", (2, 3), (0, 1)).refusal.kind
'axis-not-integer'
>>> torch.reduce_shape("max", (2, 3), keepdims=True).refusal.kind
'keepdims-no-axis'
>>> torch.reduce_shape("sum", (2, 3), ())
Known(value=())
>>> torch.reduce_shape("any", (2, 3), ())
Known(value=(2, 3))
>>> print(torch.reduce((2, 3), (0, 1)).reason)
the reductions of torch differ for a tuple of axes, which some take and some refuse: ask reduce_shape by name

```

### Products and single functions

- **Products.** `dot` and `outer` take vectors only; `tensordot` refuses a negative count of axes, and takes `axes` as an int or a pair of sequences; `vecdot` broadcasts its operands first.
- **`clip`** needs a bound, and **`expand_dims`** takes one axis.
- **`pad`** pads every axis only in mode `"constant"`, and a negative width crops.
- **`diff`** needs a tensor with an axis, and takes `prepend` and `append` only with the tensor's axes.
- **`searchsorted`** takes a batch of sorted arrays.
- **Shapes asked for.** `tile`, `reshape` and `broadcast_to` take a shape as a sequence, never one integer, and `-1` in `broadcast_to`'s target keeps the tensor's size at that axis, as `expand` does.

```python
>>> torch.dot((2, 3), (3,)).refusal.kind
'dot-vectors'
>>> sr.dot((2, 3), (3,))
Known(value=(2,))
>>> torch.clip((3,), None, None).refusal.kind
'clip-bounds'
>>> torch.pad((5,), -1)
Known(value=(3,))
>>> torch.searchsorted((2, 5), (2, 3))
Known(value=(2, 3))
>>> torch.tile((3,), 2).refusal.kind
'shape-not-a-tuple'
>>> torch.broadcast_to((2, 1), (-1, 3))
Known(value=(2, 3))

```

### Element types

torch promotes by category first: an int with a float gives the float's type, so `int64` with `float16` is `float16`, where NumPy gives `float64`, and true division of two ints is `float32`, torch's default.

```python
>>> torch.result_type("int64", "float16")
Known(value='float16')
>>> sr.result_type("int64", "float16")
Known(value='float64')
>>> torch.ufunc_dtype("true_divide", "int32", "int32")
Known(value='float32')

```

**Python numbers by value.** A Python number given by its value is judged as torch judges it. A Python int that fits `int64` wraps into an integer array's type, where NumPy raises; one from $2^{64}$, or below $-2^{63}$, is refused, `int-overflow`. torch has refusals by value of its own too, of the kind `int-value`: `power` converts its exponent with a check, so an `int8` array to 128 is refused, and so is a `float16` array to the Python float `1e300`, and to any finite float past it, since no type has a limit between `1e300` and the largest float. A value between two of the measured ones that disagree answers `Unknown`, as does the type `int` wherever some value would change the answer. Two Python ints alone are each the tensor torch makes of it: `result_type(2**63, 2**63)` is `uint64`, `result_type(2**63, 1)` is refused, `int-value`, and an int out of range refuses the call beside any other, `int-overflow`. So it does in the ufuncs, which make a tensor of each int first: `add(2**64, 2**63)` is refused, `int-overflow`, as is `add` of `2**64` and the type `int`.

```python
>>> torch.ufunc_dtype("add", "int8", 1000)
Known(value='int8')
>>> torch.ufunc_dtype("add", "int8", 2**64).refusal.kind
'int-overflow'
>>> torch.ufunc_dtype("power", "int8", 128).refusal.kind
'int-value'
>>> torch.ufunc_dtype("power", "int8", 128).refusal.raises
'RuntimeError'
>>> torch.ufunc_dtype("add", "int8", int)
Unknown(reason='add with a Python int depends on its value: some give OverflowError; pass the value', likely=Known(value='int8'))

```

**Python bools.** A Python bool beside a tensor is a number of the lowest kind, so `result_type` of a `uint16` tensor and `True` is `uint16`, where torch promotes no type from a `uint16` tensor and a `bool` one; among Python numbers alone it is a `bool` tensor. The type `bool` is read the same way, and so is a Python bool beside a 0-d tensor: `result_type` of `ZeroD("uint16")` and `bool` is `uint16`. Where torch takes no Python number in a place, refusing 1, 1.0 and 1j there beside the same operands, a Python bool is refused too, `no-loop`, as `atan2` of a tensor and `True` raises `TypeError`, with the class measured for 1. The products take no Python number at all, so `matmul`, `dot` and the rest refuse a Python bool too, beside a 0-d tensor as well. Elsewhere a Python bool given as itself to a ufunc is `Unknown`, since torch's answer for it was not tabulated.

```python
>>> torch.result_type("uint16", True)
Known(value='uint16')

```

**Reductions.** `reduce_dtype` answers for a reduction with no axis, as its cells were asked. Each cell torch refuses was asked over an axis too, and where torch answers there the cell says so (`~`): `count_nonzero` of `uint16`, `uint32`, `uint64` and the `float8` types, refused with no axis and `int64` over one, is `Unknown`. `max` and `min` of a complex tensor raise `NotImplementedError` with no axis, which the answer names by its base `RuntimeError` as the cell does, and `TypeError` over one. torch skips the element-type check of a reduction over an empty tensor: `sum` of a `float8_e5m2` tensor of shape `(0, 3)` is `float8_e5m2`, where `reduce_dtype`, which has no sizes, refuses it as torch does a tensor with elements. `argmax` and `argmin` skip it over an axis of length 1 too: of a `uint16`, `uint32`, `uint64` or `float8` tensor of shape `(1, 3)` over axis 0 they are `int64`, and they refuse it over an axis of length 2 or more, or with no axis.

**Products.** `product_dtype` has no ranks either, and torch's tables ask the products of vectors, and each pair they refuse as two matrices too. `matmul` and `inner` of two tensors of one `float8` type, other than `float8_e8m0fnu`, raise `NotImplementedError` for two vectors and answer for two matrices, so the answer is `Unknown`. `inner` answers where an operand has two axes or more. `matmul` answers only where the second operand has two axes and the first one or two: `(2,) @ (2, 2)` and `(2, 2) @ (2, 2)` answer, and `(2, 2) @ (2,)` and a batch of three axes raise.

**Sizes.** The tables ask each cell at two sizes, `(1,)` and `(3,)`. Where torch refuses at one and answers at the other the cell is `~` and the answer `Unknown`, and the reason says so: torch multiplies two `float8_e4m3fn` tensors of shape `(3,)` and refuses two of shape `(1,)`.

### Operators

torch's functions refuse a Python number in first place where NumPy's take one: `torch.less(1, t)` is a `TypeError`. Its operators take one, since `1 < t` is asked of the tensor, as `t > 1`. `operator=True` on `ufunc_dtype` and `ufunc_dtypes` asks for the operator, from rows asked of torch's operators: `1j / t` of a `float16` tensor is `complex32`, where `t / 1j` and `torch.true_divide` refuse it, and `~t` of a float tensor raises `TypeError` where `torch.bitwise_not` raises `NotImplementedError`, a `RuntimeError`, which is the class its refusal names.

```python
>>> torch.ufunc_dtype("less", 1, "int8").refusal.raises
'TypeError'
>>> torch.ufunc_dtype("less", 1, "int8", operator=True)
Known(value='bool')
>>> torch.ufunc_dtype("true_divide", 1j, "float16", operator=True)
Known(value='complex32')

```

### Tensors with no axes

A 0-d tensor, `sr.dtypes.ZeroD("int64")`, is read below every tensor with axes, as a Python number is: only its kind counts, so an `int8` tensor plus a 0-d `int64` tensor is `int8`, and plus a 0-d `float64` tensor `float64`, the 0-d tensor's own type where its kind is the higher. Two 0-d tensors promote as tensors do. Unlike a Python number it is never judged by its value.

torch's tables hold a 0-d input for each of its types, for every ufunc, operator and product and for `result_type` of two operands; `result_type` of three or more with a 0-d operand is `Unknown`, since `torch.result_type` takes two. `matmul` refuses a 0-d operand, `matmul-scalar` with `RuntimeError`, and `vecdot` takes it, refusing only the element types it refuses for tensors with axes.

```python
>>> torch.ufunc_dtype("add", "int8", sr.dtypes.ZeroD("int64"))
Known(value='int8')
>>> torch.ufunc_dtype("add", sr.dtypes.ZeroD("int8"), sr.dtypes.ZeroD("int64"))
Known(value='int64')
>>> torch.result_type("int8", sr.dtypes.ZeroD("float64"))
Known(value='float64')

```

## The exceptions

A refusal names the class torch raises for the call, not NumPy's. torch has no `AxisError`, raises `RuntimeError` for most of what NumPy calls `ValueError`, and one kind of refusal raises different classes in different functions: an axis out of range is `IndexError` from `concatenate`. Where the measured calls of one rule and kind raised several classes, the refusal names the narrowest class they all derive from, down to `Exception`, so catching the named class always catches what torch raises. A rule and kind never measured name `Exception` too.

```python
>>> torch.concatenate([(2, 3), (2, 3)], axis=2).refusal.raises
'IndexError'
>>> torch.broadcast((3, 4), (5,)).refusal.raises
'RuntimeError'
>>> sr.broadcast((3, 4), (5,)).refusal.raises
'ValueError'

```

[Refusals](../reference/refusals.md) lists every kind, and [Other libraries: measured](../internals/other-libraries.md#exceptions) the classes torch raised for each rule and kind.

## Answers left `Unknown` by design

A few calls answer `Unknown` for known sizes, by torch's own behaviour rather than for want of a rule:

- A key with several `...`, which torch takes: which axes each stands for is not modelled.
- `broadcast_to` with a negative size in a target that holds a 0, where torch makes a tensor of the negative size rather than refusing it: `(0, -1)` of a tensor with no axes.
- The nameless `reduce` over a tuple of axes, `axis=()` or `keepdims` with no axis, where torch's reductions differ. `arg_reduce` stands for `argmax` and `argmin` alone, which take `keepdims` with no axis.
- `concatenate` with `axis=None` and `count_nonzero` with `keepdims=True`, which have no counterpart in torch: `torch.cat` takes no `dim=None`, and `torch.count_nonzero` no `keepdim`.
- `reduce_dtype` of `count_nonzero` of a `uint16`, `uint32`, `uint64` or `float8` tensor, which torch refuses with no axis and counts over one.

`torch.bugs` is empty: no call is kept from its rule.

## Limits

`sr.library("torch", max_axes=..., max_size=...)` refuses a `Known` result of more axes, or of more elements, than the limits given, as every library does ([Writing a client](clients.md#library-limits)). torch was not measured for them, so those refusals name `Exception`.

```python
>>> small = sr.library("torch", max_axes=8)
>>> small.expand_dims((1,) * 8, 0).refusal.kind
'too-many-axes'
>>> small.expand_dims((1,) * 8, 0).refusal.raises
'Exception'

```

## Not covered

What is not modelled for NumPy is not modelled for torch either ([Limitations](../internals/limitations.md)). Beyond that:

- torch's own functions with no NumPy counterpart, and its arguments that NumPy does not take, have no rule: the rules keep NumPy's names and keywords.
- The rules were measured against torch 2.15 on the CPU, its arrays of `float32`. A later torch is compared weekly, and a difference there is fixed by measuring again.

## Next

- [JAX](jax.md): the same rules answering for JAX, in its two modes.
- [MLX](mlx.md): the same rules answering for MLX, on its CPU device.
- [array-api-strict](array-api-strict.md): the same rules answering for the Array API standard and nothing more.
- [Element types](dtypes.md): the functions the tables answer through, with `operator=True` and `ZeroD`.
- [Other libraries: measured](../internals/other-libraries.md): every decision in which torch differs, with the calls that show it.
