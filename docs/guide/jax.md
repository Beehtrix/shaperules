# JAX

The module functions answer for NumPy. `sr.library("jax")` returns the same rules, under the same names and signatures, answering for JAX: its shapes, its element types and the exceptions it raises. JAX need not be installed. The rules read what was measured of JAX 0.12.1, and CI holds them against JAX whenever a rule or a table changes.

```python
>>> import shaperules as sr
>>> jax = sr.library("jax")
>>> sr.fmt_shape(jax.matmul((32, "n", 64), (64, 10)).unwrap())
'(32, n, 10)'
>>> jax
shaperules.library('jax')

```

Keep one per library and call it as you call the module. Asking again with the same settings returns the same object, and so does unpickling one, so it can be sent to a worker process.

This page covers JAX's two modes, which rules answer for it, where its answers differ from NumPy's, the exceptions it raises and the calls kept from their rule because JAX has a bug there.

## The two modes

JAX works in 32 bits unless `jax_enable_x64` is set, and it narrows the operands as well as the result: an array asked for as `int64` is made as `int32`. `sr.library("jax")` is that default, 32-bit mode. `sr.library("jax", x64=True)` is the 64-bit mode, for code that runs with `jax.config.update("jax_enable_x64", True)` or `JAX_ENABLE_X64=1`.

=== "JAX, 32-bit"

    ```python
    >>> jax.result_type("int64", "float64")
    Known(value='float32')
    >>> jax.reduce_dtype("sum", "int8")
    Known(value='int32')

    ```

=== "JAX, 64-bit"

    ```python
    >>> x64 = sr.library("jax", x64=True)
    >>> x64
    shaperules.library('jax', x64=True)
    >>> x64.result_type("int64", "float64")
    Known(value='float64')
    >>> x64.reduce_dtype("sum", "int8")
    Known(value='int64')

    ```

=== "NumPy"

    ```python
    >>> sr.result_type("int64", "float64")
    Known(value='float64')
    >>> sr.reduce_dtype("sum", "int8")
    Known(value='int64')

    ```

The two modes make the same decisions about shapes. They differ in element types: each has its own tables, generated from JAX. `jax.dtypes` holds the element types of the mode, under the names `shaperules.dtypes` gives NumPy's: JAX adds `bfloat16` and its `float8` types to NumPy's, and its 32-bit mode has no 64-bit type of its own.

```python
>>> "bfloat16" in jax.dtypes.DTYPES, "int64" in jax.dtypes.DTYPES
(True, False)

```

Under the 32-bit mode a 64-bit name is read as JAX reads it, as the 32-bit type, so `jax.result_type("int64", "int8")` is `int32`. `can_cast` is the one exception: JAX's own `can_cast` reads the name as given, which its tables do not hold, so `can_cast` of a 64-bit name answers `Unknown` there.

## What it answers for

`jax.held` names the rules that answer for JAX: 55 of the 61, every rule whose property tests pass with JAX as the oracle in both modes, the element-type rules, whose tables CI asks of JAX again, and the helpers that return a plain value, such as `normalize_axis`. A rule JAX does not hold answers `Unknown`, with a reason that says why, never an exception:

```python
>>> len(jax.held)
55
>>> print(jax.partition((5,), 2).reason)
partition does not answer for jax: JAX's kth must be one integer and its axis not None, which NumPy's rule does not ask
>>> print(jax.slice_length(5, slice(1, None)).reason)
slice_length is not checked against jax yet

```

- `partition` and `argpartition`: JAX's `kth` must be one integer and its `axis` not `None`, where NumPy's rule takes a sequence of `kth` and `axis=None`.
- `broadcast_pair`, `match_pair`, `slice_length` and `function_shape`: no property test checks them against JAX yet. `function_shape` answers from rules found by calling NumPy.

## Where JAX differs from NumPy

The answer is JAX's wherever the two differ. These are the main differences, each measured call by call on [Other libraries: measured](../internals/other-libraries.md#the-decisions).

### Indexing

- **An integer out of range is clamped.** `x[7]` of an array of 5 elements is its last element, where NumPy raises. It is refused only on an empty axis. Index arrays are clamped too, and on an empty axis refused only where the result holds an element.
- **A list as the whole key is refused**, `x[[0, 1]]`, with `TypeError`. A list inside a tuple is an array of positions.

```python
>>> jax.index((5,), 7)
Known(value=())
>>> sr.index((5,), 7).refusal.kind
'index-out-of-bounds'
>>> jax.index((0,), 0).refusal.kind
'index-out-of-bounds'
>>> jax.index((5,), [0, 1]).refusal.raises
'TypeError'
>>> jax.index((5, 4), ([0, 1], slice(None)))
Known(value=(2, 4))

```

### Axes and reductions

- **An axis of an array with no axes is refused in every function but `repeat`**, where NumPy takes axis 0 in `sum` and some others.
- **Several axes are a tuple in every reduction.** JAX hashes the axes of `nansum`, `nanmean`, `nanmax`, `nanmin`, `nanprod`, `count_nonzero` and the quantile family, and a list has no hash. Under both NumPy and JAX, the axes of every reduction are `None`, an axis-range integer, or a `tuple` of them; a `list` raises `sr.UnsupportedArgument` ([Supported arguments](../reference/arguments.md#under-torch-and-jax)).
- **The quantile family** (`quantile`, `percentile`, `median` and their `nan` forms) gives `(1,)` for `keepdims=True` on an array with no axes, and `median` refuses an empty axis. The nameless `reduce` answers `Unknown` there, with `()` as the likely reading: ask `reduce_shape` by name.
- **`nanargmax` and `nanargmin` refuse a tuple of axes** with `TypeError` whatever the element type, as `argmax` does, where NumPy looks along the axes of a float array for NaN first and may raise `AxisError` there.
- **`stack` checks the axis first**, and `average` answers where its result is empty, where NumPy raises `ZeroDivisionError`.

```python
>>> jax.reduce_shape("sum", (), 0).refusal.kind
'axis-out-of-range'
>>> sr.reduce_shape("sum", (), 0)
Known(value=())
>>> jax.reduce_shape("quantile", (), None, True)
Known(value=(1,))
>>> jax.reduce_shape("median", (0, 3), 0).refusal.kind
'reduce-empty'
>>> jax.reduce_shape("average", (0, 3), 1)
Known(value=(0,))
>>> sr.reduce_shape("average", (0, 3), 1).refusal.raises
'ZeroDivisionError'

```

### repeat, tile, pad and transpose

- **`repeat` and `tile`** refuse a negative count even on an empty array, and `repeat` on an array with no axes ignores the axis.
- **`pad`** refuses a sequence of one-element sequences of widths, `((1,), (2,))` of `(3, 4)`, with `ValueError`, where NumPy gives `(5, 8)`; one width, `1` or `(1,)`, and pairs are taken as NumPy takes them.
- **`transpose` brings every axis into range first**: `(0, 0, 5)` of a 3-axis array is refused for axis 5, `ValueError`, where NumPy names the axis given twice. An axis given twice alone is JAX's `TypeError`.

```python
>>> jax.repeat((0,), -1).refusal.kind
'negative-size'
>>> sr.repeat((0,), -1)
Known(value=(0,))
>>> jax.pad((3, 4), ((1,), (2,))).refusal.raises
'ValueError'
>>> sr.pad((3, 4), ((1,), (2,)))
Known(value=(5, 8))
>>> jax.transpose((2, 3, 4), (0, 0, 5)).refusal.kind
'axis-out-of-range'
>>> sr.transpose((2, 3, 4), (0, 0, 5)).refusal.kind
'axis-repeated'

```

### Element types

An int with a float gives the float's type, so 8 to 32-bit ints go to `float32`, as does true division of two of them, in both modes.

A Python int given by its value is judged as JAX judges it. Beside an array it is refused, `int-overflow`, outside JAX's default integer, `int32` or `int64` by the mode, whatever the array's type, and inside it wraps into an integer array's type where NumPy raises. Given as the type `int`, the answer is `Unknown` wherever a value past that window would be refused, with the answer for one that fits as its likely reading. `result_type` of a Python int alone is the default integer whatever its value, `int64` for `2**63` in 64-bit mode, since `jnp.result_type` makes no array of it.

```python
>>> jax.ufunc_dtype("true_divide", "int32", "int32")
Known(value='float32')
>>> jax.ufunc_dtype("add", "int8", 1000)
Known(value='int8')
>>> sr.ufunc_dtype("add", "int8", 1000).refusal.kind
'int-overflow'
>>> jax.ufunc_dtype("add", "float32", 2**31).refusal.kind
'int-overflow'
>>> sr.library("jax", x64=True).ufunc_dtype("add", "float32", 2**31)
Known(value='float32')
>>> jax.ufunc_dtype("add", "float32", int)
Unknown(reason='add with a Python int depends on its value: some give OverflowError; pass the value', likely=Known(value='float32'))
>>> jax.result_type(2**63)
Known(value='int32')

```

### Ufunc methods

`reduce`, `accumulate` and `reduceat` of one ufunc often give different types in JAX: `add.reduce` of an `int8` array widens to the default integer, and `add.accumulate` keeps `int8`. `ufunc_method_dtype` answers for the three at once, so where they do not agree, or one refuses where the others answer, it is `Unknown` and says so: 78 of its 247 cells in 32-bit mode and 98 of 299 in 64-bit mode, about a third, most of them of integer and `bool` arrays.

```python
>>> print(jax.ufunc_method_dtype("logical_or", "int8").reason)
logical_or.reduce, .accumulate and .reduceat of int8 do not agree: one gives another type than the others, or refuses where they answer

```

### Operators and arrays with no axes

JAX's operators are its functions, and a 0-d array promotes as any array of its type, as in NumPy, but for `power` with an integer 0-d exponent, a [bug below](#jaxs-bugs). `operator=True` and `sr.dtypes.ZeroD` answer from the same tables as the functions and the types: JAX's `**` does not send an exponent to `square` as NumPy's does, so a `bool` array to the Python int 2 is `int32` either way, in both modes: in 64-bit mode that is not the default integer. `matmul` and `vecdot` refuse a 0-d operand, with `ValueError` and `IndexError`, beside any other: an array of any type, another 0-d array, a Python number or a Python bool. The one refusal before it is of a Python int outside JAX's default integer, `OverflowError`, as `matmul` of a 0-d `float32` array and `2**40` in 32-bit mode.

`can_cast` takes a `str` casting rule (a non-`str` such as `bytes` raises `sr.UnsupportedArgument`); an unknown casting string, or a Python number given as the source or the target, is refused as under NumPy, `casting-rule` and `cast-python-number`, naming `Exception`, since JAX's classes for them were not measured. `ufunc_method_dtype` of `negative`, JAX's one ufunc of one input, is refused, `ufunc-method`, as `jnp.negative.reduce` raises `ValueError`; JAX's other functions of one input are not ufuncs, and are `Unknown`.

```python
>>> jax.ufunc_dtype("power", "bool", 2, operator=True)
Known(value='int32')
>>> sr.ufunc_dtype("power", "bool", 2, operator=True)
Known(value='int8')

```

## The exceptions

A refusal names the class JAX raises for the call, not NumPy's. JAX has no `AxisError`, and one kind of refusal raises different classes in different functions: an axis out of range is `ValueError` from `concatenate`, where NumPy raises `AxisError`. Where the measured calls of one rule and kind raised several classes, the refusal names the narrowest class they all derive from, down to `Exception`, so catching the named class always catches what JAX raises.

```python
>>> jax.concatenate([(2, 3), (2, 3)], axis=2).refusal.raises
'ValueError'
>>> sr.concatenate([(2, 3), (2, 3)], axis=2).refusal.raises
'AxisError'

```

[Refusals](../reference/refusals.md) lists every kind, and [Other libraries: measured](../internals/other-libraries.md#exceptions) the classes JAX raised for each rule and kind.

## JAX's bugs

Where JAX has a bug, the answer is `Unknown`, naming JAX and the bug, in place of the rule's answer; NumPy's answer would not be JAX's, and JAX's is not one to rely on. Every other call of the same rule answers.

```python
>>> print(jax.moveaxis((1, 2), (0, 1), (0, 0)).reason)
jax does not look for an axis named twice in the destination

```

`jax.bugs` holds the six, each under the rule it is kept from, with the calls it finds:

- **`index`**: a boolean scalar beside `None` in a key, whose axis JAX places wrongly: `x[None, False]` of `(2,)` is `(1, 0, 1)`, where NumPy gives `(1, 0, 2)`.
- **`moveaxis`**: a destination that names one axis twice, which JAX never looks for.
- **`pad`**: a mode that reads a statistic of the axis (`maximum`, `minimum`, `mean`, `median`, `linear_ramp`) on an array that may hold no element, which JAX computes even where nothing is padded.
- **`repeat`**: several counts with a negative one, of which JAX checks only the total. Counts that are not as many as the axis has elements are refused, as JAX refuses them, and so is an axis out of range.
- **`ufunc_dtype`** and **`ufunc_dtypes`**: `isfinite` and `isinf` of a Python int outside the mode's default integer. JAX raises `OverflowError` for it in a new process, and answers `bool` once it has compiled the same call for an int that fits, so the answer depends on what ran before.
- **`ufunc_dtype`** and **`ufunc_dtypes`**: `power` with an exponent that is an integer array with no axes, `ZeroD("int8")`, in the operator form `**` too. Called eagerly, JAX reads the exponent's value and keeps the base's type, `uint8` for a `uint8` array; traced under `jit` it promotes the two as arrays, `int16`. So the answer depends on whether the call is traced.

## Limits

`sr.library("jax", max_axes=..., max_size=...)` refuses a `Known` result of more axes, or of more elements, than the limits given, as every library does ([Writing a client](clients.md#library-limits)). JAX was not measured for them, so those refusals name `Exception`.

```python
>>> small = sr.library("jax", max_axes=32)
>>> small.expand_dims((1,) * 32, 0).refusal.kind
'too-many-axes'

```

## Not covered

What is not modelled for NumPy is not modelled for JAX either ([Limitations](../internals/limitations.md)). Beyond that:

- JAX's own functions with no NumPy counterpart, and its arguments that NumPy does not take, have no rule: the rules keep NumPy's names and keywords, and translating JAX's spelling is the caller's work.
- The rules were measured against JAX 0.12.1 on the CPU. A later JAX is compared weekly, and a difference there is fixed by measuring again.

## Next

- [torch](torch.md): the same rules answering for torch.
- [MLX](mlx.md): the same rules answering for MLX, on its CPU device.
- [array-api-strict](array-api-strict.md): the same rules answering for the Array API standard and nothing more.
- [Element types](dtypes.md): the functions the tables answer through.
- [Other libraries: measured](../internals/other-libraries.md): every decision in which JAX differs, with the calls that show it.
