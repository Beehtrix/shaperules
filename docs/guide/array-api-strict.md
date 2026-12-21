# array-api-strict

The module functions answer for NumPy. `sr.library("array-api-strict")` returns the same rules, under the same names and signatures, answering for array-api-strict: its shapes, its element types and the exceptions it raises. array-api-strict implements the [Array API standard](https://data-apis.org/array-api/latest/) and nothing more, and refuses what the standard leaves out where NumPy would take it, so its answer is the one to ask for code that should run on every library that implements the standard, as SciPy and scikit-learn now support several backends through it. It need not be installed. The rules read what was measured of array-api-strict 2.6.1, at the standard's version 2025.12, its default, and CI holds them against array-api-strict whenever a rule or a table changes.

```python
>>> import shaperules as sr
>>> strict = sr.library("array-api-strict")
>>> sr.fmt_shape(strict.matmul((32, "n", 64), (64, 10)).unwrap())
'(32, n, 10)'
>>> strict
shaperules.library('array-api-strict')

```

Keep one and call it as you call the module. Asking again returns the same object. It takes no setting the rules read: the standard's version is part of what was measured, `2.6.1 (standard 2025.12)` in the version of its tables, and a profile of another version of the standard would be another profile. array-api-strict's own flags are read at their defaults, boolean indexing and data-dependent shapes on.

```python
>>> strict.dtypes
<element types: 13>
>>> sr.library("array-api-strict", api_version="2024.12")
Traceback (most recent call last):
  ...
TypeError: library('array-api-strict') does not take the settings given: api_version

```

This page covers how NumPy's names map to the standard's, which rules answer for it, where its answers differ from NumPy's, and the exceptions it raises.

## NumPy's names, the standard's answers

Each rule keeps NumPy's name and arguments. The answer is what the standard's counterpart does:

| Ask the rule | For array-api-strict's |
|---|---|
| `concatenate` | `xp.concat` |
| `transpose` | `xp.permute_dims`, the axes reversed for `axes=None` |
| `cumulative` | `xp.cumulative_sum`, of the array flattened for `axis=None` |
| `outer` | `xp.linalg.outer` |
| `tile` | `xp.tile`, its repetitions a tuple |
| `repeat` | `xp.repeat`, several counts as an array of `int64` |
| ufuncs | the standard's names: `acos` for `arccos`, `pow` for `power`, `bitwise_invert` for `invert`, `round` for `rint` |

## What it answers for

`strict.held` names the rules that answer for array-api-strict: 44 of the 61, every rule whose property tests pass with array-api-strict as the oracle, the element-type rules, whose tables CI asks of array-api-strict again, and the helpers that return a plain value, such as `normalize_axis`. A rule it does not hold answers `Unknown`, with a reason that says why, never an exception:

```python
>>> len(strict.held)
44
>>> print(strict.dot((3,), (3,)).reason)
dot does not answer for array-api-strict: the Array API has no dot
>>> print(strict.pad((3,), 1).reason)
pad does not answer for array-api-strict: the Array API has no pad

```

- `dot`, `inner`, `swapaxes`, `hstack`, `vstack`, `dstack`, `column_stack`, `pad`, `partition`, `argpartition`, `argwhere` and `flatnonzero`: the standard has no such function.
- `nonzero`, `broadcast_pair`, `match_pair`, `slice_length` and `function_shape`: no property test checks them against array-api-strict yet. `function_shape` answers from rules found by calling NumPy.

Of NumPy's reductions, the standard has `sum`, `prod`, `mean`, `std`, `var`, `max`, `min`, `any`, `all`, `argmax`, `argmin` and `count_nonzero`. It has no `amax`, `amin`, `median`, `average`, `ptp`, `percentile` or `quantile`, and none of the reductions that skip NaNs: `reduce_shape` answers `Unknown` for them. A function the standard does not have answers `Unknown` rather than a refusal of its own kind: a refusal says the call raises for its shapes or types, and there is no such call to make.

```python
>>> print(strict.reduce_shape("nanmax", (2, 3), 0).reason)
reduction 'nanmax' is not covered

```

## Where the standard differs from NumPy

The answer is array-api-strict's wherever the two differ. These are the differences, each measured call by call on [Other libraries: measured](../internals/other-libraries.md#array-api-strict).

### Indexing

array-api-strict reads a key before NumPy does, and refuses with `IndexError`, in this order, what the standard leaves out:

- **No bool and no Python sequence in a key.** `True`, `False`, a list, a tuple inside the key or a range is refused, item by item. A bool array with no axes, `sr.Mask(())`, is a mask as in NumPy, and an `IntArray` is an index array.
- **Every axis named, or a `...`.** A key with no `...` and no mask that names fewer axes than the array has is refused, where NumPy takes the rest whole: write `x[0, ...]`, not `x[0]`. `None` names no axis.
- **Index arrays beside integers and `None` only.** An index array, one of no axes too, beside a slice, a `...` or a mask is refused.
- **A mask only as the whole key.**
- **A slice within its axis.** A start or stop outside `-n` to `n` on an axis of size `n` is refused, where NumPy clips it. Where the size is a name the bound may pass, the answer is `Unknown`, likely NumPy's.

Several `...` and everything else are NumPy's own checks, which come after these.

```python
>>> strict.index((2, 3), (0,)).refusal.kind
'index-every-axis'
>>> strict.index((2, 3), (0, ...))
Known(value=(3,))
>>> strict.index((5,), True).refusal.raises
'IndexError'
>>> strict.index((5,), sr.Mask((5,), 2))
Known(value=(2,))
>>> strict.index((5,), [0, 1]).refusal.kind
'index-sequence'
>>> strict.index((2, 3), (sr.IntArray((4,)), 0))
Known(value=(4,))
>>> strict.index((2, 3), (sr.IntArray((4,)), slice(None))).refusal.kind
'index-arrays-beside'
>>> strict.index((2, 3), (sr.Mask((2,), 1), ...)).refusal.kind
'index-mask-alone'
>>> strict.index((3,), slice(None, 5)).refusal.kind
'index-slice-bounds'
>>> sr.index((3,), slice(None, 5))
Known(value=(3,))
>>> print(strict.index(("n",), slice(None, 5)).reason)
index: array-api-strict refuses a slice bound outside its axis, and 5 may be outside -n to n

```

### Products, axes and single functions

- **`vecdot`** takes a negative axis only, `ValueError` for 0 or more, and pads the shorter operand's shape with 1s in front before it reads the axis: the two padded sizes there must be equal, with no stretching of a 1, and the rest broadcast. So an operand with no axes is taken beside one whose axis has one element, and two with no axes are refused, `IndexError`. Where each operand has the axis among its own, the answer is NumPy's.
- **`outer`** takes two operands of one axis each.
- **`squeeze`** needs its axes named: `axis=None` is refused, `ValueError`.
- **`zeros_like`** and its kin take no `shape=`: a shape given answers `Unknown`, since no call stands for it.

```python
>>> strict.vecdot((), (1,))
Known(value=())
>>> strict.vecdot((1,), (1, 3), axis=-2)
Known(value=(3,))
>>> sr.vecdot((1,), (1, 3), axis=-2).refusal.kind
'axis-out-of-range'
>>> strict.vecdot((3,), (3,), axis=0).refusal.kind
'vecdot-axis'
>>> strict.outer((2, 3), (4,)).refusal.kind
'outer-vectors'
>>> strict.squeeze((1, 2)).refusal.kind
'squeeze-no-axis'
>>> strict.squeeze((1, 2), 0)
Known(value=(2,))
>>> print(strict.like((2, 3), (4,)).reason)
like: array-api-strict's zeros_like takes no shape=, so no call stands for this one

```

### Element types

The standard has 13 of NumPy's 14 types: no `float16`. It promotes within a kind only, refusing an integer with a float, and a signed integer with `uint64`, `TypeError`; `can_cast` follows the same lattice. A function to floats takes floats only, `true_divide` of two `int32` arrays and `mean` of an `int8` one among them, and an arithmetic function no `bool`. Where it answers, it agrees with NumPy, but for `round`, which stands for `rint` and answers integer types where `rint` gives floats.

```python
>>> strict.result_type("int64", "float32").refusal.kind
'no-promotion'
>>> sr.result_type("int64", "float32")
Known(value='float64')
>>> strict.ufunc_dtype("true_divide", "int32", "int32").refusal.kind
'no-loop'
>>> strict.reduce_dtype("sum", "int8")
Known(value='int64')
>>> "float16" in strict.dtypes.DTYPES
False
>>> strict.can_cast("int32", "float64", "safe"), sr.can_cast("int32", "float64", "safe")
(Known(value=False), Known(value=True))

```

**Python numbers.** A Python number beside an array takes the array's type: a Python int one that fits it, and a Python float or complex an array of floats only. A ufunc takes no more than one: two Python numbers are refused, `TypeError`, as `no-loop`. `result_type` needs an array or a type among its operands: Python numbers alone are refused, `numbers-alone`. A shift by a negative Python int is refused, `ValueError`, before anything else is read.

```python
>>> strict.result_type("int8", 1)
Known(value='int8')
>>> strict.result_type("int8", 1.0).refusal.kind
'no-promotion'
>>> strict.result_type(1, 2.0).refusal.kind
'numbers-alone'
>>> strict.ufunc_dtype("add", "int8", 1000).refusal.raises
'OverflowError'

```

**Products** take no Python number at all, and refuse a Python bool beside an array as they refuse 1: `matmul` of an `int8` array and `5` raises `AttributeError`, named `Exception`. The standard has no ufunc objects, so `ufunc_method_dtype` answers `Unknown`.

## The exceptions

A refusal names the class array-api-strict raises for the call. It runs NumPy underneath, so an axis out of range goes through to NumPy, which raises its own `AxisError`, and most refusals are NumPy's classes; the keys it refuses itself are `IndexError`, and two operands of `vecdot` with no axes raise `IndexError` too. Where the measured calls of one rule and kind raised several classes, the refusal names the narrowest class they all derive from, down to `Exception`. A rule and kind never measured name `Exception` too.

```python
>>> strict.concatenate([(2, 3), (2, 3)], axis=2).refusal.raises
'AxisError'
>>> strict.vecdot((), ()).refusal.raises
'IndexError'

```

[Refusals](../reference/refusals.md) lists every kind, and [Other libraries: measured](../internals/other-libraries.md#exceptions) the classes array-api-strict raised for each rule and kind. No bug of array-api-strict keeps a call from its rule: `strict.bugs` is empty.

## Answers left `Unknown` by design

- `like` with a `shape=`, which the standard's `zeros_like` has no argument for.
- A slice bound beside an axis whose size is a name it may pass, and a key with no `...` beside a run of axes, which leaves how many axes the key must name open.
- `vecdot` with a run where the axis may fall outside an operand's own axes, so the padding is open.

## Limits

`sr.library("array-api-strict", max_axes=..., max_size=...)` refuses a `Known` result of more axes, or of more elements, than the limits given, as every library does ([Writing a client](clients.md#library-limits)). array-api-strict was not measured for them, so those refusals name `Exception`.

```python
>>> small = sr.library("array-api-strict", max_axes=8)
>>> small.expand_dims((1,) * 8, 0).refusal.kind
'too-many-axes'

```

## Not covered

What is not modelled for NumPy is not modelled for array-api-strict either ([Limitations](../internals/limitations.md)). Beyond that:

- The standard's own functions with no NumPy counterpart, and its arguments that NumPy does not take, have no rule: the rules keep NumPy's names and keywords.
- Other versions of the standard, and array-api-strict's flags other than their defaults: with boolean indexing or data-dependent shapes turned off, a mask and `repeat` by an array of counts raise `RuntimeError`, which the rules do not answer.
- Other libraries that implement the standard: each has its own extensions and its own exceptions. array-api-strict answers what the standard alone takes; a call it takes runs on any library that follows the standard, though with that library's classes for what it refuses.
- The rules were measured against array-api-strict 2.6.1. A later array-api-strict is compared weekly, and a difference there is fixed by measuring again.

## Next

- [JAX](jax.md): the same rules answering for JAX, in its two modes.
- [torch](torch.md): the same rules answering for torch.
- [MLX](mlx.md): the same rules answering for MLX, on its CPU device.
- [Element types](dtypes.md): the functions the tables answer through.
- [Other libraries: measured](../internals/other-libraries.md#array-api-strict): every decision in which array-api-strict differs, with the calls that show it.
