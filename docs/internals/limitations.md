# Limitations and roadmap

This page lists what shaperules does not do. The first part is what is not modelled at all. The second is the limits of what is modelled. The last is the roadmap.

Most limits show as an `Unknown` answer, or as a question that has no function to ask. One can give an answer that differs from NumPy's, and it is described below: a platform whose default integer has 32 bits.

```python
>>> import shaperules as sr

```

## Not modelled

### What a run of axes cannot do

A shape can hold a run of axes, `("*B", "n", 3)`, whose length is not known. [Runs of axes](../guide/runs.md) describes them. They are a trial, and what a run cannot do yet is this:

- A shape holds one run at most. Where an answer would need two, as `broadcast` of `(*B, n)` and `(*C, n)`, or `dot` of `(*B, 3)` and `(*B, 3, 5)`, it is `Unknown`.
- Only `broadcast`, `broadcast_to`, `matmul`, `dot`, `inner`, `outer`, `vecdot`, `tensordot`, the reductions, `index`, `swapaxes`, `moveaxis`, `expand_dims`, `stack` and `concatenate` take runs, as do the rules that broadcast through `broadcast` (`broadcast_arrays`, `where`, `clip`). Every other rule, such as `squeeze`, `diff`, `pad`, `tile`, `repeat`, `hstack`, `searchsorted` and `like`, answers `Unknown`, and `Layout`, `c_order`, `f_order`, `IntArray` and `Mask` raise `ValueError`.
- A rule never looks inside a run. An axis that is not settled, that is, not among the sizes written before the run counted from the front or after it counted from the back, gives `Unknown`. `matmul(("*B", "k"), ("k",))` is `(*B,)` at every rank and is `Unknown`.
- A result that would drop one end of a run, reorder it or turn it into 1s has no spelling and is `Unknown`: `reduce(("*B", "n"), axis=0)`, `transpose(("*B", "n"))`, `reduce(("*B",), keepdims=True)`.
- A run has no number of elements, so `reshape` and `ravel` of a shape with one have no answer.
- The one fact about a run is its least length, `rank_at_least`. Nothing can be stated about its sizes, so a reduction over a whole run that needs an element is `Unknown`.
- An index array or a mask is taken beside a run as an integer or a slice is: the items before `...` take axes before the run and those after it axes after it, so `index((7, "*Ts"), IntArray(("k",)))` is `(k, *Ts)`. An item that takes an axis of the run gives `Unknown`, since which axis it takes depends on the run's length, as an array in a key with no `...` on `(*B, 5)` does. Positions on an empty axis are refused only where the result provably holds an element, which a run never proves.

The one place a rule's own result would need a run is `squeeze` with no axis on a size that may be 1. It answers `Unknown` there.

### Indexing by arrays and masks

`index` takes an array of positions as `IntArray(shape)` and a mask as `Mask(shape, length)`, and never sees their values. Two things follow.

The values of an `IntArray` are taken to be valid positions. An index that is out of bounds is refused only on an axis of size 0, where every position is. NumPy before 2.3 lets such positions pass, with a `DeprecationWarning`, when the result has no elements; there the answer is `Unknown`, and the likely reading is the `IndexError` of the newer versions. Where the arrays may pick no element, as `IntArray(("n",))` on an axis of size 0, the answer is `Unknown` with the `IndexError` as its likely reading too: NumPy raises at every `n` from 1.

How many elements a mask selects is a name the rule makes up, unless it is given or the mask's shape holds a 0, where it is 0. Nothing ties it to the values of an array that was computed, and two `Mask` objects get two names even when they are the same mask: use the same object to say so.

### Functions with no rule

There is no hand-written rule for:

- `np.einsum`, and the products `np.matvec`, `np.vecmat`, `np.kron` and `np.linalg.multi_dot`;
- `numpy.linalg` and `numpy.fft`;
- the functions that build arrays, such as `np.zeros`, `np.arange`, `np.linspace` and `np.eye`;
- anything else not listed in [Shape rules](../guide/shape-rules.md), such as `np.take`, `np.meshgrid`, `np.append`, `np.unique`, `np.isin`, `np.interp`, `np.gradient` and sorting.

### Found rules

Five of those have a [found rule](../guide/found-rules.md) instead, one found by calling the function on small shapes and fitting a formula to each axis of the result: `numpy.kron` of two matrices, `numpy.take` with `axis=0` of a matrix by a vector of positions, `numpy.meshgrid` of two vectors, `numpy.append` with `axis=0` of two matrices, and `numpy.convolve` of two vectors in its default mode. A client finds and registers more with `functions.find_rule` and `functions.register`, for NumPy's functions or another library's.

A found rule is evidence, not a proof. It was right at a few thousand sizes up to 20, on arrays of zeros, and nothing says it is right beyond them. So `function_shape` answers `Unknown` from it, with the formula as the likely reading, never `Known`. The rule holds for the ranks and the settings it was found with only. The search finds polynomials of degree 2 at most and divisions by 2 and 3: the larger or the smaller of two sizes is not found, so `np.convolve` with `mode="same"` and `np.linalg.svd` have no rule. Where a function raises is told only by which sizes are 0, 1 or more, and which must be equal. Element types are not found.

Element-wise functions need no rule of their own. Their shape is `broadcast` of the operand shapes, and their element type is `ufunc_dtype`.

### Arguments that change the result

The rules model the positional meaning of a call and the arguments shown in their signatures. They do not model `out=`, `where=`, `dtype=` or `casting=`. `reduce_dtype("sum", "int8")` is the element type of `np.sum(a)`, not of `np.sum(a, dtype=np.int16)`.

## Limits of what is modelled

### The formula algebra

A size is an integer, a polynomial over names and floored divisions, or `ANY`. Two formulas equal for every assignment compare equal when they use only `+`, `-` and `*`. Through a division they may not:

```python
>>> sr.dim("n//2 + (n + 1)//2") == sr.dim("n")
False

```

A rule that meets the two answers `Unknown`.

Division is by a positive integer only: `n // m` is not a formula, and neither is `max` or `min` of two sizes.

Proving that two sizes differ is incomplete too. The proof is that their difference keeps one sign, `(h + 2)*(w + 2)` against `h*w`, also with each division read at the end of its range that the sign needs, `n + 1` against `n//2`; or that its terms over names are multiples of an integer that its constant is not, `2*n` against `2*m + 1`; or that one size is a power, `b*b`, of which the other, 5, is none. A difference whose terms have both signs proves nothing: `n*n` and `2*n + 1` are never equal, since `n*n - 2*n - 1` has no integer root, and `unequal` does not prove it.

A formula of more than 64 terms is `ANY`.

### Names can be zero

Proofs hold for every assignment, and 0 is a legal size. Several rules that "obviously" work are therefore `Unknown` for a plain name, with the obvious result as the likely reading. A [fact about the name](../guide/facts.md), passed as `facts=`, turns each into a proof:

| Call | Why it is not a proof | The fact that makes it one |
|---|---|---|
| `a[0]`, `a[-1]` on an axis of size `n` | Out of bounds when `n` is 0. | `at_least("n", 1)` |
| `a[1:]`, `a[:-1]` on an axis of size `n` | The length is not `n-1` when `n` is 0. | `at_least("n", 1)` |
| `a[:5]` on an axis of size `n` | The length is `5` or `n`, whichever is smaller. | `at_least("n", 5)` or `at_most("n", 5)` |
| `np.max`, `np.argmax` over an axis of size `n` | NumPy raises when `n` is 0. | `at_least("n", 1)` |
| `a.reshape(batch, -1)` | NumPy raises when `batch` is 0. | `at_least("batch", 1)` |
| `np.squeeze(a)` with a size `n` | The axis disappears when `n` is 1. | `at_least("n", 2)` |

```python
>>> f = sr.Facts().at_least("batch", 1)
>>> sr.fmt_shape(sr.reshape(("batch", 3, 4), ("batch", -1), facts=f).unwrap())
'(batch, 12)'

```

A fact says nothing about a value that is not one name, such as "`n` is not 1". Where the code guarantees a non-empty axis, writing its size as `n + 1` also turns the indexing and the reduction into proofs, with no facts:

```python
>>> sr.index(("n + 1", 4), 0)
Known(value=(4,))
>>> sr.fmt_shape(sr.index(("n + 1", 4), slice(1, None)).unwrap())
'(n, 4)'
>>> sr.reduce(("n + 1", 4), axis=0, needs_elements=True)
Known(value=(4,))

```

It does not help `reshape` with `-1`, where the sum runs into the limit of the formula algebra described above. A fact does.

Where no fact is at hand, the `Unknown` of the indexing, `reshape` and `squeeze` calls above says what each size gives, in its [cases](../guide/answers.md#the-cases), and `cases.valid` is the guard that makes it work. The reductions write no cases: their `Unknown` has a `reason` naming the size that must not be 0, and a `likely` reading.

```python
>>> answer = sr.reshape(("batch", 3, 4), ("batch", -1))
>>> print(answer.cases.valid)
batch >= 1

```

### Slices

A slice with integer bounds is `Known` where it has one length at every size the axis can take, as `a[5:2]` (0) and `a[-1::-1]` (`n`) do. Where its length depends on the size, as `a[5::-1]`'s does, the answer is `Unknown` with the length on a long axis as the likely one, 6 there, never a negative formula. The sizes the axis can take are read from its bounds only, so `a[-1:1]` on an axis of `2*n`, 0 at every even size, is `Unknown`. A slice with a negative step and a bound that is a size has `ANY` as the likely length, unless it selects nothing at every size. With integer sizes every slice is exact.

`slice_length` is precise only where one formula holds for every assignment. It does not answer with a `min` or a `max` of two formulas, so a slice whose length depends on which of two sizes is smaller is `Unknown`. Where a bound is a size, its likely length is the one on a long axis, with the axis's names far larger than the others, and 0 where the ends cross there.

The cases of such an `Unknown` give the length on each stretch of sizes, backward slices included:

```python
>>> for case in sr.index(("n",), slice(5, None, -1)).cases.expanded():
...     print(case.when, "->", sr.fmt_shape(case.then.value))
n >= 6 -> (6,)
n <= 5 -> (n,)

```

### Reductions

`reduce` is tested against `np.sum` and `np.max`. `np.prod`, `np.any`, `np.all`, `np.min` and `np.ptp` follow the same shape rule.

`np.mean`, `np.std`, `np.var`, `np.median`, `np.average`, the quantiles (`np.quantile`, `np.percentile`, `np.nanquantile`, `np.nanpercentile`) and `np.nanmedian` differ on one input. For an array with no axes they raise `AxisError` for `axis=0` and `axis=-1`, where `np.sum` accepts both; `reduce_shape` refuses it for each of them. `reduce` follows `np.sum` unless it is told otherwise, so a client that models one of these passes `scalar_axis=False`, which is tested against `np.mean`:

```python
>>> sr.reduce((), axis=0)
Known(value=())
>>> sr.reduce((), axis=0, scalar_axis=False).refusal.kind
'axis-out-of-range'

```

For arrays with at least one axis the shapes are the same either way.

`reduce_shape` takes the reduction's name and applies these differences itself. Each of its 31 names is tested against the NumPy function of that name. The quantile reductions are read for one quantile, `q` a number: an array of quantiles adds an axis in front, which is not modelled.

An axis is an integer. A bool is no axis the rules support, and raises `sr.UnsupportedArgument` ([Supported arguments](../reference/arguments.md)), also where NumPy lets one through as 0 or 1: `np.stack`, `np.swapaxes`, `np.moveaxis`, `np.expand_dims`, `np.median`, `np.quantile`, `np.percentile`, `np.average`, `np.nanmedian`, `np.nanquantile`, `np.nanpercentile`, `np.partition` and `np.diff`, which takes a bool as its `n` too.

Lists of axes in NumPy reductions, `np.bool_` `keepdims` flags and axes outside `[-2**31, 2**31 - 1]` are turned away at the gate with `sr.UnsupportedArgument` ([Supported arguments](../reference/arguments.md)), so `np.nanmedian`/`np.nanquantile`/`np.nanpercentile`'s empty-array hand-off to `np.nanmean` and NumPy 2.1 vs 2.3 `np.bool_` `keepdims` differences do not arise for supported calls. Where a call violates two or more rules at once, the rule returns `Refused` for one of them without promising which fault the library checks first.

### Python integers that do not fit

Under NumPy 2 a Python integer takes the element type of the array it meets. If its value does not fit that type, NumPy raises `OverflowError`: `np.uint8(1) + 300` is an error. Given the value, the answer says so. Given the type `int` alone, an answer that some value would change is `Unknown`, likely the answer for a value that fits:

```python
>>> sr.ufunc_dtype("add", "uint8", 300).refusal.raises
'OverflowError'
>>> sr.ufunc_dtype("add", "uint8", int).likely
Known(value='uint8')

```

The limits of that rule:

- What a value gives is read from what NumPy does at the edges of each type (`_tables.INT_PROBES`) and taken to hold between two edges. The tests check values between and beyond them, on each NumPy version in CI.
- A ufunc registered with `register_ufunc` has no table by value. A Python int there gives `Unknown`, likely the answer for a small one.
- An int NumPy holds in an object array gives `Unknown`: from `2**64`, or below `-2**63`, where nothing beside it decides its type.
- `result_type` is `np.result_type`, which does not look at a value beside an array type: `result_type("uint8", 300)` is `uint8`. `np.where` raises for that value as `np.add` does in NumPy 2.5, and gives `uint8` in 2.1; `np.clip` never raises for it.
- Under torch and JAX a Python bool given as itself, `True` or `False`, gives `Unknown` in `ufunc_dtype`, `ufunc_dtypes` and `product_dtype`: only NumPy's reading of it, an array of `bool`, is in the tables. The type `bool` answers. Where torch refuses 1, 1.0 and 1j in the bool's place, the bool is refused too, and JAX's `matmul` and `vecdot` refuse it beside a 0-d array, as they refuse every operand there.
- `result_type` of three or more operands with a Python int among them gives `Unknown` under a library whose answer depends on the int's value, as torch's does: the tables hold the int beside one operand, and torch's `result_type` takes two.
- With two Python ints, an `OverflowError` one of them meets with the other at 2 is taken to be the answer whatever the other is, and so is any error where the other changes nothing. Two that each change the answer otherwise give `Unknown`, unless they agree on the types. The tests check it for pairs of values at the edges.

### Element types

Fourteen element types are covered. `datetime64`, `timedelta64`, `longdouble`, `clongdouble`, `object`, strings, bytes and structured types answer `Unknown`.

Only NumPy's element-wise ufuncs of one or two inputs are in the tables of `ufunc_dtype`. A ufunc of another library, such as `scipy.special`, is answered once a client has registered a table for it with `dtypes.register_ufunc`; no such table is shipped. The element types of `matmul`, `vecdot`, `dot`, `inner`, `outer` and `tensordot` are `product_dtype`. Other generalized ufuncs, such as `matvec`, answer `Unknown`.

`reduce_dtype` covers sixteen reductions. The `nan` variants, such as `np.nansum`, are not among them.

The element-type rules are NumPy 2's. NumPy 1 promoted Python numbers by their value, and that is not modelled. The tables describe NumPy 2.1 and later, and the tests run on those. NumPy 2.0 differs in one place: `np.floor`, `np.ceil` and `np.trunc` of an integer or boolean array return floats there, and `ufunc_dtype` answers with the array's own type. NumPy 2.1 differs in another: `np.count_nonzero` of a whole array returns a Python int there, which promotes as a Python number does, where later versions return an `int64` scalar, and `reduce_dtype("count_nonzero", ...)` answers `int64` for both. NumPy 2.1 and 2.2 differ from the later ones in the operator `**`, which read the value of a float exponent and of an exponent with no axes there: `ufunc_dtype("power", ..., operator=True)` answers `Unknown` where they differ, likely the later versions' answer.

The tables hold the results of a 64-bit platform, where NumPy's default integer has 64 bits. `reduce_dtype("sum", "int8")` is `int64` everywhere. On a platform where NumPy's default integer has 32 bits, NumPy's own answer differs. CI runs on 64-bit Linux only.

### Results past a library's limits

NumPy refuses an array of more than 64 axes, and a size or a number of elements past its index type, `2**63 - 1` on a 64-bit platform. By default the rules answer such a result as they prove it: `sr.expand_dims((1,) * 64, 0)` is `Known` with 65 axes, and `sr.broadcast((2**62,), (2**62, 1))` is `Known`, where NumPy raises `ValueError`. Such shapes are practically never met. A client that wants them refused makes its `Dialect` with the library's limits, `sr.library("numpy", max_axes=64, max_size=2**63 - 1)`, and gets `too-many-axes` and `size-too-large` ([Refusals](../reference/refusals.md#limits)). The limits hold a `Known` shape or size, and not the likely reading of an `Unknown`. A size that is a formula is held to `max_size` by its least value, and a size that may be 0 counts as 1 in the product of the sizes other than 0, which NumPy holds to the limit even for a result with no element. A run of axes counts as no axis for `max_axes`, so a `Known` with one is not proved where the run may be long enough to pass the limit. NumPy also limits the bytes of an array it allocates, its element count times the item size, which the rules cannot see: a client divides `max_size` by the item size for a result of one element type. NumPy's `dot`, `inner`, `broadcast_shapes` and `broadcast_arrays` take an operand of at most 32 axes and raise `RuntimeError` past it, whatever the result's rank ([#163](https://github.com/sofeikov/shaperules/issues/163)); `dot` and `inner` check the operands' sizes first, and an operand with no axes passes. The same `Dialect` refuses those operands as `too-many-axes`: the limit is held with `max_axes`, off by default as the 64 axes are, since such shapes are as rarely met and `sr.broadcast` also answers for the element-wise functions, which take 64 axes an operand. Under torch and JAX the class of these refusals was not measured, and names `Exception`, and the 32 axes are NumPy's alone.

### Messages

A refusal's message is written by shaperules. It is not NumPy's message and it may change between versions. Branch on `refusal.kind`, which is stable.

### The likely reading

`Unknown.likely` is not a proof and is wrong for some assignments by construction. The tests check it only where no name is 0, 1 or equal to another, and do not check it for slices. Treat it as a reading for a diagnostic, never as a fact about a run.

`Unknown.cases`, where a rule writes them, are checked at every assignment of small sizes. Only `broadcast` (and `where`, `clip` and `broadcast_arrays`, which broadcast through it), `broadcast_to`, `matmul`, `dot`, `inner`, `vecdot`, `tensordot`, `concatenate`, `stack`, `hstack`, `vstack`, `column_stack`, `dstack`, the reductions that need an element (`reduce`, `arg_reduce`, `reduce_shape`), `diff`, `tile`, `repeat`, `pad`, `index` with integers and slices, `squeeze`, `reshape`, and `partition` and `argpartition` for their `kth` write them, and none of them does for `ANY` or a run of axes. See [Cases: design](cases.md).

## Roadmap

Nothing below has a date.

**hotkernels as a client.** The prototype of the lazy layer of [hotkernels](https://github.com/sofeikov/hotkernels), `prototypes/lazy/`, takes the shape of each call it defers from shaperules; the lazy layer is not yet part of a released hotkernels.

**Other libraries.** The rules answer for torch, JAX, MLX and array-api-strict as well as NumPy ([#31](https://github.com/sofeikov/shaperules/issues/31), closed with all ten of its sub-issues; see [Other libraries: measured](other-libraries.md)): each rule reads its library's decisions, element types and exceptions are per library, and the facade `sr.library(...)` answers for NumPy, for JAX ([#55](https://github.com/sofeikov/shaperules/issues/55)), `sr.library("jax")` in its 32-bit mode and `sr.library("jax", x64=True)` in its 64-bit mode, for torch ([#56](https://github.com/sofeikov/shaperules/issues/56)), `sr.library("torch")`, for MLX on its CPU device ([#244](https://github.com/sofeikov/shaperules/issues/244)), `sr.library("mlx")`, and for array-api-strict, the Array API standard at its version 2025.12 ([#243](https://github.com/sofeikov/shaperules/issues/243)), `sr.library("array-api-strict")`, each held against its library in CI. JAX does not answer for `partition`, `argpartition`, `broadcast_pair`, `match_pair`, `slice_length` or `function_shape` yet, nor for the calls its six bugs break ([JAX](../guide/jax.md)); torch for `partition`, `argpartition`, `flatnonzero` and `nonzero`, which it does not have as NumPy does, nor the four rules no property test checks ([torch](../guide/torch.md)); MLX for `partition` and `argpartition`, whose `kth` it reads otherwise, the functions it does not have, such as `dot` and the stack family, the four rules no property test checks, nor the calls its four bugs break ([MLX](../guide/mlx.md)); array-api-strict for the functions the standard does not have, such as `dot`, `pad` and the stack family, `nonzero` and the four rules no property test checks, and its answers are for its flags at their defaults ([array-api-strict](../guide/array-api-strict.md)). Under MLX the likely reading of `concatenate` of runs of axes whose ranks differ, while the axis is out of range at the run's length, is `join-rank`, `ValueError`, where MLX raises `IndexError` for the axis ([#250](https://github.com/sofeikov/shaperules/issues/250)). Python numbers are judged by value under each library ([#57](https://github.com/sofeikov/shaperules/issues/57)), and operators and 0-d operands are answered for each ([#58](https://github.com/sofeikov/shaperules/issues/58)): `operator=True` and `sr.dtypes.ZeroD`. What is left `Unknown` there, and has no issue yet: an operator of Python numbers alone, which is Python's own; under torch, `result_type` of three or more operands with a 0-d one, which `torch.result_type` does not take; under JAX, `power` with an integer 0-d exponent, which answers by whether the call is traced, a 0-d operand of `matmul` or `vecdot` beside a Python number, and a Python bool given as itself beside a 0-d operand, as beside any other. Each library takes the argument forms its functions take, fewer than NumPy's where they take fewer ([Supported arguments](../reference/arguments.md#under-torch-and-jax)); under JAX that is measured for the reductions' axes alone, which it hashes, and the other arguments that name axes take NumPy's forms there.

**More rules.** [numty](https://github.com/sofeikov/numty), where these rules came from, has rules for more of NumPy than shaperules does. They are candidates to move here. The items on this page that are candidates for later versions:

- `max` and `min` of sizes in the formula algebra;
- rules for `einsum`, `numpy.linalg`, `numpy.fft` and the array constructors;
- found rules: an answer decided and not only tested (the sizes that suffice, which [From tested to proven](deciding.md) computes for `broadcast`, `index` and `reduce`), an axis as a parameter of the rule, a run of leading axes, where a function raises as the cases of an `Unknown`, and the element types of a function that is not a ufunc;
- layouts: more proofs that two views do not overlap, and that a loop in place is safe or not, loops in place in orders other than C order, the layout of an element-wise result, and reshaping in Fortran order (see [Layouts: design](layouts.md));
- runs of axes in the rules outside the trial, and the number of elements of a run (see [Runs of axes: design](runs.md));
- the cases of an `Unknown` in the rules outside the trial, and facts that hold a condition such as `n != 1` (see [Cases: design](cases.md)).

A rule is added only with a test that holds it against NumPy for every assignment of small sizes, as [Checked against NumPy](checked-against-numpy.md) describes. [Development](../contributing.md) says how to add one.
