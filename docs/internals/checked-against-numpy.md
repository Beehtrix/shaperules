# Checked against NumPy

shaperules does not need NumPy to run. Its tests do. In the tests NumPy is the oracle: the reference whose answer is taken as correct. Every claim a rule makes is compared with what a real NumPy call does.

This page says what is compared, how, and on which versions, for a reader deciding how far to trust an answer. It ends with two things the oracle found while the library was being written, and with [what the tests do not show](#what-this-does-not-show). How the rules answering for JAX and torch are held against those libraries is on [Other libraries: measured](other-libraries.md).

```python
>>> import shaperules as sr

```

## What each answer claims

The three answers claim different things, so they are checked differently.

| Answer | Claim | Check |
|---|---|---|
| `Known(shape)` | NumPy succeeds and returns exactly this shape, for every assignment. | The real call must succeed and return that shape, for every assignment tried. |
| `Refused` | NumPy raises the named exception, for every assignment. | The real call must raise an exception of that class, for every assignment tried. |
| `Unknown` | Nothing. | Nothing, except for its likely reading. See [below](#the-likely-reading). |

An `ANY` in a `Known` shape matches any size on that axis. The number of axes must still be right.

## The shape rules

The shape rules are property-tested with [Hypothesis](https://hypothesis.readthedocs.io/), a library that generates test inputs. The machinery is in `tests/oracle.py` and the tests are in `tests/test_shape_rules.py`.

One test run goes like this:

1. Hypothesis draws shapes whose sizes are formulas over three names, `k`, `m` and `n`. A size is an integer from 0 to 4, a name, or a small formula: `n+2`, `n-1`, `3*n`, `2*n+1`, `(n+1)//2`, `n//3+1`, `n*m`, `n+m`, `n*m+2`, `(n+2)*m`, `m*(n//2)`.
2. The test asks the rule and keeps its answer.
3. For every assignment of the sizes 0, 1, 2 and 3 to the names, the test turns the formulas into integers, builds real arrays of those shapes and makes the NumPy call.
4. The rule's answer is held against each real result, as in the table above.

Sizes 0 to 3 are few, and they are the ones that matter. Shape rules have their special cases at 0 and 1, and with three names every pattern of equal and unequal names occurs. An assignment that makes a formula negative is skipped, since no array has that shape. So is one that makes a size larger than 12.

A drawn size can also be a hidden name. The rule is given `ANY` in its place, and the oracle gives the hidden name every size. This checks that a rule claims nothing about a size it was told nothing about.

When every size drawn is an integer, the test also requires that the answer is not `Unknown`, except where the shapes do not decide what NumPy does. There the answer turns on the element type, as for `nanmean`, `nanstd` and `nanvar` of an array with no axes at axis 0 or -1, or on the NumPy version, as for `median` and the quantile reductions over several axes or none with an empty axis kept, and `tensordot` with an axis named twice and one out of range. Those tests hold the `Unknown` against each element type, or against the NumPy installed. Under JAX and torch an `Unknown` is also allowed where a guard keeps a bug of the library, or where the profile leaves a behaviour of torch unmodelled on purpose (`UNKNOWN_BY_DESIGN` in `tests/oracle.py`).

Each rule is checked against this call:

| Rule | NumPy call |
|---|---|
| `broadcast` | `np.broadcast_shapes(*shapes)` |
| `matmul` | `np.matmul(a, b)` |
| `reduce` | `np.sum(a, axis=axis, keepdims=keepdims)` |
| `reduce` with `needs_elements=True` | `np.max(a, axis=axis, keepdims=keepdims)` |
| `arg_reduce` | `np.argmax(a, axis=axis, keepdims=keepdims)` |
| `cumulative` | `np.cumsum(a, axis=axis)` |
| `transpose` | `np.transpose(a, axes)` |
| `swapaxes` | `np.swapaxes(a, axis1, axis2)` |
| `moveaxis` | `np.moveaxis(a, source, destination)` |
| `squeeze` | `np.squeeze(a, axis=axis)` |
| `expand_dims` | `np.expand_dims(a, axis)` |
| `reshape` | `np.reshape(a, newshape)`, with no, one or two sizes of `-1` |
| `concatenate` | `np.concatenate(arrays, axis=axis)` |
| `stack` | `np.stack(arrays, axis=axis)` |
| `hstack`, `vstack`, `dstack`, `column_stack` | The NumPy function of the same name |
| `index` | `a[key]`, for keys of integers, slices, `None` and `...`; index arrays, masks, lists and bools are held in `tests/test_advanced_indexing.py` |
| `dot`, `inner`, `outer` | `np.dot(a, b)`, `np.inner(a, b)`, `np.outer(a, b)` |
| `tensordot` | `np.tensordot(a, b, axes)` |
| `vecdot` | `np.vecdot(a, b, axis=axis)` |
| `broadcast_to` | `np.broadcast_to(a, shape)` |
| `broadcast_arrays` | `np.broadcast_arrays(*arrays)` |
| `where` | `np.where(condition, x, y)` |
| `clip` | `np.clip(a, low, high)` |
| `like` | `np.zeros_like(a, shape=shape)` |
| `pad` | `np.pad(a, pad_width, mode=mode)` |
| `diff` | `np.diff(a, n=n, axis=axis)` |
| `tile` | `np.tile(a, reps)` |
| `repeat` | `np.repeat(a, repeats, axis=axis)` |
| `searchsorted` | `np.searchsorted(a, v)` |
| `partition` | `np.partition(a, kth, axis=axis)` and `np.argpartition(a, kth, axis=axis)` |
| `reduce_shape(name, ...)` | The NumPy function of that name, each of `reduce_shape_names()`, on a float64 array and an int8 one |

Axes are drawn from a range wider than any shape drawn, so many of them are out of range. Axis arguments are drawn as `None`, as one integer and as a tuple, wherever NumPy takes all three. `broadcast`, `matmul`, `dot`, `tensordot`, `vecdot`, `index`, `broadcast_to`, `pad`, `tile`, `repeat`, `partition` and `argpartition`, and `reduce_shape` by name, have a second test each on shapes of plain integers.

By default each test draws 400 examples, which keeps the suite to seconds. A long run draws more:

```sh
SHAPERULES_EXAMPLES=20000 uv run pytest
```

### Runs of axes

The rules that take [runs of axes](../guide/runs.md) have a second set of tests, in `tests/test_runs.py`, with the same oracle. A shape there may hold `*B`, `*C`, or `*H`, a hidden run given to the rule as `ANY_RUN`. On top of the sizes of the names, the oracle gives a run every tuple of length 0 to 3 with sizes 0 to 3, which is 85 tuples. With two runs in one example, each gets every tuple of length 0 to 2 and one tuple of length 3 drawn by Hypothesis. A `Known` or `Refused` answer must hold at every one of them. The likely reading of an `Unknown` is checked with runs of length 3 and sizes from 10 up. These tests draw 150 examples each, and `SHAPERULES_RUN_EXAMPLES` draws more.

### Repairs

Each [repair](../guide/repairs.md) is a proof that an edited call works, and `tests/test_repairs.py` holds it to NumPy as a `Known` is held. Hypothesis draws a rule and its operands, with or without a run. Every repair returned is then made to real arrays with NumPy's own `expand_dims`, `swapaxes`, `moveaxis` and `squeeze`, and the operands exchanged where it says so. This is done at every assignment of the sizes 0 to 3 to the names, and of the 85 small tuples to a run. The edited arrays must have the shapes the repair states, and the NumPy call must succeed with its result. A second test starts from a call one edit away from a proven one, with that edit made by the rules `expand_dims`, `swapaxes`, `moveaxis` and `squeeze`. With the proven result as `expect`, the edit must be among the repairs, unless the call is proven as written.

### Deciding sets

For `broadcast`, `index` and `reduce`, the tests in `tests/test_deciding.py` go further. From each question and its answer they compute a finite set of assignments, with sizes past 3 where the question needs them, such that a `Known` or `Refused` answer that agrees with NumPy on all of them agrees with NumPy at every assignment. The proof, and the one assumption about NumPy it rests on, are on [From tested to proven](deciding.md). The cases of an `Unknown` are held at an assignment in every piece of the question.

### The likely reading

`Unknown.likely` is not a proof, so it cannot be checked for every assignment. It is checked where its assumptions hold: no name is 0 or 1, and no two names are equal. The test evaluates the shapes at `k = 7`, `m = 8`, `n = 9` and makes the NumPy call. A likely refusal must be an exception of the named class. A likely shape must be the shape NumPy returns, when NumPy returns one.

Two cases are left out. The likely reading of a slice assumes the axis is longer than the bounds of the slice, whatever they are, so `index` is not checked this way. Shapes with a hidden name are not checked this way either.

### Layouts

The layout rules have their own tests, with the same assignments. In `tests/test_layout.py` a chain of views is made on `np.arange(size).reshape(shape)`, and a `Known` layout must give the data pointer and the strides NumPy gives, wherever they find an element. In `tests/test_overlap.py` two chains are made on one such array, and a `Known` answer of `overlap` must be what `np.shares_memory` says for every assignment the facts allow. The likely reading of `overlap` is `True` by design, the safe side, and is not checked. In `tests/test_in_place.py` the two chains are a target and an operand. Since each element of the base holds its own address, the target's values in C order are the addresses a loop over it writes, and the operand's, broadcast by NumPy's assignment, the addresses it reads. A `Known` answer of `in_place` must agree with whether some step reads an address an earlier step wrote, or two steps write one address from two; layouts of known sizes with any strides, made with `as_strided`, give targets that hold an element twice; for `Known(True)` the loop run in one pass must leave the buffer as NumPy's `target[...] = 3 * operand + 1` does; and `Refused` must be NumPy's assignment raising. The likely reading of `in_place` is `False` by design, and is not checked.

### Arguments and two faults

Two matrices hold how a rule reads its arguments, which the property tests draw only as integers. `tests/test_argument_matrix.py` gives every argument that takes an integer, axes, a shape, a count, a width, `kth` or `keepdims` each spelling of `tests/matrices.py`: Python and NumPy integers, 0-d and 1-d arrays of integers, uint64, bools and floats, bools, floats, text, bytes, a `range`, a set, dict keys, an `int` subclass, an `IntEnum`, objects with only `__index__` or `__int__`, and the limits of a C int, an intp and a uint64 on both sides. `tests/test_fault_pairs.py` makes each rule's calls with two faults, in two arguments, or as two items of one sequence in both orders, and where NumPy's error is the error of one fault alone, the refusal must be the one the rule gives for that fault alone. Both hold the answer against NumPy's own call: `Known` its shape, `Refused` its class, and a rule may raise `TypeError` or `ValueError` itself only where NumPy raises too, for a question that is malformed. The families that fail today are listed in each file with their issues, and the differences the documentation gives, such as a bool axis, apart from them.

## The size algebra

Every rule rests on the arithmetic and the comparisons of sizes. These have their own property tests in `tests/test_dims.py`, checked for every assignment of the sizes 0 to 4 to the three names:

- `add`, `sub`, `mul` and `floordiv` on formulas give the same number as the arithmetic on the values, unless they answer `ANY`.
- The quotient of `exact_div`, times the divisor, is the dividend.
- Where `equal` says yes, the values are equal for every assignment. Where `unequal` says yes, they differ for every assignment.
- `at_least`, `at_most` and `can_be` hold for every assignment.
- `parse(fmt(size))` is the same size, and so is a form rebuilt from its `repr`.
- `substitute` agrees with evaluating the formula.

## The element types

There are few enough element types to try everything. `tests/test_dtypes.py` compares with NumPy exhaustively:

| What | Compared with | How many |
|---|---|---|
| `result_type` of one operand, of two, and of three different ones, drawn from the fourteen types and the Python types `int`, `float`, `complex`, `bool` | `np.result_type` | 18, 324 and 4,896 calls |
| Promotion of four array types | `np.result_type` | 38,416 calls |
| `can_cast` under each of the five casting rules | `np.can_cast(a, b, casting)` | 196 pairs per rule, 980 in all |
| `ufunc_dtypes`, every ufunc with every operand type, Python numbers included | The ufunc, called on arrays of one element | 13,702 calls on NumPy 2.5.5 |
| `reduce_dtype`, every reduction with every element type | The reduction, called on an array | 224 calls |
| `ufunc_dtypes` with a Python int by value: every ufunc, each place, beside each operand type, at 142 values at, between and beyond the edges of the types | The ufunc | 190,280 calls |
| The same with two Python int values, 14 of each | The ufunc | 7,448 calls |
| The type `int`, where the answer is `Known` or `Refused` | Every value above | |
| `ufunc_dtypes` with a Python float or complex by value, against its type | The ufunc | 17,696 calls |
| `result_type` and `product_dtype` with Python numbers and bools by value | `np.result_type`, the product | 1,168 and 14,464 calls |

A refusal is checked like an answer: where the rule says `Refused`, NumPy must raise, and the class the refusal names (`raises`) must be the one NumPy raises; where NumPy raises, the rule must say `Refused`. A ufunc's or `result_type`'s refusal is `TypeError`, and a Python int, float, complex or bool beside `matmul` or `vecdot` is refused with `ValueError` (`matmul-scalar`, `vecdot-scalar`), as NumPy raises. With a Python int by value, `Refused` must be the exception NumPy raises (`TypeError`, `OverflowError` or `ValueError`), and an answer may be `Unknown` only where NumPy's result is a type that is not covered.

## The tables

What a ufunc returns for its operand types is not computed by shaperules. It is read from `src/shaperules/_tables.py`, a file generated by `tools/generate_tables.py`. The generator asks the installed NumPy for every ufunc and every combination of operand types and writes the answers down. [Design](design.md#tables-for-what-a-ufunc-returns) explains the choice. The promotion of two types, `can_cast` and a Python number beside an array are read the same way, from `src/shaperules/_libraries/numpy_types.py`.

A generated file can go stale. Two tests in `tests/test_tables.py` prevent that:

- The generator is run again on the NumPy under test, and every ufunc and reduction that both the fresh tables and the shipped ones know must agree cell for cell. A ufunc that only one side knows is skipped, which lets the same file be tested on an older NumPy that lacks a newer ufunc.
- On the NumPy version that produced the shipped tables, the shipped tables must cover exactly the ufuncs the generator finds.
- The tables of Python ints by value are compared the same way, ufunc by ufunc, with each profile written out.

Two in `tests/test_element_types.py` do the same for NumPy's element types: every table is asked again, and the fold of the promotion of two is held to `np.result_type` on each of the 16,369 sets of two or more types and on 1,080 mixes of types and Python numbers.

So the tables cannot differ from a supported NumPy without a failing test.

## Versions

On a push to `main`, CI runs the whole suite on these combinations. A pull request runs the two ends, Python 3.11 with NumPy 2.1 and Python 3.14 with the latest:

| Python | NumPy |
|---|---|
| 3.11 | 2.1 |
| 3.12 | 2.1 |
| 3.13 | 2.1 |
| 3.11 | latest |
| 3.13 | latest |
| 3.14 | latest |

NumPy 2.1 is the oldest version the tables describe, and the same tables have to agree with every version after it. NumPy 2.0 is left out for one difference the table test found on its first run in CI: there `np.floor`, `np.ceil` and `np.trunc` of an integer or boolean array return a float array, and from 2.1 on they return the array's own type.

A separate job builds the wheel and installs it into an environment with no NumPy. It checks that importing shaperules does not import NumPy, then asks it a few questions: a `matmul` shape, a `result_type` and the found rule of `numpy.kron`. That is the check behind "no NumPy installed".

CI also runs `ruff` and `mypy --strict` on the package. The jobs that hold the rules against other libraries, the `libraries` comparison and the profile and property tests of JAX and of torch, are described in [Other libraries: measured](other-libraries.md) and [Development](../contributing.md#compare-with-torch-and-jax).

## The examples

Every Python example in the README and on these pages is a doctest: a session of `>>>` lines with the expected output under them. `pytest` collects the Markdown files and runs them with the unit tests, so an example that stops being true fails the build.

## What the oracle found

Two of the rules exist in their present form because the comparison with NumPy failed on the obvious version.

### Promotion is not a pairwise fold

The obvious way to promote several element types is to promote the first two, then the result with the third, and so on. For two types the rule is well known. Folding it over a list looks safe.

The exhaustive comparison over triples says it is not. `np.result_type` of `int8`, `uint8` and `float16` is `float16`. Folding gives `float32`:

```python
>>> from shaperules import dtypes

>>> dtypes.promote("int8", "uint8")
'int16'
>>> dtypes.promote("int16", "float16")
'float32'
>>> sr.result_type("int8", "uint8", "float16").value
'float16'

```

`int8` and `uint8` both fit in `float16`, so `float16` holds all three. The fold loses that. It first widens the two integers to `int16`, and `int16` does not fit in `float16`. The fold even depends on the order of the operands:

```python
>>> dtypes.promote(dtypes.promote("int8", "float16"), "uint8")
'float16'

```

NumPy works the answer out over all the operands at once. `shaperules.dtypes.promote_all`, which is NumPy's profile's fold in `result_type`, folds `promote` over the operands sorted by kind, complex first, then float, the integers and bool, and that equals NumPy's answer on every one of the 16,383 sets of the fourteen types; `tests/test_dtypes.py` checks each. Folded in the order given, of the 2,744 ordered triples of array types, the fold is wrong for 14:

```python
>>> from itertools import product

>>> wrong = [
...     (a, b, c)
...     for a, b, c in product(sr.DTYPES, repeat=3)
...     if dtypes.promote(dtypes.promote(a, b), c) != dtypes.promote_all([a, b, c])
... ]
>>> len(wrong)
14
>>> wrong[0]
('int8', 'uint8', 'float16')

```

Fourteen in 2,744 is rare enough to survive a test that tries a handful of cases by hand. It does not survive a test that tries all of them.

### Axis 0 of an array with no axes

An array with no axes has no axis 0. So `axis=0` should be out of range for it, and that is what the axis check said at first.

The oracle disagreed. NumPy accepts a single `axis=0` or `axis=-1` for an array with no axes in `np.sum`, `np.max`, `np.squeeze` and `np.argmax`. The axis names nothing and the call succeeds. The same axis inside a tuple is out of range:

```python
>>> import numpy as np

>>> scalar = np.zeros(())
>>> np.sum(scalar, axis=0).shape
()
>>> np.sum(scalar, axis=(0,))
Traceback (most recent call last):
    ...
numpy.exceptions.AxisError: axis 0 is out of bounds for array of dimension 0

```

The rules follow NumPy on both:

```python
>>> sr.reduce((), axis=0)
Known(value=())
>>> sr.reduce((), axis=(0,)).refusal.raises
'AxisError'
>>> sr.squeeze((), axis=-1)
Known(value=())
>>> sr.arg_reduce((), axis=0)
Known(value=())

```

This is not a case one thinks of testing by hand. It was found because the test draws shapes with no axes, and axes of every small value, as a matter of course.

## What this does not show

For `broadcast`, `index` with integers and slices, and `reduce`, a `Known` or `Refused` answer to a question the tests draw is decided: agreeing with NumPy on the question's deciding set is proven to mean agreeing at every assignment. What is trusted there is a line per NumPy call saying what it compares, and that line is tested on its own at sizes up to 1000. About 3% of those answers to `broadcast` are left undecided, where NumPy compares two sizes whose equality the argument cannot solve, such as `n*m` and `k`. [From tested to proven](deciding.md) has the details.

Everything else is checked at the sizes 0 to 3 for three names: the other rules, the cases and likely readings of `Unknown`, runs and facts. There, a claim that fails only at larger sizes, or with more names, would not be caught. The rules are written to be proofs, and those tests are evidence for that, not a second proof. Neither kind of test reaches beyond the NumPy versions in the table, on 64-bit Linux.

The NumPy functions in the table are the ones each rule is held against. A function with the same shape rule that is not in the table has not been compared. [Limitations](limitations.md#reductions) names one place where that matters.
