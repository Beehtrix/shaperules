<h1 align="center">shaperules</h1>

<p align="center">
  <b>The shape and dtype of a NumPy, JAX, torch or MLX call, before it runs.</b><br>
  Answers that hold for every <code>n</code>, not only the one you tested. Pure Python, no dependencies.
</p>

<p align="center">
  <a href="https://sofeikov.github.io/shaperules/"><b>Documentation</b></a> ·
  <a href="https://sofeikov.github.io/shaperules/get-started/">Get started</a> ·
  <a href="https://sofeikov.github.io/shaperules/playground/">Playground</a> ·
  <a href="https://sofeikov.github.io/shaperules/guide/jax/">JAX</a> ·
  <a href="https://sofeikov.github.io/shaperules/guide/torch/">torch</a> ·
  <a href="https://sofeikov.github.io/shaperules/guide/mlx/">MLX</a> ·
  <a href="https://sofeikov.github.io/shaperules/guide/array-api-strict/">Array API</a> ·
  <a href="https://sofeikov.github.io/shaperules/internals/limitations/">Limitations</a>
</p>

<p align="center">
  <a href="https://github.com/sofeikov/shaperules/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/sofeikov/shaperules/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://pypi.org/project/shaperules/"><img alt="PyPI" src="https://img.shields.io/pypi/v/shaperules"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue">
  <img alt="No dependencies" src="https://img.shields.io/badge/dependencies-none-blue">
  <img alt="MIT licence" src="https://img.shields.io/badge/license-MIT-green">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/sofeikov/shaperules/main/docs/assets/hero.svg" width="920" alt="A Python session with only shaperules imported. A slice of an (n, 3) array is proven to have the shape ((n+1)//2, 3). A reshape with -1 is in doubt because the batch may be empty, and is proven once the batch is said to hold a row. A broadcast that does not fit comes back with the edit that fixes it. NumPy and JAX give different element types for the same operands, and torch keeps an axis where NumPy raises ValueError.">
</p>

Nothing in that session made an array, and nothing but shaperules was imported. Each rule takes the shapes or element types of the operands and answers for the result. A size can be an integer, a name such as `n`, a formula such as `2*n+1`, or unknown, and an answer about names holds for every value they can take.

The second answer is the one a test would have missed. `reshape(batch, -1)` of `(batch, 28, 28)` works for every batch but an empty one, where NumPy cannot give `-1` a value. So the rule does not claim a shape: it says what the answer depends on, and proves it once it is told the batch holds a row.

<details>
<summary>The same session as text</summary>

```python
>>> import shaperules as sr

# Sizes can be names. The answer is a formula, proven for every n.
>>> sr.fmt_shape(sr.index(("n", 3), slice(None, None, 2)).unwrap())
'((n+1)//2, 3)'

# It does not guess. An empty batch breaks this reshape: tell it what you know.
>>> sr.reshape(("batch", 28, 28), ("batch", -1)).reason
'reshape: batch must not be 0 for -1 to have a value'
>>> some = sr.Facts().at_least("batch", 1)
>>> sr.fmt_shape(sr.reshape(("batch", 28, 28), ("batch", -1), facts=some).unwrap())
'(batch, 784)'

# A call that does not fit comes back with the edit that fixes it.
>>> [str(r) for r in sr.repairs(sr.broadcast, [("n",), ("n", "k")], expect=("n", "k"))]
['operand 0: add an axis of size 1 at -1']

# One question, three libraries, none of them installed.
>>> jax, torch = sr.library("jax"), sr.library("torch")
>>> sr.result_type("int64", "float32").value, jax.result_type("int64", "float32").value
('float64', 'float32')
>>> sr.squeeze((3, 4), 0).refusal.raises, torch.squeeze((3, 4), 0)
('ValueError', Known(value=(3, 4)))

```

</details>

## Install

```sh
pip install shaperules
```

```sh
uv add shaperules
```

It needs Python 3.11 or later and installs nothing else. To try it with nothing installed at all, the [playground](https://sofeikov.github.io/shaperules/playground/) runs the rules in the browser.

## Who it is for

- **Type checkers and linters.** A static tool cannot run the code it reads. It asks a rule for the shape of each call and reports the ones NumPy would refuse. [numty](https://github.com/sofeikov/numty), a mypy plugin that checks NumPy shapes, takes its size algebra and its dtype promotion from shaperules.
- **Lazy and graph layers.** A library that records calls and computes them later needs the shape and element type of each result without computing it, and must agree with NumPy exactly. It acts on the proofs and asks NumPy for the rest.
- **Code that moves between NumPy, JAX, torch and MLX.** The four libraries disagree about element types, about what they refuse and sometimes about shapes. The same question can be put to each, with none of them installed, and to array-api-strict, for code written against the Array API standard that should run on all of them.

## Three answers, two of them proofs

Every rule answers one of three things:

- `Known(value)`: the result, proven for every value the names can take.
- `Refused(refusal)`: NumPy raises, for every value the names can take. The refusal names its kind and the exception class.
- `Unknown(reason, likely)`: it depends on sizes the rule was not told. `likely` is a best reading for a caller that wants one, and is not a proof.

```python
>>> import shaperules as sr

>>> sr.broadcast((8, 1, 3), (5, 3))
Known(value=(8, 5, 3))

>>> refused = sr.matmul((2, 3), (4, 5))
>>> refused.refusal.kind, refused.refusal.raises
('matmul-core', 'ValueError')

>>> doubt = sr.broadcast(("n",), (3,))
>>> doubt.reason
'sizes at axis -1 must be equal or 1: n and 3'
>>> doubt.likely
Known(value=(3,))
>>> print(doubt.cases.valid)
n == 3 or n == 1

```

The last call is valid when `n` is 3 or 1 and raises in NumPy otherwise, so nothing is proven. A caller that must agree with NumPy exactly acts on `Known` and `Refused` and asks NumPy for the rest. A caller such as a type checker can carry on with `likely`. Some rules also give the cases as data: `cases.valid` is the condition under which NumPy does not raise, printed as Python, for a run-time guard. See [The three answers](https://sofeikov.github.io/shaperules/guide/answers/) and [Writing a client](https://sofeikov.github.io/shaperules/guide/clients/).

## Why trust it

NumPy is not needed to use shaperules. It is used by the tests, where it is the reference every answer is held against.

- **Every shape rule is held to NumPy.** [Hypothesis](https://hypothesis.readthedocs.io/) draws shapes whose sizes are formulas over a few names. The test asks the rule, then makes the real NumPy call for every assignment of the sizes 0 to 3 to those names. A `Known` answer must be NumPy's shape every time, and a `Refused` answer must be an exception of the named class every time.
- **Three rules are decided, not sampled.** For `broadcast`, `index` with integers and slices, and `reduce`, the test also computes from each question a finite set of assignments on which agreeing with NumPy is proven to mean agreeing at every assignment. See [From tested to proven](https://sofeikov.github.io/shaperules/internals/deciding/).
- **Element types are compared cell by cell.** Promotion is compared with `np.result_type` for every single operand, every pair, every triple of different operands, and every combination of four array types. Every cell of every ufunc table and every reduction is compared with the NumPy call it stands for, and a test generates the tables again on the NumPy under test and fails on any difference.
- **JAX, torch, MLX and array-api-strict are measured, not assumed.** Of the 61 rules and helpers, 55 answer for JAX, in both of its modes, 53 for torch, 47 for MLX and 44 for array-api-strict. CI holds each of them against the library itself, and a rule a library does not hold answers `Unknown` and says why.
- **Two ends of NumPy 2.** CI runs the suite on NumPy 2.1, the oldest version modelled, and on the latest, and installs the wheel into an environment with no NumPy to check that it answers there.
- **Every example is a test.** Each example in this README and in the documentation is run by the test suite.
- **A question over integer sizes costs about a microsecond.** `sr.broadcast((1000, 500), (500,))` takes 0.79 µs where `np.broadcast_shapes` takes 0.82 µs on the same machine, with no compiled core. A question about names takes the general path, about 8 µs for a broadcast. See [Performance](https://sofeikov.github.io/shaperules/internals/performance/).

The full account is in [Checked against NumPy](https://sofeikov.github.io/shaperules/internals/checked-against-numpy/).

## A short tour

### Preconditions of a chain

The shape rules answer one call at a time. `sr.requires` walks a whole chain of calls along each step's cases and returns the exact precondition on the input sizes under which none of them raises — printed as Python, and decomposed into equivalence classes, solved formulas, bounds and divisibility checks for signature inference.

```python
>>> from shaperules.chains import Chain, Ref, Step

>>> mlp = Chain(
...     inputs={"x": ("n", "d"), "w": ("e", "h"), "bias": ("g",)},
...     steps=[
...         Step("matmul", Ref("x"), Ref("w")),
...         Step("broadcast", Ref(0), Ref("bias")),
...         Step("reduce_shape", "max", Ref(1), axis=-1),
...     ],
... )
>>> pre = sr.requires(mlp)
>>> print(pre.guard)
(d == e and h >= 2 and (g == 1 or g == h)) or (d == e and g >= 1 and h == 1)
>>> pre.complete
True
>>> parts = pre.paths[0].parts(generic=True)
>>> [sorted(group) for group in parts.same], parts.bounds
([['d', 'e'], ['g', 'h']], Facts(h >= 2))

```

It catches paths a hand-written check misses — above, when `h == 1` the bias stretches over `h`, so `max` needs `g >= 1` rather than `h >= 1`. It reduces symbolic common factors in `reshape(..., -1)`, tracks memory layouts with `no_copy=True` to guarantee no `reshape` or `ravel` copies under NumPy, and runs under `sr.library(...).requires` with each library's own semantics:

```python
>>> attn = Chain(
...     inputs={"x": ("b", "s", "d")},
...     steps=[
...         Step("reshape", Ref("x"), ("b", "s", 4, -1)),
...         Step("transpose", Ref(0), (0, 2, 1, 3)),
...     ],
... )
>>> print(sr.requires(attn).guard)
b*s >= 1 and d % 4 == 0

>>> t_flat = Chain(
...     inputs={"x": ("m", "n")},
...     steps=[Step("transpose", Ref("x")), Step("reshape", Ref(0), (-1,))],
... )
>>> print(sr.requires(t_flat, no_copy=True).guard)
n == 0 or m == 0 or n == 1 or (n >= 2 and m == 1)

```

See [Preconditions of a chain](https://sofeikov.github.io/shaperules/guide/requires/).

### Repairs

When a call is refused or in doubt, `repairs` finds the small edits of its operands after which it is proven, such as an axis that was not added or two axes the wrong way round. A matrix product of two `(n, k)` matrices works only when `n` equals `k`:

```python
>>> for repair in sr.repairs(sr.matmul, [("n", "k"), ("n", "k")])[:2]:
...     print(sr.fmt_shape(repair.result), "after", repair)
(k, k) after operand 0: swap axes -2 and -1
(n, n) after operand 1: swap axes -2 and -1

```

A caller that knows the shape it wants passes it as `expect` and gets only the repairs with that result. See [Repairs](https://sofeikov.github.io/shaperules/guide/repairs/).

### Graph repairs and zero-copy adapters

`sr.repair_graph` fixes a whole `Chain` rather than a single call. It propagates shape demands backward from the sink and failing nodes, solves upstream parameter edits (`StepEdit`), inserts adapters on blamed edges (`EdgeEdit`), and checks every candidate forward through the active library's rules.

```python
>>> broken = Chain(
...     inputs={"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
...     steps=[
...         Step("reduce", Ref("x"), axis=-1, keepdims=False),
...         Step("broadcast", Ref(0), Ref("x")),
...         Step("matmul", Ref(1), Ref("w")),
...     ],
... )
>>> str(sr.repair_graph(broken, expect=("B", "H", "T", "K"))[0])
'node 0 (reduce): keepdims False -> True'

>>> swapped = Chain(
...     inputs={"x": ("B", "T", "D"), "w": ("K", "D")},
...     steps=[Step("matmul", Ref("x"), Ref("w"))],
... )
>>> str(sr.repair_graph(swapped, expect=("B", "T", "K"))[0])
'edge w -> node 0[1]: swapaxes(0, 1)'

```

For standalone shape transitions, `sr.synthesize_adapter` factors symbolic dimensions into prime and polynomial tokens. It builds minimal `reshape`, `transpose`, `swapaxes`, `moveaxis`, `squeeze`, and `expand_dims` pipelines, and proves whether NumPy runs the pipeline without copying (`adapter.view`).

```python
>>> adapter = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))[0]
>>> str(adapter), adapter.view
('reshape((B, T, H, D)); swapaxes(1, 2)', Known(value=True))

```

See [Graph repairs](https://sofeikov.github.io/shaperules/guide/graph-repairs/) and [Adapters](https://sofeikov.github.io/shaperules/guide/adapters/).

### Matching shapes

The rules work forward from symbolic shapes. `match_shapes` works the other way: given patterns and concrete array shapes, it binds every name and run, solves single-name linear formulas such as `2*c`, and names the conflicting axis when they do not fit.

```python
>>> sr.match_shapes(
...     {"x": ("*B", "2*c"), "w": ("c", "out")},
...     {"x": (4, 8, 6), "w": (3, 16)},
... )
Known(value=Bindings(dims={'c': 3, 'out': 16}, runs={'B': (4, 8)}))
>>> print(sr.match_shapes(
...     {"x": ("*B", "2*c"), "w": ("c", "out")},
...     {"x": (4, 8, 5), "w": (3, 16)},
... ).refusal)
x axis 2: 5 is not 2*c for any size c: c would be 5/2

```

See [Matching shapes](https://sofeikov.github.io/shaperules/guide/matching/).

### Facts about names

A name stands for any size, 0 included, so `a[0]` of an `(n, 4)` array is not proven: it fails when `n` is 0. A caller that knows more says so, and every shape rule takes it:

```python
>>> sr.index(("n", 4), 0)
Unknown(reason='index 0 needs n to be at least 1', likely=Known(value=(4,)))
>>> sr.index(("n", 4), 0, facts=sr.Facts().at_least("n", 1))
Known(value=(4,))

```

See [Facts about names](https://sofeikov.github.io/shaperules/guide/facts/).

### One question, four libraries

`sr.library("jax")`, `sr.library("torch")` and `sr.library("mlx")` return the same rules, under the same names and signatures, answering for that library: its shapes, its element types and the exceptions it raises. None of them needs to be installed.

| | NumPy | JAX | torch | MLX |
|---|---|---|---|---|
| `int64` with `float32` | `float64` | `float32` | `float32` | `float32` |
| `int32 / int32` | `float64` | `float32` | `float32` | `float32` |
| `sum` of `int8` | `int64` | `int32` | `int64` | `int32` |
| `squeeze` of `(3, 4)` at axis 0 | `ValueError` | `ValueError` | `(3, 4)` | `ValueError` |
| `a[::-1]` of `(5,)` | `(5,)` | `(5,)` | `ValueError` | `(5,)` |
| `a[True]` of `(5,)` | `(1, 5)` | `(1, 5)` | `(1, 5)` | `ValueError` |
| `matmul` of two `int32` arrays | `int32` | `int32` | `int32` | `ValueError` |

```python
>>> jax, torch, mlx = sr.library("jax"), sr.library("torch"), sr.library("mlx")
>>> for lib in (sr, jax, torch, mlx):
...     print(
...         lib.result_type("int64", "float32").value,
...         lib.ufunc_dtype("true_divide", "int32", "int32").value,
...         lib.reduce_dtype("sum", "int8").value,
...     )
float64 float64 int64
float32 float32 int32
float32 float32 int64
float32 float32 int32
>>> [type(lib.squeeze((3, 4), 0)).__name__ for lib in (sr, jax, torch, mlx)]
['Refused', 'Refused', 'Known', 'Refused']
>>> [type(lib.index((5,), slice(None, None, -1))).__name__ for lib in (sr, jax, torch, mlx)]
['Known', 'Known', 'Refused', 'Known']
>>> [type(lib.index((5,), True)).__name__ for lib in (sr, jax, torch, mlx)]
['Known', 'Known', 'Known', 'Refused']
>>> [type(lib.product_dtype("matmul", "int32", "int32")).__name__ for lib in (sr, jax, torch, mlx)]
['Known', 'Known', 'Known', 'Refused']

```

JAX is answered for in its default 32-bit mode, and `sr.library("jax", x64=True)` answers for its 64-bit mode; MLX for its CPU device. See [JAX](https://sofeikov.github.io/shaperules/guide/jax/), [torch](https://sofeikov.github.io/shaperules/guide/torch/) and [MLX](https://sofeikov.github.io/shaperules/guide/mlx/).

`sr.library("array-api-strict")` answers for array-api-strict, the [Array API standard](https://data-apis.org/array-api/latest/) and nothing more, at the standard's version 2025.12: whether a call works on every library that follows the standard, as code that supports several backends through it needs to know. It refuses what the standard leaves out, a key that names fewer axes than the array has without a `...`, an integer promoted with a float, `squeeze` with no axis:

```python
>>> strict = sr.library("array-api-strict")
>>> strict.index((5, 3), (0,)).refusal.kind, strict.index((5, 3), (0, ...))
('index-every-axis', Known(value=(3,)))
>>> strict.result_type("int64", "float32").refusal.raises
'TypeError'
>>> strict.squeeze((1, 3)).refusal.kind
'squeeze-no-axis'

```

See [array-api-strict](https://sofeikov.github.io/shaperules/guide/array-api-strict/).

### Rules found by calling the function

NumPy is larger than the list of rules written by hand. `find_rule` calls a function on small shapes, fits a formula to each axis of the result, and holds the formula to the function on sizes the fit never saw. Finding needs NumPy, or whichever library the function is from. The rule it finds is data, and answering from it needs nothing:

```python
>>> import numpy as np
>>> from shaperules import functions
>>> functions.find_rule(np.fft.rfft, (2,)).results
(('a0', 'a1//2+1'),)
>>> functions.find_rule(np.kron, (2, 2)).results
(('a0*b0', 'a1*b1'),)

```

A found rule is evidence and not a proof, so its answer is always `Unknown`, with the formula as the likely reading. See [Found rules](https://sofeikov.github.io/shaperules/guide/found-rules/).

### Layouts

A shape says what an array holds. A layout says where each element lies in memory: the strides and the offset, as formulas, and so whether a call returns a view or a copy.

```python
>>> from shaperules import layout
>>> a = layout.c_order(("n", 4))
>>> layout.text(layout.index(a, (slice(None, None, -1), 2)).unwrap())
'shape (n,), strides (-4,), offset 4*n-2'
>>> layout.reshape(a, ("n", 2, 2)).unwrap().view
True
>>> transposed = layout.transpose(a).unwrap()
>>> layout.reshape(transposed, ("4*n",), facts=sr.Facts().at_least("n", 2)).unwrap().view
False

```

See [Layouts](https://sofeikov.github.io/shaperules/guide/layouts/).

### Runs of axes

Most library code is written for any number of leading axes. A shape says so with a run: `("*B", "n", 64)` is some axes, then `n`, then 64.

```python
>>> sr.fmt_shape(sr.matmul(("*B", "n", 64), (64, 10)).unwrap())
'(*B, n, 10)'
>>> sr.fmt_shape(sr.reduce_shape("sum", ("*B", "n", 3), axis=-1, keepdims=False).unwrap())
'(*B, n)'

```

See [Runs of axes](https://sofeikov.github.io/shaperules/guide/runs/).

### Element types

Element types (dtypes) are answered the same way, with the same three answers:

```python
>>> sr.result_type("int8", "uint8").value
'int16'
>>> sr.result_type("float32", float).value
'float32'
>>> sr.ufunc_dtype("true_divide", "int32", "int32").value
'float64'
>>> sr.ufunc_dtype("subtract", "bool", "bool").refusal.raises
'TypeError'
>>> sr.ufunc_dtype("add", "uint8", 300).refusal.raises
'OverflowError'

```

Fourteen element types are covered: `bool`, `int8` to `int64`, `uint8` to `uint64`, `float16` to `float64`, `complex64` and `complex128`. A Python `int`, `float` or `complex` among the operands is promoted the way NumPy 2 promotes a Python number (NEP 50). Given by its value, a Python int is checked as NumPy checks it: `np.uint8(1) + 300` is an `OverflowError`. See the [guide to element types](https://sofeikov.github.io/shaperules/guide/dtypes/).

## What is covered

Each rule takes shapes or element types and answers with a shape, a size or an element type.

| Area | Rules | NumPy calls they stand for |
|---|---|---|
| Broadcasting | `broadcast`, `broadcast_pair`, `match_pair` | `np.broadcast_shapes`, and so the shape of any element-wise operation |
| Matrix product | `matmul` | `a @ b`, `np.matmul` |
| Reductions | `reduce`, `reduce_shape`, `arg_reduce`, `cumulative` | `np.sum`, `np.prod`, `np.any`, `np.max`, `np.min`, `np.argmax`, `np.cumsum` and the like. `reduce_shape` takes the reduction's name and knows what each of 31 of them refuses |
| Reordering axes | `transpose`, `swapaxes`, `moveaxis` | `a.T`, `np.transpose`, `np.swapaxes`, `np.moveaxis` |
| Adding and removing axes | `squeeze`, `expand_dims` | `np.squeeze`, `np.expand_dims` |
| Regrouping elements | `reshape` (with `-1`), `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack` | `np.reshape`, `np.concatenate`, `np.stack`, `np.hstack`, `np.vstack`, `np.dstack`, `np.column_stack` |
| Other products | `dot`, `inner`, `outer`, `tensordot`, `vecdot` | `np.dot`, `np.inner`, `np.outer`, `np.tensordot`, `np.vecdot` |
| Broadcasting functions | `broadcast_to`, `broadcast_arrays`, `where`, `clip` | `np.broadcast_to`, `np.broadcast_arrays`, `np.where`, `np.clip` |
| Other functions | `pad`, `tile`, `repeat`, `diff`, `partition`, `argpartition`, `searchsorted`, `like`, `function_shape` | `np.pad`, `np.tile`, `np.repeat`, `np.diff`, `np.partition`, `np.argpartition`, `np.searchsorted`, `np.zeros_like` and the other `_like` functions; `function_shape` answers for a function with no rule of its own, from a rule found by calling it |
| Indexing | `index`, `slice_length`, `IntArray`, `Mask`, `nonzero`, `flatnonzero`, `argwhere` | `a[key]` where the key holds integers, slices, `None`, `...`, index arrays, boolean masks, lists and bools; `np.nonzero`, `np.flatnonzero`, `np.argwhere` |
| Element types | `result_type`, `can_cast`, `ufunc_dtype`, `ufunc_dtypes`, `reduce_dtype`, `product_dtype` | `np.result_type`, `np.can_cast`, the result type of every element-wise ufunc of one or two inputs, of sixteen reductions, and of `matmul`, `dot`, `vecdot`, `inner`, `outer` and `tensordot` |

Beyond the rules: `requires` computes the precondition under which a chain of calls runs without raising or copying, `match_shapes` binds symbolic patterns against concrete shapes, `repairs` gives the edits that make a refused call answer, `repair_graph` repairs a whole chain of calls, `synthesize_adapter` synthesizes minimal zero-copy shape adapters, `layout` gives the strides of a result, its contiguity and whether `reshape` copies, and `library` gives every rule answering for one library. Each rule is described with examples in the [guide to the shape rules](https://sofeikov.github.io/shaperules/guide/shape-rules/) and the [guide to element types](https://sofeikov.github.io/shaperules/guide/dtypes/).

## Status and limits

The following are not modelled:

- `einsum`, `numpy.linalg`, `numpy.fft` and the functions that build arrays.
- Element types outside the fourteen, such as `datetime64`, `longdouble` and `object`. A rule given one answers `Unknown`.

A run of axes is a trial: `broadcast`, `broadcast_to`, `broadcast_arrays`, `where`, `clip`, `matmul`, `dot`, `inner`, `outer`, `vecdot`, `tensordot`, the reductions, `index` with `...`, the axis movers, `stack` and `concatenate` take runs, and the other rules answer `Unknown` for one. A shape holds at most one run.

A refusal's message is written by shaperules and is not NumPy's message. The list with details is in [Limitations and roadmap](https://sofeikov.github.io/shaperules/internals/limitations/).

## Where it comes from

The rules were extracted from [numty](https://github.com/sofeikov/numty), a mypy plugin that checks NumPy shapes statically, so that clients other than a type checker can use them. numty imports its size algebra and its dtype promotion from shaperules. A second client is the lazy layer of [hotkernels](https://github.com/sofeikov/hotkernels), which needs the shape and element type of a NumPy call at run time without computing it. Its prototype, `prototypes/lazy/`, takes the shape of each call it defers from shaperules' rules; the lazy layer is not yet part of a released hotkernels.

## Documentation

- [Get started](https://sofeikov.github.io/shaperules/get-started/)
- [Sizes](https://sofeikov.github.io/shaperules/guide/sizes/): integers, names, formulas and the unknown size
- [The three answers](https://sofeikov.github.io/shaperules/guide/answers/)
- [Facts about names](https://sofeikov.github.io/shaperules/guide/facts/): what a caller knows about a size, given to the rules
- [Preconditions of a chain](https://sofeikov.github.io/shaperules/guide/requires/): the guard under which a chain of calls runs without raising or copying
- [Matching shapes](https://sofeikov.github.io/shaperules/guide/matching/): binding symbolic patterns against concrete shapes, with linear solving and runs
- [Repairs](https://sofeikov.github.io/shaperules/guide/repairs/): the edits after which a refused or doubtful call is proven
- [Graph repairs](https://sofeikov.github.io/shaperules/guide/graph-repairs/): whole-chain upstream edits and edge-adapter insertions
- [Adapters](https://sofeikov.github.io/shaperules/guide/adapters/): zero-copy shape-adapter synthesis over symbolic dimensions
- [Found rules](https://sofeikov.github.io/shaperules/guide/found-rules/): a rule for a function with none, found by calling it on small shapes
- [JAX](https://sofeikov.github.io/shaperules/guide/jax/): the rules answering for JAX, in its 32-bit and 64-bit modes
- [torch](https://sofeikov.github.io/shaperules/guide/torch/): the rules answering for torch
- [MLX](https://sofeikov.github.io/shaperules/guide/mlx/): the rules answering for MLX, on its CPU device
- [array-api-strict](https://sofeikov.github.io/shaperules/guide/array-api-strict/): the rules answering for the Array API standard and nothing more
- [Layouts](https://sofeikov.github.io/shaperules/guide/layouts/): strides, offsets, and whether a call copies
- [Runs of axes](https://sofeikov.github.io/shaperules/guide/runs/): shapes with any number of leading axes
- [Writing a client](https://sofeikov.github.io/shaperules/guide/clients/): a run-time client and a static one
- [API reference](https://sofeikov.github.io/shaperules/reference/api/) and [the list of refusals](https://sofeikov.github.io/shaperules/reference/refusals/)
- [Design](https://sofeikov.github.io/shaperules/internals/design/)
- [Development](https://sofeikov.github.io/shaperules/contributing/)

## Licence

MIT. See [LICENSE](LICENSE).
