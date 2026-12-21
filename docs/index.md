---
title: The shape and dtype of a NumPy, JAX, torch or MLX call, before it runs
description: shaperules answers with the shape and element type of a NumPy, JAX, torch or MLX call without running it, for every value the sizes can take. Pure Python, no dependencies, checked against each library.
hide:
  - navigation
  - toc
---

<div class="sr-hero" markdown>

<p class="sr-eyebrow"><b>●</b> Pure Python, no dependencies, running in this page</p>

# The shape and dtype of a call, <span class="sr-accent">before it runs</span>

<p class="sr-lead">shaperules is the shape and dtype rules of NumPy, JAX, torch and MLX as plain functions. Give a rule the shapes of the operands, with names for the sizes you do not know, and its answer is proven for every value the names can take. Nothing is computed, and none of the four is installed.</p>

[Get started](get-started.md){ .md-button .md-button--primary } [Playground](playground.md){ .md-button } [JAX](guide/jax.md){ .md-button } [torch](guide/torch.md){ .md-button } [MLX](guide/mlx.md){ .md-button }

</div>

<div id="sr-ask" class="sr-ask"><noscript>The widget that stands here asks a rule of NumPy, JAX, torch and MLX, and needs JavaScript. The examples below give the same answers.</noscript></div>

<!-- sr:ask-data -->

<p class="sr-caption">These answers were computed when the site was built. Change a field and Python loads in your browser, with shaperules as it is at the same commit: it has no dependencies, so all of it runs here. Every example on this site has a Run button that does the same.</p>

## Sizes can be names

A size is the length of one axis: an integer, a formula over names, or unknown. A name stands for one non-negative integer, the same one wherever it appears, and the answer is a formula over the names.

```python
>>> import shaperules as sr

>>> product = sr.matmul(("batch", "n", 64), (64, 10))
>>> sr.fmt_shape(product.value)
'(batch, n, 10)'

>>> halved = sr.index(("n", 3), slice(None, None, 2))
>>> sr.fmt_shape(halved.value)
'((n+1)//2, 3)'

>>> joined = sr.concatenate([("n", 3), ("m", 3)], axis=0)
>>> sr.fmt_shape(joined.value)
'(m+n, 3)'

>>> any_batch = sr.matmul(("*B", "n", 64), (64, 10))
>>> sr.fmt_shape(any_batch.value)
'(*B, n, 10)'

```

Each of these holds for every value `batch`, `n` and `m` can take, zero included, and the last for any number of leading axes. [Sizes](guide/sizes.md) describes the formulas, and [Runs of axes](guide/runs.md) the `*B`.

## Three answers

A rule cannot always give a shape. Whether `(n,)` and `(3,)` broadcast depends on `n`. So every rule answers one of three things, and two of them are proofs:

| Answer | Meaning |
|---|---|
| `Known(value)`{ .sr-known } | The result, proven for every value the names can take. |
| `Refused(refusal)`{ .sr-refused } | The library raises, for every value the names can take. |
| `Unknown(reason, likely)`{ .sr-unknown } | It depends on sizes the rule was not told. |

```python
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

A caller that must agree with the library exactly acts on `Known` and `Refused` and asks the library otherwise. A type checker, with nothing to ask, carries on with `likely`. Where the rule can write them, `cases` say for which sizes the call works, and `cases.valid` prints as a guard for the code to check. [The three answers](guide/answers.md) has the details.

An `Unknown` is often the edge case nobody thought of. Flattening a batch of images with `-1` has no answer for an empty batch, and the rule says so. Tell it what you know, and the doubt becomes a proof:

```python
>>> flat = sr.reshape(("batch", 28, 28), ("batch", -1))
>>> flat.reason
'reshape: batch must not be 0 for -1 to have a value'

>>> at_least_one = sr.Facts().at_least("batch", 1)
>>> sr.fmt_shape(sr.reshape(("batch", 28, 28), ("batch", -1), facts=at_least_one).unwrap())
'(batch, 784)'

```

And when a call does not fit, `repairs` finds the small edits after which it is proven:

```python
>>> [str(r) for r in sr.repairs(sr.broadcast, [("n",), ("n", "k")], expect=("n", "k"))]
['operand 0: add an axis of size 1 at -1']

```

## Element types

The element type of a result, its dtype, is answered the same way: promotion, every ufunc, the reductions and the products, for fourteen element types and for Python numbers as NumPy 2 promotes them.

```python
>>> sr.result_type("int8", "uint8").value
'int16'
>>> sr.ufunc_dtype("true_divide", "int32", "int32").value
'float64'
>>> sr.reduce_dtype("sum", "int8").value
'int64'
>>> sr.ufunc_dtype("subtract", "bool", "bool").refusal.raises
'TypeError'

```

[Element types](guide/dtypes.md) has the rest.

## One question, four libraries

NumPy, JAX, torch and MLX agree on most shapes and part ways on element types, on a few shapes and on what they raise. `sr.library("jax")`, `sr.library("torch")` and `sr.library("mlx")` return the same rules, under the same names, answering as each library does, MLX on its CPU device. None of them needs to be installed: the rules read what was measured of each, and CI holds them against the real library whenever a rule or a table changes.

<!-- sr:compare -->

The table is made from the rules when the site is built. A bar at the left marks a question the four answer differently.

```python
>>> jax, torch = sr.library("jax"), sr.library("torch")
>>> sr.result_type("int64", "float32").value, jax.result_type("int64", "float32").value
('float64', 'float32')
>>> sr.squeeze((3, 4), 0).refusal.raises, torch.squeeze((3, 4), 0)
('ValueError', Known(value=(3, 4)))

```

The last two rows are MLX's: it takes no boolean index, and its `matmul` takes floats only:

```python
>>> mlx = sr.library("mlx")
>>> mlx.index((5,), True).refusal.kind
'index-boolean'
>>> mlx.product_dtype("matmul", "int32", "int32").refusal.raises
'ValueError'

```

`sr.library("array-api-strict")` answers for the Array API standard and nothing more, as array-api-strict implements it: what a call does on every library that follows the standard. It refuses a key that leaves axes out without a `...`, and promotes no integer with a float:

```python
>>> strict = sr.library("array-api-strict")
>>> strict.index((2, 3), (0,)).refusal.kind, strict.index((2, 3), (0, ...))
('index-every-axis', Known(value=(3,)))
>>> strict.result_type("int64", "float32").refusal.kind
'no-promotion'

```

[JAX](guide/jax.md), [torch](guide/torch.md), [MLX](guide/mlx.md) and [array-api-strict](guide/array-api-strict.md) list what each answers for and where it differs from NumPy.

## What is in it

<div class="grid cards" markdown>

- :material-function-variant: **Sizes as formulas**

    ---

    An integer, a name such as `n`, or a formula such as `2*n+1`. Answers come back as formulas, simplified.

    [:octicons-arrow-right-24: Sizes](guide/sizes.md)

- :material-check-decagram-outline: **Three answers**

    ---

    `Known` and `Refused` are proofs. `Unknown` says what it depends on, with a likely reading and the cases.

    [:octicons-arrow-right-24: The three answers](guide/answers.md)

- :material-wrench-outline: **Repairs**

    ---

    The edits after which a refused or doubtful call is proven: an axis to add, two axes to swap.

    [:octicons-arrow-right-24: Repairs](guide/repairs.md)

- :material-format-list-checks: **Facts about names**

    ---

    State that `n` is at least 1 or at most 64, and every rule answers for the sizes the facts allow.

    [:octicons-arrow-right-24: Facts about names](guide/facts.md)

- :material-dots-horizontal: **Runs of axes**

    ---

    `(*B, n, 3)` is any number of leading axes, then `n`, then 3: code written for any batch.

    [:octicons-arrow-right-24: Runs of axes](guide/runs.md)

- :material-swap-horizontal: **JAX, torch, MLX and the Array API**

    ---

    The same rules answering for another library: its shapes, its element types and its exceptions.

    [:octicons-arrow-right-24: JAX](guide/jax.md) · [torch](guide/torch.md) · [MLX](guide/mlx.md) · [array-api-strict](guide/array-api-strict.md)

- :material-magnify-scan: **Found rules**

    ---

    A function with no rule gets one by being called on small shapes: `np.fft.rfft` gives `a1//2+1`.

    [:octicons-arrow-right-24: Found rules](guide/found-rules.md)

- :material-memory: **Layouts**

    ---

    Strides, offsets and contiguity through the calls that make views, and whether `reshape` copies.

    [:octicons-arrow-right-24: Layouts](guide/layouts.md)

</div>

The rules themselves cover broadcasting, the matrix product and the other products, reductions, the axis movers, `reshape`, the joins, `pad`, `tile`, `repeat`, indexing with integers, slices, index arrays and masks, and the element type of every ufunc, of the reductions and of the products. [Shape rules](guide/shape-rules.md) and [Element types](guide/dtypes.md) go through them one by one, and [Limitations and roadmap](internals/limitations.md) lists what is not covered.

## Why trust it

<div class="sr-stats"><div><b>{sr:rules}</b><span>rules, each standing for NumPy calls and held against them</span></div><div><b>{sr:jax} · {sr:torch} · {sr:mlx}</b><span>of them also answer for JAX, for torch and for MLX, held against each in CI</span></div><div><b>3</b><span>rules decided: agreeing on a finite set of sizes proves agreeing on all</span></div><div><b>{sr:examples}</b><span>examples on this site, every one run by the test suite</span></div><div><b>0.8 µs</b><span>for a broadcast of integer sizes, what <code>np.broadcast_shapes</code> takes</span></div></div>

No library is needed to use shaperules. Each is the reference in the tests. Every shape rule is run against real NumPy calls for every assignment of small sizes to the names: a `Known` must be NumPy's shape every time, and a `Refused` an exception of the named class every time. Every element-type answer is compared with NumPy for every combination covered. JAX, torch, MLX and array-api-strict take NumPy's place as the reference for their own rules.

```python
>>> len(sr.library("numpy").held), len(jax.held), len(torch.held), len(mlx.held), len(strict.held)
(61, 55, 53, 47, 44)

```

[Checked against NumPy](internals/checked-against-numpy.md) describes the tests, [From tested to proven](internals/deciding.md) the three rules that are decided and not sampled, and [Performance](internals/performance.md) what a question costs.

## Who it is for

<div class="grid cards" markdown>

- :material-file-search-outline: **Type checkers and linters**

    ---

    Nothing is running, so there is no library to ask. A static tool carries the `likely` reading forward and reports a `Refused` on the line that caused it. [numty](https://github.com/sofeikov/numty), a mypy plugin, takes its size algebra and its dtype promotion from shaperules.

- :material-graph-outline: **Lazy and graph layers**

    ---

    To record `a + b` without computing it, a layer needs the shape and element type of the result. It acts on `Known` and `Refused`, which are proofs, and asks the library for the rest. [Writing a client](guide/clients.md) works through one.

- :material-source-branch: **Code that moves between libraries**

    ---

    The same question asked of NumPy, JAX, torch and MLX shows where a port changes an element type, a shape or an exception, before any of the four runs, and asked of array-api-strict, whether the call works on every library that follows the Array API standard.

</div>

## Where it comes from

The rules were extracted from [numty](https://github.com/sofeikov/numty), a mypy plugin that checks NumPy shapes statically, so that clients other than a type checker can use them. A second client is the lazy layer of [hotkernels](https://github.com/sofeikov/hotkernels), which needs the shape and element type of a NumPy call at run time without computing it. Its prototype, `prototypes/lazy/`, takes the shape of each call it defers from shaperules' rules; the lazy layer is not yet part of a released hotkernels.

## Next

- [Get started](get-started.md): install it and ask the first questions.
- [Playground](playground.md): try it in the browser, with nothing to install.
- [API reference](reference/api.md): every public function.
- [Design](internals/design.md): why there are three answers, and what a proof means here.
