# Tensor adapters

`sr.synthesize_adapter` is the reverse of an `einops` rearrangement for shapes: given a symbolic input shape and a target shape, it synthesizes short NumPy view pipelines made of `transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims` and `reshape`. Every candidate is proven with the shape rules and followed through `shaperules.layout` with `requires(..., no_copy=True)`, so a proven zero-copy adapter is one whose every `reshape` is a view.

```python
>>> import shaperules as sr
>>> found = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H", "D"))
>>> found[0].view
Known(value=True)
>>> print(found[0])
np.swapaxes(x, 1, 2)

```

## Zero-copy and guards

Each `Adapter` carries `steps`, a tuple of `AdapterStep(op, args)` where `args` are the arguments after the array as NumPy takes them; `result`, the proven output shape; `view`, an `Outcome[bool]`; and `guard`, the `Condition` under which the pipeline runs and stays a view. `Adapter.zero_copy` is `True`, `False`, or `None` when `view` is guarded.

A reshape that may copy depending on sizes gives `Unknown` and the guard under which it stays a view; for the regrouping below the generic sizes make it copy, while a `1` in the right place keeps the buffer:

```python
>>> found = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D"))
>>> print(found[0])
np.swapaxes(x, 1, 2); np.reshape(x, (B, T, D*H))
>>> found[0].view
Unknown(reason='reshape keeps the buffer or not depending on whether B is 1', likely=Known(value=False))
>>> found[0].guard.holds({"B": 2, "H": 3, "T": 4, "D": 5})
False
>>> found[0].guard.holds({"B": 1, "H": 3, "T": 1, "D": 5})
True
>>> sr.synthesize_adapter((2, 3, 4, 5), expect=(2, 4, 15))[0].view
Known(value=False)
>>> sr.synthesize_adapter((2, 3, 4, 5), expect=(2, 4, 15), zero_copy=True)
()

```

`zero_copy=True` drops pipelines proven to copy (`Known(False)`) and keeps guarded ones, which report their `guard`; when no candidate is a view, it returns an empty tuple. Asking again with `zero_copy=False` shows the copying pipelines and their `view` answer.

## Facts and input layouts

`facts=` states what is known about the names, and `layout=` gives the input's layout instead of C order:

```python
>>> sr.synthesize_adapter(("m",), expect=("n",), facts=sr.Facts().equal("m", "n"))[0].steps
()
>>> from shaperules import layout
>>> sr.synthesize_adapter(("m", "n"), expect=("n", "m"), layout=layout.f_order(("m", "n")))[0].view
Known(value=True)

```

## Order and ambiguity

Candidates are ordered with proven zero-copy pipelines first, then guarded ones, then pipelines that copy; within each, fewer steps come first, then results keeping all input names, then fewer explicit reshapes, then the canonical step order. Several semantically different pipelines can fit one shape pair: `(n, n) -> (n, n)` returns the empty identity pipeline first, followed by the axis swap.

## Next

- [Layouts](layouts.md): `Layout` and the view rules.
- [Preconditions of a chain](requires.md#no-copy): how `requires(..., no_copy=True)` proves a chain keeps its buffer.
- [Graph repairs](graph-repairs.md): fixing a chain of calls.
- [Graph repairs and tensor adapters: design](../internals/graph-repairs-and-adapters.md): the algorithm, proofs, complexity and tradeoffs.
- [API reference](../reference/api.md#tensor-adapters): `synthesize_adapter`, `Adapter` and `AdapterStep`.
