# Graph repairs

A shape error at the end of a chain of calls often starts several nodes earlier: a reduction dropped an axis it should have kept, an axis moved the wrong way, or a `None` disappeared from an index. `repair_graph` edits one node's arguments, propagates shapes forward through the rest of the chain, and returns the edits after which every node is proven and the sink has the expected shape.

The graph is a `Chain` from `shaperules.chains`: named inputs, and `Step`s that call any shape rule with `Ref`s to inputs or earlier steps. The same graph the annotation tools build is the one `repair_graph` edits.

```python
>>> import shaperules as sr
>>> from shaperules.chains import Chain, Ref, Step

```

## Asking for a repair

A transpose written with one axis instead of two:

```python
>>> chain = Chain(
...     inputs={"x": ("n", "k")},
...     steps=[Step("transpose", Ref("x"), (0,))],
... )
>>> found = sr.repair_graph(chain, expect=("n", "k"))
>>> print(found[0])
node 0 (transpose): axes (0,) -> (0, 1)
>>> sr.fmt_shape(found[0].result)
'(n, k)'

```

A missing `keepdims=True` in a reduction is found at the reduction, before the broadcast and matrix product that follow:

```python
>>> inputs = {"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")}
>>> chain = Chain(inputs, [
...     Step("reduce", Ref("x"), axis=-1, keepdims=False),
...     Step("broadcast", Ref(0), Ref("x")),
...     Step("matmul", Ref(1), Ref("w")),
... ])
>>> found = sr.repair_graph(chain, expect=("B", "H", "T", "K"))
>>> print(found[0])
node 0 (reduce): keepdims False -> True
>>> sr.fmt_shape(found[0].shapes[0])
'(B, H, T, 1)'

```

The edit is one node's argument change: `keepdims`, an `axis` or tuple of axes, the `axes` of a transpose, a swapaxes pair, a moveaxis source and destination, an index key, a squeeze or expand_dims axis, a reshape target, and so on. Every candidate is re-propagated through the shape rules with `facts=`; a repair is returned only when every node answers `Known` and the sink matches `expect` (with `ANY` and `ANY_RUN` read as in [repairs](repairs.md)).

## Reading a repair

A `GraphRepair` has:

- `edits`: the `StepEdit`s, each naming the 0-based `step`, the `before` step and the `after` step. Empty when the graph is already proven and has the expected shape.
- `chain`: the edited `Chain`.
- `shapes`: the proven shape of each input and each node, keyed by input name or step index.
- `result`: the sink's proven shape.

## Order

Repairs are ordered by one edit each (or no edit first), then by the result keeping every name of the inputs, then by the edited node losing fewer of its input's names and changing rank less, then by not adding axes of size 1 beyond those the inputs and `expect` have, then by the earliest edited node. Two repairs that leave every node with the same shapes are returned once.

A graph already proven and matching `expect` returns one repair with no edits. A graph whose earlier node is not proven cannot be repaired by editing a later node, since every node must be proven. When no single-node edit works, the answer is empty.

## Next

- [Preconditions of a chain](requires.md): `Chain`, `Step`, `Ref` and `sr.requires`.
- [Repairs](repairs.md): edits of one call.
- [Tensor adapters](adapters.md): synthesis of a view pipeline from one shape to another.
- [Graph repairs and tensor adapters: design](../internals/graph-repairs-and-adapters.md): the algorithm, proofs, complexity and tradeoffs.
- [API reference](../reference/api.md#graph-repairs): `repair_graph`, `GraphRepair` and `StepEdit`.
