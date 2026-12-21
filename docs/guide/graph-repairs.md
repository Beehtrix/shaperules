# Graph repairs

`sr.repairs` answers for one call. `sr.repair_graph` answers for a whole `shaperules.chains.Chain`: it propagates shape demands backward over a bounded meet-semilattice, synthesizes in-place `StepEdit`s and optional `EdgeEdit` adapter insertions, and checks every candidate forward through the active `Dialect`'s rules.

```python
>>> import shaperules as sr
>>> from shaperules.chains import Chain, Ref, Step

>>> broken = Chain(
...     inputs={"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")},
...     steps=[
...         Step("reduce", Ref("x"), axis=-1, keepdims=False),
...         Step("broadcast", Ref(0), Ref("x")),
...         Step("matmul", Ref(1), Ref("w")),
...     ],
... )
>>> found = sr.repair_graph(broken, expect=("B", "H", "T", "K"))
>>> str(found[0])
'node 0 (reduce): keepdims False -> True'
>>> sr.fmt_shape(found[0].shapes[0])
'(B, H, T, 1)'

```

## Non-sink upstream repairs

Because demands flow backward from the sink and failing nodes, `repair_graph` solves upstream `reshape`, `broadcast_to`, `transpose`, `reduce`, `squeeze`, `expand_dims`, and `index` parameters directly at any depth in the graph.

```python
>>> bad_reshape = Chain(
...     inputs={"x": ("B", "T", "D"), "w": ("B", "D", "K")},
...     steps=[
...         Step("reshape", Ref("x"), ("B", "D", "T")),
...         Step("matmul", Ref(0), Ref("w")),
...     ],
... )
>>> str(sr.repair_graph(bad_reshape, expect=("B", "T", "K"))[0])
'node 0 (reshape): newshape (B, D, T) -> (B, T, D)'

```

## Edge-adapter insertions and multi-edit search

When no existing upstream parameter can fix a mismatch, `allow_insert=True` (the default) inserts an `EdgeEdit` built by `sr.synthesize_adapter` on the blamed edge. Pass `max_edits=2` or higher to search for coordinated multi-edit repairs, and pass `allow_guarded=True` to include conditional repairs verified by `sr.requires`.

```python
>>> mat = Chain(
...     inputs={"x": ("B", "T", "D"), "w": ("K", "D")},
...     steps=[Step("matmul", Ref("x"), Ref("w"))],
... )
>>> str(sr.repair_graph(mat, expect=("B", "T", "K"))[0])
'edge w -> node 0[1]: swapaxes(0, 1)'

```
