# Adapters

`sr.synthesize_adapter` builds the shortest proven view pipeline between a producer shape (with an optional strided `Layout`) and a consumer shape. Every step uses `shaperules`'s library-neutral canonical op names (`transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`, `reshape`), so clients can map the pipeline onto NumPy, PyTorch, MLX, or another runtime.

```python
>>> import shaperules as sr

>>> attn_split = sr.synthesize_adapter(("B", "T", "H*D"), expect=("B", "H", "T", "D"))
>>> str(attn_split[0])
'reshape((B, T, H, D)); swapaxes(1, 2)'
>>> attn_split[0].view
Known(value=True)

```

## Non-C-order layouts and coalescence

When the producer has a non-C-order `Layout`, the solver follows the coalescence digraph of the refined modes to pick a zero-copy merge order directly.

```python
>>> f_like = sr.Layout(("B", "D", "H"), ("D*H", 1, "D"))
>>> found = sr.synthesize_adapter(("B", "D", "H"), expect=("B", "H*D"), layout=f_like, zero_copy=True)
>>> str(found[0])
'swapaxes(1, 2); reshape((B, D*H))'
>>> found[0].zero_copy
True

```

## Guarded views and `zero_copy`

When whether a `reshape` copies depends on sizes, `view` is `Unknown` and `guard` gives the exact `Condition` under which the pipeline stays zero-copy. Passing `zero_copy=True` drops pipelines proven to copy while keeping proven and guarded views.

```python
>>> regroup = sr.synthesize_adapter(("B", "H", "T", "D"), expect=("B", "T", "H*D"))[0]
>>> str(regroup)
'swapaxes(1, 2); reshape((B, T, D*H))'
>>> regroup.zero_copy is None
True
>>> regroup.guard.holds({"B": 2, "H": 3, "T": 4, "D": 5})
False
>>> regroup.guard.holds({"B": 2, "H": 1, "T": 4, "D": 5})
True

```

## Ranking and guarantees

Valid pipelines are ordered deterministically by: non-opaque semantic refinement before flat opaque fallback, `Known(True)` before `Unknown` before `Known(False)`, uncoalesced refinement before block-coalesced refinement, fewer steps, fewer `reshape` steps, and canonical step text. Every returned adapter is verified forward through the active `Dialect`'s shape rules and (for NumPy) `shaperules.layout` and `sr.requires(..., no_copy=True)`.
