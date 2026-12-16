# Graph repairs and tensor adapters: design

!!! note "Status: retrospective"

    This page records the design of [#241](https://github.com/sofeikov/shaperules/issues/241), built in [#260](https://github.com/sofeikov/shaperules/pull/260). It covers `sr.repair_graph` and `sr.synthesize_adapter`: what they answer, the algorithms behind them, their proofs, costs and limits. How to use them is in [Graph repairs](../guide/graph-repairs.md) and [Tensor adapters](../guide/adapters.md).

## The idea

The rules answer one call, and `requires` answers a chain for its shape preconditions. Two related questions sit above them. First, a shape that is wrong at the end of a chain often went wrong earlier: a reduction dropped `keepdims`, an axis moved the wrong way, or an index lost a `None`. Editing a call locally at the sink may make the error disappear without touching its cause. Second, callers frequently know only the symbolic shape they have and the shape a later operation wants, and want the shortest NumPy view pipeline between them without hand-assembling `transpose`, `moveaxis` and `reshape` chains.

Both questions are answered by reusing the computation graph the annotation stack already builds instead of introducing another graph IR, and by turning every candidate into a proof through the existing shape rules, `Facts`, `Condition` and `layout`:

- `repair_graph` edits one node's arguments and re-propagates shapes forward until every node is `Known` and the sink matches `expect`.
- `synthesize_adapter` derives candidate view pipelines from a partition of the input axes into products matching the target axes, proves each shape step, and classifies memory behavior through `layout` and `requires(..., no_copy=True)`.

## Why `Chain` is the graph

The annotation work already lowers straight-line code to `shaperules.chains.Chain`: named inputs, ordered `Step`s, and `Ref`s to inputs or earlier steps. A single-sink DAG needs nothing more than a chain of steps with references to shared earlier steps; the `Chain` constructor already validates rule names, references and order. Adding a new `Graph`/`Node` pair would have duplicated that validation, blocked reuse by consumers such as `numty_infer`, and forced every client to convert between two representations.

The tradeoff is that `Step` nodes are identified by their 0-based step index rather than a user-chosen name, and `Chain` is a straight-line sequence rather than an arbitrary multi-output graph. That is enough for a failing or mismatched sink: a repair is a `StepEdit(step, before, after)`, and a `GraphRepair` carries the edited `Chain` plus a mapping from input names or step indices to proven shapes.

The `Chain` is also only shape-rule calls, not Python `ast`. The tree-sitter/AST lowering stays in its client; shaperules stays dependency-free and keeps its one language, symbolic shapes and names.

## Graph repair

### Proof condition

A candidate repair is accepted only when every node in the edited chain answers `Known` under `facts` and the last node matches `expect`, with `ANY` matching any size and `ANY_RUN` any run, exactly as `sr.repairs` reads its expected shape. There is no “likely” path and no guessing: `Unknown` stops a node from being a proof, and `Refused` stops the candidate immediately. Because each accepted answer is a rule-level proof over all assignments of the names, the repair holds for every assignment the facts allow without running NumPy or enumerating sizes.

A graph that is already proven and matches `expect` returns a single repair with no edits. A graph whose earlier node is not proven cannot be repaired by editing a later node, since the later node's input is then not `Known`; the search therefore stops after the first non-`Known` original outcome, though it still tries edits on that node itself.

### Forward search, not backward solving

The issue described backward constraint propagation through the inverse of view, reduction, broadcast, join and indexing rules. The implementation instead visits every node that can be reached with a proven prefix and tests its candidate argument edits by forward re-propagation. This was a deliberate simplification:

- For a small computation DAG, the candidate set per node is bounded by the rank and rule kind; hundreds of candidates is a few milliseconds of symbolic rule calls.
- Forward re-evaluation gives the strongest possible check with no inverse-rule library to keep in sync with the rules. Every candidate that survives has been proven end to end, not accepted from a lossy backward approximation.
- Inverses are genuinely awkward for non-invertible operations: `reduce` loses the reduced axis length unless the dimension is recovered from values or facts, `reshape` factors a product in many ways, and `broadcast`/`concatenate` introduce unknowns. Generating candidates from the original node and checking them forward avoids encoding those partial inverses for the first version.

The result is sound but not complete in the backward sense: a fix that would need a reshape target chosen from a downstream expected shape at an intermediate node is not generated unless that node is the sink or one of its `-1` variants happens to fit. Backward pattern propagation is the natural first performance and completeness improvement (see “What remains”).

### Candidate generation

At a visited node the search changes arguments only, preserving whether each field was positional or keyword so the edited step is the spelling a caller would write:

| Rule | Candidates |
|---|---|
| `reduce`, `reduce_shape` | Toggle `keepdims`; try `axis=None`, every positive and negative single axis, and for rank at most 4 every tuple of two or more axes. |
| `transpose` | `axes=None`; for rank at most 5 every permutation; above that the written order, its reverse, every swap of two entries and every single-axis move. |
| `swapaxes` | Every pair of distinct axes for rank at least 2. |
| `moveaxis` | Every source and destination axis for single-axis moves. |
| `squeeze` | `axis=None`, every single axis, and for rank at most 4 every tuple of axes. |
| `expand_dims` | For a single-axis written form every insertion position from `-new_rank` to `new_rank - 1`; for a tuple form every combination of that many positions when the new rank is at most 6. |
| `reshape` | The sink expectation when the node is the sink, each position replaced by `-1` when no `-1` is present, and flat `(-1,)`. |
| `index` | Basic keys with each `None` removed, a `None` inserted at every position, and each item moved to either side of a `None`. |
| `concatenate`, `stack` | Every valid axis, positive and negative. |
| `broadcast_to` | The sink expectation when the node is the sink. |
| `matmul` | Exchange the two operands. |

Malformed candidates are discarded by catching the `TypeError`/`ValueError` a rule raises for an unusable argument; candidates that answer `Refused` or `Unknown` are discarded in the ordinary way. Candidates whose full edit compares equal to the original step are skipped, and candidates whose complete vector of node outputs was already seen are deduplicated, so semantically identical repairs such as the two operand orders of a symmetric swap appear once.

### Ranking and causal parsimony

The ordering is a deterministic tuple, not a numeric score:

1. Number of edits, with the no-edit repair first.
2. The result keeping every symbolic name from the graph inputs.
3. The edited node losing fewer of its own input's names and changing its rank less, so a repair that keeps the shape structure at the edited node wins over one that discards and restores names downstream.
4. The result introducing no more axes of size 1 than the graph inputs and `expect` already have.
5. Earlier edited nodes first, then a canonical textual step order.

The name-locality and rank-change keys are the implementation of “upstream causal parsimony”: in the motivating missing-`keepdims` case, dropping several axes at a reduction and letting a later broadcast restore them is a valid proof but changes more of the edited node's structure than toggling `keepdims`; the toggle ranks first. Earliest-node order is the final tiebreak, not the primary one, because a later node with a smaller local disturbance can still be the better explanation.

### Complexity

Let $N$ be the number of steps, $E_i$ the number of candidate edits generated for node $i$, and $c$ the average cost of asking one shape rule for a node. The prefix walk costs $O(N c)$. A candidate at node $i$ evaluates the edited node and its suffix, so $O((N-i)c)$; total worst-case $O\bigl(\sum_{i=0}^{N-1} E_i (N-i)c\bigr)$, with space $O(N)$ outputs plus the dedup set of seen output vectors. In practice $N$ is small and each rule is a symbolic calculation, not an enumeration of concrete sizes.

The candidate counts are the main lever:

- `transpose` permutations make rank 5 cost $120$ candidates; above rank 5 the generator switches to $O(r^2)$ swaps and moves rather than $r!$.
- `reduce` and `squeeze` iterate tuples up to rank 4 to keep combinatorial growth bounded; `expand_dims` caps tuple combinations at result rank 6.
- `index` variants grow quadratically in the key length, normally 2 to 5 items.
- `moveaxis` and `swapaxes` grow quadratically in the rank.

No rule call is cached across candidates because each edit changes one node's output and therefore the suffix inputs; the dedup by full output vector prevents repeating an identical downstream question.

## Tensor-adapter synthesis

### Why axis partitions, not just a reshape

A reshape from a C-contiguous array to any target with the same number of elements is always a view in NumPy, so blindly emitting `reshape(x, target)` would make synthesis trivial and always “zero-copy” while silently reinterpreting the meaning of the axes. A reverse-`einops` adapter has to say which input axes supply which output axis: in `(B, H, T, D) -> (B, T, H*D)`, output axis `B` is input axis 0, `T` is input axis 2, and `H*D` is the product of input axes 1 and 3. That grouping is a partition of the source axes; the axes must be moved into `(B, T, H, D)` order before the reshape can merge `H` and `D`.

That example also shows why copy analysis is essential: after the move, `H` and `D` are not contiguous in memory because `T` lies between them in the original layout, so the generic reshape copies. `layout` proves the copy for concrete sizes; symbolically the view holds only under degenerate size equalities and zero-sized arrays, so the adapter reports `Unknown` with an exact guard instead of claiming zero-copy.

### Partition search

For source axes $s_0, \ldots, s_{r-1}$ and target axes $t_0, \ldots, t_{m-1}$:

1. Each source axis is a bit in an $r$-bit mask. For each target axis $t_j$, enumerate every mask whose product of source sizes is proven equal to $t_j$ under the facts (`dims.equal`), with the empty mask allowed only when the target axis is 1.
2. Backtrack over target axes choosing pairwise disjoint masks. At the end, any source axes left unused must themselves be proven equal to 1, because only then can they be squeezed away without changing the element count.
3. For each complete partition, form the target-group order: for target axis $j$, the source axes in its mask in original order, concatenated in target order.

The search is exhaustive over partitions for rank at most 8, with at most 512 complete partitions followed; past the rank cap only the fallback reshape is tried. The bitmask bounds keep the subset test at $2^r$ per target axis. Repeated or equal sizes can produce many equivalent partitions, which is why both the partition count and the later pipeline dedup exist.

### From a partition to a pipeline

Each partition produces three kinds of candidate, all sharing the same grouping:

- **Canonical**: squeeze any dropped axes, apply one permutation that puts retained axes in target-group order, then one `reshape` to the target if the grouped order or target singletons still differ. The permutation is emitted as the shortest single operation that realizes it: `swapaxes` for a transposition, `moveaxis` for moving one axis, else one `transpose(axes=...)`.
- **Explicit singleton expansion**: when no target group merges more than one source axis, singletons in the target are inserted with `expand_dims` instead of a final `reshape`, so `(B,) -> (B, 1)` uses `expand_dims` rather than relying on reshape semantics.
- **Keep-dropped-through-permutation**: when source axes of size 1 are dropped, two alternatives keep them in the permutation (at the front or back) so a single final `reshape` removes them instead of a separate squeeze plus reshape.

If no partition exists at all, the search falls back to one `reshape(source -> target)`. This covers concrete axis splitting such as `(6,) -> (2, 3)` and flattening across axes; the layout proof still decides whether that reshape is a view or a copy. It is deliberately not mixed into partition cases because an arbitrary C-order reshape does not preserve the named axis mapping the partition search encodes.

Dropped-axis handling is where the search can produce multiple distinct pipelines for the same partition; dedup by the exact step sequence keeps alternatives that differ in explicit operations but removes repeats from different masks or order permutations.

### Shape and layout proofs

Every candidate passes two independent checks:

1. **Shape proof**: walk the candidate steps with the shape rules under `facts`. Each step must answer `Known`, and the final shape must equal the target under `facts` (`dims.equal` per axis). `Adapter.result` is the target shape once that proof succeeds.
2. **Memory proof**: walk the same steps from the input `Layout` (C order by default, or `layout=` supplied by the caller) through `shaperules.layout`. A `Known(Reshaped(view=False))` settles a proven copy; all view steps settling true settles `Known(True)` with `guard=TRUE`.
3. **Guarded layout**: if any layout step answers `Unknown`, the candidate is rebuilt as a `Chain` with input name `"x"` and asked through `requires(chain, facts=..., expect=target, no_copy=True)`. The returned `Precondition.guard` is the condition under which the whole pipeline runs and keeps its buffer. Evaluating `guard.under(facts)` gives `Known(True)`/`TRUE` when unconditional, `Known(False)`/`FALSE` when impossible under the facts, and an `Unknown` view carrying the guard otherwise.

A guarded view does not claim universal zero-copy. Its `view` is `Unknown`, its `likely` mirrors the layout rule's likely view answer when available, and `Adapter.zero_copy` is `None`; callers can inspect or bind the guard. `zero_copy=True` filters only adapters whose `view` is `Known(False)`, leaving proven and guarded views. When no view-capable candidate exists it returns empty; calling again with `zero_copy=False` exposes the copying pipelines and their `Known(False)` result.

### Ranking

The adapter sort key is:

1. View class: `Known(True)` before `Unknown` guarded before `Known(False)` copy.
2. Fewer steps.
3. Keeping every source name in the target.
4. Fewer explicit `reshape` steps, preferring named axis operations when both are one step.
5. Canonical step sequence for a stable tiebreak.

`(n, n) -> (n, n)` returns the empty identity pipeline first and exposes the axis swap as another valid semantic answer, following the same “ordered but not uniquely determined” contract as `sr.repairs`. The view-first key means a proven zero-copy pipeline with an extra axis move can outrank a one-step reshape that is proven to copy; with `zero_copy=True` the copy candidate is dropped outright.

### Complexity

Let $r$ be the source rank, $m$ the target rank, $P$ the number of complete partitions found (capped at 512), and $S$ the number of steps per pipeline (normally at most 3 for partition pipelines, 1 for identity or fallback). Subset enumeration costs $O(m \cdot 2^r)$ product/equality checks; backtracking costs $O(P \cdot m)$ mask checks over the bounded search tree. Pipeline emission costs $O(P \cdot r^2)$ in the worst case for permutation checks and tuple construction. Proof costs $O(P \cdot S \cdot (c_{\text{shape}} + c_{\text{layout}}))$; only guarded candidates invoke `requires`, whose case-splitting cost is bounded by its `max_paths` default and usually follows a single layout path. Memory is $O(P \cdot S)$ candidate steps plus the dedup keys.

The exponential factor in $r$ is tamed by three hard caps: rank 8 for partition search, 512 complete partitions, and single-axis / rank-bounded families inside graph repair. Rank 8 is far past ordinary tensor ranks; past it the fallback still gives a sound single-reshape adapter when the shape rules prove it.

## What reuses the annotation machinery

Both features are deliberately thin layers over existing proofs:

- `shaperules.chains.Chain`, `Step`, `Ref` provide the IR, validation, reference resolution and future dialect lookup.
- Shape rules provide every step answer; `Facts` and `dims.equal` decide symbolic equality under caller knowledge.
- `shaperules.layout` provides memory layout propagation and `Reshaped.view` for reshape copy decisions.
- `sr.requires(..., no_copy=True)` provides the exact guarded no-copy condition when layout returns `Unknown`, avoiding a second implementation of case splitting.
- `AdapterOp` is the first public operation enum, intended as the pattern for the library-wide string-constant cleanup in [#261](https://github.com/sofeikov/shaperules/issues/261).

## How it is checked

- **Graph mutation tests** start from valid multi-op NumPy pipelines, inject one upstream bug (missing `keepdims`, wrong reduction axis, swapped or moved axis, dropped `None` index axis, wrong squeeze/expand_dims axis), and assert the unmutated node arguments appear among ordered repairs.
- **NumPy soundness for graph repairs** executes the edited chain on real empty arrays across small assignments of the names (and facts-satisfying assignments), checking every claimed node shape against NumPy's shape and that no step raises.
- **Adapter soundness** executes every synthesized pipeline with NumPy over Hypothesis-drawn symbolic shape pairs and concrete sizes, asserting the exact target shape and `np.shares_memory(out, inp)` whenever `view` is `Known(True)`; guarded adapters are checked where their guard holds.
- **Deterministic adapter tests** cover identity-before-swap ambiguity, explicit squeeze/expand_dims, concrete axis splitting, proven copies, guarded zero-copy, facts, custom input layouts, errors and documentation examples.
- **Docs tests** run all `>>>` examples in this page and the guides with NumPy-free shaperules, and the README examples are doctests too.

## What remains

- **Backward constraints for graph repair**: propagate target patterns back through view and reduction rules to propose reshape targets or prune candidate edits before the forward walk. This would improve completeness for intermediate reshape mismatches and could cut candidate counts on large graphs.
- **Edits beyond argument changes**: wrapping an operand in `swapaxes`/`moveaxis`/`expand_dims` or inserting a view node would surface local band-aid fixes alongside upstream causal repairs, and multi-node edits (`max_edits > 1`) would require combining candidates while preserving proof cost.
- **Multi-input adapters**: `broadcast_to`, `concatenate` and `stack` synthesis, plus broadcast-shaped axis products, would extend the partition model beyond single-input view pipelines.
- **Guarded symbolic splitting**: a source axis split into symbolic factors currently relies on the fallback reshape and the shape rule's divisibility cases; generating partitions under explicit divisibility guards would make symbolic head reshapes first-class.
- **Dialect-aware adapters and repairs**: `Chain` can already be asked through `sr.library(...)`; adapter operations are NumPy layout semantics, so other libraries need their own layout profile before `no_copy` claims transfer.
- **Operation enums across the package**: continuing the `AdapterOp` pattern for every string-keyed rule map and operation set tracked in [#261](https://github.com/sofeikov/shaperules/issues/261).
