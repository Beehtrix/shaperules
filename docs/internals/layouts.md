# Layouts: design

This page records how the layout rules are built and why, and what comes after them. How to use them is in the guide, under [Layouts](../guide/layouts.md).

## What a layout is

A layout is a shape, a stride per axis and an offset, so the element at index $i$ lies in a buffer at

$$\text{offset} + \sum_k i_k \cdot \text{strides}_k.$$

That is what NumPy keeps for every array (`shape`, `strides`, and the data pointer less the start of the buffer), and the calls that make views change only these three.

**Strides count elements.** No rule for indexing, moving axes or reshaping depends on the item size, and contiguity and overlap can be worked out in elements. A client that needs bytes multiplies by the item size. The rules assume an item size of at least 1: with an item size of 0, as for `np.dtype([])`, every byte stride is 0, so NumPy finds `x[::2]` C-contiguous and `np.ravel` of it a view, and `np.shares_memory(x, x)` is False, where the rules answer `False`, a copy and `True`. Strides in bytes would be needed only for `.view()` with another element type, or for buffers not aligned to their item size. A client that has either can wrap these rules.

**Strides and offsets are sizes**, so they can be formulas over names, with the same algebra as the shape rules: `n`, `4*n - 2`, `(n + 1)//2`. A stride can be negative, after a slice with a negative step.

## What a layout claims

A layout claims where each element of the array lies, and nothing more:

- the stride of an axis of length 1 is never used to find an element;
- an array with no elements has no element to find, so neither its strides nor its offset mean anything.

NumPy itself gives these values that depend on how the array was made. An empty `(2, 0, 3)` array of 8-byte elements has strides `(0, 0, 0)` from `np.zeros`, and `(24, 24, 8)` from `np.arange(0).reshape(2, 0, 3)`. `flags.c_contiguous` ignores them the same way. Leaving them out makes more answers `Known`: the layout of `a[0:0]` holds whatever its offset is said to be.

The tests hold exactly these claims to NumPy. For each assignment of small sizes they build `np.arange(size).reshape(shape)`, make the chain of calls, and compare the data pointer and the strides of the axes longer than 1. They also check `.base`, which tells a view of that buffer from a copy.

## Known only where proven

As everywhere in the library, an answer is `Known` only when it holds for every assignment of the names. With a plain name `n`, many answers depend on whether `n` is 0 or 1: the stride of an axis of length 1 does not count, and an empty array is contiguous. Those answers are `Unknown`, with the usual reading (every name at least 2) as `likely`. [Facts](../guide/facts.md) turn them into proofs, and every layout rule takes `facts=`.

## The rules and how they are made

**Axis movers.** `transpose`, `swapaxes`, `moveaxis` and `expand_dims` ask the shape rule about a shape of distinct sizes above 1, and read from its answer where each axis went. Their refusals are the shape rules' own, and their permutations cannot drift from them.

**Indexing.** `index` takes its shape, and its verdict, from the shape rule. It adds to the offset the position of the first element each item selects: the integer, or the first element of the slice. A slice's first element is `start` when the slice selects anything; a negative start counts from the end, and is clamped to 0 when the axis is shorter. Where that depends on a size, the answer is `Unknown`.

**Contiguity** is NumPy's test, last axis first: empty, or each axis longer than 1 has the running product of the sizes after it as its stride. Each axis's condition is decided with the size checks of `shaperules.dims`. A condition that fails for every assignment gives `False` only when the array is proven to have an element. A condition left open is likely `False` when the size is a name, or when the stride is the running product only where a name is 0 or 1, as `apart_when_large` finds for the shape rules: the stride `k + 3` of `x[:, :3]` of a `(3, k + 3)` array is 3 only at `k = 0`.

**Reshape** follows NumPy's `_attempt_nocopy_reshape` for C order:

1. An array with no elements, or one proven C-contiguous, gives a view in C order. NumPy does not call the procedure for those.
2. The axes of length 1 are dropped. An axis that may be 1 leaves the answer `Unknown`, since it would change the groups.
3. Old and new axes are matched in groups with equal products of sizes. With formulas, one product is proven smaller than another when the other is it times a quotient proven to be at least 2. When the old product is the new one times a quotient that may be 1, as `2*n` is `2` times `n`, the group grows on the new side anyway: where the quotient is 1, the new axes it takes in multiply to 1, so each is 1, and NumPy ends the group before them and starts the next one with them, which changes no stride that is used. If the old side then has to grow too, the answer is `Unknown`. So `x[::-1]` of shape `(2*n,)` reshaped to `(2, n)` is a view at every `n`, as in NumPy.
4. The old axes of each group must lie as in C order: each stride is the next size times the next stride. If one provably does not, the result is a copy. The two may differ by a formula with terms of both signs, `m*m*n - n` in a Fortran-order `(n, m, m)` array reshaped to `(n, m*m)`, which the overlap rule's bounds of a difference (below) prove apart.
5. The new axes of the group take the last old stride, multiplied up.

A copy is laid out in C order in a new buffer, at offset 0.

**Ravel** is not reshape to `(-1,)`: NumPy's `PyArray_Ravel` in C order views the array only when its C-contiguous flag is set, and otherwise copies, even where `_attempt_nocopy_reshape` would find a view, as for every other element of a vector. So `ravel` asks `c_contiguous`, and its likely reading is the answer when every name is at least 2, or else the likely reading of `c_contiguous`.

**Cases.** `c_contiguous`, `f_contiguous`, `ravel`, `reshape`, `index` and `squeeze` attach lazy `Unknown.cases` when sizes leave contiguity, a slice's first element, an axis of length 1, a product comparison or a C-order stride check undecided. For `reshape` and `ravel`, `.cases` record a copying branch as `Refused(kind="reshape-copies")` while keeping a direct proven copy as `Known(Reshaped(False, ...))`, so `sr.requires(..., no_copy=True)` drops copies alongside refusals. Each piece writer receives the precomputed shape answer from the rule call rather than reading the library context lazily.

## Overlap

`overlap(a, b)` is `np.shares_memory` for two layouts. A layout does not say which buffer it is over, so the rule takes the caller's word that the two are over one. Whether two arrays share an element is the general question: the integer points of two boxes, each mapped into the buffer by its strides, and whether the images meet. NumPy's `solve_may_share_memory` answers it for integers with a bounded search, and it is hard even there. The rule runs a three-layer pipeline detailed in [Bounded linear Diophantine solver for layouts](diophantine-solver-design.md): fast symbolic bounds and GCD checks (Layer 0), exact pure-Python 1D EEA with parameter interval intersection plus coalescing and modular block decomposition (Layer 1, `shaperules._diophantine`), and a gated small-rank QF_LIA fallback (Layer 2, `shaperules._smt`).

**The ranges are apart.** A layout with an element reaches the offsets from its first offset plus $(n_k - 1)\, s_k$ over its negative strides to its first offset plus the same over its positive ones. When the least offset of one is past the greatest of the other for every assignment, they share nothing: `u[:3]` and `u[3:]`, or `a[0]` and `a[-1]`. The sign of each stride must be proven, and axes of length 1 are skipped.

**A divisor separates the first offsets.** Every offset a layout reaches is its first offset plus a multiple of each of its strides, so plus a multiple of any divisor common to all the strides of both layouts. When the difference of the first offsets is never a multiple of that divisor, they never meet: `u[::2]` and `u[1::2]`. The divisor is one of two kinds:

- an integer: the greatest common divisor of every coefficient of every stride. The difference is then its constant term modulo what also divides its other terms;
- a formula: a stride that divides every other one. The difference is written as a multiple of it plus a remainder, and the remainder must be proven strictly between 0 and the divisor. The columns `a[:, 0]` and `a[:, 1]` of an `(n, m)` array have stride `m` and offsets 1 apart.

An array with no elements shares nothing, so neither proof needs a fact that the arrays have elements: where a size is 0, `False` holds anyway.

**An element in both** proves `Known(True)`. The candidates are the first element of each layout. Its distance from the other layout's first element is split into an index of the other greedily, from the largest stride down: each axis takes the multiple of its stride left of the distance, and none must be left over. The multiple is taken term by term, or from the leading terms when no term divides (`m + 2` holds `m + 1` once), and it moves by one when the strides after it all have one sign and what is left has the other: `n - 1` along strides `-n` and 1 is at `(0, n - 1)`, not `(-1, -1)`. Axes of length 1 keep index 0. Then each part of the index must be proven in bounds, and the first layout proven to have an element. This finds the neighbours of a stencil, `u[1:-1]` against `u[:-2]` or `a[1:-1, 1:-1]` against `a[2:, 2:]` one step down each axis, and a view and itself.

**Bounded linear Diophantine solver and block decomposition.** When the fast checks leave `overlap` undecided, `shaperules._diophantine` drops length-1 and stride-0 axes, coalesces contiguous axis pairs, solves 1D equations with the extended Euclidean algorithm and parameter interval intersection, and splits symbolic-stride views along a proven-positive stride unit into decoupled outer and inner subproblems. That resolves coprime disjoint views such as `Layout((2,), (2,), 0)` against `Layout((2,), (3,), 1)`, non-first and parity-switching symbolic collisions such as `u[1::2]` against `u[::3]` and `u[::-2]` against `u[::3]`, and row/column slices such as `a[::2]` against `a[1::2]`, `a[:, :2]` against `a[:, 2:]`, and `a[:, ::2]` against `a[:, 1::2]`. For remaining integer-stride layouts with at most 8 total active axes and no `AnyDim`, `shaperules._smt.layout_overlap_smt` checks existential QF_LIA satisfiability (`unsat` proves `Known(False)`) and validates symbolic collisions via bounded minimal-index witness search plus quantifier-free `prove_poly` verification.

Anything else is `Unknown`, with `True` as the likely reading. That breaks the rule that `likely` is the answer when no name is small: the proofs miss pairs that are apart however large the sizes. `True` is the safe reading for a client deciding whether to copy, and the reason names the element, and the conditions, that would make it a proof.

**Bounds of a difference.** The difference of two offsets often has terms of both signs. The first and the last row of an `(n, m)` array are `m*n - 2*m + 1` apart, and `bounds` finds no least value for it: it adds up the least value of each term, and `-2*m` has none. So `dims.never_negative` and `dims.never_positive`, the sign tests the proofs use, also write each name as its least size under the facts plus a new name, which for `n >= 2` gives `m*q + 1`, and read the least value from that. A formula with a floored division in it is left to `bounds`. A term of `d` names so written becomes $2^d$ terms, so the step writes them with `forms.shifted`, which stops and gives up past `forms.MAX_TERMS`, as a size of more terms is `ANY`: a stride of a C-order array of rank 24 is a product of 23 names, and writing it out took seconds and gigabytes. Every rule that asks the sign of a difference gets this step through those two tests; `Facts.bounds` does not take it, and could, which would prove more for every bound.

The tests draw a base shape and two chains of views, ask the rules, and compare every `Known` with `np.shares_memory` on real arrays, for every assignment of small sizes the facts allow: in general, for known sizes, and on axes long enough that every slice of a few elements has a layout.

### What the proofs miss

The proofs still leave these cases as `Unknown`:

- **Symbolic slice bounds.** `u[:k]` and `u[k:]` are apart for every `k`, but `index` takes integer bounds only. That belongs with slices of formulas, not here.
- **High-rank or symbolic-stride layouts outside block decomposition.** Layouts with more than 8 total active axes, non-integer strides that do not decouple along a common stride unit, or `AnyDim` entries skip the QF_LIA fallback.
- **Floored divisions.** A difference with a division in it is bounded by `bounds` alone, which knows that `(n+1)//2` is at least 0 and not that twice it is at most `n + 1` (though Z3 proves specific inequalities in `never_negative` and `never_positive`).

## Loops in place

`in_place(target, operand)` is the question a client fusing a write asks once `overlap` has not proven the two apart. NumPy computes `target[...] = f(operand)` as if the right side were finished before the first write. A fused loop takes one step per element of the target, in C order over the target, and at each step reads the operand's element and then writes the target's. It gives NumPy's result unless a step reads an element that an earlier step wrote: a read after a write, in the words of a loop compiler's dependence test. A read of the element the same step writes is fine, since the read comes first.

A target that holds an element twice, made with `as_strided` or a stride of 0, breaks that too, unless the two steps that write the element read one element: the last write is left, and NumPy's assignment walks the target in an order of its own, the order of the addresses, not C order, so the write it leaves need not be the loop's. The target `Layout((3, 2), (1, 2), 0)` holds element 2 at `(0, 1)` and at `(2, 0)`; with the operand `Layout((3, 2), (2, 1), 6)`, which it does not overlap, the loop leaves what step `(2, 0)` wrote and NumPy what step `(0, 1)` wrote. A copy of the operand does not help there, so the rule counts such a pair of writes as unsafe, as it does a read after a write.

**The loop order** is C order over the target, the one a client writes first. It is the one order the rule knows; a client that loops in another order permutes the axes of both layouts first, which the axis movers do.

**The operand** is broadcast to the target's shape as an assignment does: as `broadcast_to` does, after dropping leading axes of length 1 past the target's rank. Its layout then has stride 0 along each axis it is stretched over, and the element step `j` reads lies at the operand's offset plus `j` times its strides. Where the shapes never broadcast the answer is `Refused`, with `broadcast_to`'s refusal, and where that depends on a size it is `Unknown`.

`Known(True)` has five proofs, each sound alone:

- **At most one step**: a size is 0, or every size is at most 1.
- **No shared element**: `overlap` answers `Known(False)`, and the target holds each element once, or the operand's strides are the target's or all 0, so two steps that write one element read one element.
- **Each step reads its own element**: the offsets are equal, the strides are equal on every axis longer than 1, and the target holds each element once. The last is proven by sorting the axes by stride and finding that each stride steps past the reach of the axes after it. A stride that may be 0 is let through to that test, which then needs it above the reach after it, so the strides `(m, 1)` of an `(m, m)` array, 0 only where the array is empty, hold each element once. The proofs below need the target's addresses to rise or fall, or each axis to step past the reach after it, so they too prove only targets that hold each element once.
- **The reader keeps ahead**: the target's addresses rise in C order, and at every step the operand's address is at or past the target's. The next step after an index adds 1 at some axis and resets the axes after it, so the addresses rise when each stride is at least 1 more than the reach of the axes after it. Every element written before step `j` then lies below the one step `j` writes, and the one it reads is at or above that. The operand's address less the target's is the difference of the offsets plus, per axis, the difference of the strides times the index, whose least value is read off the sign of each difference. The same holds with every address negated: the target's addresses fall and the reader keeps behind. This proof allows strides that differ, as a broadcast operand's do.
- **The reader keeps behind, axis by axis**: with equal strides, a step `j` that reads what step `i` writes is a fixed distance from it, the difference of the offsets split along the strides. When each axis, in C order, steps past the reach of the axes after it, the first axis on which `j` and `i` differ decides the sign of that distance: the sign of its stride times the sign of the difference. So it is enough that every axis that can be the first to differ has a stride of the sign opposite to the distance's; an axis cannot be first when the distance is smaller than its stride less the reach after it, or larger than its whole reach. This is what proves views whose axes run in opposite directions.

**`Known(False)`** names a pair of steps, both in bounds for every assignment. Either two steps write one element of the target and read two elements of the operand: the pairs tried are one step along an axis of stride 0, and `q` steps along one axis against one along another whose stride is `q` times its stride, and the two reads must be proven apart. Or a step `j` reads the element an earlier step `i` writes: the operand's element at `j` is the target's at `i`. The steps tried for `j` are: the positive part of the distance above, when the strides are equal; the step that reads the target's first element, which the first step writes; one step along each axis; and the last step. For each, the element it reads is split into an index of the target, as `overlap` does, and the conditions that make both steps steps of the loop, and `i` come before `j`, must be proven. Where they are not, the reason of the `Unknown` names the pair and the conditions: `u[1:] = u[:-1] + 1` with `n` at least 2 is unsafe only if `n - 1` is at least 2.

Anything else falls through to the same Diophantine solver and block decomposition (with `order="lt"` for read-after-write hazards, exact 2D GCD target injectivity/self-collision in `_once` and `_written_twice`, and `layout_in_place_smt` checking both RAW and conflicting WAW hazards for integer-stride layouts of active rank at most 4). If still undecided, the answer is `Unknown`, with `False` as the likely reading: the safe one for a client deciding whether to fuse. A client that gets it copies the operand first.

The tests make the target and the operand on `np.arange(size)`, so the value of each element is its address. The addresses each step writes are the target's values in C order, and those it reads are the operand's, broadcast by NumPy's own assignment. A `Known` answer must agree with whether some step reads an element an earlier step wrote, or two steps write one element from two elements, for every assignment the facts allow, and for `Known(True)` the loop run in one pass must leave the buffer as NumPy's `target[...] = 3 * operand + 1` does. `Refused` must be NumPy's assignment raising, and only then. Views of one array never hold an element twice, so layouts of known sizes with any strides, from -3 to 3, are also made with `as_strided` and held the same way.

### What the proofs miss

The cases still left `Unknown` (apart from doubts about the broadcast) are multi-dimensional symbolic-stride pairs with axes in opposite directions that do not decouple cleanly along a C-order prefix stride unit, and integer-stride layouts above active rank 4.

## Next

In order of what a client planning loops needs:

1. **Loops in other orders.** A loop over the target in Fortran order, or in the order of its strides (NumPy's `order="K"`), is C order over the target with its axes permuted, so the rule would take the order and permute both layouts (`#239`).
2. **The layout of an element-wise result** (`order="K"`): NumPy keeps the order of the operands' axes by their strides. It needs the operands' layouts and the broadcast shape, both of which are here.
3. **Reshape in Fortran order** and `np.ravel(a, order="K")`.
4. **Advanced indexing.** It copies, into a new C-order buffer only from a C-contiguous operand with the index arrays first: `x[:, [0, 1]]` and an index of a transposed `x` are not in C order, so `requires(..., no_copy=True)` leaves a reshape of them open. The question worth a rule is how NumPy orders the axes of that copy.
