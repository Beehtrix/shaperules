# Algebraic graph repair and tensor-adapter synthesis: design

!!! note "Status: design"

    Nothing on this page is built yet. It is the design for [issue #241], replacing the brute-force prototype in pull request #260 with an algebraic framework. The code blocks of the proposed API are illustrative rather than doctests, since there is nothing yet to run.

[issue #241]: https://github.com/sofeikov/shaperules/issues/241

This page specifies a unified mathematical and algorithmic framework for the two graph-level synthesis problems in [issue #241]: whole-DAG shape repair (`repair_graph`) and zero-copy tensor-adapter synthesis (`synthesize_adapter`). Both sit directly on `shaperules`'s existing symbolic stack (`PolyForm`, `Facts`, `Condition`, `Layout`, `Chain`, and `requires`) and share a single invariant: **algebraic synthesis proposes; the forward rule engine proves** ($\text{Synthesize} \implies \text{ForwardProve}$).

## 1. Post-mortem: why brute-force mutation and bitmask partitioning fail

Pull request #260 prototyped `repair_graph` and `synthesize_adapter` via generate-and-test enumeration. Inspection of that prototype revealed structural failure modes that cannot be patched by adding more special cases:

- **No backward propagation in `repair_graph`:** Despite [issue #241] asking to backpropagate shape constraints through upstream operations, `repair_graph` walked forward to the first failing node, generated a hardcoded menu of blind argument mutations for 13 of the 41 rules in `_SHAPE_RULES`, and re-ran the suffix on every candidate.
- **Blind to non-sink `reshape` and `broadcast_to`:** `_reshape_edits` and `_broadcast_to_edits` only substituted the expected shape when the node was the final sink of the `Chain`. An upstream bug such as `reshape(x, (B, D, T))` feeding `matmul(..., (B, D, K))` was unrepairable because no backward demand ever reached the `reshape`.
- **Combinatorial cutoffs instead of algebraic solving:** Blindly enumerating all permutations or axis subsets forced arbitrary walls: `rank <= 5` for `transpose` (`_MAX_PERMUTATION_RANK = 5`), `rank <= 4` for `reduce` and `squeeze`, `new_rank <= 6` for `expand_dims`, and `max_edits == 1` only.
- **No structural edge repairs:** When a binary node such as `matmul((B, T, D), (K, D))` failed with no existing upstream `transpose` step to mutate, `repair_graph` returned nothing—leaving single-call `sr.repairs` and `synthesize_adapter` disconnected from graph repair.
- **Silent ambiguity loss:** Deduplicating repairs by intermediate output-shape tuples silently discarded semantically distinct repairs that happened to produce equal shapes, such as alternative axis moves on `(n, n)`.
- **Merge-only bitmask partitioning in `synthesize_adapter`:** `_partition_pipelines` partitioned source axes into products matching each target axis, which handles merging `(B, H, T, D) -> (B, T, H*D)` but fails completely on **split-then-permute**. For the standard attention reshape `(B, T, H*D) -> (B, H, T, D)`, no subset of `{B, T, H*D}` matches `H` or `D`, so the prototype fell back to a single opaque `np.reshape(x, (B, H, T, D))`—silently scrambling the `T` and `H` dimensions instead of synthesizing `reshape((B, T, H, D)); swapaxes(1, 2)`.
- **Layout-blind axis ordering:** Within each merged group, `_pipelines_for_partition` fixed the internal source-axis order to ascending index `range(rank)`. On a non-C-order layout such as `Layout((B, D, H), strides=(D*H, 1, D))` targeting `(B, H*D)`, the zero-copy order puts `H` before `D` via `swapaxes(1, 2); reshape((B, H*D))`, which the prototype never generated and therefore falsely classified as copy-only.
- **No block re-factoring:** Pairs such as `(B, 4, 3, T) -> (B, 2, T, 6)` require coalescing `(4, 3)` into `12` and splitting `12` into `(2, 6)` before swapping axes `2` and `3`; pure source-axis subsets cannot express this.

The root cause in both modules is the same: trying to solve algebraic equations over symbolic dimensions and strided buffers by enumerating syntax trees forward instead of reasoning over the underlying mathematical objects.

## 2. Shared algebraic foundations

Both parts of the framework operate over the same symbolic objects already provided by `shaperules`.

**Symbolic dimension semiring modulo facts.** Let $\mathcal{D}$ denote the set of symbolic sizes (`PolyForm` over non-negative integer atoms and floored divisions, plus non-negative integer literals, excluding `ANY` where exact proofs are required), equipped with addition $+$, multiplication $\cdot$, additive identity $0$, and multiplicative identity $1$. Given a `Facts` object $F$, define:

$$a \equiv_F b \iff \text{dims.equal}(a, b, F), \qquad b \mid_F a \iff \text{dims.exact\_div}(a, b) \text{ is not None (after } F\text{)}.$$

We likewise inherit the sound predicates $\text{at\_least}_F(d, k)$, $\text{at\_most}_F(d, k)$, $\text{can\_be}_F(d, k)$, and $\text{never\_negative}_F(d - d')$ from `shaperules.dims` and `shaperules.facts`.

**Shapes and volumes.** A ranked symbolic shape of rank $r \ge 0$ is a tuple $S = (d_0, \dots, d_{r-1}) \in \mathcal{D}^r$. Its element count (volume) is the commutative product:

$$\operatorname{vol}(S) = \prod_{i=0}^{r-1} d_i \in \mathcal{D}, \qquad \operatorname{vol}(()) = 1.$$

**Strided layouts as affine coordinate maps.** A `Layout` $L = (S, \sigma, o)$ of rank $r$ pairs $S = (d_0, \dots, d_{r-1})$ with signed strides $\sigma = (\sigma_0, \dots, \sigma_{r-1}) \in \mathcal{Z}^r$ (polynomials with possibly negative coefficients) and offset $o \in \mathcal{Z}$. It defines the affine buffer-address map on the index box $\mathcal{B}(S) = \prod_{i=0}^{r-1} \{0, \dots, d_i - 1\}$:

$$\phi_L(x_0, \dots, x_{r-1}) = o + \sum_{i=0}^{r-1} x_i \sigma_i.$$

As recorded in [Layouts](layouts.md), a layout claims only the addresses $\phi_L(x)$ for $x \in \mathcal{B}(S)$: axes with $d_i \equiv_F 1$ constrain $x_i = 0$ so $\sigma_i$ is immaterial, and any $d_k \equiv_F 0$ makes $\mathcal{B}(S) = \emptyset$.

**Computation DAGs (`Chain`).** A `Chain` $G = (I, V, E)$ consists of named input shapes $I = \{k \mapsto S_k\}$ (with optional input layouts $L_k$) and topologically ordered steps $V = (v_0, \dots, v_{n-1})$, where each step $v_i$ applies rule $f_i \in \text{\_SHAPE\_RULES}$ with arguments (operands $e_{i,1}, \dots, e_{i,m_i}$ referencing $I \cup \{v_0, \dots, v_{i-1}\}$ and static parameters $\theta_i \in \Theta_{f_i}$). Its forward shape transfer function is $\vec{f}_i(S_{e_{i,1}}, \dots, S_{e_{i,m_i}}; \theta_i) \in \text{Outcome}[\text{Shape}]$.

**Trusted proof kernel invariant.** Algebraic synthesis and backward propagation are permitted to over-approximate (or use heuristic bounds) when generating candidates, provided they never silently prune a valid solution where completeness is claimed. Every returned `Adapter` or `GraphRepair` is verified forward from scratch through `shaperules`'s exact forward rules, `shaperules.layout`, and `sr.requires(..., no_copy=True)` under $F$. Soundness never depends on completeness of the algebraic solver.

## 3. Part I: Strided layout morphism algebra (`synthesize_adapter`)

Synthesizing a view pipeline from source layout $L_{\text{src}} = (S, \sigma, o)$ to target shape $T = (t_0, \dots, t_{q-1})$ (under facts $F$) is the problem of factoring a coordinate-preserving morphism $L_{\text{src}} \to L_{\text{tgt}}$ over NumPy's view primitives while certifying when $\operatorname{im}(\phi_{L_{\text{tgt}}})$ lives in the same buffer as $L_{\text{src}}$.

### 3.1 View primitives as coordinate-map morphisms

Each operation in `AdapterOp = {transpose, swapaxes, moveaxis, squeeze, expand_dims, reshape}` acts as one or a composition of four elementary layout morphisms over modes $(d_i, \sigma_i)$:

1. **Split (mode refinement):** Replaces a single mode $(d, \sigma)$ with $d \equiv_F a \cdot b$ by two adjacent modes $((a, b\sigma), (b, \sigma))$. Writing $x \in [0, a b)$ uniquely in mixed radix as $x = q b + r$ with $q \in [0, a)$ and $r \in [0, b)$, we have $x \sigma = q(b\sigma) + r\sigma$. Split is **unconditionally zero-copy** for any stride $\sigma$ (including negative or zero strides).
2. **Permute:** Reorders modes $(d_i, \sigma_i)_{i=0}^{r-1} \mapsto (d_{\pi(i)}, \sigma_{\pi(i)})_{i=0}^{r-1}$ for $\pi \in S_r$. Permuting $\mathcal{B}(S)$ leaves $\phi_L$ invariant up to re-indexing and is **unconditionally zero-copy**.
3. **Unit insert / delete (`expand_dims` / `squeeze`):** Inserts $(1, 0)$ at an arbitrary axis position, or deletes a mode $(d_i, \sigma_i)$ with $d_i \equiv_F 1$. Since $x_i = 0$ on $\mathcal{B}(S)$, both preserve $\phi_L$ identically and are **unconditionally zero-copy**.
4. **Merge (mode coarsening):** Replaces two adjacent modes $(d_u, \sigma_u), (d_v, \sigma_v)$ by $(d_u d_v, \sigma_v)$ (in C-order flattening, where the inner coordinate $x_v$ varies fastest). This matches NumPy's `_attempt_nocopy_reshape` condition in [Layouts](layouts.md): the linear form $x_u \sigma_u + x_v \sigma_v$ equals $(x_u d_v + x_v) \sigma_v$ across all $(x_u, x_v) \in [0, d_u) \times [0, d_v)$ **if and only if** the **coalescence condition** holds:

$$C(u, v) \;\equiv\; (\sigma_u = d_v \sigma_v) \;\lor\; (d_u \le 1) \;\lor\; (d_v \le 1) \;\lor\; \bigvee_{k=0}^{r-1} (d_k = 0).$$

When `broadcast_to` is enabled (Section 8, Decision 4), a fifth primitive **broadcast** replaces $(1, *)$ with $(d, 0)$, which is likewise zero-copy in NumPy.

### 3.2 Coalescence normal form and the coalescence digraph

Given a layout $L = (S, \sigma, o)$ and facts $F$:

**Block coalescence.** Strip modes with $d_i \equiv_F 1$ (if all modes are $1$, keep a single empty product $1$). For remaining adjacent modes $(i, i+1)$, whenever $\sigma_i \equiv_F d_{i+1} \sigma_{i+1}$, merge them into a contiguous super-mode $(M_b, s_b)$ with $M_b = \prod_{k \in b} d_k$ and $s_b = \sigma_{\text{last}(b)}$. The resulting layout $L^{\text{coal}}$ is the **coalesced normal form** of $L$: its contiguous sub-tensors are collapsed into single modes without losing any view property. For any C-order array of rank $r$ with non-zero dims, $L^{\text{coal}}$ collapses to a single mode $(\operatorname{vol}(S), 1)$; for a transposed or sliced tensor, $L^{\text{coal}}$ exposes the exact maximal contiguous blocks.

**Refined atomic modes and the coalescence digraph.** Suppose $L$ (or a split refinement of $L$) is decomposed into a multiset of atomic modes $\mathcal{A} = \{(a_1, \tau_1), \dots, (a_m, \tau_m)\}$ with $a_k \in \mathcal{D} \setminus \{1\}$ (modulo $F$). Define the directed **coalescence digraph** $\mathcal{G}_{\text{coal}}(\mathcal{A}) = (\mathcal{A}, E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?})$ with two edge kinds between distinct atoms $u \neq v$:

$$(u \to v) \in E_{\text{coal}}^{+} \iff \tau_u \equiv_F a_v \tau_v,$$

$$(u \to v) \in E_{\text{coal}}^{?} \iff (u \to v) \notin E_{\text{coal}}^{+} \;\land\; \neg \text{proven\_false}_F\big((\tau_u = a_v \tau_v) \lor (a_u \le 1) \lor (a_v \le 1)\big).$$

For each conditional edge $(u \to v) \in E_{\text{coal}}^{?}$, its local guard is $\kappa(u, v) \equiv (\tau_u = a_v \tau_v) \lor (a_u \le 1) \lor (a_v \le 1)$. When $\tau_u$ and $a_v \tau_v$ are proven unequal and $\text{at\_least}_F(a_u, 2) \land \text{at\_least}_F(a_v, 2)$, there is no edge $u \to v$: merging $u$ before $v$ provably copies on non-empty tensors.

**Lemma (Zero-copy merge characterization).** *Let a target axis $t_j = \prod_{p=1}^{\ell} a_{k_p}$ be formed by merging the atomic modes $(k_1, \dots, k_\ell)$ in that order, with no shape dimension proven $0$. Then the merge is:*

1. *unconditionally zero-copy under $F$ if $(k_p \to k_{p+1}) \in E_{\text{coal}}^{+}$ for all $1 \le p < \ell$;*
2. *guarded zero-copy if $(k_p \to k_{p+1}) \in E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?}$ for all $1 \le p < \ell$, with exact path guard $\big(\bigwedge_{p=1}^{\ell-1} \kappa(k_p, k_{p+1})\big) \lor \bigvee_{i} (d_i = 0)$ (refined further by `requires(..., no_copy=True)`);*
3. *a proven copy if some consecutive pair $(k_p, k_{p+1})$ has no edge in $\mathcal{G}_{\text{coal}}(\mathcal{A})$ and $\text{at\_least}_F(d_i, 1)$ holds for all $i$.*

Notice how this immediately generalizes beyond C-order inputs: an arbitrary strided layout (e.g., F-order or partially transposed) simply induces different directed edges in $\mathcal{G}_{\text{coal}}(\mathcal{A})$, and finding a zero-copy order for group $G_j$ becomes finding a directed Hamiltonian path in the induced subgraph $\mathcal{G}_{\text{coal}}(\mathcal{A})|_{G_j}$.

### 3.3 The Three-Phase Canonical Factorization Theorem

**Theorem (Three-Phase View Factorization).** *Every finite composition of `{transpose, swapaxes, moveaxis, squeeze, expand_dims, reshape}` from source layout $L_{\text{src}} = (S, \sigma, o)$ to target shape $T$ with $\operatorname{vol}(S) \equiv_F \operatorname{vol}(T)$ is behaviorally equivalent (producing the identical element mapping $\phi_{L_{\text{tgt}}}$ and equal or strictly weaker copy requirements) to a pipeline in three canonical phases:*

$$L_{\text{src}} \xrightarrow{\;\text{Phase 1: Drop 1s + Split into atoms }\mathcal{A}\;} L_{\text{atoms}} \xrightarrow{\;\text{Phase 2: Permute }\pi \in S_m\;} L_{\text{aligned}} \xrightarrow{\;\text{Phase 3: Merge atoms + Insert 1s}\;} L_{\text{tgt}}.$$

*Proof sketch.* Three algebraic commutation laws reduce any view pipeline to this normal form:

1. **Unit axes commute out:** Deleting a size-$1$ mode (`squeeze`) commutes left across splits, permutations, and merges (adjusting axis indices); inserting a size-$1$ mode (`expand_dims`) commutes right across permutations and merges (since $(1, 0)$ contributes $0$ to coalescence or can be absorbed into an adjacent mode via $d \cdot 1 = d$).
2. **Splits commute left past permutations:** Applying $\pi$ then splitting axis $j$ into $(a, b)$ yields the same strides $((a, b\sigma_{\pi(j)}), (b, \sigma_{\pi(j)}))$ as splitting axis $\pi(j)$ first and then applying the lifted permutation $\tilde{\pi}$.
3. **Coalescence vs. common refinement:** Whenever an intermediate `reshape` merges modes $(u, v)$ and a later `reshape` splits the merged product along a different boundary, refining both sides to their common multiplicative divisors before permuting either eliminates an unnecessary copy (when $(u, v)$ did not coalesce) or preserves the exact stride relation (when $(u, v)$ did coalesce via $\sigma_u = d_v \sigma_v$). $\square$

### 3.4 Common multiplicative refinement over `PolyForm` + `Facts`

To apply the Three-Phase Factorization constructively, we compute a **common multiplicative refinement** between the source modes and target modes over $(\mathcal{D}, \cdot, 1)$ modulo $F$. We distinguish two semantic tiers so that axis-preserving adapters are never shadowed by accidental flat reshapes:

**Tier 1 — Semantic (axis-respecting) refinement:** Preserves the axis structure of $S$ without dissolving unrelated axes into a flat buffer first:

1. **Normalize under $F$:** Substitute any equalities in $F$ that equate one name to another or to a constant/monomial, and strip axes with $d_i \equiv_F 1$ from $S$ (yielding $S'$) and $t_j \equiv_F 1$ from $T$ (yielding $T'$).
2. **Factor each mode into symbolic atoms:** Decompose every $d \in S'$ and $t \in T'$ into `(integer_content, symbolic_factor_multiset, opaque_residual)`:
   - For a monomial $c \prod_k x_k^{e_k}$, its symbolic multiset has $x_k$ with multiplicity $e_k$ and integer content $c \ge 1$.
   - For a general `PolyForm` $p$ (such as $2n + 2m$ or $k(a + b)$), extract the monomial GCD $g = \gcd_{\text{mono}}(p)$ so $p = g \cdot \tilde{p}$ with $\tilde{p}$ primitive, and check cross-axis divisibility between distinct primitive factors via `forms.exact_div` (so $(a+b)\cdot c$ and $(a+b)$ share atom $(a+b)$).
3. **Integer-content refinement:** Only when the integer contents of $S'$ and $T'$ do not align 1-to-1 across matching symbolic signatures, refine integer factors by pairwise $\gcd$ / minimal common factor decomposition (e.g., matching $(6)$ against $(2, 3)$, or $(4, 3)$ against $(2, 6)$ inside a coalesced block).
4. **Match & partition atoms into target axes:** Each target axis $t_j \in T'$ claims a disjoint multiset $G_j \subseteq \mathcal{A}$ whose product equals $t_j$ under $F$.
   - **Sub-tier 1a (Uncoalesced semantic refinement):** $\mathcal{A}$ refines the original source axes $S'$ directly (splitting individual source axes where needed, never merging two source axes only to re-split them). This handles `(B, T, H*D) -> (B, H, T, D)` and `(B, H, T, D) -> (B, T, H*D)`.
   - **Sub-tier 1b (Block-coalesced refinement):** $\mathcal{A}$ refines the coalesced super-modes $L_{\text{src}}^{\text{coal}}$ instead of $S'$. This handles contiguous block re-factoring such as `(B, 4, 3, T) -> (B, 2, T, 6)` where `(4, 3)` coalesces to `12` and splits into `(2, 6)` with zero copy.

**Tier 2 — Opaque flat-reshape fallback:** When $\operatorname{vol}(S) \equiv_F \operatorname{vol}(T)$ holds globally (or `T` contains $-1$ / indivisible polynomial factors) but no Tier 1 refinement exists (or as an explicit lower-ranked alternative), emit `reshape(T)` directly and let `layout.reshape` + `requires(..., no_copy=True)` determine whether it is a view, guarded view, or copy.

Why the Tier 1 vs. Tier 2 separation matters: on `(B, T, H*D) -> (B, H, T, D)`, a bare `np.reshape(x, (B, H, T, D))` is **both** shorter (1 step vs. 2 steps) **and** unconditionally zero-copy (`Known(True)`), yet it **corrupts the data layout** by mixing axes `T` and `H`! Ranking Tier 1a (semantic axis-preserving refinement) ahead of Tier 1b ahead of Tier 2 guarantees that `reshape((B, T, H, D)); swapaxes(1, 2)` is returned first, never the data-scrambling `reshape`.

### 3.5 Constructive ordering, peephole lowering, and worked examples

Given a valid partition $(G_0, \dots, G_{q'-1})$ of the refined atoms $\mathcal{A}$:

1. **Constructive intra-group ordering:** For each target axis $t_j$ with atom multiset $G_j$, construct the induced coalescence subgraph $\mathcal{G}_{\text{coal}}(\mathcal{A})|_{G_j}$:
   - Order $G_j$ along a directed Hamiltonian path using proven edges $E_{\text{coal}}^{+}$ first (if one exists, this group merges unconditionally zero-copy);
   - Otherwise, order along a directed Hamiltonian path in $E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?}$ (yielding a guarded zero-copy merge);
   - Otherwise (no directed Hamiltonian path exists), fall back to canonical index order (proven copy).
2. **Global permutation $\pi$:** Concatenating the ordered groups yields the aligned atom sequence $\tilde{\mathcal{A}} = G_0^{\text{ord}} \mathbin{\Vert} \dots \mathbin{\Vert} G_{q'-1}^{\text{ord}}$, defining $\pi \in S_m$ directly without brute-force $m!$ search. (When atoms or groups have repeated symbolic sizes such as `(n, n) -> (n, n)`, multiple valid matchings are emitted up to `max_candidates` in deterministic canonical order, keeping the identity matching first.)
3. **Peephole lowering to NumPy `AdapterStep`s:**
   - **Phase 1 lowering:** If any source axis splits into multiple atoms (or block-coalesces and splits), emit one `reshape(S_atoms)` (combining dropped unit axes when no standalone `squeeze` is cleaner); otherwise, if unit axes are dropped and $\pi \neq \text{id}$ or no trailing `reshape` absorbs them, emit `squeeze`.
   - **Phase 2 lowering:** Lower $\pi$ into the minimal single axis call: `None` if $\pi = \text{id}$, `swapaxes(i, j)` if $\pi$ is a single transposition, `moveaxis(s, d)` if $\pi$ is a single cyclic shift, or `transpose(pi)` otherwise.
   - **Phase 3 lowering:** If every group has size $\le 1$ (`len(G_j) <= 1`), insert any remaining target unit axes via `expand_dims`; otherwise emit one `reshape(T)`. When $\pi = \text{id}$, collapse Phase 1 and Phase 3 into a single `reshape(T)` (or `squeeze` / `expand_dims` / empty identity).

**Four worked examples:**

| Source $L_{\text{src}}$ (strides) | Target $T$ | Coalescence / Refinement | Emitted pipeline | `view` / `guard` |
|---|---|---|---|---|
| `(B, T, H*D)` C-order `(T*H*D, H*D, 1)` | `(B, H, T, D)` | Tier 1a splits `H*D -> (H, D)` with strides `(D, 1)`; $\pi = (0, 2, 1, 3)$ | `reshape((B, T, H, D)); swapaxes(1, 2)` | `Known(True)` |
| `(B, H, T, D)` C-order `(H*T*D, T*D, D, 1)` | `(B, T, H*D)` | Tier 1a atoms `(B, H, T, D)`, $\pi = (0, 2, 1, 3)$, merge `(H, D)` needs $H \to D$ ($\tau_H = T D$ vs $D \cdot 1$) | `swapaxes(1, 2); reshape((B, T, H*D))` | `Unknown`, guard $B = 0 \lor H = 0 \lor T \le 1 \lor D = 0 \lor H = 1 \lor D = 1$ |
| `Layout((B, D, H), (D*H, 1, D))` | `(B, H*D)` | $\tau_H = D = D \cdot \tau_D \implies (H \to D) \in E_{\text{coal}}^{+}$; Hamiltonian path orders `(H, D)` | `swapaxes(1, 2); reshape((B, H*D))` | `Known(True)` |
| `(B, 4, 3, T)` C-order `(12*T, 3*T, T, 1)` | `(B, 2, T, 6)` | Tier 1b coalesces `(4, 3) -> (12, T)`; refines `12 -> (2, 6)` with strides `(6*T, T)`; $\pi = (0, 1, 3, 2)$ | `reshape((B, 2, 6, T)); swapaxes(2, 3)` | `Known(True)` |

### 3.6 Ranking contract and proof verification

Every lowered `Pipeline` is passed to `_prove(steps, source, target, initial_layout, facts)`, which:

1. Evaluates every step forward through `shaperules`'s exact shape rules under `facts` and rejects any step that is not `Known` or whose final shape is not equal to `target` under `facts`.
2. Evaluates the pipeline through `shaperules.layout` starting from `initial_layout`; if any `Reshaped` step is `Unknown`, delegates to `sr.requires(_adapter_chain(steps, source, initial_layout), facts=facts, expect=target, no_copy=True)` to obtain the exact `Condition` `guard` and sharpen `view` (`TRUE -> Known(True)`, `FALSE -> Known(False)`, otherwise `Unknown(..., guard)`).

Valid adapters are sorted deterministically by:

$$\text{order}(A) = (\text{view\_class},\; \text{semantic\_class},\; \lvert A.\text{steps} \rvert,\; \text{reshapes}(A),\; \text{canonical}(A.\text{steps})),$$

where `view_class` is `0` (`Known(True)`), `1` (`Unknown` guarded), `2` (`Known(False)`), and `semantic_class` is `0` (Tier 1a axis-preserving), `1` (Tier 1b block-coalesced), `2` (Tier 2 opaque flat reshape).

## 4. Part II: Bidirectional abstract interpretation on a shape-demand semilattice (`repair_graph`)

Whole-DAG shape repair is formulated as **bidirectional abstract interpretation**: a forward pass computes exact proven shapes on valid prefixes and unblamed branches, and a backward pass propagates **shape demands** (weakest shape preconditions) from the sink and failing nodes across a meet-semilattice $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$, allowing local algebraic solvers to synthesize repairs directly at any node or edge in the DAG.

### 4.1 The shape-demand meet-semilattice $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$

**Axis-slot semilattice $\mathcal{S}$.** Each axis constraint is an element of $\mathcal{S} = \{\bot_{\text{slot}}, \operatorname{Exact}(d), \operatorname{Bcast}(d), \operatorname{AtLeast}(k), \top_{\text{slot}}\}$ (with $d \in \mathcal{D}$ and $k \in \mathbb{Z}_{\ge 1}$), ordered by concretization $\gamma_{\text{slot}} : \mathcal{S} \to \mathcal{P}(\mathcal{D})$ modulo $F$:

- $\gamma_{\text{slot}}(\top_{\text{slot}}) = \mathcal{D}$ (any size);
- $\gamma_{\text{slot}}(\operatorname{AtLeast}(k)) = \{x \in \mathcal{D} \mid \text{at\_least}_F(x, k)\}$;
- $\gamma_{\text{slot}}(\operatorname{Bcast}(d)) = \{x \in \mathcal{D} \mid x \equiv_F 1 \lor x \equiv_F d\}$ (normalized so $\operatorname{Bcast}(1) = \operatorname{Exact}(1)$; note that in `broadcast(x, y)` against a sibling of size $1$, `x` is unconstrained and receives $\top_{\text{slot}}$, whereas `broadcast_to(x, 1)` produces $\operatorname{Exact}(1)$);
- $\gamma_{\text{slot}}(\operatorname{Exact}(d)) = \{x \in \mathcal{D} \mid x \equiv_F d\}$;
- $\gamma_{\text{slot}}(\bot_{\text{slot}}) = \emptyset$.

The slot meet $s_1 \sqcap_{\text{slot}} s_2$ is commutative, associative, and idempotent:

| $s_1 \sqcap_{\text{slot}} s_2$ | $\top_{\text{slot}}$ | $\operatorname{AtLeast}(k_2)$ | $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ |
|---|---|---|---|---|
| $\top_{\text{slot}}$ | $\top_{\text{slot}}$ | $\operatorname{AtLeast}(k_2)$ | $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ |
| $\operatorname{AtLeast}(k_1)$ | $\operatorname{AtLeast}(k_1)$ | $\operatorname{AtLeast}(\max(k_1, k_2))$ | $\operatorname{Exact}(d_2)$ if $k_1 \ge 2 \land \text{at\_least}_F(d_2, k_1)$; $\bot_{\text{slot}}$ if $k_1 \ge 2 \land \text{at\_most}_F(d_2, k_1-1)$; else $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ if $\text{at\_least}_F(d_2, k_1)$; $\bot_{\text{slot}}$ if $\text{at\_most}_F(d_2, k_1 - 1)$; else $\operatorname{Exact}(d_2)$ |
| $\operatorname{Bcast}(d_1)$ | $\operatorname{Bcast}(d_1)$ | (symmetric) | $\operatorname{Bcast}(d_1)$ if $d_1 \equiv_F d_2$; $\operatorname{Exact}(1)$ if $d_1 \not\equiv_F d_2$ and both can be $1$; else $\bot_{\text{slot}}$ | $\operatorname{Exact}(d_2)$ if $d_2 \equiv_F 1 \lor d_2 \equiv_F d_1$; $\bot_{\text{slot}}$ if proven apart and $d_2 \not\equiv_F 1$; else $\operatorname{Exact}(d_2)$ |
| $\operatorname{Exact}(d_1)$ | $\operatorname{Exact}(d_1)$ | (symmetric) | (symmetric) | $\operatorname{Exact}(d_1)$ if $d_1 \equiv_F d_2$; $\bot_{\text{slot}}$ if $\text{unequal}_F(d_1, d_2)$; else keep symbolic check |

**Shape-demand semilattice $\mathcal{L}$.** A shape demand $D \in \mathcal{L}$ is a tuple $(P, \nu, r_{\min})$ where:

- $P$ is a **rank pattern**: $\top_{\text{rank}}$ (any rank/axes), $\bot_{\text{rank}}$ (unsatisfiable), $\operatorname{Fixed}(s_0, \dots, s_{r-1})$ (exact rank $r$ with slots $s_i \in \mathcal{S}$), or $\operatorname{Suffix}(s_0, \dots, s_{k-1})$ (rank $\ge 0$ whose last $k$ axes, padded on the left with $1$ as NumPy broadcasting does, satisfy $s_0, \dots, s_{k-1}$, and any earlier axes are unconstrained);
- $\nu \in \mathcal{D} \cup \{\top_{\text{vol}}\}$ is a **volume invariant** $\operatorname{Numel}(N)$ requiring $\operatorname{vol}(S) \equiv_F N$;
- $r_{\min} \in \mathbb{Z}_{\ge 0}$ is a **minimum rank** constraint $\lvert S \rvert \ge r_{\min}$.

**Shape-level meet $D_1 \sqcap D_2$.** Meeting two shape demands combines each component and applies cross-tightening:

1. **Rank-pattern meet $P_1 \sqcap P_2$:**
   - $\operatorname{Fixed}(s_0, \dots, s_{r_1-1}) \sqcap \operatorname{Fixed}(s'_0, \dots, s'_{r_2-1}) = \bot$ if $r_1 \neq r_2$, else $\operatorname{Fixed}(s_0 \sqcap_{\text{slot}} s'_0, \dots, s_{r-1} \sqcap_{\text{slot}} s'_{r-1})$.
   - $\operatorname{Fixed}(s_0, \dots, s_{r-1}) \sqcap \operatorname{Suffix}(t_0, \dots, t_{k-1})$ right-aligns: for $j \in \{0, \dots, k-1\}$, slot $t_j$ meets $s_{r - k + j}$ if $r - k + j \ge 0$, or requires $1 \in \gamma_{\text{slot}}(t_j)$ when $r - k + j < 0$ (missing leading axis acts as $1$ in NumPy broadcasting!).
   - $\operatorname{Suffix}(s_0, \dots, s_{k_1-1}) \sqcap \operatorname{Suffix}(t_0, \dots, t_{k_2-1})$ right-aligns the overlapping tail of length $\min(k_1, k_2)$ via $\sqcap_{\text{slot}}$ and preserves the longer prefix.
2. **Volume meet $\nu_1 \sqcap \nu_2$:** $\operatorname{Numel}(N_1) \sqcap \operatorname{Numel}(N_2) = \bot$ if $\text{unequal}_F(N_1, N_2)$, else $\operatorname{Numel}(N_1)$.
3. **Cross-tightening ($\text{Fixed} \leftrightarrow \text{Numel}$):** If $P = \operatorname{Fixed}(s_0, \dots, s_{r-1})$ has $r - 1$ axes settled as $\operatorname{Exact}(d_i)$ (with $d_i \not\equiv_F 0$) and one open axis $s_j \in \{\top_{\text{slot}}, \operatorname{AtLeast}(k)\}$, and $\nu = \operatorname{Numel}(N)$ with quotient $q = N /_F \prod_{i \neq j} d_i$ found by `dims.exact_div`, tighten $s_j \leftarrow s_j \sqcap_{\text{slot}} \operatorname{Exact}(q)$. Conversely, if all $r$ axes of $\operatorname{Fixed}$ are $\operatorname{Exact}(d_i)$, check $\prod_i d_i$ against $\nu$ and prune to $\bot$ if unequal!

**Galois soundness invariant.** For every rule $f$, backward adjoint $\overleftarrow{f}_j$ on operand $j$ must be a **sound over-approximation** of the pre-image under $f$:

$$\forall S_1, \dots, S_m, \forall \theta \in \Theta_f:\quad \vec{f}(S_1, \dots, S_m; \theta) = \text{Known}(R) \land R \in \gamma(D_{\text{out}}) \implies S_j \in \gamma\big(\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta)\big).$$

Backward demand propagation operates in two distinct modes during repair search:

- **Fixed-parameter adjoint $\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta)$:** Assumes node $v$'s own parameter $\theta$ stays *unchanged* and propagates $D_{\text{out}}$ to operand $j$ so an *upstream* node can fix it.
- **Parameter-free (existential) adjoint $\overleftarrow{f}_j^{\exists}(D_{\text{out}}, S_{\neq j}) = \bigsqcup_{\theta' \in \Theta_f} \overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta')$:** Used only in multi-edit search when node $v$ itself may *also* be edited.

Because the forward rule engine checks every synthesized candidate, the soundness invariant guarantees no genuine repair is ever falsely pruned.

### 4.2 Algebraic op families: backward adjoints and local solvers

Nearly all 41 rules in `_SHAPE_RULES` partition into **7 algebraic families**. Instead of ad-hoc candidate menus, each family implements two small functions: its fixed-parameter backward adjoint $\overleftarrow{f}$ and its local parameter solver $\text{solve}_f(S_{\text{in}}, D_{\text{out}})$ (which directly solves for $\theta' \in \Theta_f$ from known input shape(s) and output demand $D_{\text{out}}$):

| Family | Rules in `_SHAPE_RULES` | Backward adjoint $\overleftarrow{f}(D_{\text{out}})$ | Local solver $\text{solve}_f(S_{\text{in}}, D_{\text{out}})$ |
|---|---|---|---|
| **Group actions** | `transpose`, `swapaxes`, `moveaxis` | Apply inverse permutation $\pi^{-1}$ to `Fixed` slots (or $\top_{\text{rank}}$ with $\nu$ preserved if `Suffix`) | Bipartite matching of $S_{\text{in}}$ slots against $D_{\text{out}}$ slots in $O(r^2)$ — works for **any rank** |
| **Broadcast monoid** | `broadcast`, `where`, `clip`, `broadcast_to`, `broadcast_arrays` | Suffix-aligned inverse against sibling shape $B$: $\operatorname{Bcast}(t)$ if $B_j \equiv_F 1$, else $\top_{\text{slot}}$ if $B_j \equiv_F t$ | For `broadcast_to`: solve `target` directly from $D_{\text{out}}$ at **any** DAG depth |
| **Contractions** | `matmul`, `dot`, `inner`, `tensordot`, `vecdot`, `outer` | Fix contracted axis to sibling's contracted size, slice free axes from $D_{\text{out}}$, broadcast-invert batch dims | Exchange operands (`matmul`, `dot`, `inner`, `tensordot`), or solve `axes` count/pairs (`tensordot`) |
| **Projections & injections** | `reduce`, `reduce_shape`, `arg_reduce`, `squeeze`, `expand_dims`, `index` | Insert $\top_{\text{slot}}$ / $\operatorname{AtLeast}(1)$ at dropped axes; require $\operatorname{Exact}(1)$ at squeezed axes (for `squeeze`) or slice length | Subsequence alignment of $S_{\text{in}}$ against $D_{\text{out}}$ — **any rank**, no $2^r$ cutoff; toggles `keepdims`, solves `axis`, swaps `i` $\leftrightarrow$ `slice(i, i+1)` / `None` in `index` |
| **Volume-preserving** | `reshape`, `ravel` | Propagate $\operatorname{Numel}(\operatorname{vol}(D_{\text{out}}))$ upstream (when $D_{\text{out}}$ is `Fixed` with exact slots) | Solve `newshape` directly from $S_{\text{in}}$ and $D_{\text{out}}$ (filling one $\top_{\text{slot}}$ with `-1` via `exact_div`) at **any** DAG depth |
| **Affine / additive axes** | `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`, `diff`, `pad`, `tile`, `repeat` | Exact match off-axis; exact inverse on `axis` ($t_a - \sum_{i \neq j} S_i[a]$, $t_a + n$, $t_a - l_a - r_a$, $t_a /_F \text{rep}$) | Match non-`axis` dims of operands to solve valid `axis` in $O(r)$; solve `pad_width` or `repeats` where single-axis |
| **Shape-preserving** | `cumulative`, `partition`, `argpartition`, `like`, `searchsorted` | Identity $D_{\text{in}} = D_{\text{out}}$ (with `MinRank` for axis-requiring `partition`/`cumulative`) | Solve `axis` / `kth` bounds when out of range |

Below are the exact backward formulas for the core families:

**1. Group actions (`transpose(x, axes)`, `swapaxes(x, a1, a2)`, `moveaxis(x, src, dst)`).** Given normalized permutation $\pi \in S_r$ (from `axes.normalize_axes`):

$$\overleftarrow{\pi}\big(\operatorname{Fixed}(t_0, \dots, t_{r-1}), \nu\big) = \big(\operatorname{Fixed}(t_{\pi^{-1}(0)}, \dots, t_{\pi^{-1}(r-1)}),\, \nu\big),$$

and $\overleftarrow{\pi}(\operatorname{Suffix}(\dots), \nu) = (\top_{\text{rank}}, \nu,\, r_{\min}=r)$ unless $D_{\text{out}}$ is `Fixed`. To solve $\theta'$ locally from $S_{\text{in}} = (d_0, \dots, d_{r-1})$ and $D_{\text{out}} = \operatorname{Fixed}(t_0, \dots, t_{r-1})$: build the bipartite compatibility graph $E_{\text{match}} = \{(i, j) \mid d_i \in \gamma_{\text{slot}}(t_j)\}$ and find perfect matchings $\pi$. For `swapaxes`, restrict to permutations with $\lvert \{i \mid \pi(i) \neq i\} \rvert = 2$; for `moveaxis`, single cyclic shifts; for `transpose`, enumerate valid bipartite matchings (typically 1 when dims are distinct, capped at `max_candidates` when symmetric such as `(n, n, n, n)`).

**2. Broadcast monoid (`broadcast(a, b)`, `broadcast_to(a, target)`).** For `broadcast(a, b)` with right-aligned sibling $B$ and output demand $D_{\text{out}} = \operatorname{Fixed}(t_0, \dots, t_{r-1})$ (or `Suffix`): align $a$, $B$, and $D_{\text{out}}$ from the right. At back-offset $k \ge 1$ with sibling size $b = B[-k]$ (or $1$ if $k > \lvert B \rvert$) and target slot $t = D_{\text{out}}[-k]$:

$$\text{slot}_a[-k] = \begin{cases} \top_{\text{slot}} & \text{if } b \equiv_F 1 \text{ and } t = \top_{\text{slot}}, \\ \operatorname{Exact}(1) \text{ or } \operatorname{Exact}(d) & \text{if } t = \operatorname{Exact}(d) \text{ and } b \equiv_F d \implies \operatorname{Bcast}(d), \\ \operatorname{Exact}(d) & \text{if } t = \operatorname{Exact}(d) \text{ and } \text{unequal}_F(b, d) \implies b \text{ must be } 1 \text{ and } \operatorname{Exact}(d), \\ \bot_{\text{slot}} & \text{if } t = \operatorname{Exact}(d) \text{ and } \text{unequal}_F(b, d) \text{ and } \text{unequal}_F(b, 1). \end{cases}$$

More compactly, for $t = \operatorname{Exact}(d)$: if $b \equiv_F d$, $a[-k]$ may be $1$ or $d$ ($\operatorname{Bcast}(d)$); if $b \equiv_F 1$, $a[-k]$ must be $d$ ($\operatorname{Exact}(d)$); if $b$ could be $1$ or $d$, $a[-k]$ lies in $\operatorname{Bcast}(d)$ (with forward proof deciding); if $b$ is proven neither $1$ nor $d$, the demand is $\bot$. Where $k > \lvert B \rvert$ and $k \le r$, $b$ acts as $1$, so $\text{slot}_a[-k] = t$. Crucially, because a missing leading axis of $a$ also acts as $1$ when $b \in \gamma_{\text{slot}}(t)$, any leading prefix of $\text{slot}_a$ where $b$ already satisfies $t$ collapses into a `Suffix` demand! For `broadcast_to(a, target)`, the backward adjoint on `a` against the written `target` is $\operatorname{Suffix}(\operatorname{Bcast}(\text{target}_0), \dots, \operatorname{Bcast}(\text{target}_{r-1}))$, and the local solver simply instantiates `target'` directly from $D_{\text{out}}$ (at **any** node in the DAG, not only the sink).

**3. Contractions (`matmul(a, b)`).** For `matmul` with operands of rank $\ge 2$, split each shape into $(\text{batch}, \text{row}, \text{col})$. Given right operand $B = (*B_{\text{batch}}, k_B, n)$ and output demand $D_{\text{out}}$ (with last two slots $t_{-2}, t_{-1}$ and batch prefix $D_{\text{batch}}$):

$$\overleftarrow{\text{matmul}}_0(D_{\text{out}}, B) = \operatorname{Suffix}\big(D_{\text{batch}} \text{ inverted against } B_{\text{batch}},\; t_{-2},\; \operatorname{Exact}(k_B)\big),$$

and symmetrically for operand $1$: $\overleftarrow{\text{matmul}}_1(D_{\text{out}}, A) = \operatorname{Suffix}(D_{\text{batch}} \text{ inverted against } A_{\text{batch}}, \operatorname{Exact}(k_A), t_{-1})$, with 1-D vector contractions handled by the standard promotion rules ($a$ of rank $1$ drops $t_{-2}$, $b$ of rank $1$ drops $t_{-1}$). Note that when $k_A$ or $k_B$ is known, `matmul` injects $\operatorname{Exact}(k_B)$ directly onto the inner axis of the upstream demand even if $D_{\text{sink}} = \top$!

**4. Projections and injections (`reduce`, `squeeze`, `expand_dims`, `index`).** For a reduction over axes $A \subseteq \{0, \dots, r-1\}$ with `keepdims=False`:

$$\overleftarrow{\text{reduce}}(D_{\text{out}}, A, \text{keepdims=False}) = \operatorname{Fixed}\big(\text{insert } \sigma_{\text{drop}} \text{ at } i \in A \text{ into } D_{\text{out}}\big),$$

where $\sigma_{\text{drop}} = \operatorname{AtLeast}(1)$ if the reduction refuses empty axes along $A$ (e.g., `max`, `min`, `argmax`), and $\top_{\text{slot}}$ otherwise (`sum`, `prod`). For `keepdims=True`, $\text{Exact}(1)$ slots in $D_{\text{out}}$ at $i \in A$ lift to $\sigma_{\text{drop}}$ (and any $t_i \in D_{\text{out}}$ with $1 \notin \gamma_{\text{slot}}(t_i)$ yields $\bot$). To solve `(axis, keepdims)` locally from $S_{\text{in}}$ and $D_{\text{out}}$ at **any rank**: align $D_{\text{out}}$ as a subsequence of $S_{\text{in}}$ (matching $1$s for `keepdims=True` and skipping dropped axes for `keepdims=False`) via dynamic programming in $O(\lvert S_{\text{in}} \rvert \cdot \lvert D_{\text{out}} \rvert)$—eliminating the $2^r$ cutoff completely.

**5. Volume-preserving (`reshape`, `ravel`).** For `reshape(x, newshape)`:

$$\overleftarrow{\text{reshape}}(D_{\text{out}}) = \begin{cases} \big(\top_{\text{rank}},\, \operatorname{Numel}(\operatorname{vol}(D_{\text{out}})),\, r_{\min}=0\big) & \text{if } D_{\text{out}} = \operatorname{Fixed}(\dots) \text{ has all } \operatorname{Exact}(d_j) \text{ slots}, \\ \top_{\mathcal{L}} & \text{otherwise.} \end{cases}$$

For the local solver at **any** node in the DAG: given $S_{\text{in}}$ and $D_{\text{out}} = \operatorname{Fixed}(t_0, \dots, t_{q-1})$, if all $t_j$ are $\operatorname{Exact}(d_j)$ and $\operatorname{vol}(S_{\text{in}}) \equiv_F \prod_j d_j$, emit `newshape = (d_0, ..., d_{q-1})`; if exactly one slot $t_k$ is open ($\top_{\text{slot}}$ or $\operatorname{AtLeast}(1)$) and $\prod_{j \neq k} d_j \mid_F \operatorname{vol}(S_{\text{in}})$, fill $t_k$ with either the exact quotient or `-1` (`newshape = (d_0, ..., -1, ..., d_{q-1})`).

**6. Affine / additive axis operations (`concatenate`, `stack`, `diff`, `pad`, `tile`, `repeat`).** For `concatenate([X_0, ..., X_{p-1}], axis=a)` and output demand $D_{\text{out}} = \operatorname{Fixed}(t_0, \dots, t_{r-1})$: on every axis $i \neq a$, operand $j$ receives $t_i$; on axis $a$, if $t_a = \operatorname{Exact}(d)$ and all sibling sizes $X_{k \neq j}[a]$ are known, operand $j$ receives $\operatorname{Exact}(d - \sum_{k \neq j} X_k[a])$ (or $\bot_{\text{slot}}$ if proven negative). Similarly:
- `diff(x, n=n, axis=a)`: $\text{slot}[a] = \operatorname{Exact}(d + n)$ when $t_a = \operatorname{Exact}(d)$ (with $\operatorname{AtLeast}(n)$ when $d \equiv_F 0$ or open);
- `pad(x, pad_width)`: $\text{slot}[i] = \operatorname{Exact}(d_i - l_i - r_i)$;
- `tile(x, reps)` / `repeat(x, k, axis=a)`: $\text{slot}[i] = \operatorname{Exact}(d_i /_F \text{rep}_i)$ via `dims.exact_div` (pruning to $\bot$ if indivisible!).

### 4.3 Whole-DAG blame propagation, diamond fan-outs, and self-interference

Given a `Chain` $G = (I, V, E)$, optional target expectation `expect`, and facts $F$:

1. **Forward pass:** Evaluate every step $v_0, \dots, v_{n-1}$ in topological order. Let $S_v$ be the `Known` shape of $v$ (when all its operands are `Known` and $\vec{f}_v$ answers `Known`), or `UNPROVEN` otherwise. Let $f_{\text{fail}}$ be the index of the first node whose answer is not `Known` (or $n$ if all nodes are `Known` and only the sink mismatches `expect`).
2. **Single-blame exactness lemma:** *If a single edit is applied at node $v$ (or edge $e = (u \to v)$), every node $w$ outside the forward reachable set $\operatorname{Reach}^{+}(v)$ preserves its exact original forward shape $S_w$.* Consequently, only nodes up to $f_{\text{fail}}$ can be edited in a single-edit repair (no later edit can make an earlier `Refused`/`Unknown` node `Known`), and any operand of a downstream node coming from outside $\operatorname{Reach}^{+}(v)$ is an immutable constant during the backward pass for $v$.
3. **Seeding demands:** Initialize $D_{v_{n-1}} = \operatorname{Fixed}(\text{expect})$ if `expect` is provided, else $\top_{\mathcal{L}}$. Additionally, at the first failing node $v_{f_{\text{fail}}}$ (e.g., `matmul(Ref(1), Ref("w"))` failing on inner axis), extract the rule's own precondition demand on its operands (for `matmul`, if `w` is known with shape $(\dots, k_w, n_w)$ and fails against `Ref(1)`, seed edge demand $\operatorname{Suffix}(\operatorname{Exact}(k_w), \top_{\text{slot}})$ on `Ref(1)` even when `expect=None`).
4. **Reverse topological demand pass & diamond meets:** Walk backward from $n - 1$ down to $0$. At each node $u$ with downstream consumers $w_1, \dots, w_c$:

$$D_u = \prod_{k=1}^{c} D_{u \leftarrow w_k} \qquad (\text{meet in } \mathcal{L}).$$

If $D_u = \bot$, no single edit at $u$ (or strictly upstream of $u$ when all paths pass through $u$) can satisfy all consumers simultaneously—prune that branch immediately.

5. **Handling diamond self-interference:** Suppose an upstream node $v$ reaches both operands of a downstream binary node $w$ (a diamond $v \rightsquigarrow u_1 \to w$ and $v \rightsquigarrow u_2 \to w$, e.g. `broadcast(v, transpose(v))`). Holding $S_{u_2}$ constant while inverting $w$ onto $u_1$ would be unsound if editing $v$ changes both $u_1$ and $u_2$ simultaneously! Therefore, let $\text{multi\_reach}(w)$ flag any node $w$ reachable from candidate blame node $v$ along two or more distinct operand paths. For any such self-interfering node $w$, replace its fixed-sibling backward adjoint with its **sibling-free (existential) over-approximation** (retaining only rank/volume/intrinsic constraints independent of the co-varying sibling, e.g., $D_{\text{out}}$'s rank for `broadcast` rather than `Exact` equality to the unedited sibling). Because forward verification checks the exact chain, this guarantees both soundness (no false positives) and completeness (diamond repairs are never wrongly pruned).

**Three end-to-end DAG traces:**

- **Trace 1 — Upstream `keepdims=False` (Attention):** `inputs={"x": (B, H, T, D), "w": (B, H, D, K)}`, steps `[reduce(x, axis=-1, keepdims=False), broadcast(0, x), matmul(1, w)]`, `expect=(B, H, T, K)`.
  1. Forward pass: $S_0 = (B, H, T)$, $S_1 = \text{Refused}$ (cannot broadcast $(B, H, T)$ with $(B, H, T, D)$), $f_{\text{fail}} = 1$.
  2. Backward pass from sink: $D_2 = \operatorname{Fixed}(B, H, T, K)$. Inverting `matmul(1, w)` against $S_w = (B, H, D, K)$ gives $D_1 = \operatorname{Suffix}(B, H, T, D)$ (exact match with `B, H, T` and `D` from `w`'s $k$-axis). Inverting `broadcast(0, x)` against $S_x = (B, H, T, D)$ gives $D_0 = \operatorname{Suffix}(\operatorname{Bcast}(B), \operatorname{Bcast}(H), \operatorname{Bcast}(T), \operatorname{Bcast}(D))$.
  3. At node `0` (`reduce(x, axis=-1, keepdims=False)`): local subsequence solver matches $S_x = (B, H, T, D)$ against $D_0$ (`Exact(B, H, T, 1)` satisfies `Suffix(Bcast(...))`) and immediately synthesizes `keepdims=True`! Forward verification confirms $S_0' = (B, H, T, 1)$, $S_1' = (B, H, T, D)$, $S_2' = (B, H, T, K)$.

- **Trace 2 — Non-sink upstream `reshape` bug:** `inputs={"x": (B, T, D), "w": (B, D, K)}`, steps `[reshape(x, (B, D, T)), matmul(0, w)]`, `expect=(B, T, K)`.
  1. Forward pass: $S_0 = (B, D, T)$, $S_1 = \text{Refused}$ (`matmul`: $T \neq D$).
  2. Backward pass: $D_1 = \operatorname{Fixed}(B, T, K) \implies D_0 = \operatorname{Fixed}(\operatorname{Bcast}(B), \operatorname{Exact}(T), \operatorname{Exact}(D))$ (inner axis $D$ comes from $w$'s row axis!).
  3. At node `0` (`reshape`): local solver sees $\operatorname{vol}(S_x) = B T D \equiv B T D = \operatorname{vol}(D_0)$ and synthesizes `newshape=(B, T, D)` directly—something PR #260 could never do because node `0` is not the sink.

- **Trace 3 — Diamond fan-out meet & contradiction prune:** `inputs={"x": (B, C, H, W)}`, node `0` is `reduce(x, axis=1, keepdims=False)` feeding both `1: broadcast(0, (B, 1, H, W))` and `2: matmul(0, (H, K))`, with sink `expect=(B, H, K)` on `2` and a join combining `1` and `2` (or requiring both `1` and `2` to remain `Known`). Consumer `1` sends $D_{0 \leftarrow 1} = \operatorname{Suffix}(\operatorname{Bcast}(B), \top_{\text{slot}}, \operatorname{Bcast}(H), \operatorname{Bcast}(W))$, while consumer `2` sends $D_{0 \leftarrow 2} = \operatorname{Fixed}(B, W, H)$ or $(B, H)$ depending on rank; their meet $D_{0 \leftarrow 1} \sqcap D_{0 \leftarrow 2}$ either tightens to a single consistent target shape (say `(B, 1, H, W)` if rank 4, or $\bot$ if consumer `1` needs `Fixed` rank 4 while consumer `2` needs `Fixed` rank 2), pruning impossible upstream edits before any forward trial is run.

### 4.4 Unifying parameter edits, edge adapters, and multi-edit search

Because every edge $e = (u \to v)$ carries both its forward proven shape $S_u$ and its backward demand $D_e$:

- **Edge-adapter insertion (`EdgeEdit`):** Whenever $S_u \notin \gamma(D_e)$ (or node $v$ fails even though $u$ is proven), instantiate target shape(s) $T_e$ solving $D_e$ (e.g., substituting `Exact` slots and resolving `Bcast` slots by retaining $S_u$'s dimensions where compatible or picking minimal permutations) and invoke **Part I (`synthesize_adapter(S_u, T_e, layout=L_u, facts=facts)`)**. Inserting the resulting adapter $A$ as a `Step` (or sequence of `Step`s) along edge $e$ turns `matmul((B, T, D), (K, D))` into `swapaxes(w, -2, -1); matmul(x, 0)` automatically. Single-call `sr.repairs` thus becomes a special case of `repair_graph` on a 1-step `Chain`.
- **Multi-edit search (`max_edits >= 1`):** Formulate multi-edit repair as bounded Dijkstra / best-first search over partial states `(cost, edits, active_demands)`. When a local edit $\theta'_v$ at node $v$ produces $S'_v \in \gamma(D_v)$ only under a refined input demand $D'_u = \overleftarrow{f}_v(D_v; \theta'_v)$ that current $S_u$ does not yet satisfy, push $(D'_u, \text{budget} - 1)$ upstream. For example, if a `matmul` needs both a `reduce(..., keepdims=True)` upstream *and* a `swapaxes` on the weights, 2-edit search solves both in milliseconds without quadratic blowup because backward demands guide each edit.
- **Optional guarded repairs (`allow_guarded=True`):** Replacing the `Known`-only forward verifier with `sr.requires(edited_chain, facts=facts, expect=expect)` surfaces repairs that hold under a non-trivial `Condition` (such as `D == K` or `T >= 1`) alongside unconditional `Known` proofs.

## 5. Proposed API and module structure

To avoid the `import shaperules.repairs` function-vs-module collision noted in [Preconditions of a chain](requires.md), module layout and public exports stay cleanly separated:

- `src/shaperules/_demand.py`: internal shape-demand semilattice (`SlotDemand`, `ShapeDemand`), `meet`, backward adjoints $\overleftarrow{f}$, and local solvers $\text{solve}_f$ for the 7 op families.
- `src/shaperules/adapters.py`: `AdapterOp`, `AdapterStep`, `Adapter`, and `synthesize_adapter`.
- `src/shaperules/graph.py`: `StepEdit`, `EdgeEdit`, `GraphRepair`, and `repair_graph`.
- `src/shaperules/__init__.py` & `Dialect`: re-exports `synthesize_adapter`, `repair_graph`, `AdapterOp`, `AdapterStep`, `Adapter`, `StepEdit`, `EdgeEdit`, `GraphRepair`, with `Dialect.repair_graph` and `Dialect.synthesize_adapter` delegating to the dialect's rules.

Illustrative public signatures:

```python
class AdapterOp(StrEnum):
    TRANSPOSE = "transpose"
    SWAPAXES = "swapaxes"
    MOVEAXIS = "moveaxis"
    SQUEEZE = "squeeze"
    EXPAND_DIMS = "expand_dims"
    RESHAPE = "reshape"

@dataclass(frozen=True, slots=True)
class Adapter:
    steps: tuple[AdapterStep, ...]
    result: Shape
    view: Outcome[bool]
    guard: Condition = TRUE
    # semantic_tier: "exact" | "coalesced" | "opaque"

def synthesize_adapter(
    source: ShapeLike | str,
    expect: ShapeLike | str,
    *,
    facts: Facts | None = None,
    layout: Layout | None = None,
    zero_copy: bool = False,
    max_candidates: int = 64,
) -> tuple[Adapter, ...]: ...

@dataclass(frozen=True, slots=True)
class EdgeEdit:
    consumer: int
    arg_index: int | tuple[int, int]  # positional arg, or (arg_index, list_index) for joins
    source_ref: Ref
    adapter: Adapter

@dataclass(frozen=True, slots=True)
class GraphRepair:
    edits: tuple[StepEdit | EdgeEdit, ...]
    chain: Chain
    shapes: Mapping[str | int, Shape]
    result: Shape
    guard: Condition = TRUE

def repair_graph(
    chain: Chain,
    *,
    expect: ShapeLike | str | None = None,
    facts: Facts | None = None,
    max_edits: int = 1,
    allow_insert: bool = True,
    max_candidates: int = 64,
) -> tuple[GraphRepair, ...]: ...
```

**Graph repair ranking contract:** Valid repairs are sorted deterministically by:

1. **Edit count** $\lvert \text{edits} \rvert$ (`0` for already-valid graphs first);
2. **Edit kind cost** (in-place parameter edits `StepEdit` ranked ahead of edge-adapter insertions `EdgeEdit` at equal edit count, with `EdgeEdit` sub-ranked by `adapter.view` class: proven view $\prec$ guarded view $\prec$ copy);
3. **Preservation of input symbolic names** in `result` (all input dim names kept first);
4. **Minimal node disturbance** (fewer lost names and smaller rank delta at edited nodes, plus no superfluous size-$1$ axes);
5. **Upstream causal parsimony** (earliest edited step index first, then canonical string representation).

## 6. Complexity, pruning, and caps

For distinct symbolic dimensions (the overwhelming majority of real ML and numerical shapes), every step of both algorithms runs in low-degree polynomial time regardless of tensor rank:

| Stage | Complexity (distinct dims) | Symmetry worst case (e.g. `(n, n, ..., n)`) | Deterministic cap / bound |
|---|---|---|---|
| Layout coalescence & atom factoring | $O(r \cdot \text{terms})$ | $O(r \cdot \text{terms})$ | Bounded by `forms.MAX_TERMS` |
| Atom partitioning into target groups | $O(m \cdot q)$ | Exponential in $m$ when atoms are identical | `max_refinements = 256`, `max_candidates = 64` |
| Coalescence-graph intra-group ordering | $O(\ell^2)$ for unique path; $O(\ell!)$ if degenerate | Bounded per group | Stop at first proven Hamiltonian path, else guarded, else canonical |
| Forward + backward lattice pass | $O(\lvert V \rvert \cdot r_{\max})$ | $O(\lvert V \rvert \cdot r_{\max})$ | Single linear pass per search state |
| Local solver (permutation / subsequence) | $O(r^2)$ | Exponential if all axes identical | `max_local_solutions = 32` per node |
| Multi-edit search | $O((b \cdot \lvert V \rvert)^k)$ for $k = \text{max\_edits}$ | Controlled by demand pruning ($\bot$) | `max_edits` (default `1`), `max_states = 512` |

All caps stop deterministically in canonical order so results never depend on hash randomization or wall-clock time.

## 7. Verification strategy

Every test in Milestones 1–4 runs against NumPy in CI's existing `test` job (adding zero JAX/torch calls and zero new CI jobs, per [Development](../contributing.md) and [Other libraries: measured](other-libraries.md)):

1. **Adapter soundness & arbitrary-layout property tests (`tests/test_adapters.py`):**
   - Hypothesis generates symbolic shape pairs, random view chains (`transpose`, `swapaxes`, `index` with slices, `broadcast_to`) producing non-trivial strided `Layout`s, and consistent `Facts`.
   - For every returned `Adapter` and every small concrete assignment satisfying `Facts`: executing the emitted `np.<op>` steps gives exact shape `target`; whenever `adapter.view == Known(True)` (or `adapter.guard.holds(sizes)`), `np.shares_memory(x, y)` must hold on non-empty arrays; whenever `adapter.view == Known(False)`, `not np.shares_memory(x, y)` must hold on non-empty arrays.
   - Explicit regression tests for split-then-permute (`(B, T, H*D) -> (B, H, T, D)`), non-C-order coalescence (`Layout((B, D, H), (D*H, 1, D)) -> (B, H*D)`), and block re-factoring (`(B, 4, 3, T) -> (B, 2, T, 6)`).
2. **Lattice laws & Galois soundness property tests (`tests/test_demand.py`):**
   - Hypothesis generates random slot/shape demands $D_1, D_2, D_3$ and checks commutativity ($D_1 \sqcap D_2 = D_2 \sqcap D_1$), associativity, idempotence, and cross-tightening soundness on sampled concrete shapes.
   - **Galois soundness invariant:** For every rule $f$ across all 7 op families, generate random operands $S_1, \dots, S_m$, parameters $\theta$, and output demand $D_{\text{out}}$; whenever $\vec{f}(S_1, \dots, S_m; \theta) = \text{Known}(R)$ and $R \in \gamma(D_{\text{out}})$, assert $S_j \in \gamma(\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta))$.
3. **Whole-DAG soundness & mutation completeness (`tests/test_graph_repairs.py`):**
   - **Soundness:** For every `GraphRepair` returned on random and curated `Chain`s, execute every step on NumPy arrays across small size assignments satisfying `Facts`, asserting no step raises and every intermediate and sink shape matches `repair.shapes[i]`.
   - **Mutation completeness:** Take valid multi-op NumPy pipelines (attention, conv-to-linear, batched outer/inner contractions, rank-8 transposes, non-sink `reshape`, diamond fan-outs), inject 1 or 2 upstream bugs (drop `keepdims=True`, wrong `axis`, wrong `reshape` target, missing `swapaxes` edge, dropped `None` in `index`), and assert the unmutated original pipeline (or an exact equivalent) is recovered in the top-ranked results.

## 8. Open design decisions

These five decisions should be settled on this design PR before Milestone 1 begins:

1. **Semantic vs. opaque reshape visibility in `synthesize_adapter`:** Should Tier 2 opaque flat reshapes (such as bare `reshape((B, H, T, D))` on `(B, T, H*D)`) be omitted when a Tier 1 semantic adapter exists, or returned after Tier 1 adapters so callers inspecting all valid paths still see them? *Proposed default:* return Tier 2 after Tier 1 (ranked by `semantic_class`), so `found[0]` is always semantic while full ambiguity remains inspectable.
2. **Edge-adapter insertions in `repair_graph` by default:** Should `repair_graph` enable `allow_insert=True` by default (ranking `StepEdit` ahead of `EdgeEdit` at equal edit count) or require callers to opt in? *Proposed default:* `allow_insert=True`, because missing transposes/reshapes before `matmul` are among the most common real shape failures and `StepEdit` still always wins ties.
3. **Guarded repairs in v1 vs. Milestone 5:** Should `repair_graph` expose `allow_guarded: bool = False` in Milestone 3/4 (calling `sr.requires`), or keep `repair_graph` strictly `Known`-only until Milestone 5? *Proposed default:* keep `Known`-only through Milestone 4 for predictable millisecond performance and add `allow_guarded` in Milestone 5.
4. **Stride-0 `broadcast_to` in `synthesize_adapter`:** [issue #241] mentions optional `broadcast_to` / `concatenate` adapters. Should `synthesize_adapter` stay view-size-preserving (`allow_broadcast=False` default) and add `allow_broadcast=True` (using `(1, *) -> (d, 0)`) in Milestone 5, keeping multi-input `concatenate` synthesis separate? *Proposed default:* yes.
5. **Runs of axes (`*B`):** `synthesize_adapter` currently refuses runs because `Layout` does not model runs. Should shape-only pass-through of a single shared leading run `(*B, H, T, D) -> (*B, T, H*D)` (with `view=Unknown` or shape-only mode) be supported in Milestone 5 or left out of scope?

## 9. Implementation milestones

Each milestone is structured as one focused, independently reviewable pull request:

- **Milestone 0 (this PR): Design record and alignment.** Review mathematical framework, resolve Section 8 open decisions, and close pull request #260 in favor of this plan.
- **Milestone 1: Strided layout morphism algebra (`shaperules.adapters`).** Implement `PolyForm` + `Facts` multiplicative refinement, coalescence normal form, coalescence digraph $\mathcal{G}_{\text{coal}}$, Three-Phase Factorization, peephole lowering, `sr.synthesize_adapter`, and `tests/test_adapters.py` (including arbitrary strided layouts and Hypothesis property tests).
- **Milestone 2: Shape-demand semilattice and algebraic op families (`shaperules._demand`).** Implement `SlotDemand`, `ShapeDemand`, meet $\sqcap$ with cross-tightening, backward adjoints $\overleftarrow{f}$, and local solvers $\text{solve}_f$ for all 7 op families, verified by `tests/test_demand.py` (lattice laws and Galois soundness across all 41 rules).
- **Milestone 3: Bidirectional single-edit whole-DAG repair (`shaperules.graph`).** Implement forward/backward demand propagation, diamond fan-out meets, self-interference relaxation, `sr.repair_graph` (`max_edits=1`, `StepEdit`), and `tests/test_graph_repairs.py` (soundness + mutation suite covering non-sink `reshape`, rank > 5 `transpose`, and diamonds).
- **Milestone 4: Unified edge-adapter insertions and bounded multi-edit search.** Connect `synthesize_adapter` into `repair_graph` via `EdgeEdit` and add bounded best-first `max_edits >= 1` search over residual demands, subsuming single-call `sr.repairs` and multi-bug pipelines.
- **Milestone 5: Dialects, guards, guides, and closure of [issue #241].** Wire `Dialect.repair_graph` and `Dialect.synthesize_adapter` (`torch`, `jax`, `mlx`), add optional `allow_guarded=True` via `sr.requires`, resolve Milestone 5 scope (`broadcast_to` / runs), write user guide pages and API reference entries, and close [issue #241].
