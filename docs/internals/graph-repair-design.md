# Algebraic graph repair and tensor-adapter synthesis: design

[issue #241]: https://github.com/sofeikov/shaperules/issues/241

This page specifies an algebraic design for the two graph-level synthesis problems in [issue #241]: whole-DAG shape repair (`repair_graph`) and zero-copy tensor-adapter synthesis (`synthesize_adapter`). Both build directly on `shaperules`'s existing symbolic stack (`PolyForm`, `Facts`, `Condition`, `Layout`, `Chain`, and `requires`). Both follow one invariant: algebraic synthesis proposes candidates, and the forward rule engine proves them ($\text{Synthesize} \implies \text{ForwardProve}$).

## 1. Shared algebraic foundations

Both parts of this design work over the same symbolic objects in `shaperules`.

**Symbolic sizes and admissible assignments under `Facts`.** Let $\mathcal{D}$ be the set of symbolic sizes (`PolyForm` over non-negative integer atoms and floored divisions, plus non-negative integer literals, without `ANY`). Sizes form a commutative semiring $(\mathcal{D}, +, \cdot, 0, 1)$. A `Facts` object $F$ restricts the variable assignments to an admissible set $\Omega_F \subseteq \mathbb{Z}_{\ge 0}^k$ that satisfies every equality, bound, exclusion, and divisibility rule in $F$. Two sizes $a, b \in \mathcal{D}$ are equivalent under $F$ when they evaluate to the same integer on every admissible assignment:

$$a \equiv_F b \iff \forall \mathbf{v} \in \Omega_F,\; a(\mathbf{v}) = b(\mathbf{v}).$$

Reasoning under $F$ treats equivalent expressions as the same size (the quotient $\mathcal{D}/{\equiv_F}$). Likewise, exact divisibility under $F$ is $b \mid_F a$, meaning $a(\mathbf{v})$ is a multiple of $b(\mathbf{v})$ on all of $\Omega_F$. In code, `dims.equal(a, b, F)` and `dims.exact_div` are **sound** decision procedures for $\equiv_F$ and $\mid_F$: a `True` or non-`None` result proves the relation on all of $\Omega_F$, while `False` or `None` means "not proven". We also use the sound predicates $\text{at\_least}_F(d, k)$, $\text{at\_most}_F(d, k)$, $\text{can\_be}_F(d, k)$, and $\text{never\_negative}_F(d - d')$ from `shaperules.dims` and `shaperules.facts`.

*Example:* With `Facts().equal("c", "2*h").at_least("h", 1)`, every assignment in $\Omega_F$ has `c == 2*h >= 2`, so `c` $\equiv_F$ `2*h`, `h` $\mid_F$ `c`, and $\text{at\_least}_F(\text{c}, 2)$ holds.

**Shapes and volumes.** A ranked symbolic shape of rank $r \ge 0$ is a tuple $S = (d_0, \dots, d_{r-1}) \in \mathcal{D}^r$. Its element count (volume) is the commutative product:

$$\operatorname{vol}(S) = \prod_{i=0}^{r-1} d_i \in \mathcal{D}, \qquad \operatorname{vol}(()) = 1.$$

Here `()` is a 0-d scalar that holds 1 element, not an empty array. An empty array has a `0` axis, such as `(0,)` or `(0, 3)`, and has volume `0`. Defining $\operatorname{vol}(()) = 1$ keeps volume multiplicative ($\operatorname{vol}(S_1 \mathbin{\Vert} S_2) = \operatorname{vol}(S_1) \cdot \operatorname{vol}(S_2)$) and ensures `reshape`, `squeeze`, and `expand_dims` between `(1,)` and `()` conserve element count.

**Strided layouts as affine coordinate maps.** A `Layout` $L = (S, \sigma, o)$ of rank $r$ pairs $S = (d_0, \dots, d_{r-1})$ with signed strides $\sigma = (\sigma_0, \dots, \sigma_{r-1}) \in \mathcal{Z}^r$ (polynomials with possibly negative coefficients) and offset $o \in \mathcal{Z}$. It maps each index tuple $x \in \mathcal{B}(S) = \prod_{i=0}^{r-1} \{0, \dots, d_i - 1\}$ to a buffer offset:

$$\phi_L(x_0, \dots, x_{r-1}) = o + \sum_{i=0}^{r-1} x_i \sigma_i.$$

As recorded in [Layouts](layouts.md), a layout claims only the addresses $\phi_L(x)$ for $x \in \mathcal{B}(S)$: axes with $d_i \equiv_F 1$ fix $x_i = 0$ so $\sigma_i$ does not matter, and any $d_k \equiv_F 0$ makes $\mathcal{B}(S) = \emptyset$.

**Computation DAGs (`Chain`).** A `Chain` $G = (I, V, E)$ holds named input shapes $I = \{k \mapsto S_k\}$ (with optional input layouts $L_k$) and topologically ordered steps $V = (v_0, \dots, v_{n-1})$. Each step $v_i$ calls rule $f_i \in \text{\_SHAPE\_RULES}$ on operands referencing $I \cup \{v_0, \dots, v_{i-1}\}$ with static parameters $\theta_i \in \Theta_{f_i}$. Its forward transfer function is $\vec{f}_i(S_{e_{i,1}}, \dots, S_{e_{i,m_i}}; \theta_i) \in \text{Outcome}[\text{Shape}]$.

**Trusted proof kernel.** Algebraic solvers may over-approximate when generating candidates. Every returned `Adapter` or `GraphRepair` is checked forward through `shaperules`'s exact rules (under the active `Dialect`), `shaperules.layout`, and `sr.requires(..., no_copy=True)` under $F$. Soundness never relies on completeness of the algebraic search.

## 2. Part I: Strided layout morphism algebra (`synthesize_adapter`)

An **adapter** sits between a **producer** (an existing tensor or upstream op whose output has shape and layout $L_{\text{src}} = (S, \sigma, o)$) and a **consumer** (a downstream op or interface that expects shape $T = (t_0, \dots, t_{q-1})$). It bridges that shape mismatch with value-preserving view ops, without changing elements and ideally without copying the buffer. Synthesizing an adapter under facts $F$ factors a coordinate-preserving map $L_{\text{src}} \to L_{\text{tgt}}$ over canonical view ops. The algebra models general **strided row-major (C-order) memory layouts** (as used by NumPy, PyTorch, and MLX), independently of any single runtime's API syntax.

### 2.1 View primitives as coordinate-map morphisms

Each canonical operation in `AdapterOp = {transpose, swapaxes, moveaxis, squeeze, expand_dims, reshape}` acts on modes $(d_i, \sigma_i)$ through four elementary layout morphisms:

1. **Split (mode refinement):** Replaces one mode $(d, \sigma)$ with $d \equiv_F a \cdot b$ by two adjacent modes $((a, b\sigma), (b, \sigma))$. Every $x \in [0, a b)$ writes uniquely as $x = q b + r$ with $q \in [0, a)$ and $r \in [0, b)$, so $x \sigma = q(b\sigma) + r\sigma$. Split is **unconditionally zero-copy** for any stride $\sigma$, including negative or zero strides.
2. **Permute:** Reorders modes $(d_i, \sigma_i)_{i=0}^{r-1} \mapsto (d_{\pi(i)}, \sigma_{\pi(i)})_{i=0}^{r-1}$ for $\pi \in S_r$. Permuting $\mathcal{B}(S)$ preserves the buffer image of $\phi_L$ and is **unconditionally zero-copy**.
3. **Unit insert / delete (`expand_dims` / `squeeze`):** Inserts $(1, 0)$ at any axis position, or removes a mode $(d_i, \sigma_i)$ with $d_i \equiv_F 1$. Because $x_i = 0$ on $\mathcal{B}(S)$, both preserve $\phi_L$ identically and are **unconditionally zero-copy**.
4. **Merge (mode coarsening):** Replaces two adjacent modes $(d_u, \sigma_u), (d_v, \sigma_v)$ with $(d_u d_v, \sigma_v)$ in row-major (C-order) traversal, where the inner coordinate $x_v$ varies fastest. As shown in [Layouts](layouts.md), the offset $x_u \sigma_u + x_v \sigma_v$ equals $(x_u d_v + x_v) \sigma_v$ for all $(x_u, x_v) \in [0, d_u) \times [0, d_v)$ **if and only if** the **coalescence condition** holds:

$$C(u, v) \;\equiv\; (\sigma_u = d_v \sigma_v) \;\lor\; (d_u \le 1) \;\lor\; (d_v \le 1) \;\lor\; \bigvee_{k=0}^{r-1} (d_k = 0).$$

*Example:* A C-order matrix `Layout((m, n), (n, 1))` satisfies $\sigma_0 = d_1 \sigma_1$ ($n = n \cdot 1$) and merges to `(m*n,)` zero-copy; its transpose `Layout((m, n), (1, m))` has $1 \neq n \cdot m$, so merging copies unless $m \le 1$ or $n \le 1$.

When `broadcast_to` is enabled (Section 7, Decision 4), a fifth primitive **broadcast** replaces $(1, *)$ with $(d, 0)$, which is also zero-copy under strided layouts.

### 2.2 Coalescence normal form and the coalescence digraph

Given a layout $L = (S, \sigma, o)$ and facts $F$:

**Block coalescence.** Strip modes with $d_i \equiv_F 1$ (if all modes are $1$, keep one size-$1$ mode). Merge adjacent modes $(i, i+1)$ whenever $\sigma_i \equiv_F d_{i+1} \sigma_{i+1}$ into a contiguous super-mode $(M_b, s_b)$ with $M_b = \prod_{k \in b} d_k$ and $s_b = \sigma_{\text{last}(b)}$. The resulting layout $L^{\text{coal}}$ is the **coalesced normal form** of $L$. It collapses contiguous sub-tensors into single modes without losing any view property: any non-empty C-order layout collapses to $(\operatorname{vol}(S), 1)$, while transposed or sliced layouts keep their maximal contiguous blocks.

**Refined atomic modes and the coalescence digraph.** Suppose $L$ (or a split refinement of $L$) decomposes into atomic modes $\mathcal{A} = \{(a_1, \tau_1), \dots, (a_m, \tau_m)\}$ with no $a_k \equiv_F 1$. Define the directed **coalescence digraph** $\mathcal{G}_{\text{coal}}(\mathcal{A}) = (\mathcal{A}, E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?})$ over distinct atoms $u \neq v$:

$$(u \to v) \in E_{\text{coal}}^{+} \iff \tau_u \equiv_F a_v \tau_v,$$

$$(u \to v) \in E_{\text{coal}}^{?} \iff (u \to v) \notin E_{\text{coal}}^{+} \;\land\; \neg \text{proven\_false}_F\big((\tau_u = a_v \tau_v) \lor (a_u \le 1) \lor (a_v \le 1)\big).$$

Each conditional edge $(u \to v) \in E_{\text{coal}}^{?}$ carries the local guard $\kappa(u, v) \equiv (\tau_u = a_v \tau_v) \lor (a_u \le 1) \lor (a_v \le 1)$. When $\tau_u$ and $a_v \tau_v$ are proven unequal and $\text{at\_least}_F(a_u, 2) \land \text{at\_least}_F(a_v, 2)$, no edge $u \to v$ exists: merging $u$ before $v$ copies on non-empty tensors.

*Example:* For `Layout((B, D, H), (D*H, 1, D))`, $\tau_H = D = D \cdot \tau_D$ creates a proven edge $(H \to D) \in E_{\text{coal}}^{+}$, while $(D \to H)$ is only in $E_{\text{coal}}^{?}$ (when $D \le 1$ or $H \le 1$), so `(H, D)` is the unique unconditional zero-copy merge order.

**Lemma (Zero-copy merge characterization).** *Suppose target axis $t_j = \prod_{p=1}^{\ell} a_{k_p}$ merges atomic modes $(k_1, \dots, k_\ell)$ in that order, with no shape dimension proven $0$. Then the merge is:*

1. *unconditionally zero-copy under $F$ if $(k_p \to k_{p+1}) \in E_{\text{coal}}^{+}$ for all $1 \le p < \ell$;*
2. *guarded zero-copy if $(k_p \to k_{p+1}) \in E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?}$ for all $1 \le p < \ell$, with guard $\big(\bigwedge_{p=1}^{\ell-1} \kappa(k_p, k_{p+1})\big) \lor \bigvee_i (d_i = 0)$ (refined by `requires(..., no_copy=True)`);*
3. *a proven copy if some consecutive pair $(k_p, k_{p+1})$ has no edge in $\mathcal{G}_{\text{coal}}(\mathcal{A})$ and $\text{at\_least}_F(d_i, 1)$ holds for all $i$.*

This works identically for any strided layout (C-order, F-order, or transposed). Finding a zero-copy merge order for a target group $G_j$ reduces to finding a directed Hamiltonian path in the induced subgraph $\mathcal{G}_{\text{coal}}(\mathcal{A})|_{G_j}$.

### 2.3 The Three-Phase Canonical Factorization Theorem

**Theorem (Three-Phase View Factorization).** *Every finite composition of `{transpose, swapaxes, moveaxis, squeeze, expand_dims, reshape}` from source layout $L_{\text{src}} = (S, \sigma, o)$ to target shape $T$ with $\operatorname{vol}(S) \equiv_F \operatorname{vol}(T)$ is behaviorally equivalent (producing the same coordinate map $\phi_{L_{\text{tgt}}}$ and equal or strictly weaker copy requirements) to a pipeline in three canonical phases:*

$$L_{\text{src}} \xrightarrow{\;\text{Phase 1: Drop 1s + Split into atoms }\mathcal{A}\;} L_{\text{atoms}} \xrightarrow{\;\text{Phase 2: Permute }\pi \in S_m\;} L_{\text{aligned}} \xrightarrow{\;\text{Phase 3: Merge atoms + Insert 1s}\;} L_{\text{tgt}}.$$

*Proof sketch.* Three commutation laws reduce any view pipeline to this normal form:

1. **Unit axes commute out:** Deleting a size-$1$ mode (`squeeze`) commutes left past splits, permutations, and merges; inserting a size-$1$ mode (`expand_dims`) commutes right past permutations and merges.
2. **Splits commute left past permutations:** Permuting by $\pi$ and splitting axis $j$ into $(a, b)$ produces the same modes $((a, b\sigma_{\pi(j)}), (b, \sigma_{\pi(j)}))$ as splitting axis $\pi(j)$ first and applying the lifted permutation $\tilde{\pi}$.
3. **Common refinement eliminates intermediate merges:** If an intermediate `reshape` merges modes $(u, v)$ and a later `reshape` splits the product across another boundary, splitting both to their common factors before permuting either removes a false copy (when $(u, v)$ did not coalesce) or preserves the exact stride relation (when $\sigma_u = d_v \sigma_v$). $\square$

*Example:* For `(B*H, T, D) -> (B, T, H*D)`, Phase 1 splits `B*H` into `(B, H)`, Phase 2 swaps axes `1` and `2` to `(B, T, H, D)`, and Phase 3 merges `(H, D)` into `H*D`.

### 2.4 Common multiplicative refinement over `PolyForm` and `Facts`

To build the Three-Phase Factorization, we compute a **common multiplicative refinement** between source modes and target modes over $(\mathcal{D}, \cdot, 1)$ under $F$. We separate two tiers so axis-preserving pipelines always beat accidental flat reshapes:

**Tier 1 — Semantic (axis-respecting) refinement:** Keeps source-axis correspondence intact:

1. **Normalize under $F$:** Substitute equalities from $F$ that bind one name to another or to a constant or monomial, and drop axes with $d_i \equiv_F 1$ from $S$ (giving $S'$) and $t_j \equiv_F 1$ from $T$ (giving $T'$).
2. **Factor modes into `PolyForm` atoms:** Treat plain integers as constant `PolyForm`s (no separate integer branch is needed). Apply one uniform content-primitive factorization to every mode $p \in S' \cup T'$:

   $$p = c \cdot \left(\prod_k x_k^{e_k}\right) \cdot \tilde{p},$$

   where $c \in \mathbb{Z}_{\ge 1}$ is the GCD of all coefficients (integer content), $\prod_k x_k^{e_k}$ is the monomial content, and $\tilde{p}$ is the primitive polynomial residual ($\tilde{p} = 1$ for plain integers and monomials). Check cross-axis divisibility between distinct primitive residuals $\tilde{p}$ via `forms.exact_div`.

3. **Integer-content refinement:** Only when integer contents $c$ do not match 1-to-1 across matching symbolic factors, refine them by pairwise $\gcd$ (for example, matching `(6)` against `(2, 3)`, or `(4, 3)` against `(2, 6)` inside a coalesced block). Keeping $c$ intact first avoids needlessly splitting coarse sizes like `6` in `(6, n) -> (n, 6)`.
4. **Partition atoms into target axes:** Each $t_j \in T'$ claims a disjoint subset $G_j \subseteq \mathcal{A}$ whose product equals $t_j$ under $F$:
   - **Sub-tier 1a (Uncoalesced refinement):** $\mathcal{A}$ refines the original source axes $S'$ directly. This handles `(B, T, H*D) -> (B, H, T, D)` and `(B, H, T, D) -> (B, T, H*D)`.
   - **Sub-tier 1b (Block-coalesced refinement):** $\mathcal{A}$ refines the coalesced super-modes $L_{\text{src}}^{\text{coal}}$. This handles contiguous block re-factoring such as `(B, 4, 3, T) -> (B, 2, T, 6)`.

**Tier 2 — Opaque flat-reshape fallback:** When $\operatorname{vol}(S) \equiv_F \operatorname{vol}(T)$ holds globally (or $T$ uses `-1`) and no Tier 1 refinement succeeds, emit `reshape(T)` directly and check it via `layout.reshape` and `requires(..., no_copy=True)`. This keeps data-scrambling flat reshapes from competing with valid semantic adapters.

**Scope of volume-conserving size changes.** Three cases arise when sizes change while $\operatorname{vol}(S) = \operatorname{vol}(T)$:

- Dropping and re-adding a size-$1$ axis (such as `(B, 1, D) -> (B, D, 1)`) conserves every element and is handled cleanly by Phases 1 and 3.
- Equal-volume view reshapes—concrete `(3, 2) -> (2, 3)` (Tier 1a `swapaxes` ranked ahead of Tier 2 `reshape`), polynomial identities `(n*n - 1,) -> (n - 1, n + 1)` (factored via `forms.exact_div`, with the forward proof enforcing `n >= 1`), or empty shapes `(0, 5) -> (0, 6)` (Tier 2 zero-copy)—all satisfy the view model.
- Non-view pairs that discard and re-add elements (such as `diff` then `pad` taking `n -> n - 1 -> n`, or `reduce` then `broadcast_to`) alter data values. They are outside `synthesize_adapter` and are handled by `repair_graph` using each op's backward adjoint.

Separating Tier 1 from Tier 2 is critical. On `(B, T, H*D) -> (B, H, T, D)`, a bare `reshape((B, H, T, D))` is both shorter (1 step vs. 2 steps) and unconditionally zero-copy, yet it **scrambles the axes** `T` and `H`. Ranking Tier 1a before Tier 1b before Tier 2 ensures `reshape((B, T, H, D)); swapaxes(1, 2)` always comes first.

### 2.5 Constructive ordering, canonical op lowering, and worked examples

Given a partition $(G_0, \dots, G_{q'-1})$ of the refined atoms $\mathcal{A}$:

1. **Constructive intra-group ordering:** For each target axis $t_j$ with atom set $G_j$, inspect the induced coalescence subgraph $\mathcal{G}_{\text{coal}}(\mathcal{A})|_{G_j}$:
   - Order $G_j$ along a directed Hamiltonian path in $E_{\text{coal}}^{+}$ first (unconditional zero-copy);
   - Else order along a directed Hamiltonian path in $E_{\text{coal}}^{+} \cup E_{\text{coal}}^{?}$ (guarded zero-copy);
   - Else fall back to canonical index order (proven copy).
2. **Global permutation $\pi$:** Concatenating the ordered groups gives the aligned atom sequence $\tilde{\mathcal{A}} = G_0^{\text{ord}} \mathbin{\Vert} \dots \mathbin{\Vert} G_{q'-1}^{\text{ord}}$, which fixes $\pi \in S_m$ directly with no $m!$ search. When repeated dims allow several matchings (such as `(n, n) -> (n, n)`), emit candidates in canonical order up to `max_candidates`, with the identity first.
3. **Lowering to canonical view ops (`AdapterStep`):** Lower the three phases into `shaperules`'s library-neutral op IR (`AdapterStep`, using the same op names as `Chain`—rendering `np.`, `torch.`, `jnp.`, or `mx.` syntax belongs in a thin client formatter, not in the solver):
   - **Phase 1:** If any source axis splits (or block-coalesces and splits), emit one `reshape(S_atoms)`; else if unit axes are dropped and $\pi \neq \text{id}$, emit `squeeze`.
   - **Phase 2:** Lower $\pi$ to the shortest single op: `None` for $\pi = \text{id}$, `swapaxes(i, j)` for a single swap, `moveaxis(s, d)` for a single axis move, or `transpose(pi)` otherwise.
   - **Phase 3:** If every group has size $\le 1$, insert target unit axes with `expand_dims`; else emit one `reshape(T)`. When $\pi = \text{id}$, collapse Phases 1 and 3 into a single `reshape(T)` (or `squeeze` / `expand_dims` / empty identity).

**Four worked examples:**

| Source $L_{\text{src}}$ (strides) | Target $T$ | Coalescence / Refinement | Canonical steps (`AdapterStep`) | `view` / `guard` |
|---|---|---|---|---|
| `(B, T, H*D)` C-order `(T*H*D, H*D, 1)` | `(B, H, T, D)` | Tier 1a splits `H*D -> (H, D)` with strides `(D, 1)`; $\pi = (0, 2, 1, 3)$ | `reshape((B, T, H, D)); swapaxes(1, 2)` | `Known(True)` |
| `(B, H, T, D)` C-order `(H*T*D, T*D, D, 1)` | `(B, T, H*D)` | Tier 1a atoms `(B, H, T, D)`, $\pi = (0, 2, 1, 3)$, merge `(H, D)` needs $H \to D$ ($\tau_H = T D$ vs $D \cdot 1$) | `swapaxes(1, 2); reshape((B, T, H*D))` | `Unknown`, guard $B = 0 \lor H = 0 \lor T \le 1 \lor D = 0 \lor H = 1 \lor D = 1$ |
| `Layout((B, D, H), (D*H, 1, D))` | `(B, H*D)` | $\tau_H = D = D \cdot \tau_D \implies (H \to D) \in E_{\text{coal}}^{+}$; path orders `(H, D)` | `swapaxes(1, 2); reshape((B, H*D))` | `Known(True)` |
| `(B, 4, 3, T)` C-order `(12*T, 3*T, T, 1)` | `(B, 2, T, 6)` | Tier 1b coalesces `(4, 3) -> (12, T)`; refines `12 -> (2, 6)` with strides `(6*T, T)`; $\pi = (0, 1, 3, 2)$ | `reshape((B, 2, 6, T)); swapaxes(2, 3)` | `Known(True)` |

### 2.6 Ranking contract and proof verification

Every lowered pipeline is checked in two clean layers:

1. **Shape proof (dialect-aware):** Walk every step forward through the active `Dialect`'s shape rules under `facts`. Drop any pipeline where a step is not `Known` or the final shape does not equal `target` under `facts`.
2. **Layout proof (strided row-major model):** Walk the pipeline through `shaperules.layout` from `initial_layout`. If a `Reshaped` step answers `Unknown`, call `sr.requires(_adapter_chain(steps, source, initial_layout), facts=facts, expect=target, no_copy=True)` to obtain the exact `Condition` `guard` and sharpen `view` (`TRUE -> Known(True)`, `FALSE -> Known(False)`, else `Unknown(..., guard)`). For non-aliased or compiled dialects where strided buffer sharing does not apply, callers pass `zero_copy=False` and still get exact shape-proven pipelines from the same 3-phase algebra.

Valid adapters are sorted deterministically by:

$$\text{order}(A) = (\text{is\_opaque},\; \text{view\_class},\; \text{semantic\_class},\; \lvert A.\text{steps} \rvert,\; \text{reshapes}(A),\; \text{canonical}(A.\text{steps})),$$

where `is_opaque` is `False` for Tier 1 and `True` for Tier 2, `view_class` is `0` (`Known(True)`), `1` (`Unknown` guarded), `2` (`Known(False)`), and `semantic_class` is `0` (Tier 1a axis-preserving), `1` (Tier 1b block-coalesced), `2` (Tier 2 opaque flat reshape).

## 3. Part II: Bidirectional abstract interpretation on a shape-demand semilattice (`repair_graph`)

Whole-DAG shape repair runs **bidirectional abstract interpretation**. A forward pass computes proven shapes on valid prefixes and unaffected branches. A backward pass propagates **shape demands** (weakest shape preconditions) from the sink and failing nodes across a meet-semilattice $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$, so local algebraic solvers can repair any node or edge in the DAG.

### 3.1 The shape-demand meet-semilattice $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$

A **bounded meet-semilattice** $(\mathcal{L}, \sqsubseteq, \sqcap, \top, \bot)$ is a partially ordered set of abstract constraints where every pair of constraints has a unique combined constraint (their greatest lower bound):

- **Order ($\sqsubseteq$):** $A \sqsubseteq B$ means $A$ is at least as strict as $B$, so every shape allowed by $A$ is allowed by $B$ ($\gamma(A) \subseteq \gamma(B)$).
- **Meet ($\sqcap$):** $A \sqcap B$ is the combined constraint ("both $A$ and $B$ hold"); it is commutative, associative, and idempotent.
- **Top ($\top$):** The weakest element (no constraint; $\gamma(\top)$ contains every shape, and $A \sqcap \top = A$).
- **Bottom ($\bot$):** The contradiction element (no shape satisfies it; $\gamma(\bot) = \emptyset$, and $A \sqcap \bot = \bot$).

*Example:* $\operatorname{Exact}(8) \sqsubseteq \operatorname{Bcast}(8) \sqsubseteq \top_{\text{slot}}$, $\operatorname{Bcast}(8) \sqcap \operatorname{AtLeast}(2) = \operatorname{Exact}(8)$, and $\operatorname{Exact}(8) \sqcap \operatorname{Exact}(4) = \bot_{\text{slot}}$.

**Axis-slot semilattice $\mathcal{S}$.** An axis constraint is an element of $\mathcal{S} = \{\bot_{\text{slot}}, \operatorname{Exact}(d), \operatorname{Bcast}(d), \operatorname{AtLeast}(k), \top_{\text{slot}}\}$ ($d \in \mathcal{D}$, $k \in \mathbb{Z}_{\ge 1}$), with concretization $\gamma_{\text{slot}} : \mathcal{S} \to \mathcal{P}(\mathcal{D})$:

- $\gamma_{\text{slot}}(\top_{\text{slot}}) = \mathcal{D}$ (any size);
- $\gamma_{\text{slot}}(\operatorname{AtLeast}(k)) = \{x \in \mathcal{D} \mid \text{at\_least}_F(x, k)\}$;
- $\gamma_{\text{slot}}(\operatorname{Bcast}(d)) = \{x \in \mathcal{D} \mid x \equiv_F 1 \lor x \equiv_F d\}$ (normalized with $\operatorname{Bcast}(1) = \operatorname{Exact}(1)$; in `broadcast(x, y)` against sibling `1`, `x` is unconstrained so it gets $\top_{\text{slot}}$, while `broadcast_to(x, 1)` gives $\operatorname{Exact}(1)$);
- $\gamma_{\text{slot}}(\operatorname{Exact}(d)) = \{x \in \mathcal{D} \mid x \equiv_F d\}$;
- $\gamma_{\text{slot}}(\bot_{\text{slot}}) = \emptyset$.

The slot meet $s_1 \sqcap_{\text{slot}} s_2$ is commutative, associative, and idempotent:

| $s_1 \sqcap_{\text{slot}} s_2$ | $\top_{\text{slot}}$ | $\operatorname{AtLeast}(k_2)$ | $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ |
|---|---|---|---|---|
| $\top_{\text{slot}}$ | $\top_{\text{slot}}$ | $\operatorname{AtLeast}(k_2)$ | $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ |
| $\operatorname{AtLeast}(k_1)$ | $\operatorname{AtLeast}(k_1)$ | $\operatorname{AtLeast}(\max(k_1, k_2))$ | $\operatorname{Exact}(d_2)$ if $k_1 \ge 2 \land \text{at\_least}_F(d_2, k_1)$; $\bot_{\text{slot}}$ if $k_1 \ge 2 \land \text{at\_most}_F(d_2, k_1-1)$; else $\operatorname{Bcast}(d_2)$ | $\operatorname{Exact}(d_2)$ if $\text{at\_least}_F(d_2, k_1)$; $\bot_{\text{slot}}$ if $\text{at\_most}_F(d_2, k_1 - 1)$; else $\operatorname{Exact}(d_2)$ |
| $\operatorname{Bcast}(d_1)$ | $\operatorname{Bcast}(d_1)$ | (symmetric) | $\operatorname{Bcast}(d_1)$ if $d_1 \equiv_F d_2$; $\operatorname{Exact}(1)$ if $d_1 \not\equiv_F d_2$ and both can be $1$; else $\bot_{\text{slot}}$ | $\operatorname{Exact}(d_2)$ if $d_2 \equiv_F 1 \lor d_2 \equiv_F d_1$; $\bot_{\text{slot}}$ if proven apart and $d_2 \not\equiv_F 1$; else $\operatorname{Exact}(d_2)$ |
| $\operatorname{Exact}(d_1)$ | $\operatorname{Exact}(d_1)$ | (symmetric) | (symmetric) | $\operatorname{Exact}(d_1)$ if $d_1 \equiv_F d_2$; $\bot_{\text{slot}}$ if $\text{unequal}_F(d_1, d_2)$; else keep symbolic check |

**Shape-demand semilattice $\mathcal{L}$.** A shape demand $D \in \mathcal{L}$ is a triple $(P, \nu, r_{\min})$:

- $P$ is a **rank pattern**: $\top_{\text{rank}}$ (any rank/axes), $\bot_{\text{rank}}$ (unsatisfiable), $\operatorname{Fixed}(s_0, \dots, s_{r-1})$ (exact rank $r$ with slots $s_i \in \mathcal{S}$), or $\operatorname{Suffix}(s_0, \dots, s_{k-1})$ (rank $\ge 0$ whose last $k$ axes, left-padded with $1$ as right-aligned broadcasting does, match $s_0, \dots, s_{k-1}$);
- $\nu \in \mathcal{D} \cup \{\top_{\text{vol}}\}$ is a **volume invariant** $\operatorname{Numel}(N)$ requiring $\operatorname{vol}(S) \equiv_F N$;
- $r_{\min} \in \mathbb{Z}_{\ge 0}$ is a **minimum rank** constraint $\lvert S \rvert \ge r_{\min}$.

**Shape-level meet $D_1 \sqcap D_2$.** Meeting two demands intersects each component and cross-tightens:

1. **Rank-pattern meet $P_1 \sqcap P_2$:**
   - $\operatorname{Fixed}(s_0, \dots, s_{r_1-1}) \sqcap \operatorname{Fixed}(s'_0, \dots, s'_{r_2-1}) = \bot$ if $r_1 \neq r_2$, else $\operatorname{Fixed}(s_0 \sqcap_{\text{slot}} s'_0, \dots, s_{r-1} \sqcap_{\text{slot}} s'_{r-1})$.
   - $\operatorname{Fixed}(s_0, \dots, s_{r-1}) \sqcap \operatorname{Suffix}(t_0, \dots, t_{k-1})$ aligns from the right: for $j \in \{0, \dots, k-1\}$, $t_j$ meets $s_{r - k + j}$ if $r - k + j \ge 0$, or requires $1 \in \gamma_{\text{slot}}(t_j)$ when $r - k + j < 0$ (missing leading axes broadcast as $1$).
   - $\operatorname{Suffix}(s_0, \dots, s_{k_1-1}) \sqcap \operatorname{Suffix}(t_0, \dots, t_{k_2-1})$ aligns the shared tail via $\sqcap_{\text{slot}}$ and keeps the longer prefix.
2. **Volume meet $\nu_1 \sqcap \nu_2$:** $\operatorname{Numel}(N_1) \sqcap \operatorname{Numel}(N_2) = \bot$ if $\text{unequal}_F(N_1, N_2)$, else $\operatorname{Numel}(N_1)$.
3. **Cross-tightening ($\text{Fixed} \leftrightarrow \text{Numel}$):** If $P = \operatorname{Fixed}(s_0, \dots, s_{r-1})$ has $r - 1$ axes set to $\operatorname{Exact}(d_i)$ ($d_i \not\equiv_F 0$) and one open axis $s_j \in \{\top_{\text{slot}}, \operatorname{AtLeast}(k)\}$, and $\nu = \operatorname{Numel}(N)$ has quotient $q = N /_F \prod_{i \neq j} d_i$ from `dims.exact_div`, update $s_j \leftarrow s_j \sqcap_{\text{slot}} \operatorname{Exact}(q)$. If all $r$ axes are $\operatorname{Exact}(d_i)$, check $\prod_i d_i$ against $\nu$ and return $\bot$ if unequal.

*Example:* Meeting $\operatorname{Fixed}(\operatorname{Exact}(B), \top_{\text{slot}}) \sqcap \operatorname{Suffix}(\operatorname{Bcast}(T))$ gives $\operatorname{Fixed}(\operatorname{Exact}(B), \operatorname{Bcast}(T))$; meeting $\operatorname{Fixed}(\operatorname{Exact}(B), \top_{\text{slot}}) \sqcap (\top_{\text{rank}}, \operatorname{Numel}(B \cdot D))$ cross-tightens the open axis to $\operatorname{Exact}(D)$.

**Galois soundness invariant.** For every rule $f$, the backward adjoint $\overleftarrow{f}_j$ on operand $j$ must be a **sound over-approximation**:

$$\forall S_1, \dots, S_m, \forall \theta \in \Theta_f:\quad \vec{f}(S_1, \dots, S_m; \theta) = \text{Known}(R) \land R \in \gamma(D_{\text{out}}) \implies S_j \in \gamma\big(\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta)\big).$$

*Example:* For `reshape(x, (B, D))` under $D_{\text{out}} = \operatorname{Fixed}(\operatorname{Exact}(B), \operatorname{Exact}(D))$, the adjoint returns $(\top_{\text{rank}}, \operatorname{Numel}(B \cdot D))$, which accepts `(B*D,)`, `(B, D)`, and `(D, B)` so no valid upstream shape is dropped.

Backward propagation uses two modes:

- **Fixed-parameter adjoint $\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta)$:** Keeps node $v$'s parameter $\theta$ fixed and pushes $D_{\text{out}}$ to operand $j$ so an upstream node can satisfy it.
- **Existential adjoint $\overleftarrow{f}_j^{\exists}(D_{\text{out}}, S_{\neq j}) = \bigsqcup_{\theta' \in \Theta_f} \overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta')$:** Used in multi-edit search when node $v$ itself may also change.

### 3.2 Algebraic op families: backward adjoints and local solvers

Nearly all 41 rules in `_SHAPE_RULES` group into **7 algebraic families**. Each family supplies its backward adjoint $\overleftarrow{f}$ and its local parameter solver $\text{solve}_f(S_{\text{in}}, D_{\text{out}})$:

| Family | Rules in `_SHAPE_RULES` | Backward adjoint $\overleftarrow{f}(D_{\text{out}})$ | Local solver $\text{solve}_f(S_{\text{in}}, D_{\text{out}})$ |
|---|---|---|---|
| **Group actions** | `transpose`, `swapaxes`, `moveaxis` | Apply $\pi^{-1}$ to `Fixed` slots (or $\top_{\text{rank}}$ with $\nu$ preserved if `Suffix`) | Bipartite matching of $S_{\text{in}}$ against $D_{\text{out}}$ in $O(r^2)$ — any rank |
| **Broadcast monoid** | `broadcast`, `where`, `clip`, `broadcast_to`, `broadcast_arrays` | Suffix-aligned inverse against sibling $B$: $\operatorname{Bcast}(t)$ if $B_j \equiv_F 1$, else $\top_{\text{slot}}$ if $B_j \equiv_F t$ | For `broadcast_to`: solve `target` from $D_{\text{out}}$ at any DAG depth |
| **Contractions** | `matmul`, `dot`, `inner`, `tensordot`, `vecdot`, `outer` | Fix contracted axis to sibling's contracted size, slice free axes from $D_{\text{out}}$, invert batch dims | Exchange operands (`matmul`, `dot`, `inner`, `tensordot`), or solve `axes` (`tensordot`) |
| **Projections & injections** | `reduce`, `reduce_shape`, `arg_reduce`, `squeeze`, `expand_dims`, `index` | Insert $\top_{\text{slot}}$ / $\operatorname{AtLeast}(1)$ at dropped axes; require $\operatorname{Exact}(1)$ at squeezed axes or slice length | DP subsequence alignment of $S_{\text{in}}$ against $D_{\text{out}}$ in $O(\lvert S_{\text{in}} \rvert \cdot \lvert D_{\text{out}} \rvert)$ — any rank; toggles `keepdims`, solves `axis`, swaps `i` $\leftrightarrow$ `slice(i, i+1)` / `None` in `index` |
| **Volume-preserving** | `reshape`, `ravel` | Push $\operatorname{Numel}(\operatorname{vol}(D_{\text{out}}))$ upstream when $D_{\text{out}}$ is `Fixed` with exact slots | Solve `newshape` from $S_{\text{in}}$ and $D_{\text{out}}$ (filling one $\top_{\text{slot}}$ with `-1` via `exact_div`) at any DAG depth |
| **Affine / additive axes** | `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`, `diff`, `pad`, `tile`, `repeat` | Exact match off-axis; exact inverse on `axis` ($t_a - \sum_{i \neq j} S_i[a]$, $t_a + n$, $t_a - l_a - r_a$, $t_a /_F \text{rep}$) | Match off-axis dims to solve `axis` in $O(r)$; solve `pad_width` or `repeats` where single-axis |
| **Shape-preserving** | `cumulative`, `partition`, `argpartition`, `like`, `searchsorted` | Identity $D_{\text{in}} = D_{\text{out}}$ (with `MinRank` where axis-indexed) | Solve `axis` / `kth` bounds when out of range |

Core backward formulas:

**1. Group actions (`transpose`, `swapaxes`, `moveaxis`).** Given normalized permutation $\pi \in S_r$:

$$\overleftarrow{\pi}\big(\operatorname{Fixed}(t_0, \dots, t_{r-1}), \nu\big) = \big(\operatorname{Fixed}(t_{\pi^{-1}(0)}, \dots, t_{\pi^{-1}(r-1)}),\, \nu\big),$$

and $\overleftarrow{\pi}(\operatorname{Suffix}(\dots), \nu) = (\top_{\text{rank}}, \nu,\, r_{\min}=r)$ otherwise. To solve $\theta'$ locally from $S_{\text{in}}$ and $D_{\text{out}} = \operatorname{Fixed}(t_0, \dots, t_{r-1})$, build the bipartite graph $E_{\text{match}} = \{(i, j) \mid d_i \in \gamma_{\text{slot}}(t_j)\}$ and find perfect matchings $\pi$ (`swapaxes` takes 2-cycles; `moveaxis` takes single shifts; `transpose` takes general matchings, capped at `max_candidates` on symmetric shapes).

**2. Broadcast monoid (`broadcast`, `broadcast_to`).** Align `a`, sibling `B`, and $D_{\text{out}}$ from the right. At back-offset $k \ge 1$ with sibling size $b = B[-k]$ ($1$ if $k > \lvert B \rvert$) and target slot $t = D_{\text{out}}[-k] = \operatorname{Exact}(d)$:

$$\text{slot}_a[-k] = \begin{cases} \operatorname{Bcast}(d) & \text{if } b \equiv_F d \text{ (or } b \text{ may be } 1 \text{ or } d\text{)}, \\ \operatorname{Exact}(d) & \text{if } b \equiv_F 1, \\ \bot_{\text{slot}} & \text{if } \text{unequal}_F(b, d) \land \text{unequal}_F(b, 1). \end{cases}$$

Any leading prefix where $b$ already satisfies $t$ collapses into a `Suffix` demand, because a missing leading axis of `a` broadcasts as $1$. For `broadcast_to(a, target)`, the backward adjoint is $\operatorname{Suffix}(\operatorname{Bcast}(\text{target}_0), \dots, \operatorname{Bcast}(\text{target}_{r-1}))$, and the local solver writes `target'` directly from $D_{\text{out}}$ at any node in the DAG.

**3. Contractions (`matmul`).** For operands of rank $\ge 2$, split each shape into $(\text{batch}, \text{row}, \text{col})$. Given right operand $B = (*B_{\text{batch}}, k_B, n)$ and $D_{\text{out}}$ with tail $(t_{-2}, t_{-1})$:

$$\overleftarrow{\text{matmul}}_0(D_{\text{out}}, B) = \operatorname{Suffix}\big(D_{\text{batch}} \text{ inverted against } B_{\text{batch}},\; t_{-2},\; \operatorname{Exact}(k_B)\big),$$

and symmetrically for operand $1$ (with 1-D vector promotion rules dropping $t_{-2}$ or $t_{-1}$). Even when $D_{\text{sink}} = \top$, `matmul` injects $\operatorname{Exact}(k_B)$ onto the upstream inner axis.

**4. Projections and injections (`reduce`, `squeeze`, `expand_dims`, `index`).** For a reduction over axes $A$ with `keepdims=False`:

$$\overleftarrow{\text{reduce}}(D_{\text{out}}, A, \text{keepdims=False}) = \operatorname{Fixed}\big(\text{insert } \sigma_{\text{drop}} \text{ at } i \in A \text{ into } D_{\text{out}}\big),$$

where $\sigma_{\text{drop}} = \operatorname{AtLeast}(1)$ for reductions that refuse empty axes (`max`, `min`, `argmax`), and $\top_{\text{slot}}$ otherwise (`sum`, `prod`). Dynamic programming aligns $D_{\text{out}}$ as a subsequence of $S_{\text{in}}$ in $O(\lvert S_{\text{in}} \rvert \cdot \lvert D_{\text{out}} \rvert)$ to solve `(axis, keepdims)` at any rank, with no $2^r$ cutoff.

**5. Volume-preserving (`reshape`, `ravel`).** For `reshape(x, newshape)`:

$$\overleftarrow{\text{reshape}}(D_{\text{out}}) = \begin{cases} \big(\top_{\text{rank}},\, \operatorname{Numel}(\operatorname{vol}(D_{\text{out}})),\, r_{\min}=0\big) & \text{if } D_{\text{out}} = \operatorname{Fixed}(\dots) \text{ has all } \operatorname{Exact}(d_j) \text{ slots}, \\ \top_{\mathcal{L}} & \text{otherwise.} \end{cases}$$

At any node in the DAG, the local solver compares $\operatorname{vol}(S_{\text{in}})$ to $D_{\text{out}}$ and builds `newshape` directly, filling one open slot with `-1` or the exact quotient via `dims.exact_div`.

**6. Affine / additive axis ops (`concatenate`, `stack`, `diff`, `pad`, `tile`, `repeat`).** Off-axis dims copy directly from $D_{\text{out}}$. On `axis=a` with $t_a = \operatorname{Exact}(d)$: `concatenate` requires $\operatorname{Exact}(d - \sum_{k \neq j} X_k[a])$, `diff` requires $\operatorname{Exact}(d + n)$, `pad` requires $\operatorname{Exact}(d_i - l_i - r_i)$, and `tile` / `repeat` require $\operatorname{Exact}(d_i /_F \text{rep}_i)$ via `dims.exact_div`.

### 3.3 Whole-DAG blame propagation, diamond fan-outs, and self-interference

Given a `Chain` $G = (I, V, E)$, optional `expect`, and facts $F$:

1. **Forward pass:** Evaluate steps $v_0, \dots, v_{n-1}$ in topological order. Record each `Known` shape $S_v$, and let $f_{\text{fail}}$ be the index of the first step that is not `Known` (or $n$ if all steps are `Known`).
2. **Single-blame exactness lemma:** *Editing a single node $v$ (or edge $e = (u \to v)$) leaves every node $w \notin \operatorname{Reach}^{+}(v)$ with its exact original shape $S_w$.* Thus single-edit repairs only visit nodes $0 \dots f_{\text{fail}}$, and operands from outside $\operatorname{Reach}^{+}(v)$ stay constant during the backward pass for $v$.
3. **Seeding demands:** Set $D_{v_{n-1}} = \operatorname{Fixed}(\text{expect})$ if given, else $\top_{\mathcal{L}}$. At the failing node $v_{f_{\text{fail}}}$, also seed local precondition demands onto its operands (such as `Exact(k_w)` from `w` onto a failing `matmul` left operand even when `expect=None`).
4. **Reverse topological pass and diamond meets:** Walk backward from $n - 1$ to $0$. At any node $u$ with consumers $w_1, \dots, w_c$:

$$D_u = \prod_{k=1}^{c} D_{u \leftarrow w_k} \qquad (\text{meet in } \mathcal{L}).$$

If $D_u = \bot$, prune $u$ and any strictly upstream path that passes only through $u$.

5. **Diamond self-interference:** If node $v$ reaches two or more operands of a downstream node $w$ (for instance `broadcast(v, transpose(v))`), changing $v$ changes both operands at once. Mark any such node $w$ as self-interfering and replace its fixed-sibling adjoint with its sibling-free over-approximation (keeping rank, volume, and intrinsic constraints). Forward verification still checks the full edited chain, so soundness and completeness both hold.

**Three end-to-end DAG traces:**

- **Trace 1 — Upstream `keepdims=False` (Attention):** `inputs={"x": (B, H, T, D), "w": (B, H, D, K)}`, steps `[reduce(x, axis=-1, keepdims=False), broadcast(0, x), matmul(1, w)]`, `expect=(B, H, T, K)`. Forward gives $S_0 = (B, H, T)$ and fails at `1`. Backward gives $D_2 = \operatorname{Fixed}(B, H, T, K)$, $D_1 = \operatorname{Suffix}(B, H, T, D)$, and $D_0 = \operatorname{Suffix}(\operatorname{Bcast}(B), \operatorname{Bcast}(H), \operatorname{Bcast}(T), \operatorname{Bcast}(D))$. At node `0`, DP subsequence alignment matches `(B, H, T, 1)` to $D_0$ and returns `keepdims=True`.
- **Trace 2 — Non-sink upstream `reshape`:** `inputs={"x": (B, T, D), "w": (B, D, K)}`, steps `[reshape(x, (B, D, T)), matmul(0, w)]`, `expect=(B, T, K)`. Forward fails at `1` (`T != D`). Backward gives $D_1 = \operatorname{Fixed}(B, T, K)$ and $D_0 = \operatorname{Fixed}(\operatorname{Bcast}(B), \operatorname{Exact}(T), \operatorname{Exact}(D))$. At node `0`, the local `reshape` solver verifies $\operatorname{vol}(S_x) \equiv B T D$ and directly solves `newshape=(B, T, D)`.
- **Trace 3 — Diamond fan-out meet:** Node `0` feeds both `1: broadcast(0, (B, 1, H, W))` and `2: matmul(0, (H, K))`. Consumer `1` sends $D_{0 \leftarrow 1} = \operatorname{Suffix}(\operatorname{Bcast}(B), \top_{\text{slot}}, \operatorname{Bcast}(H), \operatorname{Bcast}(W))$, while consumer `2` sends a `Fixed` demand from `matmul`. Meeting $D_{0 \leftarrow 1} \sqcap D_{0 \leftarrow 2}$ either narrows to one consistent target shape or collapses to $\bot$ before any forward evaluation runs.

### 3.4 Unifying parameter edits, edge adapters, and multi-edit search

Because every edge $e = (u \to v)$ holds both its proven shape $S_u$ and its backward demand $D_e$:

- **Edge-adapter insertion (`EdgeEdit`):** When $S_u \notin \gamma(D_e)$, instantiate target shape(s) $T_e$ solving $D_e$ and call **Part I (`synthesize_adapter(S_u, T_e, layout=L_u, facts=facts)`)**. Inserting the adapter along edge $e$ turns `matmul((B, T, D), (K, D))` into `swapaxes(w, -2, -1); matmul(x, 0)`, making single-call `sr.repairs` a special case of `repair_graph`.
- **Multi-edit search (`max_edits >= 1`):** Run bounded best-first search over `(cost, edits, active_demands)`. When a local edit $\theta'_v$ at node $v$ satisfies $D_v$ only under a refined input demand $D'_u = \overleftarrow{f}_v(D_v; \theta'_v)$, push $(D'_u, \text{budget} - 1)$ upstream.
- **Optional guarded repairs (`allow_guarded=True`):** Replace the `Known`-only forward check with `sr.requires(edited_chain, facts=facts, expect=expect)` to return conditional repairs with their exact `Condition` guard.

## 4. Proposed API and module structure

To avoid the `import shaperules.repairs` function-vs-module collision noted in [Preconditions of a chain](requires.md), module layout and public exports stay separate:

- `src/shaperules/_demand.py`: internal shape-demand semilattice (`SlotDemand`, `ShapeDemand`), `meet`, backward adjoints $\overleftarrow{f}$, and local solvers $\text{solve}_f$.
- `src/shaperules/adapters.py`: `AdapterOp`, `AdapterStep`, `Adapter`, and `synthesize_adapter`.
- `src/shaperules/graph.py`: `StepEdit`, `EdgeEdit`, `GraphRepair`, and `repair_graph`.
- `src/shaperules/__init__.py` & `Dialect`: re-exports the public types and functions, with `Dialect.repair_graph` and `Dialect.synthesize_adapter` delegating to each dialect's rules.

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

**Graph repair ranking contract:** Valid repairs sort deterministically by:

1. **Edit count** $\lvert \text{edits} \rvert$ (`0` first for valid graphs);
2. **Edit kind** (`StepEdit` before `EdgeEdit` at equal count, with `EdgeEdit` sub-ranked by `adapter.view` class: proven view $\prec$ guarded view $\prec$ copy);
3. **Name preservation** (keeping all input dim names in `result` first);
4. **Minimal node disturbance** (fewer lost names and smaller rank change at edited nodes, plus no extra size-$1$ axes);
5. **Upstream causal order** (earliest edited step index first, then canonical string order).

## 5. Complexity, pruning, and caps

When symbolic dims are distinct, both algorithms run in low-degree polynomial time at any tensor rank:

| Stage | Complexity (distinct dims) | Symmetry worst case (e.g. `(n, n, ..., n)`) | Deterministic cap / bound |
|---|---|---|---|
| Layout coalescence & atom factoring | $O(r \cdot \text{terms})$ | $O(r \cdot \text{terms})$ | Bounded by `forms.MAX_TERMS` |
| Atom partitioning into target groups | $O(m \cdot q)$ | Exponential in $m$ for identical atoms | `max_refinements = 256`, `max_candidates = 64` |
| Coalescence-graph ordering | $O(\ell^2)$ for unique path; $O(\ell!)$ if degenerate | Bounded per group | Stop at first proven Hamiltonian path, else guarded, else canonical |
| Forward + backward lattice pass | $O(\lvert V \rvert \cdot r_{\max})$ | $O(\lvert V \rvert \cdot r_{\max})$ | Single linear pass per state |
| Local solver (permutation / subsequence) | $O(r^2)$ | Exponential if all axes identical | `max_local_solutions = 32` per node |
| Multi-edit search | $O((b \cdot \lvert V \rvert)^k)$ for $k = \text{max\_edits}$ | Controlled by demand pruning ($\bot$) | `max_edits` (default `1`), `max_states = 512` |

**End-to-end complexity.** For a generic DAG $G = (I, V, E)$ with $n = \lvert V \rvert$ steps, $\lvert E \rvert$ edges, max rank $r$, and edit budget $k = \text{max\_edits}$:

- **`repair_graph` ($k = 1$), typical case (distinct dims, no self-interfering diamonds):** One forward pass $O(n r)$, one reverse pass $O((n + \lvert E \rvert) r)$, $O(r^2)$ local solving per node, and $O(M n r)$ forward checks for the $M$ surviving candidates (typically $M = O(1)$), giving $O(n r^2 + M n r)$ end-to-end (at most $O(n^2 r)$ when each node yields $O(1)$ candidates).
- **`repair_graph` ($k = 1$), worst case (identical dims such as `(n, ..., n)` and self-interfering diamonds):** Uncapped search is exponential in $r$ ($r!$ matchings). With deterministic caps (`max_local_solutions = L`, `max_candidates = C`), runtime is strictly polynomial at $O((L + C) \cdot n (n + \lvert E \rvert) r)$, or $O((L + C) n^2 r)$ for bounded-arity ops.
- **`repair_graph` ($k > 1$), end-to-end:** Uncapped search is $O((b n)^k)$ for branching factor $b$. Capped at `max_states = S`, runtime is bounded by $O(S (n + \lvert E \rvert + L n) r)$.
- **`synthesize_adapter`, end-to-end:** For distinct dims and $m$ atoms, runtime is $O(r \cdot \text{terms} + m^2)$. Uncapped worst case is $O(m!)$. With `max_refinements = R` and `max_candidates = C`, runtime is bounded by $O(R m^2 + C r)$, plus `requires` guard cost only when a reshape is `Unknown` (capped by `requires`'s `max_paths`).

All caps stop deterministically in canonical order.

## 6. Verification strategy

Every test in Milestones 1–4 runs against NumPy in CI's existing `test` job (adding zero JAX/torch calls and zero new CI jobs, per [Development](../contributing.md) and [Other libraries: measured](other-libraries.md)):

1. **Adapter soundness & arbitrary-layout tests (`tests/test_adapters.py`):**
   - Hypothesis draws symbolic shape pairs, random view chains producing non-trivial strided `Layout`s, and consistent `Facts`.
   - On every small concrete assignment satisfying `Facts`: running the emitted steps produces exact shape `target`; whenever `adapter.view == Known(True)` (or `adapter.guard.holds(sizes)`), `np.shares_memory(x, y)` holds on non-empty arrays; whenever `adapter.view == Known(False)`, `not np.shares_memory(x, y)` holds on non-empty arrays.
   - Regression tests cover split-then-permute (`(B, T, H*D) -> (B, H, T, D)`), non-C-order coalescence (`Layout((B, D, H), (D*H, 1, D)) -> (B, H*D)`), and block re-factoring (`(B, 4, 3, T) -> (B, 2, T, 6)`).
2. **Lattice laws & Galois soundness tests (`tests/test_demand.py`):**
   - Hypothesis checks commutativity, associativity, idempotence, and cross-tightening soundness of `meet` on sampled shapes.
   - **Galois soundness invariant:** Across all 7 op families, for random operands $S_1, \dots, S_m$, parameters $\theta$, and demand $D_{\text{out}}$, whenever $\vec{f}(S_1, \dots, S_m; \theta) = \text{Known}(R)$ and $R \in \gamma(D_{\text{out}})$, assert $S_j \in \gamma(\overleftarrow{f}_j(D_{\text{out}}, S_{\neq j}; \theta))$.
3. **Whole-DAG soundness & mutation completeness (`tests/test_graph_repairs.py`):**
   - Execute every returned `GraphRepair` step-by-step on NumPy arrays across small assignments satisfying `Facts`, checking every intermediate shape and the sink.
   - Inject 1 or 2 upstream bugs into valid multi-op pipelines (dropped `keepdims=True`, wrong `axis`, non-sink `reshape`, rank-8 `transpose`, missing `swapaxes` edge, dropped `None` in `index`, diamond graphs) and assert the original pipeline (or an equivalent) appears among the top repairs.

## 7. Open design decisions

These five decisions should be settled before Milestone 1 starts:

1. **Semantic vs. opaque reshape visibility in `synthesize_adapter`:** *Decision:* Tier 2 opaque flat reshapes are emitted only when no Tier 1 semantic adapter succeeds, so `zero_copy=True` never surfaces a data-scrambling flat `reshape` when a semantic view pipeline exists.
2. **Edge-adapter insertions in `repair_graph` by default:** Should `repair_graph` enable `allow_insert=True` by default (ranking `StepEdit` ahead of `EdgeEdit` at equal edit count) or require opting in? *Proposed default:* `allow_insert=True`, because missing transposes or reshapes before `matmul` are common failures and `StepEdit` wins ties.
3. **Guarded repairs in v1 vs. Milestone 5:** Should `repair_graph` expose `allow_guarded: bool = False` in Milestone 3/4, or stay strictly `Known`-only until Milestone 5? *Proposed default:* stay `Known`-only through Milestone 4 and add `allow_guarded` in Milestone 5.
4. **Stride-0 `broadcast_to` in `synthesize_adapter`:** Should `synthesize_adapter` stay volume-preserving (`allow_broadcast=False` default) and add `allow_broadcast=True` (using `(1, *) -> (d, 0)`) in Milestone 5, keeping multi-input `concatenate` synthesis separate? *Proposed default:* yes.
5. **Runs of axes (`*B`):** `synthesize_adapter` currently refuses runs because `Layout` does not model runs. Should shape-only pass-through of a shared leading run `(*B, H, T, D) -> (*B, T, H*D)` be added in Milestone 5 or kept out of scope?

## 8. Implementation milestones

Each milestone is one focused, reviewable pull request:

- **Milestone 0 (this PR): Design record.** Finalize the math, APIs, and Section 7 decisions.
- **Milestone 1: Strided layout morphism algebra (`shaperules.adapters`).** Implement `PolyForm` + `Facts` refinement, coalescence normal form, coalescence digraph $\mathcal{G}_{\text{coal}}$, Three-Phase Factorization, canonical op lowering, `sr.synthesize_adapter`, and `tests/test_adapters.py`.
- **Milestone 2: Shape-demand semilattice and algebraic op families (`shaperules._demand`).** Implement `SlotDemand`, `ShapeDemand`, `meet` with cross-tightening, backward adjoints, and local solvers for all 7 op families, verified by `tests/test_demand.py`.
- **Milestone 3: Bidirectional single-edit whole-DAG repair (`shaperules.graph`).** Implement forward/backward demand propagation, diamond meets, self-interference relaxation, `sr.repair_graph` (`max_edits=1`, `StepEdit`), and `tests/test_graph_repairs.py`.
- **Milestone 4: Unified edge-adapter insertions and multi-edit search.** Connect `synthesize_adapter` into `repair_graph` via `EdgeEdit` and add bounded best-first `max_edits >= 1` search.
- **Milestone 5: Dialects, guards, guides, and closure of [issue #241].** Wire `Dialect.repair_graph` and `Dialect.synthesize_adapter` (`torch`, `jax`, `mlx`, `array-api-strict`), add `allow_guarded=True` via `sr.requires`, resolve Milestone 5 scope (`broadcast_to` / runs), write guides and API docs, and close [issue #241].
