# Other libraries: design

!!! note "Status: built"

    Everything on this page is built, and [issue #31] is closed with its ten sub-issues: JAX has answered since 0.14.0, torch since 0.15.0, and Python numbers by value, operators and 0-d operands since 0.16.0. The page is kept as the record of the decisions. For what the rules do now, read [JAX](../guide/jax.md) and [torch](../guide/torch.md); for the data, [Other libraries: measured](other-libraries.md). Where the build differs from the design, the text says so in place.

This page is the design for [issue #31]: the same rules for torch and JAX, first by measuring where they differ from NumPy, then by restructuring the rules so that a library is an implementation of one abstraction, with NumPy the first. All of it is built now: the measurement ([#49]), the golden capture ([#50]), NumPy as the first library ([#51]), element types ([#52]) and exceptions ([#53]) per library, the facade ([#54]), JAX in both modes ([#55]), measured, held against JAX in CI and public as `sr.library("jax")`, its 32-bit mode, and `sr.library("jax", x64=True)`, its 64-bit mode, and torch ([#56]), held against torch in CI and public as `sr.library("torch")`. MLX was added after, on the same abstraction ([#244](https://github.com/sofeikov/shaperules/issues/244)): measured, held against MLX in CI and public as `sr.library("mlx")`, on its CPU device. So was array-api-strict ([#243](https://github.com/sofeikov/shaperules/issues/243)), the Array API standard and nothing more, as one more library and not as the interface, which [What was rejected](#what-was-rejected) turned down: held against array-api-strict in CI and public as `sr.library("array-api-strict")`, at the standard's version 2025.12. Python numbers by value ([#57]) and operators and 0-d operands ([#58]) are built too, each on a design page of its own. Parts 1 and 2 are kept as the design was written, and say where the build differs. The measurement it rests on was run before writing it. A probe asked torch 2.15.0, JAX 0.12.1 (32-bit and 64-bit) and array-api-strict 2.6.1 every question the table generator asks NumPy 2.5.5. The shape-rule property tests were run with torch and JAX called beside NumPy at every call. A reviewer then checked the claims below against the raw data and by direct calls, and the critics of Part 2 corrected some of them against the libraries.

Part 1 is what the measurement found. Part 2 is the library abstraction, the centre of the design. Part 3 is the measurement, written before it was built and corrected since. Part 4 is what a client sees. Part 5 lists the decisions and the sub-issues #31 splits into.

The probe was a prototype of step 1; step 1 brought it into the repository as `tools/libraries.py` and `tools/compare_libraries.py`, the files Part 3 names. Run as the NumPy backend, its element-type half reproduces `src/shaperules/_tables.py` exactly, so it asks the same questions.

## 1. What the measurement found

Step 1 ([#49]) measured again on a fixed grid, and the page [Other libraries: measured](other-libraries.md) has its data. It confirmed most of this part. Where it did not, this part has been corrected to match, and that page says what changed.

### The premise needs a correction

The issue says that broadcasting, the matrix product, reductions and basic indexing follow NumPy in both libraries. That holds for broadcasting and `matmul` only, in shape and in which calls are refused. It does not hold for reductions in either library, or for basic indexing in either.

### Shapes

These are the kinds of difference found. The counts the prototype logged overlap between runs, and some rows came from a harness bug fixed partway through, so they are not given here. Step 1 measured again on a fixed grid (Part 3); see [Other libraries: measured](other-libraries.md).

| Rule | torch | JAX |
|---|---|---|
| `broadcast`, `broadcast_arrays`, `matmul`, `inner`, `where`, `stack`, `transpose`, `reshape`, `clip` | agrees | agrees |
| reductions | `dim=()` reduces every axis for `sum`, `mean`, `std`, `amax`, `count_nonzero` and others, but not for `any` and `all`. A 0-d tensor is taken as rank 1 when an axis is wrapped, in every function and with an int or a tuple, so it takes axis 0 or -1 everywhere. `prod`, `median` and `quantile` take no tuple of dims. `torch.max` is not `torch.amax`: it refuses a tuple. Nine NumPy reductions have no counterpart. | A 0-d array with axis 0 or -1 is refused for every reduction NumPy allows it for. `median` of an empty axis is refused. The quantile family with `keepdims=True` on 0-d gives `(1,)`, not `()`. `average` gives a shape where its result is empty, where NumPy raises `ZeroDivisionError`. Over an empty axis with a result that is not empty, NumPy answers with a warning, and JAX agrees. |
| `index`, basic | Every negative step is refused, even where NumPy's result is empty. Several `...` are accepted. | An out-of-range integer is clamped, not refused, except on an empty axis. |
| `index`, advanced | The ints of a key, Python ints or 0-d index tensors, are applied first, and NumPy's rule for where the advanced axes go is then applied to what is left: `(2,3,4)[0, :, [0,1]]` is `(2, 3)` in NumPy and `(3, 2)` in torch. Judging an int as basic in place misses 2 of 273 keys. A mask that does not match is always refused. | Out-of-range index arrays are clamped, except on an empty axis, where they are refused. `x[None, False]` gives the wrong shape (a JAX bug). |
| `squeeze` | A size other than 1 is ignored, not refused. | 0-d with an axis is refused. |
| `concatenate`, `hstack` | A 1-D `(0,)` tensor is dropped (a legacy rule), even when every operand is 1-D, so `[(0,), (0,)]` takes any axis. No `axis=None`. | agrees |
| `stack` | The axis is checked before the shapes, so a call wrong in both is refused for the axis, where NumPy refuses it for the shapes. | as torch |
| `dot`, `outer` | 1-D only | agrees |
| `tensordot`, `vecdot` | A contracted size of 1 broadcasts. `vecdot` broadcasts before it takes the axis. | agrees |
| `expand_dims` | `unsqueeze` takes one int. | agrees |
| `tile`, `repeat`, `pad` | `repeat` differs at negative counts and on 0-d; `pad` (`F.pad`) differs in what its argument means. | Negative counts are refused, as in NumPy, which accepts them only on an empty array or axis; there JAX's `tile` and `repeat` refuse. `tile` refuses only when it compiles, since tracing lets a negative count through. `jnp.repeat` refuses a Python list of counts, but takes an array of the same counts. `repeat` takes an out-of-range axis on 0-d. `pad` of a 0-d array with `[(0,)]` is refused. |
| `cumsum`, `diff`, `searchsorted`, `swapaxes`, `moveaxis`, `broadcast_to` | Each differs at 0-d, at an empty axis, or in what its arguments mean. | `cumsum` on 0-d is refused. |

Whether runs of axes add anything was not measured. The prototype mixed the results of `test_runs.py` with those of `test_shape_rules.py`, which share ten test names.

### Exceptions

A `Refused` names the exception NumPy raises. Neither library raises the same one, and neither has `AxisError`:

- torch raises `RuntimeError` for most of what NumPy calls `ValueError`.
- JAX keeps `ValueError` for most. For errors found while tracing (`matmul`, `transpose`, `reshape`) it raises `TypeError`.
- An axis out of range raises a different class from one function to the next. torch raises `IndexError` in `sum` and `concatenate`, `RuntimeError` in `sum` on a 0-d tensor, and `TypeError` in `expand_dims`; `moveaxis` raises `IndexError` and `RuntimeError`. JAX raises `IndexError` in `swapaxes` and `ValueError` in `sum`. Their only common base is `Exception`.

### Element types

These are the cells compared against NumPy, all tables together. A cell where both libraries refuse counts as equal, whatever the exception.

| Library | Cells | Differ | What most of the difference is |
|---|---|---|---|
| torch | 15,510 | 7,621 | Python numbers refused by about half the functions. `uint16`, `uint32` and `uint64` refused in any promotion and missing many kernels. Products that need equal types. An int with a float gives the float's type. Ints go to `float32`. |
| JAX, 32-bit | 15,932 | 6,959 | 5,577 are width only, 64 bits to 32 |
| JAX, 64-bit | 15,932 | 2,121 | An int with a float gives the float's type. 8 to 32-bit ints go to `float32`. `cumsum` keeps the width. `arctan2` and its relatives accept complex. |
| array-api-strict | 12,249 | 6,758 | Refusals, and no `float16`. Where it answers, it agrees with NumPy in 3,352 of 3,360 cells. The other 8 come from standing `round` in for `rint`. |

The three differences the issue expected:

1. **torch divides two integer tensors into `float32`.** NumPy gives `float64`. Confirmed, and it is not only division: every int-to-float function does the same (331 cells), and 137 more give `float32` where NumPy gives `float16`. JAX 64-bit is not "always `float64`" either. It gives `float32` for 8 to 32-bit ints and `float64` for 64-bit ones.
2. **torch refuses a slice with a negative step.** Confirmed, every one.
3. **JAX works in 32 bits by default.** Confirmed, and it narrows the operands as well as the result: an array asked for as `int64` is `int32`. So in 32-bit JAX the `int64` rows only mean "`int64` was asked for". Narrowed inputs give narrowed outputs: $\text{32-bit}(a, b) = \text{narrow}(\text{64-bit}(\text{narrow}(a), \text{narrow}(b)))$ in all but 36 of 15,932 cells. The 36 are `jnp.dot` with a Python number.

Python ints by value act three ways:

- NumPy raises when the int does not fit the array's type.
- torch accepts any int in $[-2^{63}, 2^{64})$ and wraps it, so `int8` plus 1000 is `int8`.
- JAX accepts any int in its default integer's range, whatever the array, and raises outside it, even with a `float32` array.

Not measured:

- Python operators, such as `t + 1`, which torch accepts where `torch.add` with a number in first place does not;
- 0-d tensors as operands;
- ufunc methods;
- `bfloat16`, `complex32` and the `float8` types, which NumPy does not have;
- a default float other than `float32`;
- 2-D products;
- older versions.

## 2. The library abstraction

This part answers the review's main question. Can the code be restructured so that supporting a new library comes down to implementing a well-defined abstraction, with NumPy as its first implementation? Or is it already at that point?

It was not at that point when this design was written. It could get there, and the restructuring came before any dialect: [#51] has since done it. NumPy is the first implementation of `Library` (`src/shaperules/_libraries/numpy.py`), and JAX's profile, in its 32-bit and 64-bit modes, is the second, public as `sr.library("jax")` and `sr.library("jax", x64=True)`.

The answer was worked out in a gauntlet. Three architects designed independently from three angles:

- a profile of data plus named decision points;
- abstract classes, one per concern;
- profiles generated by measurement.

Each design then met two critics. One checked it against the code: the lazy cases, facts, runs, the fast paths, mypy and numty. The other walked every measured difference through it and simulated a fourth library, CuPy and MLX. All three were judged sound with fixes, and they converged. This part keeps what survived. [What was rejected](#what-was-rejected) lists the rest.

### Where library knowledge lived before #51

NumPy's behaviour sat in five forms, mixed into the rules:

- **Tables.** `_tables.py`, read 22 times in `dtypes.py`.
- **A hand-written promotion lattice.** `promote`, `promote_all`, `promote_weak`, `result_type`, `can_cast`, `DTYPE_INFO` and `WEAK_DEFAULT`.
- **Exception names.** Written at 83 places that build a refusal.
- **Inline branches.** NumPy's choices taken as the only ones: refusing an out-of-range index, allowing a negative step, `axis=()` as no axes.
- **Version branches.** `_SEVERAL_AXES_QUIRK` and `_before_numpy_2_5` in `axes.py`, the empty-axis positions in `indexing.py`, the out-of-range order in `products.py`.

Two of these already had the shape the abstraction needs:

- **`_REDUCTIONS` in `axes.py`.** It sorted 30 reductions into 9 behaviour kinds, and the rules read the kind, not the name.
- **The version branches.** These were one library varying at named points. NumPy 2.1 and NumPy 2.5 were already, in effect, two dialects.

The abstraction generalises both, and [#51] has since moved all five into NumPy's profile. The tables and the promotion are its generated element types (`dtypes.py` reads `_tables` only for its list of inputs, and the hand-written lattice is gone). The inline and version branches are the decisions of its `Indexing`, `Axes`, `Joins`, `Products` and `Functions` records, and `_REDUCTIONS`, `_SEVERAL_AXES_QUIRK` and `_before_numpy_2_5` its `Reduction` records. The rules still write NumPy's exception names, and `Library.raises` relabels them for another library ([#53]).

### The principle: a library supplies decisions, never sizes

Every rule's hard part is symbolic: what is `Known` for every size, where the answer splits into cases, what facts settle, what a run of axes allows. That code is the engine (`dims.at_least`, `cases.compare`, `_cases.either` and `later`, `_assemble.meet` and `stretch`). It is written once.

A library never takes part in it. A library answers questions about the fixed parts of a call, the integers written in a key or an axis argument and the function's name. It returns a plain decision: an enum member, an int, a frozen record, or a refusal template. It never sees a symbolic size, and it never returns a `Dim`, a condition or an `Outcome`.

The engine reads the decision and does the symbolic work for every library. So clamping is written once, as are "`axis=()` means every axis" and "an int beside an index array is applied first". Any library that behaves that way gets the cases, facts and runs that go with it.

A test enforces the line: the library modules may not import `dims`, `cases`, `_cases` or `_assemble`.

### The contract

A library is one frozen object, `Library`, built from records with **no defaults**. A new decision point added to a record therefore fails `mypy --strict` until every library has chosen a value. Nothing is inherited from NumPy silently.

```python
@dataclass(frozen=True)
class Library:
    name: str
    versions: Versions                  # the version range the profile was measured on
    types: ElementTypes                 # generated: the library's own type list and tables
    promotion: Promotion                # a strategy: kind-ordered fold, or left fold
    indexing: Indexing
    reductions: Mapping[str, Reduction] # by function name; a missing name has no counterpart
    axes: Axes
    joins: Joins
    products: Products
    functions: Functions
    raises: Mapping[tuple[str, str], str]   # generated: (rule, refusal kind) -> exception class
    fast: FastPaths                     # which integer fast paths are valid

@dataclass(frozen=True)
class Indexing:
    int_needs: Callable[[int], int]     # the least axis size an integer at `position` needs:
                                        # NumPy position+1 (or -position), JAX 1, an unchecked library 0
    negative_step: Refusal | None       # None: allowed; torch refuses every one
    int_beside_arrays: IntRole          # ADVANCED (NumPy) | APPLIED_FIRST (torch)
    mask_axis: MaskAxis                 # an empty mask fits any axis (NumPy) | must match (torch)
    several_ellipses: Refusal | None    # None: accepted (torch), the engine answers Unknown
    empty_axis_positions: Decision      # ACCEPT | REFUSE | DEPENDS, NumPy's own version branch

@dataclass(frozen=True)
class Reduction:                        # one record per name; replaces the 9 string kinds
    axes: AxesTaken                     # ANY | ONE | ONE_BY_DTYPE (nanargmax: which error depends on the type)
    empty: Empty                        # FINE | REFUSE | REFUSE_INDEX | RESULT_ZERO_DIVISION
    scalar_axis: Decision               # axis 0 on a 0-d array, where the library decides per function
    empty_tuple: EmptyTuple             # NONE (NumPy) | ALL (torch sum, mean, amax, ...)
    keepdims_scalar_one: bool           # JAX's quantile family on 0-d
    several_axes_empty_kept: Decision   # NumPy 2.1 to 2.4's quirk, as data
```

`Axes` holds the library-wide axis rules:

- how a 0-d array wraps an axis: as rank 0 (NumPy), as rank 1 (torch, in every function, with an int or a tuple), or refused (JAX);
- whether `squeeze` refuses or ignores a size other than 1;
- the order a rule checks in, axis before shapes or after.

`Joins`, `Products` and `Functions` are the same kind of record.

The foundation of [#51](https://github.com/sofeikov/shaperules/issues/51) built these records in `src/shaperules/_libraries/records.py`, with NumPy's profile beside them, and the sketch above shows them as built. Two things differ from the first sketch. `Indexing.array_out_of_range` waits until `IntArray` holds the positions' values, since no rule can show it before. A reduction also records `scalar_axis`, because NumPy decides axis 0 on a 0-d array per function: `sum` takes it and `mean` refuses it. `Axes` says whether that per-function choice applies at all. The records for element types, promotion, exceptions and the fast paths come with their own steps. All the records are compiled to plain booleans and ints when the `Library` is built, so a rule pays an attribute read, not an enum comparison. The products step added four decisions to `Products` that the measurement found: `vecdot` broadcasting the operands before it sums the axis, `dot` and `outer` taking only vectors, and `tensordot` refusing a negative count. The functions step built `Functions` from the measurement of torch and JAX: `clip` needing a bound and `expand_dims` taking one axis (torch); `repeat` on a 0-d array taking an axis as one of one element (NumPy), refusing every axis (torch) or ignoring it (JAX); negative counts refused even on an empty array or axis, by `repeat` (torch, JAX) and `tile` (JAX); `diff` refusing a 0-d array whatever `n` is, at 0 too (torch); `searchsorted` taking a batch of sorted arrays (torch); and `pad` padding every axis only in its constant mode (torch's `F.pad`), cropping by a negative width there (torch), checking a negative width only where it falls on an axis (JAX), and taking only pairs where NumPy broadcasts one-element sequences (JAX). The element-type step made `promote_all` the kind-ordered fold of `promote`, once a test had shown the two equal, and NumPy's own answer, on all 16,383 sets of the fourteen types, and `result_type` reads the fold from `Library.promotion`: `KIND_ORDERED` for NumPy and JAX, `LEFT_FOLD` for torch. The foundation of [#52](https://github.com/sofeikov/shaperules/issues/52) gave `Library` its `types`, an `ElementTypes` record of generated tables: the library's type list with each type's kind and size, the aliases of a type it makes as another, the type of a Python number alone, the promotion of two, `can_cast`, an array beside a Python number, the ufunc, reduction and product tables, and what a Python int does by its value where that is tabulated. Every rule of `dtypes` reads them, and `Library.dtypes` gives them numty's names. NumPy's promotion of two, `can_cast` and the weak rule are now generated too, so the hand-written lattice is gone; the generator checks the kind-ordered fold against `np.result_type` on all 16,369 sets of two or more types before it writes. A library whose Python ints are not tabulated by value answers `Unknown` for a Python int operand, with its table's answer as the likely one, until [#57](https://github.com/sofeikov/shaperules/issues/57). The second step generated torch's and JAX's, in both modes, as `torch_types.py`, `jax32_types.py` and `jax64_types.py`. Checking the fold on every set of JAX's 23 types would ask JAX 8.4 million times, nearly all of them for a set it refuses. So the library is asked every set whose every pair it promotes, every set of up to six with a pair it refuses, and every larger one the fold gives a type for; the larger sets the fold refuses are only counted. That last group is not empty of answers: torch's `cat` is a left fold, and in that order it promotes `bfloat16`, `uint32`, `int16`, `int8` and `bool` to `bfloat16`, though it refuses `uint32` with `int16`. The 0-d columns wait for [#58](https://github.com/sofeikov/shaperules/issues/58). The facade ([#54](https://github.com/sofeikov/shaperules/issues/54)) keeps `held` off `Library`: which rules a library answers for is a property of the facade, not a decision of the rules, so the `Dialect` holds it. Each library's entry in `shaperules._dialect._PROFILES` builds its `Dialect` from the profile and the set of rules held, and `Dialect` refuses a set that leaves out a rule returning a plain value.

Code hooks exist only where an algorithm differs, not a choice:

- **`Promotion`**: NumPy's and JAX's n-ary promotion is a fold of the pairwise table over the operands sorted by kind, highest first; torch's is a left fold.
- **`IntValues`**: Python ints by value, its own sub-issue. Its design, [Python ints by value: design](int-values-design.md), keeps it a generated table for every library rather than a hook.

Decisions are written as parameters of the mechanism where they can be, not as named library modes. `int_needs(position) -> int` covers NumPy, JAX's clamping and MLX's unchecked indexing (0) without a new member. An enum per library would need one each.

### How the rules reach it

- **The carrier.** A private `ContextVar`, `_context.LIBRARY`, beside `facts`' `ACTIVE`, defaulting to NumPy. The module functions therefore stay NumPy's with no change in their code path. Nested rules see it without a signature change: `hstack` calling `concatenate`, `reduce_shape` calling `reduce`, `_advanced` calling `broadcast`. A keyword argument was rejected: there are 102 public names, and rules call rules.
- **The discipline.** A rule reads the library once, at its top, and passes the concern it needs (`ix = current().indexing`) to its helpers as an argument.
- **Lazy cases.** `Unknown.cases` is written after the call has returned, so every lazy piece binds the concern in its `partial`. There are six such sites today. A sentinel test makes `LIBRARY` raise while cases are being written, so a missed binding fails.
- **The fast path.** It answers only where every library agrees, except at guarded branches. Only one branch diverges, the negative step (`_fast.py`), and it costs about 12 ns. Out-of-range indices, several `...` and index arrays already fall back to the rules. `test_fast_path.py` runs under every library.
- **Caches.** `_UFUNC_ANSWERS` becomes one cache per library, about 11 ns a lookup.
- **Exceptions.** Inside, refusals keep NumPy's names. The rules that branch on `raises` (`reshaping.py`, `dtypes.product_dtype`) keep working, and the 83 construction sites stay as they are. The `Dialect` facade relabels `raises` from the library's map, keyed by (rule, kind), at the boundary. It relabels the lazily written cases too, by composing into the callable rather than by forcing them. [#53](https://github.com/sofeikov/shaperules/issues/53) built the maps and the relabelling: `tools/generate_raises.py` writes `src/shaperules/_libraries/raises.py` from `tools/comparison.json`, one map each for torch and JAX's two modes, `Library.raises` holds one (None for NumPy, whose names the rules already give), and `shaperules._raises.relabel(answer, library, rule)` is what the facade calls. The facade builds `rule`: the public name for every rule but `reduce_shape`, and for `reduce_shape` the key `reduce_shape:` followed by the call's first argument, the reduction's name, whether given by position or as `name=` (`reduce_shape("sum", s, 0)` is keyed `reduce_shape:sum`). A pair the map lacks, never measured, names `Exception`, so a bare `reduce_shape` key would name `Exception` for every refusal. `arg_reduce` and `reduce` were measured through `reduce_shape`'s grid, and their entries are the common base over the reductions each stands for: `argmax` and `argmin` for `arg_reduce`, every other reduction the library has for `reduce`. `tools/check_raises.py` makes the grid's calls on each library again and checks that every refusal relabelled names a class the library raised. The element-type rules were measured apart, cell by cell of each library's tables ([#52](https://github.com/sofeikov/shaperules/issues/52)), and one class per (rule, kind) would throw that away: torch's ufunc cells raise `RuntimeError` or `TypeError` by the types, and JAX's `ValueError`, `TypeError` or `RuntimeError`, so their common base is `Exception`. So the map holds `AS_MEASURED` for `no-loop` of `ufunc_dtype`, `ufunc_dtypes`, `reduce_dtype`, `product_dtype` and `ufunc_method_dtype`: `_decode` names the class of the cell and sets `Refusal.measured`, which is out of the repr and of equality, and `relabel` keeps that class only for a refusal so marked; one of the same pair given another way names `Exception`. Each refused cell was asked at two shapes before it was written, and where the classes differed it holds their narrowest common base; where one shape answered, the cell is `#`, since the types do not decide it (torch's `float8` `multiply` raises at one element and answers at three). `result_type`'s `no-promotion` is not read from a cell, so its entry is the common base of the refused promotions: `RuntimeError` for torch, `ValueError` for JAX. `tools/check_raises.py --types-only` makes each refused cell's calls again, at three shapes, and checks the class named.

### The hard cases, as decisions

| Behaviour | NumPy | JAX | torch | Decision |
|---|---|---|---|---|
| an out-of-range integer | refused | clamped; refused on an empty axis | refused | `int_needs`: JAX needs 1, so `(n,3)[5]` is `Unknown` with the cases `n >= 1` → `(3,)` and `n == 0` → refused |
| a negative step | allowed | allowed | refused | `negative_step` |
| an int beside index arrays | advanced | advanced | applied first, then NumPy's adjacency rule on what is left | `int_beside_arrays` |
| `axis=()` in a reduction | no axes | no axes | every axis for `sum`, `mean`, `amax`, ...; no axes for `any`, `all` | `Reduction.empty_tuple`, per name |
| a 0-d array with axis 0 | depends on the function | refused | taken as rank 1, everywhere | `Axes`, library-wide |
| `squeeze` of a size other than 1 | refused | refused | ignored | `Axes` |
| a 1-D `(0,)` operand of `concatenate` | joined | joined | dropped, even when every operand is 1-D | `Joins` |
| an operand of `concatenate` with no axes after the first | the axis read, then the rank | the axis read, then the rank | refused first | `Joins.scalars_first` |
| several `...` | refused | refused | accepted | `several_ellipses`: torch's answer is `Unknown` |
| `x[None, False]` | `(1, 0, 2)` | `(1, 0, 1)`, a JAX bug | not measured | none: under JAX the facade answers `Unknown` for a key with a boolean scalar and `None` in place of `index`'s answer (`_dialect.JAX_BUGS`) |

The last row is deliberate. A library bug gets no decision point. The narrow input it breaks stays `Unknown` for that library, and the page lists the bug. JAX's profile ([#55](https://github.com/sofeikov/shaperules/issues/55)) does this with the facade: `index` answers for JAX, and `Dialect` takes, beside `held`, the calls of a rule held where the library has a bug (`_dialect.JAX_BUGS`), which answer `Unknown` in place of the rule's answer. For `index` under JAX these are the keys with a boolean scalar and `None`; JAX's bugs in `moveaxis`, `pad` and `repeat` are kept out the same way.

### Element types: each library's own

NumPy's 14 types stop being a gate. Each library has its own type list:

- torch adds `bfloat16`, `complex32` and the `float8` types;
- JAX adds `bfloat16` and the `float8` types from `ml_dtypes`.

The adapter lists a library's types, and a type counts when it can be created. A type that can be created but has no kernel for an operation, like torch's `uint16` in `add`, shows in that operation's cells as refused.

- **One code registry.** It is global and only ever appended to. It gives each type name one character, and NumPy's 14 keep NumPy's own, so `_tables.py` stays byte for byte the same. Each library's tables are laid out over its own inputs: its types, the three Python numbers, and a 0-d column for a type wherever the generator finds that a 0-d operand changes a cell (torch, not NumPy).
- **No hand-written lattice per library.** Promotion is a generated pairwise table plus an n-ary combinator, and the generator proves the combinator over every subset:
  - NumPy: the kind-ordered fold equals `np.result_type` on 16,369 subsets.
  - shaperules itself: the hand-written `promote_all` equals the kind-ordered fold of `promote` on 16,383 subsets, so it can be retired.
  - JAX: equal on 131,054 subsets, in each mode.
  - torch: a left fold.
- **`can_cast` is its own table.** It is a library rule, not a consequence of promotion: `torch.can_cast(float64, float32)` is true, `np.can_cast` false.
- **Also generated:** the weak Python-number rule, the weak default (`int32` under JAX's 32-bit mode), the aliases of that mode, and the ufunc, reduction and product tables.
- **numty keeps working.** `dtypes.DTYPE_INFO`, `WEAK_DEFAULT` and `promote*` stay NumPy's objects. Each library has a `library.dtypes` namespace with the same names.

### NumPy's versions, by the same means

A decision whose versions disagree takes the value `DEPENDS`, which the engine turns into `Unknown` with the newer version's answer as the likely reading. That is today's behaviour, and the version branches become data. `sr.library("numpy", version=(2, 5))` could then narrow it; that setting is not built, and `sr.library("numpy")` takes none but the limits `max_axes` and `max_size`.

This is done only as each version branch is touched. It is not a goal of its own.

### The guarantee

A dialect may never say `Known` or `Refused` where its library does otherwise. Three things hold it:

1. **The grid.** Each library's decision values are written by hand and checked on step 1's grid. A value that leaves a difference fails, with its smallest counterexample printed. The values are not searched for by machine (see below). `tools/check_profile.py` is this check: it asks every call of the grid of the rules answering for the library, through the facade, and of the library itself, and fails where the rules answer `Known` or `Refused` and the library does otherwise, a class it does not raise included. JAX's profile is checked so in both modes, by the `JAX (profile)` job of CI on every pull request, torch's by the `torch (profile)` job, and MLX's and array-api-strict's by steps of the light job, `MLX and array-api-strict (profiles, property tests, by-value tests)`.
2. **`held`.** A rule enters a library's `held` set only when CI checks it against that library. A shape rule enters when its property tests pass with that library as the oracle, the `JAX (property tests, jax32)` and `JAX (property tests, jax64)` jobs for JAX, `torch (property tests)` for torch, and a step of the light job for MLX and for array-api-strict. An element-type rule (`result_type`, `can_cast`, `ufunc_dtype`, `ufunc_dtypes`, `ufunc_method_dtype`, `reduce_dtype`, `product_dtype`) enters when the library's generated tables are asked of the library again in CI (`tools/generate_tables.py --check`) and its element-type comparison passes. The plain helpers of item 3 are the only rules held without such a check. A rule outside `held` answers `Unknown`, with a reason that names the library.
3. **Plain helpers.** The few rules that return a plain value rather than an `Outcome`, such as `normalize_axis` and `reduce_shape_names`, cannot answer `Unknown`. They must be in `held` before a dialect ships, and numty calls them.

### What a library costs

The critics counted every measured difference against the contract and simulated two libraries it had not seen.

| Library | Decision values with no library before it | Hand-written | Generated |
|---|---|---|---|
| NumPy | none: it is the first implementation | | the tables, as today |
| JAX | about 7: clamping, the 0-d axis refusal, the quantile keepdims, ... | about 120 lines in its profile | both modes' tables and promotion, the exception map, `held` |
| torch | about 20 to 25: steps, ints applied first, `axis=()`, `squeeze`, joins, products that do not broadcast, ... | about 200 lines | as JAX |
| CuPy (simulated) | 1: index arrays wrap where ints refuse, so the array rule is apart from `int_needs` | a profile | as JAX |
| MLX (simulated) | 2 to 3: masks only on assignment, `float64` only on the CPU; unchecked indices already fit (`int_needs` 0) | a profile | as JAX |

So the review's goal is met for element types and exceptions: there, a new library is generated. For shapes, a new library is a profile plus engine code for each behaviour no library has shown before. That code is written once in the shared engine and is open to every later library. torch pays the most because it is the first to differ much. Libraries after it pay little. The cost is in the vocabulary, not per library, and that is the most the measurement allows.

### NumPy first

The restructuring comes before any dialect, and it must change nothing:

1. **A golden capture.** For every public rule on the step-1 grid and on a symbolic grid (`n`, `n+1`, `2*n`, `n` with `m`, `*B`), record `repr(answer)`, the refusal's fields, `doubts`, `partial` and `str(cases)`. Every later step must reproduce it byte for byte. This is stricter than the property tests, which check soundness but not messages or cases.
2. **The skeleton.** The `Library` records, `_context.LIBRARY`, and NumPy's profile, which no rule reads yet.
3. **One concern per pull request**, each passing the golden capture, `tools/benchmark.py` and `mypy --strict`:
   - reductions (`_REDUCTIONS` becomes NumPy's `Reduction` records);
   - indexing;
   - axes;
   - joins;
   - products;
   - functions;
   - element types (promotion as a fold, with `promote_all`'s equality proved first).

   A prototype of the reductions and indexing steps already passes the whole suite with `mypy --strict` clean. On a 3,471-call indexing grid, it brings the disagreements with torch from 604 to 69, and those 69 are out-of-range list values that `IntArray` does not model. With JAX they fall from 637 to 24.
4. **The facade.** `sr.library("jax", x64=False)` comes last; the sentinel and import tests came with the skeleton. Then a library is a new profile.

### What was rejected

- **Abstract classes with subclassing.** About 80% of what they held was data. And `TorchIndexing(NumpyIndexing)` inherits every behaviour nobody measured. The design keeps that proposal's central rule, decisions and never sizes, and its grouping by concern, as frozen records with no defaults.
- **Profiles found by search.** Fitting decision values to the grid by machine ties where two values give the same shapes. It needs a scoring for `Unknown` that makes NumPy's own profile fit. It also marks a rule as held when the grid has no cell for it. A person who has just read the counterexample writes the value; the grid checks it. Kept from that proposal: the exhaustive proofs of promotion, and the check of the fast path against the grid.
- **A `dialect=` keyword on every rule.** There are 102 public names, rules call rules, and the keyword would still need the variable inside.
- **The Array API standard as the interface.** torch does not implement its namespace info, the standard's type lists are incomplete, and none has `bfloat16`. It stays a column on the page.

## 3. Step 1: measure

One pull request, with no change under `src/`. It has two halves with different jobs. The **comparison** is exhaustive and deterministic and makes the page. The **swapped property tests** have two modes. Recording (`SHAPERULES_RECORD`) is a tool for exploring, and its result is not a check. With a library's profile as the oracle (`SHAPERULES_ORACLE=jax32` or `jax64`), they ask the rules answering for that library, fail where it differs, and decide its `held` set.

### The library adapter: `tools/libraries.py`

The adapter has one factory per library: `numpy()`, `torch()`, `jax(x64)` and `array_api_strict()`. Each imports its library inside the factory, so that importing `tests/oracle.py` in the default suite does not need torch. Like the generator, it is loaded by path: `tools/` is not a package.

The object a factory returns holds:

- `name`, `version`.
- `array(shape, dtype)`: an array to call with.
- `calls(numpy_name)`: the library calls that stand for a NumPy call, as a list. Usually there is one. torch's `max` is two, `torch.max` and `torch.amax`, and each is measured, because they take different arguments. Names and keywords are translated here: `cat`, `dim=`, `keepdim=`, `unsqueeze`, `permute`, the `.values` of torch's `median`. That is about 60 entries for torch and 3 for JAX. An empty list means there is no counterpart.
- `dtype_name(result)`, `shape_of(result)`, and `classify(error)`, which replaces the `except` ladder in the generator.

The adapter's table is what "torch's `reduce`" means, so the page prints it, as [Checked against NumPy] prints NumPy's calls.

### The comparison: `tools/compare_libraries.py`

It compares **NumPy against the library, call by call**. It never compares a rule against the library, so a change to a rule changes nothing in it.

**Element types.** Each library is asked over its own type list (Part 2), not NumPy's 14, so `bfloat16` and the `float8` types are measured. The generator's askers (`operand`, `cell`, `method_cell`, `product_cells`, `int_profile`, `tables`) take a library that defaults to NumPy. `render()` stays NumPy's, and the script still writes the same `_tables.py`. Three questions are added for the comparison only:

- `result_type` of pairs and of triples, and `can_cast` of pairs. NumPy's answers to these are computed in `dtypes.py`, not tabulated.
- The operator form (`a + b`, `a < b`) of each binary ufunc that has one. A client sees operators more often than functions.

These questions are exhaustive, so their answers do not depend on a draw.

**Shapes.** Each rule gets a fixed grid of calls, not Hypothesis draws:

- every shape of rank 0 to 3 with sizes 0 to 3;
- for each function, a fixed list of axis, key and count arguments;
- the cases of the prototype's minimal examples, kept as named rows.

Each call is made on NumPy and on the library. What is kept is the pair of answers: a shape, or an exception class. Cells are grouped by kind, and a kind has a fixed definition: (rule, library call, NumPy's answer class, the library's answer class). The answer classes are "same shape", "other shape", "refused", and "refused where NumPy answers" or the reverse. Each kind keeps its smallest example and its count. The exception classes are kept per (rule, `refusal.kind`), not per kind alone, because one kind raises different classes in different rules.

Each library and each JAX mode runs in a process of its own, since `jax_enable_x64` is global to a process. Shapes are measured under both JAX modes, and the page says whether they differ.

**Output.** `tools/comparison.json` holds, per library and version, the differing cells, the calls with no counterpart, the shape kinds, and the exception classes. It also records the NumPy, Python and Hypothesis versions it was made with. `--render` writes the generated part of the page. Element-type differences are grouped by what changes (NumPy's answer to the library's answer), or 32-bit JAX alone would list five thousand cells.

`--check` regenerates on the installed versions and compares data, not Markdown. Since the grid is fixed, the same versions give the same data.

### The swapped property tests

`tests/oracle.py` gains the library as a parameter. `test_shape_rules.py`, `test_runs.py` and `test_advanced_indexing.py` call it through `xp`, about 75 sites. The other users of the oracle (`test_cases.py`, `deciding.py`, `test_facts.py`, `test_deciding.py`, `test_found.py`) stay on NumPy. The switch is `SHAPERULES_ORACLE`, and it is read in those three files only. The tests keep their own element types (`float64`, `int8`). A refusal that comes from the element type is recorded as such, not as a shape difference.

`SHAPERULES_RECORD=<dir>` makes `call()` record NumPy's answer and the library's answer and carry on, keyed by the pytest node id. Each xdist worker writes its own file. The output is the list of rules whose property test fails under each library. That is what the issue asked for, and it finds what the grid's shapes are too small to show. Its draws change with any edit to a test, so it feeds the page's prose, never `--check`.

### The page: `docs/internals/other-libraries.md`

The page opens with written prose:

- the method;
- the call that stands for each NumPy call;
- the decisions of Part 2, with each library's value: the page is organised by decision as well as by rule, so a reader sees where torch and JAX choose differently, not only which rules fail;
- what was not measured;
- every name in `sr.__all__`, classed as neutral (no library behaviour, such as `dim` or `fmt_shape`), measured, or not measured.

A generated region between two markers follows. The page is checked in, like `_tables.py`, and has three constraints:

- It has no `>>>` lines, because the default suite runs the docs as doctests without torch.
- It goes into the nav under "Under the hood", after "Checked against NumPy", or `mkdocs --strict` fails.
- A test in the default suite renders the region from `tools/comparison.json` and compares it with the page.

### CI

The comparison runs as `libraries (<check>)` jobs side by side, each in an environment of its own, thirteen of them now: NumPy, array-api-strict, torch and MLX together, MLX added with [#244](https://github.com/sofeikov/shaperules/issues/244); JAX's element types and JAX's shapes, each for jax32 and for jax64; the generated tables of torch, jax32, jax64 and MLX; and, added with [#57], the exceptions of the element-type rules of the same four (`tools/check_raises.py --types-only`), MLX's two with its profile. array-api-strict's tables and the exceptions of its element-type rules, added with its profile ([#243](https://github.com/sofeikov/shaperules/issues/243)), are two more checks of the same list, run as steps of the light job below. Each job installs only the pins its check asks for from `tools/libraries-pinned.txt`, torch from the CPU index and MLX with its CPU build, `mlx-cpu`, with Python 3.12 and `JAX_PLATFORMS=cpu`. Nothing goes into `pyproject.toml` or `uv.lock`: torch in a dependency group would enter the lock for every platform, with the CUDA packages from PyPI on Linux. The NumPy matrix already installs its versions per job in the same way.

- **pinned**: the versions `tools/comparison.json` was made with: numpy, torch, jax, jaxlib, ml_dtypes, array-api-strict, mlx and, on Linux, mlx-cpu, and hypothesis, pytest and pytest-xdist for the tests. `--check` must match exactly. A job measures only on a pull request that touches a file its check reads, and on main only for a state of those files that has not passed before; a pass keeps a marker in the Actions cache, keyed by the week ([Development](../contributing.md#compare-with-torch-and-jax)). No check is a required status check.
- **latest**: compared against the pinned entry, and not required. A difference here is news about torch or JAX, and the fix is to raise the pin and regenerate. It runs weekly.
- **JAX (profile)** and **torch (profile)**: `tools/check_profile.py` asks every call of the grid of the rules answering for the library, and of the library, JAX in both modes, on every pull request.
- **MLX and array-api-strict (profiles, property tests, by-value tests)**, the light job: MLX's profile, its swapped property tests and its by-value tests, the three checks the jobs above and the `by-value` jobs make for JAX and torch, as steps of one job, added with [#244](https://github.com/sofeikov/shaperules/issues/244), and with [#243](https://github.com/sofeikov/shaperules/issues/243) array-api-strict's same three and its tables and element-type exceptions: each takes seconds, MLX's calls built and never evaluated and array-api-strict pure Python over NumPy, less than a runner's install, so one runner and one place in the queue hold all eight. The `plan` job decides each step as it decides the other libraries' jobs, an entry with a `step` naming it, and each keeps its own marker.
- **JAX (property tests, jax32), (property tests, jax64) and torch (property tests)**: the swapped property tests with JAX or torch as the oracle (`SHAPERULES_ORACLE`), one job per library and mode, with fewer examples than the suite against NumPy. They run on a pull request that touches what they read, and on main for a state of those files not passed before. A rule the library does not hold skips the tests that ask it.
- **explore**: the swapped property tests in recording mode (`SHAPERULES_RECORD`) for torch, jax32, jax64, MLX and array-api-strict, weekly, in `libraries-weekly.yml`, not required. Its report is an artifact of the run.
- **JAX (property tests, eager, jax32) and (eager, jax64)**: the property-test jobs' command with every call of JAX run rather than traced (`SHAPERULES_ORACLE_EAGER`), weekly, in the same workflow, added when the jobs of a pull request began to trace ([Other libraries: measured](other-libraries.md#jaxs-calls-are-traced)).

The single `libraries` job, measured, took 51 to 56 minutes on one runner, nearly all of it JAX. That is why it was split ([#105](https://github.com/sofeikov/shaperules/pull/105)), and why JAX's element types, which no rule can change, are measured apart from its shapes.

## 4. The public face

- **Choosing a library.** `sr.library("torch")` and `sr.library("jax", x64=False)` return a facade with every public rule under NumPy's name and signature. Each attribute is a `staticmethod` wrapper typed with a `ParamSpec`, so mypy sees the full signature. There is one class for every library. The module functions stay NumPy's.
- **A rule not held** answers `Unknown`, with a reason naming the library. `library.held` lists the rules that were held. A missing attribute would crash numty, which runs inside mypy.
- **Names and meanings.** Names and keywords stay NumPy's (`concatenate`, `axis=`). Translating `torch.cat` and `dim=` is the client's job. The meaning is the library's: under torch, `reduce_shape("sum", s, axis=())` is every axis. Where NumPy and the library share a name with different arguments, the name means the library's function. `reduce_shape("max")` under torch is `torch.max`, which refuses a tuple, and `reduce_shape("amax")` is `torch.amax`. The nameless `reduce` answers only where every reduction of the library agrees.
- **`Refusal.raises`.** It names the exception the library raises, from the generated (rule, kind) map. Where one rule and kind raise several classes, it names their narrowest common base, down to `"Exception"`. A refusal is never turned into `Unknown` for that, since the call still raises.
- **JAX's 64-bit switch.** One library with a setting, backed by two generated tables. The setting also moves the weak default and the range of a Python int.
- **What stays out.** Devices, gradients, in-place calls, `Tensor.view` and layouts.

## 5. Decisions, and the sub-issues

The review settled these:

- **#31 becomes sub-issues.** It closes when they are all resolved.
- **Types.** Each library's own type list, with `bfloat16`; NumPy's set is not a gate.
- **Python ints by value** get their own sub-issue, and their own design: [Python ints by value: design](int-values-design.md).
- **torch** waits for the abstraction, which carries most of its cost.

Still open, each with the answer I would take:

1. **The Array API standard (Q5).** A column on the page, not a library and not the reference. Where array-api-strict answers, it agrees with NumPy. JAX differs from it in 84 cells at 64 bits. torch differs in 1,583 of its 3,360 cells, mostly its unsigned types and products that need equal types.
2. **Operators and 0-d tensors** are measured in step 1. A type checker sees `a + 1` more often than `torch.add`, and a 0-d torch tensor promotes like a Python number. Measured since, on [Operators and 0-d operands: design](operators-design.md): step 1 measured `result_type` with 0-d inputs and the operator forms beside NumPy's, not a 0-d operand of a ufunc or product, and a 0-d torch tensor promotes like a Python number in 1,755 of 2,057 cells and otherwise in 302.
3. **The order.** Measuring first, then NumPy as the first implementation, then JAX, then torch.

The sub-issues, filed under #31 in order. Each says what done means.

1. **Measure ([#49](https://github.com/sofeikov/shaperules/issues/49)), done.** The adapter, the comparison on the fixed grid, the page organised by decision, and the CI job (Part 3). Done when the page is in the documentation and the pinned job regenerates it.
2. **The golden capture ([#50](https://github.com/sofeikov/shaperules/issues/50)), done.** Every public rule's full answer on the step-1 grid and the symbolic grid, as a test. Done when it passes on main.
3. **NumPy as the first library ([#51](https://github.com/sofeikov/shaperules/issues/51)), done.** The `Library` records and the carrier, then one concern per pull request (Part 2, NumPy first). Done when every rule reads its decisions from NumPy's profile, the golden capture is unchanged, and the benchmark shows no regression.
4. **Element types per library ([#52](https://github.com/sofeikov/shaperules/issues/52)), done.** Each library's own type list with `bfloat16` and the `float8` types, the code registry, the pairwise tables and the proved combinators, `can_cast` tables, and `library.dtypes`. Done when JAX's and torch's tables are generated and checked, and NumPy's `_tables.py` is unchanged.
5. **Exceptions per library ([#53](https://github.com/sofeikov/shaperules/issues/53)), done.** The generated (rule, kind) map, applied at the facade boundary, lazy cases included.
6. **The facade ([#54](https://github.com/sofeikov/shaperules/issues/54)), done.** `sr.library(...)`, `held`, and the typed wrappers. Done when numty can hold one per head.
7. **JAX ([#55](https://github.com/sofeikov/shaperules/issues/55)).** Its profile in both modes, its decision values, and its `held` set from the swapped property tests and its generated tables. Measured, held and public, done: `sr.library("jax")` is the 32-bit mode, JAX's default, and `sr.library("jax", x64=True)` the 64-bit mode. The design wrote the setting as `x64=False`; the build takes `x64` as a bool, False by default, as `jax_enable_x64` is.
8. **torch ([#56](https://github.com/sofeikov/shaperules/issues/56)), done.** Its profile, its decision values, and its `held` set from the swapped property tests and its generated tables. Measured, held and public: `sr.library("torch")`, which takes no setting. torch needed decisions NumPy and JAX did not: a negative step, `median` and the quantile family on empty tensors, `keepdims` only beside an axis, the order of an axis named twice and one out of range per reduction, `moveaxis` of one axis beside a sequence, one integer as a shape, the ends of `diff`, and `-1` in `broadcast_to`'s target.
9. **Python ints by value, per library ([#57](https://github.com/sofeikov/shaperules/issues/57)), done.** Each library acts its own way: NumPy raises, torch wraps, JAX checks its default integer's range. Each has its own tables by value, generated from it, and Python floats and complex numbers are tabulated too. The design, measured on all three, is [Python ints by value: design](int-values-design.md).
10. **Operators and 0-d tensors ([#58](https://github.com/sofeikov/shaperules/issues/58)), done.** A 0-d operand is `sr.dtypes.ZeroD("int64")`, in the tables of the libraries where it changes a cell, which is torch; an operator is asked with `operator=True` and answered from its own row of each library's tables. Measured, designed and built on [Operators and 0-d operands: design](operators-design.md).

[Checked against NumPy]: checked-against-numpy.md
[issue #31]: https://github.com/sofeikov/shaperules/issues/31
[#49]: https://github.com/sofeikov/shaperules/issues/49
[#50]: https://github.com/sofeikov/shaperules/issues/50
[#51]: https://github.com/sofeikov/shaperules/issues/51
[#52]: https://github.com/sofeikov/shaperules/issues/52
[#53]: https://github.com/sofeikov/shaperules/issues/53
[#54]: https://github.com/sofeikov/shaperules/issues/54
[#55]: https://github.com/sofeikov/shaperules/issues/55
[#56]: https://github.com/sofeikov/shaperules/issues/56
[#57]: https://github.com/sofeikov/shaperules/issues/57
[#58]: https://github.com/sofeikov/shaperules/issues/58
