# API reference

This page is generated from the docstrings in the source, for a reader who wants a signature or the exact wording of what a name does; the [guide](../guide/shape-rules.md) explains the rules with examples. It is grouped by module. Most names are also importable from the top-level package, so `shaperules.broadcast` is `shaperules.elementwise.broadcast`. Each section lists the names that are.

The package is typed and ships a `py.typed` marker. Its version is `shaperules.__version__`.

## Answers

Module `shaperules.outcome`. At the top level: `Known`, `Refused`, `Unknown`, `Doubt`, `Outcome`, `Refusal`, `RuleError`, `ShapeRefused`, `ShapeUnknown`, `UnsupportedArgument`.

Described in [The three answers](../guide/answers.md). Every rule raises `UnsupportedArgument`, a `TypeError`, for an argument of a form [Supported arguments](arguments.md) does not list.

::: shaperules.outcome

## Cases

Module `shaperules.cases`. The module itself is exported, so it is `sr.cases`. At the top level: `Case`, `Cases`, `Condition`, `Split`. The builders, `compare`, `divides`, `all_of`, `any_of` and `negate`, and the condition classes are reached through the module.

Described in [The three answers](../guide/answers.md#the-cases) and [Cases: design](../internals/cases.md).

::: shaperules.cases

## Sizes

Module `shaperules.dims`. The module itself is exported, so it is `sr.dims` after `import shaperules as sr`. At the top level: `ANY`, `AnyDim`, `Dim`, `DimLike`, `Shape`, `ShapeLike`, `Sizes`, `Run`, `ANY_RUN`, `dim`, `shape`, `as_shape`, `sym`, `fresh`, `parse`, `fmt`, `fmt_shape`, `is_known`, `substitute`, `substitute_shape`. The arithmetic and the comparisons are reached through the module: `shaperules.dims.add`, `shaperules.dims.equal` and the rest.

Described in [Sizes](../guide/sizes.md) and [Runs of axes](../guide/runs.md).

::: shaperules.dims

## Facts

Module `shaperules.facts`. The module itself is exported, so it is `sr.facts`. At the top level: `Facts`.

Described in [Facts about names](../guide/facts.md).

::: shaperules.facts

## Broadcasting and the matrix product

Module `shaperules.elementwise`. At the top level: `broadcast`, `broadcast_pair`, `match_pair`, `matmul`, `broadcast_to`, `broadcast_arrays`, `where`, `clip`.

Described in [Shape rules](../guide/shape-rules.md#broadcasting).

::: shaperules.elementwise

## Other products

Module `shaperules.products`. At the top level: `dot`, `inner`, `outer`, `tensordot`, `vecdot`.

Described in [Shape rules](../guide/shape-rules.md#other-products).

::: shaperules.products

## Axes

Module `shaperules.axes`. At the top level: `reduce`, `reduce_shape`, `reduce_shape_names`, `arg_reduce`, `cumulative`, `transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`, `normalize_axis`, `normalize_axes`.

Described in [Shape rules](../guide/shape-rules.md#reductions).

::: shaperules.axes

## Reshaping and joining

Module `shaperules.reshaping`. At the top level: `reshape`, `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`.

Described in [Shape rules](../guide/shape-rules.md#regrouping-elements).

::: shaperules.reshaping

## Other functions

Module `shaperules.functions`. The module itself is exported, as `sr.functions`. At the top level: `like`, `pad`, `diff`, `tile`, `repeat`, `searchsorted`, `partition`, `argpartition`, `function_shape`, `FoundRule`. The rest of the found rules is reached through the module: `find_rule`, `register`, `unregister`, `function_names`, `found_rules` and `RuleNotFound`.

Described in [Shape rules](../guide/shape-rules.md#other-functions) and [Found rules](../guide/found-rules.md).

::: shaperules.functions

## Indexing

Module `shaperules.indexing`. At the top level: `index`, `slice_length`, `IntArray`, `Mask`, `nonzero`, `flatnonzero`, `argwhere`.

Described in [Shape rules](../guide/shape-rules.md#indexing).

::: shaperules.indexing

## Layouts

Module `shaperules.layout`. The module itself is exported, so it is `sr.layout`. At the top level: `Layout`. The rules are reached through the module, since their names are those of the shape rules: `sr.layout.index`, `sr.layout.reshape` and the rest.

Described in [Layouts](../guide/layouts.md).

::: shaperules.layout

## Repairs

Module `shaperules.repairs`. At the top level: `repairs`, `Repair`, `Edit`.

Described in [Repairs](../guide/repairs.md).

::: shaperules.repairs

## Adapters

Module `shaperules.adapters`. At the top level: `synthesize_adapter`, `Adapter`, `AdapterStep`, `AdapterOp`.

Described in [Adapters](../guide/adapters.md) and [Algebraic graph repair and adapters: design](../internals/graph-repair-design.md).

::: shaperules.adapters

## Graph repair

Module `shaperules.graph`. At the top level: `repair_graph`, `GraphRepair`, `StepEdit`, `EdgeEdit`.

Described in [Graph repairs](../guide/graph-repairs.md) and [Algebraic graph repair and adapters: design](../internals/graph-repair-design.md).

::: shaperules.graph

## Preconditions of a chain

Module `shaperules.chains`. At the top level: `requires`. The types `Chain`, `Step`, `Ref`, `Precondition`, `Path`, `Open` and `GuardParts` are imported from `shaperules.chains`.

Described in [Preconditions of a chain](../guide/requires.md) and [Preconditions of a chain: design](../internals/requires.md).

::: shaperules.chains

## Matching shapes

Module `shaperules.matching`. At the top level: `match_shapes`, `Bindings`. `shaperules.matching.KINDS` lists the kinds of refusal it gives.

Described in [Matching shapes](../guide/matching.md).

::: shaperules.matching

## Element types

Module `shaperules.dtypes`. The module itself is exported, as `sr.dtypes`. At the top level: `DTYPES`, `result_type`, `can_cast`, `ufunc_dtype`, `ufunc_dtypes`, `reduce_dtype`, `product_dtype`. The rest is reached through the module: `shaperules.dtypes.ZeroD`, an operand that is an array with no axes, `np.array(3)`, which a NumPy scalar such as `np.float32(1)` is not, `shaperules.dtypes.ufunc_names`, `shaperules.dtypes.promote_all`, the registry of ufuncs outside NumPy (`shaperules.dtypes.ufunc_table`, `register_ufunc`, `unregister_ufunc`, `UfuncTable`) and the others.

Described in [Element types](../guide/dtypes.md).

::: shaperules.dtypes

## Libraries

`library` and `Dialect`, at the top level. `sr.library("numpy")` returns a `Dialect`: every rule above, from `reduce` to `ufunc_dtypes`, and `ufunc_names`, `ufunc_arity`, `ufunc_method_dtype`, `reduction_names` and `product_names` of `shaperules.dtypes`, under the same name and signature, answering for that library, the exceptions its refusals name included. Its `dtypes` is the library's element types under the names `shaperules.dtypes` gives NumPy's, `DTYPE_INFO`, `WEAK_DEFAULT`, `promote` and the rest, and cannot be changed. NumPy's gives exactly the module functions' answers; the module functions stay NumPy's.

A rule the library does not hold answers `Unknown`, with a reason that names the library, so a client such as numty never meets an `AttributeError`. The size helpers, `shaperules.layout` and the registry of ufuncs outside NumPy (`ufunc_table`, `register_ufunc`, `unregister_ufunc`), which is one for the process, are read from the module.

`library` answers for `"numpy"`, which takes no setting, `"jax"`, JAX's 32-bit mode, its default, or with `x64=True` its 64-bit mode, `"torch"`, which takes no setting of its own, `"mlx"`, MLX on its CPU device, which takes none either, and `"array-api-strict"`, the Array API standard and nothing more at its version 2025.12, which takes none either; any other name raises `ValueError`, and a setting the library does not take `TypeError`.

Every library also takes two limits, off by default: `max_axes`, the most axes a result may have, and `max_size`, the largest size of an axis and product of the sizes other than 0, as NumPy counts the elements. A rule answering `Known` with a shape or size past one is refused instead, `too-many-axes` or `size-too-large` ([Refusals](refusals.md#limits)); NumPy's own limits are `max_axes=64` and `max_size=2**63 - 1` on a 64-bit platform. A limit that is not an integer or None raises `TypeError`, and a negative one `ValueError`. A `Dialect` holds them as `max_axes` and `max_size`.

A `Dialect` also has `bugs`, the rules where the library has a bug, each with what finds the calls it breaks: those answer `Unknown`, naming the library and the bug. See [JAX](../guide/jax.md), [torch](../guide/torch.md), [MLX](../guide/mlx.md) and [array-api-strict](../guide/array-api-strict.md).

Described in [Other libraries: design](../internals/other-libraries-design.md#4-the-public-face).

::: shaperules.library
    options:
      show_root_heading: true

::: shaperules.Dialect
    options:
      show_root_heading: true
      members: false

## Canonical forms

Module `shaperules.forms`. The module itself is exported, as `sr.forms`. At the top level: `Form`, `PolyForm`, `Floor`.

This is the low-level layer under `shaperules.dims`. It has no notion of an unknown size and does no coercion. Most clients do not need it.

::: shaperules.forms
