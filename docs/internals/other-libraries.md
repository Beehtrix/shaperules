# Other libraries: measured

The module functions of shaperules answer with NumPy's rules. This page says where torch, JAX and MLX answer otherwise, measured call by call. It is step 1 of [issue #31], built as Part 3 of [Other libraries: design](other-libraries-design.md) says, and the measurement itself changes nothing in what shaperules answers: it is what `sr.library("jax")`, `sr.library("torch")`, `sr.library("mlx")` and `sr.library("array-api-strict")` were written from and are held against ([JAX](../guide/jax.md), [torch](../guide/torch.md), [MLX](../guide/mlx.md), [array-api-strict](../guide/array-api-strict.md)). [MLX](#mlx) below gives MLX's decisions and its bugs ([#244](https://github.com/sofeikov/shaperules/issues/244)), and [array-api-strict](#array-api-strict) the standard's ([#243](https://github.com/sofeikov/shaperules/issues/243)).

The libraries are torch, JAX in its 32-bit mode and in its 64-bit mode, array-api-strict, the Array API standard with nothing else, and MLX, on its CPU device. Each is compared with NumPy, never with a rule of shaperules, so a change to a rule changes nothing here. The second half of the page, [The comparison](#the-comparison), is generated from `tools/comparison.json`, and the versions it was made with are at its top.

The page is long, and most readers want one part of it:

- [The decisions](#the-decisions): one table of where the libraries choose differently. Start here.
- [How it is measured](#how-it-is-measured) and [The swapped property tests](#the-swapped-property-tests): the method, for someone changing the tools or CI.
- [What is not measured](#what-is-not-measured).
- [The comparison](#the-comparison): the data, by rule and by library. Look a rule up in it; it is not meant to be read through.

## How it is measured

### The call that stands for a NumPy call

`tools/libraries.py` has one adapter per library. For each NumPy function the comparison calls, the adapter gives the library calls that stand for it, each taking NumPy's arguments: `concatenate(arrays, axis=1)` is `torch.cat(arrays, dim=1)`. That table is what "torch's `concatenate`" means on this page, and [the calls](#the-calls) prints it.

Usually one call stands for a NumPy call. torch's `max` is two, `torch.max` and `torch.amax`, which take different arguments, and both are measured. Some NumPy functions have no counterpart, such as `nanmax` in torch, and some arguments have none, such as `axis=None` for `torch.cat`, `keepdims` for `torch.count_nonzero`, `shape=` for array-api-strict's `zeros_like`, or a list of counts for `mx.repeat`, which takes one int. A `squeeze` with no axis is asked of array-api-strict, which refuses it. Such a call is counted as "no counterpart", apart from the calls that differ.

### Element types

Each library is asked every question that `tools/generate_tables.py` asks NumPy to write `_tables.py`: the result type of every ufunc for every combination of inputs, the reductions, `reduce`, `accumulate` and `reduceat`, the products, and Python ints by value at the probes of `INT_PROBES`. The generator's askers take the library as an argument, and asked of NumPy without one they still write `_tables.py` byte for byte. Four questions are added for the comparison:

- `result_type` of every pair of inputs, with a 0-d array of each type among the inputs, and of every triple;
- `can_cast` of every pair of types;
- the operator forms: `a + b`, `a < b`, `a @ b`, `-a`, `~a`, `abs(a)` and the others, on 1-element arrays and Python numbers on either side;
- a 0-d array as an operand, in either place and both, beside each type, each 0-d array and each Python number: of the 18 ufuncs of two inputs that have an operator, of `maximum`, `arctan2`, `hypot`, `copysign`, `logaddexp` and `fmod`, and of the products. The generator asks it of every ufunc, and lays a library's tables out over a 0-d input for each type whose 0-d array changes a cell, which is torch alone ([Operators and 0-d operands: design](operators-design.md)).

Each library is asked over its own list of element types, not NumPy's fourteen: a type is in the list when the library can create an array of it. torch adds `bfloat16`, `complex32` and its `float8` types; JAX adds `bfloat16` and its `float8` types. JAX in 32-bit mode accepts a request for a 64-bit type and makes the 32-bit type instead, so there an `int64` input means only that `int64` was asked for.

A cell is compared with NumPy's only where NumPy has every input. A cell where both refuse counts as equal, whatever the exception. The differences are grouped by what changes, NumPy's answer to the library's, since 32-bit JAX alone differs in thousands of cells that say the same thing.

JAX's cells are traced and lowered, not run. Called eagerly, each of JAX's functions is compiled for its element types and shape, and the compiling was nine tenths of what the element types of a JAX mode took. The adapter's `result` (`_Jax.result` in `tools/libraries.py`) asks a cell with `jax.jit(...).trace(...).lower()` instead: the call is traced, each array by its shape and element type and each Python number as the number it is, and lowered to the program that would be compiled, and no further. The cell is the element type the traced call returns, or the exception tracing or lowering raises. Lowering is needed because JAX makes some of its checks there: tracing alone answers a type for `argmax` and `argmin` of a complex array, which lowering refuses as the eager call does. A call that needs a value while tracing is made eagerly; no cell does on JAX 0.12.1, and both tools say on stderr how many cells were traced and how many of them made eagerly. `--eager`, of `tools/compare_libraries.py` and of `tools/generate_tables.py`, makes every call eagerly, and the data must not change but for the cells named below.

Some cells have no one eager answer: `isfinite` and `isinf` of a Python int outside the mode's default integer, 28 cells at the 14 probes outside `int32` in 32-bit mode and 16 at the 8 outside `int64` in 64-bit mode. Eagerly the answer depends on what ran before in the process: the call raises `OverflowError` in a new process, and answers `bool` where the function was first called with an int that fits and the compiled program of that call is still among the 8192 JAX keeps. Traced, it raises every time, which is what `tools/comparison.json` holds, and the generated tables with it. The rules answering for JAX do not give that answer: the facade answers `Unknown` for `isfinite` and `isinf` of a Python int outside the mode's default integer in place of the answer of `ufunc_dtype` or `ufunc_dtypes` (`shaperules._dialect.JAX_BUGS`), so that no answer depends on what ran before.

And one cell differs between the traced call and the eager one: `power` with an exponent that is a 0-d array of an integer type. Traced, the two are promoted as arrays, `uint8` to a 0-d `int8` is `int16`, which is what the comparison and the generated tables hold. Called eagerly, JAX reads the exponent's value and keeps the base's type, `uint8`, as for a Python int. So `--eager` changes those cells, 13 in 32-bit mode and 15 in 64-bit mode with one 0-d operand, and the facade answers `Unknown` for `power` and `pow` with an integer 0-d exponent, the sixth entry of `shaperules._dialect.JAX_BUGS`; `tests/test_by_value.py` makes both calls.

MLX's calls are lazy: a call gives an array with its shape and element type, and computes nothing until the array is evaluated (`mx.eval`). The adapter never evaluates one, so MLX's cells and shapes are those of calls built and not run, which is what MLX checks when a call is made. When the adapter was written every cell of its element types was also asked evaluated, and none changed.

The adapter also turns off JAX's traceback filtering, unless `JAX_TRACEBACK_FILTERING` is set in the environment. JAX trims its own frames from the traceback of every exception, which takes 2 to 3 ms a refusal against 0.1 ms untrimmed, and the comparison reads only the class of an exception.

### Shapes

Each rule gets a fixed grid of calls, not draws of Hypothesis, so that the same versions give the same data:

- every shape of rank 0 to 3 with sizes 0 to 3, 85 shapes, as the operand of the rules with one;
- every pair of them for `broadcast`, `broadcast_to`, `matmul`, `dot`, `inner`, `outer` and `vecdot`;
- for the rules with two operands and many arguments (`tensordot`, `where`, the joins), every pair of the 40 shapes with sizes 0 to 2;
- for each rule, a fixed list of axes, keys, counts and widths, written in `tools/compare_libraries.py`;
- named calls, the witnesses of the decisions below.

Every array holds `float32`, a type each library has in both of JAX's modes, so that a refusal on the grid is about the shape. Each call is made on NumPy and on the library, and what is kept is the pair of answers: a shape or an exception class. A cell's outcome is "same shape", "other shape", "refused" (both), "refused where NumPy answers", "answers where NumPy refuses", or "no counterpart". Cells are grouped by kind, a rule, a library call and an outcome, and each kind keeps its count and its smallest call: the fewest axes, then the smallest sizes. In the tables `a(2, 3)` is an array of shape `(2, 3)`, `array([0, 1])` an array of positions, and `mask(3,)` a boolean array of that shape, all `True` unless it is empty.

JAX compiles each operation for each new shape, which would make the grid take most of an hour. Its calls are traced with `jax.eval_shape` instead, which runs the same checks and raises the same exceptions without compiling, and a call that needs a concrete array while tracing, such as a boolean mask, is made eagerly. `--eager` makes every call eagerly, here and for the element types, which are traced and lowered, as [above](#element-types). MLX's calls are built and never evaluated, as [above](#element-types) too. Evaluated, every rule of the grid answers the same but `index`: an integer out of range is not checked, and evaluating the result reads outside the array, so that `a(1,)[-4]` evaluated ended the process with a bus error.

The exception classes are kept per rule and per kind of refusal, where NumPy refuses. The kind is the one shaperules gives that refusal (`Refusal.kind`), the only use the comparison makes of the rules, because one kind raises different classes in different rules.

### Regenerating and checking

```sh
python tools/compare_libraries.py
python tools/compare_libraries.py --render
```

measure every library, each in a process of its own, and write `tools/comparison.json`, then this page from it. It needs torch, JAX, array-api-strict, MLX and NumPy at the versions of `tools/libraries-pinned.txt`, which are not in the project's lock file (see [Development](../contributing.md#compare-with-torch-and-jax)). `--check` measures again and compares the data with the file, not the page. The `libraries` jobs of CI run `--check` on those versions, each check on a runner of its own: NumPy, array-api-strict, torch and MLX together, and each JAX mode in two parts, its element types (`--only element-types`) and its shapes (`--only shapes`), beside jobs that check the generated tables of torch, of each JAX mode and of MLX, and the exceptions of their element-type rules (`tools/check_raises.py --types-only`): thirteen checks in all, and array-api-strict's tables and element-type exceptions as two more, steps of the light job beside its profile. A check that measures must match exactly. On a pull request a check measures only when the change touches a file it reads, and on main only for a state of those files that has not passed in the same week; otherwise it passes without measuring and starts no job ([Development](../contributing.md#compare-with-torch-and-jax)). A weekly job compares the latest versions with the file and is not required: a difference there is news about a library, and the fix is to raise the pins and regenerate.

A test in the default suite renders the generated part from the file and compares it with this page, and needs neither torch nor JAX.

## The decisions

Part 2 of the design gives a library as a set of decisions: what it does where libraries choose differently. These are the values each library takes, as [the named calls](#the-named-calls) show them.

| Decision | NumPy | torch | JAX, both modes | array-api-strict | MLX |
|---|---|---|---|---|---|
| an out-of-range integer | refused | refused | clamped, and refused on an empty axis | refused | not checked, and refused, `ValueError`, on an empty axis |
| an out-of-range index array | refused | refused | clamped, and refused on an empty axis only where the result holds an element | refused | not checked, and refused, `ValueError`, on an empty axis |
| an int beside index arrays, on an empty axis | refused | not measured | a position like the arrays': refused only where the result holds an element; beside no index array of some axes, ints and arrays of no axes are integers, `a(0, 0)[array(0)]` refused | not measured | not measured |
| a list as the whole key, `x[[0, 1]]` | an array of positions | an array of positions; of fewer than 32 items, one that holds a sequence, a slice, `...`, `None` or a tensor is a tuple: `x[[[0], [1]]]` of `(5, 4)` is `(1,)` | refused, `TypeError`; a list inside a tuple is an array | not measured | not measured |
| a negative step | allowed | refused, even where the result is empty | allowed | allowed | allowed |
| an int beside index arrays | an advanced index | applied first, then NumPy's rule for where the advanced axes go: `(3, 2)` for NumPy's `(2, 3)` | an advanced index | refused | an advanced index |
| a mask that does not match | an empty mask fits any axis, any other is refused | refused, an empty mask too | as NumPy | as NumPy | refused, `ValueError`: MLX takes no boolean index, a mask or a boolean scalar |
| a boolean scalar apart from the other advanced indices, `x[:, array([0, 1]), :, True]` of `(4, 5, 6)` | an advanced index like the others: `(2, 4, 6)` | not measured | left out when deciding whether the others stand together, `(4, 2, 6)`; where they do, the result goes at the first advanced index, a boolean scalar included | not measured | refused: no boolean index |
| a mask that does not match beside arrays that do not broadcast | the mask's `IndexError`: NumPy reads the masks, then the integers, then broadcasts the arrays | not measured; torch's profile names the broadcast's, also an `IndexError` | the mask's `IndexError`, where the broadcast's is `ValueError` | not measured | refused, `ValueError`: no boolean index |
| a list of empty lists in a key, `x[[[], []],]` | an array of positions, `(2, 0)` | as NumPy; as the whole key, `x[[[], []]]`, a tuple of two empty arrays | refused, `TypeError`: an array of floats; a flat `[]` is an array of positions | not measured | not measured |
| several `...` | refused | accepted | refused | refused | refused |
| a key of more than 128 items, or more than 64 index arrays, 63 where the axes left hold one element | refused, `IndexError`; a mask alone in the key with all the array's elements is one index, not an array per axis | taken | taken | not measured | not measured |
| a boolean scalar beside `None` | `(1, 0, 2)` | as NumPy | `(1, 0, 1)`, a JAX bug | refused | refused: no boolean index |
| `axis=()` in a reduction | no axes | every axis for `sum`, `mean`, `amax` and others, no axes for `any` and `all` | no axes | no axes | no axes |
| a 0-d array with axis 0 | depends on the function | taken as rank 1 in every function but `repeat` and `tensordot`, which refuse it | refused in every function but `repeat` | as NumPy | refused in every function, `IndexError` |
| a tuple of axes | taken | refused by `torch.max`, `prod` and `median`, taken by `torch.amax` | taken | taken | taken |
| a reduction's axis named twice before one out of range, `mean` of `(2,)` over `(-1, 0, 1)` | the axis out of range, `AxisError` | not measured | the axis out of range: `IndexError` from `mean`, `std` and `var`, `ValueError` from the others, and from `nanmean` `IndexError` for an array of ints or bools, which it reduces as `mean` does | not measured | not measured |
| `transpose` by axes with one named twice and one out of range, `(0, 0, 5)` of `(3, 1, 2)` | the axis named twice, `ValueError` | not measured | the axis out of range, `ValueError`, where an axis named twice alone is `TypeError` | not measured | not measured |
| an empty axis | refused by `max`, not by `median` or `average` | refused by `max` and `median` | refused by `max` and `median`, not by `average` | as NumPy where it has the function | refused by `max` and `median`; `argmax` and `argmin` refuse any empty array; no `average` |
| `keepdims` on a 0-d array, the quantile family | `()` | `()` | `(1,)` | no `quantile` | no `quantile` |
| `squeeze` of a size other than 1 | refused | ignored | refused | refused | refused |
| a 1-D `(0,)` operand of `concatenate` | joined like any other | dropped, even when every operand is 1-D | as NumPy | as NumPy | as NumPy |
| the order a rule checks in | `stack` checks the shapes first | the axis first | the axis first, with NumPy's class, so the table cannot show it | as NumPy | as NumPy's class |
| products of one dimension | `dot` and `outer` of any rank | 1-D only | as NumPy | `outer` 1-D only, no `dot` | `outer` of any rank, no `dot` |
| a contracted size of 1 | refused | broadcast | refused | refused | refused |
| several axes at once in `expand_dims` | taken | refused, `unsqueeze` takes one int | taken | taken | taken |
| negative counts | refused | refused, as `RuntimeError` | refused, `tile` only when it compiles; `tile` of an empty array is refused where NumPy answers | as NumPy | refused, `tile` of an empty array too; `repeat` takes one count |
| `tensordot`'s `axes` as a NumPy integer | read as the integer | not measured | refused, `TypeError`: a Python int, or a pair of ints or of lists | not measured | not measured |

Eight rows were measured while writing JAX's profile ([#55](https://github.com/sofeikov/shaperules/issues/55)) and have no named call: an int beside index arrays on an empty axis, a list as the whole key, a boolean scalar apart from the other advanced indices, a mask that does not match beside arrays that do not broadcast, a list of empty lists in a key, `transpose` by axes with one named twice and one out of range, a reduction's axis named twice before one out of range, and `tensordot`'s `axes` as a NumPy integer. `tests/test_jax.py` holds JAX's answers to calls of each, and all but the last two have calls on the grid, which `tools/check_profile.py` asks. The grid also asks the reductions that skip NaNs of an int8 array, at axes refused for every shape, since JAX's `nanmean` raises another class there. NumPy's profile takes NumPy's order for the mask since [#163](https://github.com/sofeikov/shaperules/issues/163), and the reductions since [#150](https://github.com/sofeikov/shaperules/issues/150); torch's keeps the order the rules checked in before, which names the broadcast's `IndexError`. torch's cells of the two rows of lists were measured for [#129](https://github.com/sofeikov/shaperules/issues/129), and `tests/test_torch.py` holds torch's answers to calls of each, which the grid does not ask. The row of a key's limits was measured on torch and JAX for [#147](https://github.com/sofeikov/shaperules/issues/147), with a key of 64 bools and one of 129 items; `tests/test_torch.py` and `tests/test_jax.py` hold that neither profile limits a key, and the grid asks no such call.

### JAX's bugs

A library's bug gets no decision. The facade answers `Unknown` for the calls a bug breaks, in place of the rule's answer (`shaperules._dialect.JAX_BUGS`), so that `index`, `moveaxis`, `pad` and `repeat` can answer for JAX everywhere else. These are the four bugs in shapes; the two in element types, `isfinite` and `isinf` of a Python int outside the mode's default integer and `power` with an integer 0-d exponent, are under [Element types](#element-types) above. Each guard (`_dialect.Bug`) is asked after the rule, with the call bound once to the rule's signature and the rule's answer: a call the rule raises for raises under every library, and a guard reads what the rule refuses from the answer rather than asking it again. torch's profile has no such guard (`TORCH_BUGS` is empty):

- **A boolean scalar beside `None`.** `a(2,)[None, False]` is `(1, 0, 1)` in JAX, where NumPy gives `(1, 0, 2)`: the boolean's axis of size 0 or 1 takes the place of the array's own first axis. On an array with no axes `a()[None, True]` raises `ValueError`, where NumPy gives `(1, 1)`, and with two `None` the axes come out in another order: `a(2, 3)[None, None, False]` is `(1, 1, 0, 3, 1)`, not `(1, 1, 0, 2, 3)`.

Any key with a boolean scalar and `None` is `Unknown` under JAX: JAX makes each boolean scalar an axis at its place in the key, counting `None` as a place, and `None` makes those places and the array's axes differ. Without `None` the boolean scalars are answered, by the decision on where the advanced indices go above. Beside integers and index arrays a boolean scalar is answered: JAX takes `a(0,)[0, False]`, giving `(0,)`, where NumPy refuses the integer out of range, since with `False` the result holds no element and JAX's integers there are positions like the arrays', as the decisions above say.

- **A statistic of nothing in `pad`.** In a mode that reads a statistic of the axis (`maximum`, `minimum`, `mean`, `median`, `linear_ramp`), JAX computes it even where the width is 0: `pad` of `(0, 2)` by `((0, 0), (1, 1))` in mode `"maximum"` raises `ValueError`, where NumPy gives `(0, 4)`, and in mode `"mean"` JAX pads an empty axis, `(2, 0)` to `(2, 2)`, where NumPy refuses to extend it. `pad` in those modes is `Unknown` under JAX for any shape that may hold no element.
- **A negative count among several in `repeat`.** JAX checks only their total: `repeat` of `(2,)` by `array([3, -1])` gives `(2,)`, where NumPy refuses the negative count. JAX refuses a Python list of counts as such; the rules read a list as the counts, for every library, as the comparison's adapters pass an array. `repeat` by several counts with a negative one, in a list, a tuple or an array, is `Unknown` under JAX.
- **A destination named twice in `moveaxis`.** JAX never looks for it: `moveaxis` of `(1, 2)` from `(0, 1)` to `(0, 0)` gives `(2, 1)`, and of `(2, 3, 4)` from `(0, 1)` to `(1, 1)` gives `(4, 3, 2)`, where NumPy refuses the axis named twice. `moveaxis` with a destination that names an axis twice, or may where the rank is not known, is `Unknown` under JAX.

### MLX

MLX's profile (`shaperules._libraries.mlx.MLX`, part of [#244](https://github.com/sofeikov/shaperules/issues/244)) holds these places on the grid where MLX differs from NumPy, each with its count and smallest call in [Shapes, by rule](#shapes-by-rule), and the decision of the records that answers for it. A decision MLX needed and no other library did is a field of the records with NumPy's value in the other profiles, never a test of which library it is:

- **No boolean index.** A mask or a boolean scalar anywhere in a key is refused, `ValueError`, before the rest of the key is read: `a()[True]` (992). `Indexing.booleans`, the refusal, `index-boolean`.
- **An integer or index array alone is a take.** As the whole key it is not checked, unless the axis is empty: `a(1,)[2]` is `()` (367), and the values of such a result are undefined. In a tuple MLX checks an integer as NumPy does, and an int or a 0-d array beside an index array is gathered like the arrays' positions, unchecked. `Indexing.lone_key_taken` and `IntRole.GATHERED`. A gather from an empty axis is refused unless the slice it gathers holds no element, and MLX reads some slices of the key before the gather and others after, `a(2, 0)[:0, array([0, 0])]` is `(0, 2)` and `a(2, 0, 3)[:, array([0, 0]), :0]` refused, so such a key answers `Unknown` (`empty_axis_positions` is `Decision.DEPENDS`).
- **A slice of step 0** has no answer that holds on every CPU ([#249](https://github.com/sofeikov/shaperules/issues/249)). MLX computes the slice's length by an integer division by the step: on Apple silicon that gives 0, and `a(3,)[::0]` is `(0,)`, while on x86-64 Linux the division traps and the process ends with SIGFPE. The adapter never asks MLX such a key, and the rules answer `Unknown` for a step that is or may be 0 (`Indexing.zero_step_unknown`).
- **A negative integer of a tuple is brought into range twice** ([#249](https://github.com/sofeikov/shaperules/issues/249)). With no index array in the key, MLX makes an integer `i` of an axis of size `n` the slice `i + n : i + n + 1`, and the slice adds `n` again to a bound still negative, so `i` with `-2n <= i <= -n - 2` is taken as `i + 2n`: `a(2, 3)[-4,]` is `(3,)` and `a(3, 2)[-5,]` is `(2,)`, where NumPy refuses, while `-n - 1` gives an empty slice and is refused. `Indexing.negative_doubled`; an axis whose size may fall in that stretch is `Unknown`. The grid asks no such key: the swapped property tests found it.
- **`squeeze` brings every axis into range first**: `squeeze` of `(0, 0, 1, 0)` by `(2, 2, 4)` raises `IndexError` for axis 4, where NumPy raises `ValueError` for axis 2 named twice (`Axes.squeeze_repeated_axis`).
- **A 0-d array with an axis** is refused, `IndexError`, by every reduction, `cumsum`, `squeeze`, `repeat` and `diff` where NumPy takes axis 0 or -1: `sum(a(), axis=0)`, `repeat(a(), 0, axis=0)` (172). `Axes.zero_d` and `Functions.repeat_scalar_axis`; `diff` checks the axis even with `n=0`, `diff(a(), n=0, axis=0)`, `Functions.diff_axis_first`.
- **An empty array.** `median` refuses an empty axis (634), and `argmax` and `argmin` any empty array, over an axis that is not empty too: `argmax(a(2, 0), axis=0)` is refused where NumPy gives `(0,)`, `Empty.REFUSE_ANY_EMPTY`. `pad` in mode `"edge"` extends an empty axis, `(0,)` padded by 1 is `(2,)` where NumPy refuses (135), and a 0-d array takes a negative width (2), `Functions.pad_negative`. `tile` and `repeat` refuse a negative count on an empty array too, `tile(a(0,), -1)` (42).
- **`clip` with neither bound** is refused, `ValueError`: `clip(a(), None, None)` (85), `Functions.clip_needs_a_bound`.
- **One axis in `moveaxis` and one count in `repeat`**: a sequence is refused, `TypeError` (`Axes.moveaxis_one_axis`, `Functions.repeat_one_count`). `pad` takes modes `"constant"` and `"edge"` only (`Functions.pad_modes`), and widths in pairs; another mode answers `Unknown`. `tile` takes one int as its count, `reshape` and `broadcast_to` take no int as a shape (`Functions.int_as_shape`), and `broadcast_shapes` takes neither no shape nor an int, `ValueError` and `RuntimeError` (`Functions.broadcast_needs_shapes`).
- **`tensordot`'s `axes`**: any integer is a count, a NumPy integer read as it is, a negative count is refused, `ValueError`, and a pair must be of two sequences, `(1, 0)` refused, `TypeError` (`AxesSpelling.ANY_INTEGERS_TWO_SEQUENCES`, `Products.negative_count_refused`).
- **No counterpart** for `dot`, `hstack`, `vstack`, `dstack`, `column_stack`, `average`, `ptp`, `percentile`, `quantile`, the reductions that skip NaNs, and 21 ufuncs, among them `cbrt`, `copysign`, `exp2`, `fmod`, `hypot` and `signbit`; `diff` has no `prepend` or `append`. `amax` and `amin` are `mx.max` and `mx.min`, `deg2rad` and `rad2deg` `mx.radians` and `mx.degrees`, and `mx.divmod` returns a list, taken as a tuple. The reductions MLX has not answer `Unknown`.

Four are MLX's bugs, which answer `Unknown` (`shaperules._dialect.MLX_BUGS`), each guard keeping calls of the grid:

- **`vecdot` of operands of different ranks.** With the ranks equal MLX answers as NumPy in every cell. With them different it does not move the axis to the end of each operand: it brings a negative axis into range by the larger rank and requires it in range of both, compares the two sizes at that position counted from the front of each operand, then broadcasts the operands as they are and sums over the axis. So `vecdot(a(0,), a(0, 0), axis=-1)` is refused, `ValueError`, where NumPy gives `(0,)` (660 cells, every negative axis of the grid with the ranks different and 180 with axis 0), and `vecdot(a(0,), a(0, 1), axis=0)` is `(0,)` where NumPy gives `(1,)` (90).
- **`concatenate` of one operand** gives it back as it is, the axis unchecked: `concatenate([a()], axis=0)` is `()` and `concatenate([a(2,)], axis=3)` is `(2,)` (177).
- **`pad` in mode `"edge"` of an axis that may hold no element**, padded on one side only.
- **`median` over no axes**, `axis=()`, of an array with axes is refused, where every other reduction takes it as no axes.

MLX holds every rule its property tests pass for, the element-type rules and the plain helpers (`_dialect.MLX_HELD`). It does not hold `partition` and `argpartition`, since its `kth` must be one integer and is checked against the axis even of an empty array, nor the rules torch and JAX leave out (`_dialect.MLX_NOT_HELD`).

In element types, of 73,338 cells compared, 22,299 differ, by the tables of [The comparison](#the-comparison):

- **The defaults are 32-bit and there is no `complex128`.** A Python int alone is `int32`, `int64` past it, and a Python float `float32`; where NumPy gives `float64` from an int beside a float or a `uint64` beside a signed int, MLX gives `float32`, and `complex64` where NumPy gives `complex128`. `mean` of an int is `float32`, `count_nonzero` is `int32`, and `argmax` and `argmin` are `uint32`.
- **`float16` is not widened by an int**: `add(int32, float16)` is `float16` where NumPy gives `float64`, and `add(int16, float16)` `float16` where it gives `float32`. The other way, a function to floats of `bool`, `int8` or `uint8` is `float32` where NumPy gives `float16`: `acos(int8)`.
- **Most products take floats only**: `matmul`, `inner` and `tensordot` of two integer or boolean arrays are refused, `ValueError`; `outer` and `vecdot` take them.
- **A Python int must fit the array's type**, in a comparison too: `equal(int8, 300)` is refused where NumPy gives `bool`, and an int past `int64` is refused everywhere, `RuntimeError`; `-1` is taken beside a `uint64` and refused beside a `uint8`.
- **`result_type` takes arrays and types only**, refusing a Python number, `ValueError`, and the bitwise and shift operators refuse a Python int on the left, `1 & a`, `TypeError`.
- **Complex where NumPy has no loop**: `floor_divide`, `deg2rad` and others of `complex64` give `complex64` where NumPy refuses, and `can_cast` calls 15 casts safe that NumPy does not, `int32` to `float32` among them.

### array-api-strict

array-api-strict's profile (`shaperules._libraries.array_api_strict.ARRAY_API_STRICT`, [#243](https://github.com/sofeikov/shaperules/issues/243)) answers for the Array API standard and nothing more, at the standard's version 2025.12, array-api-strict 2.6.1's default. It runs NumPy underneath, so wherever it makes no choice of its own the value is NumPy's, the choices that depend on NumPy's version among them, and the classes it raises are mostly NumPy's, `AxisError` too. These are the places on the grid where it differs from NumPy, each with its count and smallest call in [Shapes, by rule](#shapes-by-rule), and the decision of the records that answers for it, each NumPy's value in the other profiles:

- **The keys the Array API leaves out** (2,119 calls, `a()[True]`). array-api-strict reads a key before NumPy does and refuses, `IndexError`, in this order: a Python bool, or a list, a tuple or a range, anywhere in the key (`Indexing.bool_items`, `sequence_items`); a key with no `...` and no mask that names fewer axes than the array has, `a(2, 3)[0]` (`every_axis`); an index array, one of no axes too, beside a slice, a `...` or a mask, `a(2, 3, 4)[0, :, array([0, 1])]` (`arrays_beside_integers`); and, pairing the items but `None` and `...` with the axes in turn, those of the `...` left out, a slice whose start or stop is outside `-n` to `n` of its axis, `a(3,)[:5]`, and a mask in a key of more than one item, `x[mask, ...]` (`slice_bounds`, `mask_alone`). An item past the last axis is not paired, and a key of several `...` goes to NumPy's own checks. A bool array with no axes is a mask. Where a size that is a name may pass a slice's bound, or a run leaves how many axes a key must name open, the answer is `Unknown`, likely NumPy's.
- **`vecdot`** takes a negative axis only, `vecdot(a(0,), a(0,), axis=0)` refused (924), and pads the shorter operand with 1s in front before it reads the axis, so it answers where NumPy refuses an operand with no axes or one too short for the axis, `vecdot(a(), a(1,), axis=-1)` (42): the two padded sizes at the axis must be equal, and the rest broadcast; two operands with no axes are refused, `IndexError` (`Products.vecdot_pads`).
- **`outer`** takes two operands of one axis each (7,209, `outer(a(), a())`), as torch's does (`Products.outer_vectors_only`).
- **`squeeze`** needs its axes named: `axis=None` is refused, `ValueError` (85) (`Axes.squeeze_needs_an_axis`).
- **`zeros_like`** takes no `shape=` (425, no counterpart): `like` with a shape answers `Unknown` (`Functions.like_shape`).
- **No counterpart** for `dot`, `inner`, `swapaxes`, `pad`, `hstack`, `vstack`, `dstack`, `column_stack`, `partition`, `argpartition`, `argwhere` and `flatnonzero`, which `_dialect.ARRAY_API_STRICT_NOT_HELD` names, nor for `amax`, `amin`, `median`, `average`, `ptp`, `percentile`, `quantile` and the reductions that skip NaNs, which answer `Unknown`. A function the standard does not have answers `Unknown` rather than a refusal of its own kind, as under every library: a refusal says the call raises for its shapes or types, and there is no such call.

It holds every rule its property tests pass for, the element-type rules and the plain helpers (`_dialect.ARRAY_API_STRICT_HELD`), 42 of the 59, and has no bug guard: `_dialect.ARRAY_API_STRICT_BUGS` is empty. Its flags are read at their defaults, boolean indexing and data-dependent shapes on.

In element types, of the cells both have, array-api-strict refuses where NumPy answers in 35,017, answers where NumPy refuses in 420, and gives another type in 44, by the tables of [The comparison](#the-comparison):

- **No `float16`**, 13 types in all, and **promotion within a kind only**: an integer with a float, and a signed integer with `uint64`, are refused, `TypeError`, and `can_cast` follows the same lattice, `int32` to `float64` not safe.
- **The functions take their kinds**: a function to floats takes floats only, `true_divide` of two `int32` arrays and `mean` of an `int8` one refused, an arithmetic function takes no `bool`, and the products take numbers only. Where it answers it agrees with NumPy, but for `round`, which stands for `rint` and keeps an integer type where `rint` gives a float.
- **Python numbers**: one beside an array takes the array's type, a Python int one that fits it, `add(int8, 1000)` refused, `OverflowError`, and a Python float or complex an array of floats only; two are refused, `TypeError`, `no-loop`, since a ufunc takes at most one. `result_type` needs an array or a type among its operands, `numbers-alone`, `ValueError` (`Library.numbers_alone_promoted`). A shift by a negative count, a Python int or an array that holds one, is refused, `ValueError`, before anything else is read. The products take no Python number, a Python bool neither (`Library.bool_refused_with_numbers`).
- **A 0-d operand** changes 1,008 of 2,340 product cells, where NumPy's changes 1,176 of 4,032: `matmul` refuses one, and `vecdot` takes one beside an array whose axis has one element. An operator differs from its function in 75 of 1,482 cells with a Python number and 72 of 3,263 with arrays alone.

## The swapped property tests

The grid is small. The property tests of `test_shape_rules.py`, `test_runs.py` and `test_advanced_indexing.py` reach larger shapes, runs of axes and keys the grid does not have, so they can also be run with another library as the oracle:

```sh
SHAPERULES_ORACLE=torch SHAPERULES_RECORD=records python -m pytest tests/test_shape_rules.py tests/test_runs.py tests/test_advanced_indexing.py
python tools/compare_libraries.py --records records
```

Every call these tests make goes through `xp` and `empty` in `tests/oracle.py`, and with `SHAPERULES_ORACLE` set, `call` makes it on NumPy and on the library. With `SHAPERULES_RECORD` it returns NumPy's answer, so the test carries on, and records both, keyed by the pytest node id, one file per xdist worker. The tests keep their own element types (`float64`, `int8`), and a refusal whose message is about the element type is recorded as such, apart from the shapes. Without `SHAPERULES_RECORD` the test holds the rules against the library and fails where they differ: where one answers and the other refuses, in a shape, or in the class of a refusal, which must be the class the rule names or one derived from it, matched by name so that a class of the library's own, as JAX's `MLIRError`, counts. For a library without a profile, of which there is none now that array-api-strict has one, the rules are NumPy's and so are the classes they name, so such a run fails at each test where the library raises another class; it shows where the library differs, and the records show it better. A weekly CI job runs them with `SHAPERULES_RECORD` for torch, both JAX modes, MLX and array-api-strict, JAX's calls run rather than traced ([below](#jaxs-calls-are-traced)), and keeps the report; recording, a test is held to NumPy's own answer, so the library's classes never fail it.

Hypothesis's draws change with any edit to a test, so this run is for exploring and feeds this page's prose, never `--check`.

For a library with a profile, JAX in either mode, torch, MLX or array-api-strict, the tests without `SHAPERULES_RECORD` ask the rules answering for it rather than NumPy's: its profile, its bugs kept out, and the rules it holds (`shaperules._dialect.MEASURED`). A test that asks a rule the library does not hold is skipped, and a test that checks answers written out for NumPy is skipped too. A refusal must be of the class the library's map names (`Library.raises`), and an answer for known sizes may be `Unknown` only where a bug guard of the library gives it, a reason that begins with the library's name, or where the library's own decisions leave it so (`UNKNOWN_BY_DESIGN` in `tests/oracle.py`: torch's several `...`, its reductions that differ, and its `broadcast_to` of a negative size beside a 0). torch's arrays there are of `float32`, and a call torch has no counterpart for is skipped. JAX holds three kinds of rule: every rule these tests pass for in both modes; the element-type rules, whose tables CI asks of JAX again; and the plain helpers every profile holds (`normalize_axis`, `repairs`, `ufunc_names` and the others), which cannot answer `Unknown`. Six rules are not held. `partition` and `argpartition` are left out since JAX's `kth` must be one integer and its `axis` not `None`, and `broadcast_pair`, `match_pair`, `function_shape` and `slice_length` since no property test checks them against JAX; a test that asks `slice_length`, `test_a_slice_bound_that_is_a_size`, is skipped under JAX. torch holds the same kinds of rule, and not `partition`, `argpartition`, `flatnonzero` or `nonzero`, which it does not have as NumPy does, nor the four rules no property test checks. With `SHAPERULES_ORACLE=mlx` MLX's arrays are of `float32` too, since its `matmul` takes floats only, its calls are built and never evaluated, the tests of masks are skipped, a key with a slice of step 0 is never asked of it, since MLX's slice divides by the step as an integer, which ends the process with SIGFPE on x86-64 Linux, where CI runs ([#249](https://github.com/sofeikov/shaperules/issues/249)), and `UNKNOWN_BY_DESIGN` holds its reductions and arg reductions that differ, the `pad` modes it has not, and positions on an empty axis that its gather reads before some slices and not others. With `SHAPERULES_ORACLE=array-api-strict` its arrays are of `float32`, since its `mean`, `std` and `var` take floats only, a NumPy bool in a key is a bool array with no axes, as NumPy reads it, the tests of keys written out for NumPy are skipped (`takes_numpy_keys`), and `UNKNOWN_BY_DESIGN` holds `zeros_like`'s `shape=`. Three CI jobs, `JAX (property tests, jax32)`, `JAX (property tests, jax64)` and `torch (property tests)`, run them, each on a runner of its own, and for MLX and array-api-strict a step each of the light job, `MLX and array-api-strict (profiles, property tests, by-value tests)`, which also checks each library's profile and runs its by-value tests, and array-api-strict's tables and element-type exceptions, since each takes seconds there, less than a runner's install; all run with fewer examples than the suite against NumPy. They run on a pull request that touches a file they read, the package among them, and on main for a state of those files not passed there before:

```sh
SHAPERULES_ORACLE=jax32 SHAPERULES_EXAMPLES=100 SHAPERULES_RUN_EXAMPLES=30 python -m pytest -n auto tests/test_shape_rules.py tests/test_runs.py tests/test_advanced_indexing.py
```

To find which rules a library can hold, `SHAPERULES_HELD=all` holds every one, and `SHAPERULES_ASKED=<directory>` writes there the rules each test asked: the rules to hold are those asked only by tests that pass.

### JAX's calls are traced

With JAX as the oracle the calls of these three files are traced, not run. Called eagerly, JAX compiles each call for its shapes, Hypothesis draws new shapes all the time, and each compiled program is run once: compiling was most of what the three files took under JAX, about 1,000 CPU-seconds for the 64-bit mode against about 170 traced, over four workers on the machine that measured both. `empty` and `xp.zeros` give the adapter a shape and an element type with no array behind them (`_Jax.operand` in `tools/libraries.py`), and `_Jax.made` traces the call with `jax.jit(...).trace(...)`: each operand by its shape and element type, and every other argument as it is, so that an axis or a count stays the Python number it is, and the arrays of an index key, made before tracing, keep their values, which a mask is read by. The answer is the shape of what the traced call returns, or the exception tracing raises. A call that needs an operand's values while tracing is made eagerly, on arrays of zeros, as `repeat` by a list of counts is, and so is one whose traced shape has a negative size, which tracing lets through and compiling refuses: `tile` by a negative count. The other libraries' calls are made as before.

`SHAPERULES_ORACLE_EAGER=1` runs every call instead, and the tests must pass either way. When the oracle was changed, each call of a run of the three files was made both ways in one process, in each mode with the examples CI draws: 224,099 calls a mode, every one with the same shapes and element types returned or the same class raised with the same message, 1,393 of them made eagerly, all of `repeat` and `tile`. What tracing cannot see is a refusal JAX makes only when it lowers or compiles a call. The one known is `tile` by a negative count, which the adapter makes eagerly; another would pass unseen. So both paths are held. The two JAX jobs of a pull request hold the rules against the traced answers, and two jobs of the weekly workflow, `JAX (property tests, eager, jax32)` and `JAX (property tests, eager, jax64)`, run the same command with `SHAPERULES_ORACLE_EAGER=1` and hold them against the eager ones: a call the two paths answer differently fails one of the two.

`tests/test_by_value.py` does not go through `made`: its calls are run eagerly under either setting, as they were. Two of JAX's bugs are differences between a call run and the same call traced ([Element types](#element-types)), and that file holds the rules against JAX run. Those calls are most of what a JAX mode takes, about 1,000 CPU-seconds on the same machine before the settings below, and nearly all of it is XLA compiling a program for each new call: about 10 ms a program, and 50 to 150 ms for a `float8` type. A Python int exponent of `power` is compiled into its program (`lax.integer_pow`), so each value is a program of its own, and `power` of an int was the two longest tests, about 140 seconds each, the function's and the operator's. CI runs `tests/test_by_value.py` in its own `by-value` jobs, gated by `plan` on the dtype, dialect, gate and library modules alone so changes to shape rules do not re-run it; `power` with an int is split by operand type, each ufunc's function and operator tests share an `xdist_group` under `--dist loadgroup` so operators hit the worker's in-process JAX cache (0.02 to 0.08 ms), workers share a per-run compilation cache (`JAX_COMPILATION_CACHE_DIR`, `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0`) at XLA optimization level 0 (`XLA_FLAGS=--xla_backend_optimization_level=0`), and each JAX mode runs in two group-preserving shards (`SHAPERULES_SHARD`). Every call stays eager.

## What is not measured

- Element types below a byte (`int4`, `float4_e2m1fn` and the others), quantized types, torch's `bcomplex32`, which it creates but cannot fill, and JAX's `complex32`, which it names but cannot create.
- A default float other than `float32`.
- Ufunc methods other than `reduce`, `accumulate` and `reduceat`, and the `out=`, `where=`, `dtype=` and `casting=` arguments.
- Shapes larger than the grid's, and runs of axes, except by the swapped property tests.
- Python ints by value other than at the probes, and Python numbers other than `1`, `1.0` and `1j` elsewhere, in the comparison. The rules answer by value under each library from its generated tables ([Python ints by value: design](int-values-design.md)), which hold Python floats and complex numbers at probes of their own too, and `tests/test_by_value.py` holds the answers between the probes against the library.
- The values of a result. torch compares an array with a wrapped int: `torch.tensor([-24], dtype=torch.int8) == 1000` is `True`, since 1000 wraps to -24 in `int8`. That is a wrong value, not a wrong type, and nothing shaperules answers depends on it.
- `can_cast` in JAX's 32-bit mode of a type it makes as another, such as `int64`: its arrays are `int32`, but its `can_cast` reads the name as given, so `can_cast("int64", "int32", "safe")` is False. The rules answer `Unknown` there.
- Devices, gradients, in-place calls, `Tensor.view` and layouts. MLX is measured on its CPU device, the one CI's runners have and the one with `float64`.
- Versions other than the pinned ones, except weekly.

## Against the design's measurement

Part 1 of the design came from a prototype that drew shapes with Hypothesis. The grid confirms most of it. These are the places where it does not, or where it adds to it. Part 1 has since been corrected to match; the quotes below are what it said before.

- **`average` over an empty axis.** Part 1 said JAX gives a shape where NumPy raises. NumPy raises only where the result is empty, `ZeroDivisionError` for `average(a(3, 0), axis=0)`, and JAX answers there, 442 calls of the grid. Over an empty axis with a result that is not empty NumPy answers too, `(3,)` for `average(a(0, 3), axis=0)`, with a `RuntimeWarning`, and JAX agrees.
- **Negative counts in JAX.** Part 1 said `tile` and `repeat` raise at negative counts where NumPy accepts them. NumPy accepts them only on an empty array or axis, `tile(a(0,), -1)` is `(0,)`, and refuses `tile(a(2,), -1)` as JAX does. JAX's `tile` refuses only when it compiles, since tracing lets a negative count through. `repeat` on a 0-d array takes an out-of-range axis, as Part 1 says.
- **`repeat` with a list of counts in JAX.** `jnp.repeat` refuses a Python list as such, not the counts in it: an array of the same counts is taken. The adapter passes an array, as it does for torch and array-api-strict, so the comparison is of the counts.
- **JAX's keys.** An out-of-range index array on an empty axis is refused where the result holds an element, as an out-of-range integer is, not clamped. Beside `x[None, False]`, which Part 1 has, JAX refuses `None` with `True` on a 0-d array, `a()[None, True]`, where NumPy gives `(1, 1)`.
- **torch's exceptions for an axis out of range.** Part 1 said `RuntimeError` in `concatenate`. On the grid it is `IndexError` there, as in `sum`; `sum` raises `RuntimeError` only for a 0-d tensor, and `moveaxis` raises `IndexError` and `RuntimeError`.
- **`x[None, False]` in torch**, not measured in Part 1, is `(1, 0, 2)`, as NumPy.
- **A mask that does not match.** torch refuses every one, as Part 1 says. NumPy and JAX take an empty mask on any axis, so `a(2, 3)[mask(0,)]` is the call where torch differs.
- **The order `stack` checks in.** JAX checks the axis first, as Part 1 says, but raises NumPy's class, `ValueError`, so only the message shows it; the grid, which keeps classes, cannot.
- **array-api-strict**, which Part 1 measured only for element types, refuses an int beside index arrays, `x[None, False]`, several kinds of key NumPy takes, a `vecdot` axis that is not negative, and `outer` of anything but two 1-D arrays.

The element-type counts are not comparable with Part 1's table, since each library is now asked over its own types and the comparison asks `result_type`, `can_cast`, the operators and the ints by value as well. Over the five tables Part 1 counted, unary, binary, reductions, methods and products, torch has 15,266 cells and 7,518 differ, against Part 1's 15,510 and 7,621: the products are now asked on 1-D operands, which torch's `dot` needs. The three differences the issue expected are confirmed: torch divides two int tensors into `float32`, torch refuses every negative step, and 32-bit JAX narrows its operands as well as its results. Part 1's findings for 64-bit JAX hold as well: an int with a float gives the float's type, `int16` and `float16` giving `float16`; 8 to 32-bit ints go to `float32`; `cumsum` keeps the width; `arctan2` accepts complex. One is new: JAX's `reduce` of a small int widens it to the default int while `accumulate` keeps it, so the methods table differs in most of its int cells.

## The comparison

<!-- Generated by tools/compare_libraries.py --render from tools/comparison.json: do not edit below. -->

### Versions

| Library | Version | Element types |
|---|---|---|
| NumPy | 2.5.5 | 14 |
| torch | 2.15.0 | 21: adds `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` |
| JAX, 32-bit | 0.12.1 | 23: adds `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu`; asked for `complex128` it makes `complex64`, `float64` it makes `float32`, `int64` it makes `int32`, `uint64` it makes `uint32` |
| JAX, 64-bit | 0.12.1 | 23: adds `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` |
| array-api-strict | 2.6.1 (standard 2025.12) | 13: has no `float16` |
| MLX | 0.32.5 | 14: adds `bfloat16`; has no `complex128` |

Made with Python 3.12 and NumPy 2.5.5.

### The calls

The call that stands for each NumPy call in each library. A note says how NumPy's arguments are translated. `none` is no counterpart.

| NumPy | torch | JAX, 32-bit | JAX, 64-bit | array-api-strict | MLX |
|---|---|---|---|---|---|
| `np.absolute` | `torch.absolute` | `jnp.absolute` | `jnp.absolute` | `xp.abs` | `mx.abs` |
| `np.all` | `torch.all` (dim=axis, keepdim=keepdims) | `jnp.all` | `jnp.all` | `xp.all` | `mx.all` |
| `np.amax` | `torch.amax` (dim=axis, keepdim=keepdims) | `jnp.amax` | `jnp.amax` | none | `mx.max` |
| `np.amin` | `torch.amin` (dim=axis, keepdim=keepdims) | `jnp.amin` | `jnp.amin` | none | `mx.min` |
| `np.any` | `torch.any` (dim=axis, keepdim=keepdims) | `jnp.any` | `jnp.any` | `xp.any` | `mx.any` |
| `np.arccos` | `torch.arccos` | `jnp.arccos` | `jnp.arccos` | `xp.acos` | `mx.arccos` |
| `np.arccosh` | `torch.arccosh` | `jnp.arccosh` | `jnp.arccosh` | `xp.acosh` | `mx.arccosh` |
| `np.arcsin` | `torch.arcsin` | `jnp.arcsin` | `jnp.arcsin` | `xp.asin` | `mx.arcsin` |
| `np.arcsinh` | `torch.arcsinh` | `jnp.arcsinh` | `jnp.arcsinh` | `xp.asinh` | `mx.arcsinh` |
| `np.arctan` | `torch.arctan` | `jnp.arctan` | `jnp.arctan` | `xp.atan` | `mx.arctan` |
| `np.arctan2` | `torch.arctan2` | `jnp.arctan2` | `jnp.arctan2` | `xp.atan2` | `mx.arctan2` |
| `np.arctanh` | `torch.arctanh` | `jnp.arctanh` | `jnp.arctanh` | `xp.atanh` | `mx.arctanh` |
| `np.argmax` | `torch.argmax` (dim=axis, keepdim=keepdims) | `jnp.argmax` | `jnp.argmax` | `xp.argmax` | `mx.argmax` |
| `np.argmin` | `torch.argmin` (dim=axis, keepdim=keepdims) | `jnp.argmin` | `jnp.argmin` | `xp.argmin` | `mx.argmin` |
| `np.average` | none | `jnp.average` | `jnp.average` | none | none |
| `np.bitwise_count` | none | `jnp.bitwise_count` | `jnp.bitwise_count` | none | none |
| `np.bitwise_invert` | `torch.bitwise_not` | `jnp.bitwise_invert` | `jnp.bitwise_invert` | `xp.bitwise_invert` | `mx.bitwise_invert` |
| `np.bitwise_not` | `torch.bitwise_not` | `jnp.bitwise_not` | `jnp.bitwise_not` | `xp.bitwise_invert` | `mx.bitwise_invert` |
| `np.broadcast_arrays` | `torch.broadcast_tensors` | `jnp.broadcast_arrays` | `jnp.broadcast_arrays` | `xp.broadcast_arrays` | `mx.broadcast_arrays` |
| `np.broadcast_shapes` | `torch.broadcast_shapes` | `jnp.broadcast_shapes` | `jnp.broadcast_shapes` | `xp.broadcast_shapes` | `mx.broadcast_shapes` |
| `np.broadcast_to` | `torch.broadcast_to` | `jnp.broadcast_to` | `jnp.broadcast_to` | `xp.broadcast_to` | `mx.broadcast_to` |
| `np.can_cast` | `torch.can_cast` | `jnp.can_cast` | `jnp.can_cast` | `xp.can_cast` | `mx.can_cast` |
| `np.cbrt` | none | `jnp.cbrt` | `jnp.cbrt` | none | none |
| `np.clip` | `torch.clamp` | `jnp.clip` | `jnp.clip` | `xp.clip` | `mx.clip` |
| `np.column_stack` | `torch.column_stack` | `jnp.column_stack` | `jnp.column_stack` | none | none |
| `np.concatenate` | `torch.cat` (dim=axis; no dim=None) | `jnp.concatenate` | `jnp.concatenate` | `xp.concat` | `mx.concatenate` |
| `np.conjugate` | `torch.conj` | `jnp.conjugate` | `jnp.conjugate` | `xp.conj` | `mx.conjugate` |
| `np.copysign` | `torch.copysign` | `jnp.copysign` | `jnp.copysign` | `xp.copysign` | none |
| `np.count_nonzero` | `torch.count_nonzero` (dim=axis; no keepdim) | `jnp.count_nonzero` | `jnp.count_nonzero` | `xp.count_nonzero` | `mx.count_nonzero` |
| `np.cumprod` | `torch.cumprod` (dim=axis; axis=None: of a.flatten(), dim=0) | `jnp.cumprod` | `jnp.cumprod` | `xp.cumulative_prod` | `mx.cumprod` |
| `np.cumsum` | `torch.cumsum` (dim=axis; axis=None: of a.flatten(), dim=0) | `jnp.cumsum` | `jnp.cumsum` | `xp.cumulative_sum` (axis=None: of the array reshaped to (-1,), axis=0) | `mx.cumsum` |
| `np.deg2rad` | `torch.deg2rad` | `jnp.deg2rad` | `jnp.deg2rad` | none | `mx.radians` |
| `np.degrees` | none | `jnp.degrees` | `jnp.degrees` | none | `mx.degrees` |
| `np.diff` | `torch.diff` (dim=axis) | `jnp.diff` | `jnp.diff` | `xp.diff` | `mx.diff` (no prepend or append) |
| `np.divmod` | none | `jnp.divmod` | `jnp.divmod` | none | `mx.divmod` (the list it returns as a tuple) |
| `np.dot` | `torch.dot` | `jnp.dot` | `jnp.dot` | none | none |
| `np.dstack` | `torch.dstack` | `jnp.dstack` | `jnp.dstack` | none | none |
| `np.equal` | `torch.eq` | `jnp.equal` | `jnp.equal` | `xp.equal` | `mx.equal` |
| `np.exp2` | `torch.exp2` | `jnp.exp2` | `jnp.exp2` | none | none |
| `np.expand_dims` | `torch.unsqueeze` (dim=axis) | `jnp.expand_dims` | `jnp.expand_dims` | `xp.expand_dims` | `mx.expand_dims` |
| `np.fabs` | none | `jnp.fabs` | `jnp.fabs` | none | none |
| `np.float_power` | `torch.float_power` | `jnp.float_power` | `jnp.float_power` | none | none |
| `np.fmax` | `torch.fmax` | `jnp.fmax` | `jnp.fmax` | none | none |
| `np.fmin` | `torch.fmin` | `jnp.fmin` | `jnp.fmin` | none | none |
| `np.fmod` | `torch.fmod` | `jnp.fmod` | `jnp.fmod` | none | none |
| `np.frexp` | `torch.frexp` | `jnp.frexp` | `jnp.frexp` | none | none |
| `np.gcd` | `torch.gcd` | `jnp.gcd` | `jnp.gcd` | none | none |
| `np.heaviside` | `torch.heaviside` | `jnp.heaviside` | `jnp.heaviside` | none | none |
| `np.hstack` | `torch.hstack` | `jnp.hstack` | `jnp.hstack` | none | none |
| `np.hypot` | `torch.hypot` | `jnp.hypot` | `jnp.hypot` | `xp.hypot` | none |
| `a[key]` | `a[key]` (index arrays as tensors) | `a[key]` (index arrays as JAX arrays) | `a[key]` (index arrays as JAX arrays) | `a[key]` (index arrays as arrays) | `a[key]` (index arrays as arrays) |
| `np.inner` | `torch.inner` | `jnp.inner` | `jnp.inner` | none | `mx.inner` |
| `np.invert` | `torch.bitwise_not` | `jnp.invert` | `jnp.invert` | `xp.bitwise_invert` | `mx.bitwise_invert` |
| `np.isnat` | none | none | none | none | none |
| `np.lcm` | `torch.lcm` | `jnp.lcm` | `jnp.lcm` | none | none |
| `np.ldexp` | `torch.ldexp` | `jnp.ldexp` | `jnp.ldexp` | none | none |
| `np.left_shift` | `torch.bitwise_left_shift` | `jnp.left_shift` | `jnp.left_shift` | `xp.bitwise_left_shift` | `mx.left_shift` |
| `np.logaddexp2` | `torch.logaddexp2` | `jnp.logaddexp2` | `jnp.logaddexp2` | none | none |
| `np.matmul` | `torch.matmul` | `jnp.matmul` | `jnp.matmul` | `xp.matmul` | `mx.matmul` |
| `np.max` | `torch.max` (dim=axis, keepdim=keepdims; .values); `torch.amax` (dim=axis, keepdim=keepdims) | `jnp.max` | `jnp.max` | `xp.max` | `mx.max` |
| `np.mean` | `torch.mean` (dim=axis, keepdim=keepdims) | `jnp.mean` | `jnp.mean` | `xp.mean` | `mx.mean` |
| `np.median` | `torch.median` (dim=axis, keepdim=keepdims; .values) | `jnp.median` | `jnp.median` | none | `mx.median` |
| `np.min` | `torch.min` (dim=axis, keepdim=keepdims; .values); `torch.amin` (dim=axis, keepdim=keepdims) | `jnp.min` | `jnp.min` | `xp.min` | `mx.min` |
| `np.mod` | `torch.remainder` | `jnp.mod` | `jnp.mod` | `xp.remainder` | `mx.remainder` |
| `np.modf` | none | `jnp.modf` | `jnp.modf` | none | none |
| `np.moveaxis` | `torch.moveaxis` | `jnp.moveaxis` | `jnp.moveaxis` | `xp.moveaxis` | `mx.moveaxis` |
| `np.nanargmax` | none | `jnp.nanargmax` | `jnp.nanargmax` | none | none |
| `np.nanargmin` | none | `jnp.nanargmin` | `jnp.nanargmin` | none | none |
| `np.nanmax` | none | `jnp.nanmax` | `jnp.nanmax` | none | none |
| `np.nanmean` | `torch.nanmean` (dim=axis, keepdim=keepdims) | `jnp.nanmean` | `jnp.nanmean` | none | none |
| `np.nanmedian` | `torch.nanmedian` (dim=axis, keepdim=keepdims; .values) | `jnp.nanmedian` | `jnp.nanmedian` | none | none |
| `np.nanmin` | none | `jnp.nanmin` | `jnp.nanmin` | none | none |
| `np.nanpercentile` | `torch.nanquantile` (q/100, dim=axis, keepdim=keepdims) | `jnp.nanpercentile` | `jnp.nanpercentile` | none | none |
| `np.nanprod` | none | `jnp.nanprod` | `jnp.nanprod` | none | none |
| `np.nanquantile` | `torch.nanquantile` (dim=axis, keepdim=keepdims) | `jnp.nanquantile` | `jnp.nanquantile` | none | none |
| `np.nanstd` | none | `jnp.nanstd` | `jnp.nanstd` | none | none |
| `np.nansum` | `torch.nansum` (dim=axis, keepdim=keepdims) | `jnp.nansum` | `jnp.nansum` | none | none |
| `np.nanvar` | none | `jnp.nanvar` | `jnp.nanvar` | none | none |
| `np.nextafter` | `torch.nextafter` | `jnp.nextafter` | `jnp.nextafter` | `xp.nextafter` | none |
| `np.outer` | `torch.outer` | `jnp.outer` | `jnp.outer` | `xp.linalg.outer` | `mx.outer` |
| `np.pad` | `torch.nn.functional.pad` (pad_width as a flat list, last axis first; edge: replicate, wrap: circular) | `jnp.pad` | `jnp.pad` | none | `mx.pad` (constant and edge only) |
| `np.percentile` | `torch.quantile` (q/100, dim=axis, keepdim=keepdims) | `jnp.percentile` | `jnp.percentile` | none | none |
| `np.power` | `torch.pow` | `jnp.power` | `jnp.power` | `xp.pow` | `mx.power` |
| `np.prod` | `torch.prod` (dim=axis, keepdim=keepdims) | `jnp.prod` | `jnp.prod` | `xp.prod` | `mx.prod` |
| `np.ptp` | none | `jnp.ptp` | `jnp.ptp` | none | none |
| `np.quantile` | `torch.quantile` (dim=axis, keepdim=keepdims) | `jnp.quantile` | `jnp.quantile` | none | none |
| `np.rad2deg` | `torch.rad2deg` | `jnp.rad2deg` | `jnp.rad2deg` | none | `mx.degrees` |
| `np.radians` | none | `jnp.radians` | `jnp.radians` | none | `mx.radians` |
| `np.repeat` | `torch.repeat_interleave` (dim=axis; a list of counts as a tensor) | `jnp.repeat` (a list of counts as an array) | `jnp.repeat` (a list of counts as an array) | `xp.repeat` (a list of counts as an int64 array) | `mx.repeat` |
| `np.reshape` | `torch.reshape` (a shape as a tuple; one int as it is) | `jnp.reshape` | `jnp.reshape` | `xp.reshape` | `mx.reshape` |
| `np.result_type` | `torch.result_type` (two operands only) | `jnp.result_type` | `jnp.result_type` | `xp.result_type` | `mx.result_type` |
| `np.right_shift` | `torch.bitwise_right_shift` | `jnp.right_shift` | `jnp.right_shift` | `xp.bitwise_right_shift` | `mx.right_shift` |
| `np.rint` | `torch.round` | `jnp.rint` | `jnp.rint` | `xp.round` | `mx.round` |
| `np.searchsorted` | `torch.searchsorted` | `jnp.searchsorted` | `jnp.searchsorted` | `xp.searchsorted` | `mx.searchsorted` |
| `np.signbit` | `torch.signbit` | `jnp.signbit` | `jnp.signbit` | `xp.signbit` | none |
| `np.spacing` | none | `jnp.spacing` | `jnp.spacing` | none | none |
| `np.squeeze` | `torch.squeeze` (dim=axis) | `jnp.squeeze` | `jnp.squeeze` | `xp.squeeze` (axis by keyword) | `mx.squeeze` |
| `np.stack` | `torch.stack` (dim=axis) | `jnp.stack` | `jnp.stack` | `xp.stack` | `mx.stack` |
| `np.std` | `torch.std` (dim=axis, keepdim=keepdims, correction=0) | `jnp.std` | `jnp.std` | `xp.std` | `mx.std` |
| `np.sum` | `torch.sum` (dim=axis, keepdim=keepdims) | `jnp.sum` | `jnp.sum` | `xp.sum` | `mx.sum` |
| `np.swapaxes` | `torch.swapaxes` | `jnp.swapaxes` | `jnp.swapaxes` | none | `mx.swapaxes` |
| `np.tensordot` | `torch.tensordot` (dims=axes) | `jnp.tensordot` | `jnp.tensordot` | `xp.tensordot` (axes by keyword) | `mx.tensordot` |
| `np.tile` | `torch.tile` (reps a sequence as a tuple) | `jnp.tile` (made eagerly when a count is negative) | `jnp.tile` (made eagerly when a count is negative) | `xp.tile` (reps as a tuple) | `mx.tile` (reps a sequence as a list) |
| `np.transpose` | `torch.permute` (axes=None: the axes reversed) | `jnp.transpose` | `jnp.transpose` | `xp.permute_dims` (axes=None: the axes reversed) | `mx.transpose` |
| `np.true_divide` | `torch.true_divide` | `jnp.true_divide` | `jnp.true_divide` | `xp.divide` | `mx.divide` |
| `np.var` | `torch.var` (dim=axis, keepdim=keepdims, correction=0) | `jnp.var` | `jnp.var` | `xp.var` | `mx.var` |
| `np.vecdot` | `torch.linalg.vecdot` (dim=axis) | `jnp.vecdot` | `jnp.vecdot` | `xp.vecdot` | `mx.vecdot` |
| `np.vstack` | `torch.vstack` | `jnp.vstack` | `jnp.vstack` | none | none |
| `np.where` | `torch.where` | `jnp.where` | `jnp.where` | `xp.where` | `mx.where` |
| `np.zeros_like` | `torch.zeros_like` (shape=: a.new_zeros(shape)) | `jnp.zeros_like` | `jnp.zeros_like` | `xp.zeros_like` (no shape=) | `mx.zeros_like` (shape=: mx.zeros(shape, dtype=a.dtype)) |

The other 57 ufuncs have their NumPy name in every library.

### The named calls

Each row is one call, kept by name. A shape is the result's; a class name is the exception raised.

| Decision | Call | NumPy | torch | JAX, 32-bit | JAX, 64-bit | array-api-strict | MLX |
|---|---|---|---|---|---|---|---|
| an out-of-range integer | `a(2, 3)[5]` | IndexError | IndexError | (3,) | (3,) | IndexError | (3,) |
| an out-of-range integer | `a(2, 3)[-3]` | IndexError | IndexError | (3,) | (3,) | IndexError | (3,) |
| an out-of-range integer | `a(0, 3)[0]` | IndexError | IndexError | IndexError | IndexError | IndexError | ValueError |
| an out-of-range index array | `a(2,)[array([5])]` | IndexError | IndexError | (1,) | (1,) | IndexError | (1,) |
| an out-of-range index array | `a(0, 3)[array([0, 0])]` | IndexError | IndexError | TypeError | TypeError | IndexError | ValueError |
| a negative step | `a(3,)[::-1]` | (3,) | ValueError | (3,) | (3,) | (3,) | (3,) |
| a negative step | `a(0,)[::-1]` | (0,) | ValueError | (0,) | (0,) | (0,) | (0,) |
| an int beside index arrays | `a(2, 3, 4)[0, :, array([0, 1])]` | (2, 3) | (3, 2) | (2, 3) | (2, 3) | IndexError | (2, 3) |
| an int beside index arrays | `a(2, 3, 4)[array([0, 0, 0, 0, 0]), :, 0]` | (5, 3) | (5, 3) | (5, 3) | (5, 3) | IndexError | (5, 3) |
| a mask that does not match | `a(2, 3)[mask(3,)]` | IndexError | IndexError | IndexError | IndexError | IndexError | ValueError |
| a mask that does not match | `a(2, 3)[mask(0,)]` | (0, 3) | IndexError | (0, 3) | (0, 3) | (0, 3) | ValueError |
| several `...` | `a(2, 3)[..., ...]` | IndexError | (2, 3) | IndexError | IndexError | IndexError | ValueError |
| a boolean scalar beside `None` | `a(2,)[None, False]` | (1, 0, 2) | (1, 0, 2) | (1, 0, 1) | (1, 0, 1) | IndexError | ValueError |
| `axis=()` in a reduction | `sum(a(2, 3), axis=())` | (2, 3) | () | (2, 3) | (2, 3) | (2, 3) | (2, 3) |
| `axis=()` in a reduction | `any(a(2, 3), axis=())` | (2, 3) | (2, 3) | (2, 3) | (2, 3) | (2, 3) | (2, 3) |
| `axis=()` in a reduction | `amax(a(2, 3), axis=())` | (2, 3) | () | (2, 3) | (2, 3) | no counterpart | (2, 3) |
| a 0-d array with axis 0 | `sum(a(), axis=0)` | () | () | ValueError | ValueError | () | IndexError |
| a 0-d array with axis 0 | `sum(a(), axis=(-1,))` | AxisError | () | ValueError | ValueError | AxisError | IndexError |
| a 0-d array with axis 0 | `mean(a(), axis=0)` | AxisError | () | IndexError | IndexError | AxisError | IndexError |
| a 0-d array with axis 0 | `cumsum(a(), axis=0)` | (1,) | () | ValueError | ValueError | (1,) | IndexError |
| a 0-d array with axis 0 | `squeeze(a(), axis=0)` | () | () | ValueError | ValueError | () | IndexError |
| a tuple of axes | `max(a(2, 3), axis=(0, 1))` | () | torch.max: TypeError; torch.amax: () | () | () | () | () |
| a tuple of axes | `prod(a(2, 3), axis=(0, 1))` | () | TypeError | () | () | () | () |
| a tuple of axes | `median(a(2, 3), axis=(0, 1))` | () | TypeError | () | () | no counterpart | () |
| an empty axis | `max(a(0, 3), axis=0)` | ValueError | torch.max: IndexError; torch.amax: IndexError | ValueError | ValueError | ValueError | ValueError |
| an empty axis | `median(a(0, 3), axis=0)` | (3,) | IndexError | ValueError | ValueError | no counterpart | ValueError |
| an empty axis | `average(a(0, 3), axis=0)` | (3,) | no counterpart | (3,) | (3,) | no counterpart | no counterpart |
| `keepdims` on a 0-d array | `quantile(a(), 0.5, axis=None, keepdims=True)` | () | () | (1,) | (1,) | no counterpart | no counterpart |
| `squeeze` of a size other than 1 | `squeeze(a(2, 3), axis=0)` | ValueError | (2, 3) | ValueError | ValueError | ValueError | ValueError |
| a 1-D `(0,)` operand of `concatenate` | `concatenate([a(0,), a(2, 3)], axis=0)` | ValueError | (2, 3) | TypeError | TypeError | ValueError | ValueError |
| a 1-D `(0,)` operand of `concatenate` | `concatenate([a(0,), a(0,)], axis=1)` | AxisError | (0,) | ValueError | ValueError | AxisError | IndexError |
| the order a rule checks in | `stack([a(2,), a(3,)], axis=5)` | ValueError | IndexError | ValueError | ValueError | ValueError | ValueError |
| products of one dimension | `dot(a(2, 3), a(3,))` | (2,) | RuntimeError | (2,) | (2,) | no counterpart | no counterpart |
| products of one dimension | `outer(a(2, 3), a(4,))` | (6, 4) | RuntimeError | (6, 4) | (6, 4) | ValueError | (6, 4) |
| a contracted size of 1 | `tensordot(a(2, 1), a(3, 4), ((1,), (0,)))` | ValueError | (2, 4) | TypeError | TypeError | ValueError | ValueError |
| a contracted size of 1 | `vecdot(a(2, 1), a(3,))` | ValueError | (2,) | ValueError | ValueError | ValueError | ValueError |
| several axes at once | `expand_dims(a(2,), (0, 1))` | (1, 1, 2) | TypeError | (1, 1, 2) | (1, 1, 2) | (1, 1, 2) | (1, 1, 2) |
| negative counts | `tile(a(2,), -1)` | ValueError | TypeError | MLIRError | MLIRError | ValueError | ValueError |
| negative counts | `repeat(a(2,), -1)` | ValueError | RuntimeError | TypeError | TypeError | ValueError | ValueError |
| negative counts | `repeat(a(2,), [1, 2])` | (3,) | (3,) | (3,) | (3,) | (3,) | TypeError |
| negative counts | `diff(a(3,), n=5)` | (0,) | (0,) | (0,) | (0,) | (0,) | (0,) |

### Shapes, by rule

The calls of each rule's grid, and how many differ from NumPy in each library.

| Rule | Calls | torch | JAX, 32-bit | JAX, 64-bit | array-api-strict | MLX |
|---|---|---|---|---|---|---|
| `broadcast` | 7225 | agrees | agrees | agrees | agrees | agrees |
| `broadcast_arrays` | 7225 | agrees | agrees | agrees | agrees | agrees |
| `broadcast_to` | 7225 | agrees | agrees | agrees | agrees | agrees |
| `matmul` | 7225 | agrees | agrees | agrees | agrees | agrees |
| `dot` | 7225 | 1929 differ | agrees | agrees | no counterpart | no counterpart |
| `inner` | 7225 | agrees | agrees | agrees | no counterpart | agrees |
| `outer` | 7225 | 7209 differ | agrees | agrees | 7209 differ | agrees |
| `vecdot` | 14450 | 3548 differ | agrees | agrees | 966 differ | 750 differ |
| `tensordot` | 9600 | 3256 differ | agrees | agrees | agrees | agrees |
| `where` | 3200 | agrees | agrees | agrees | agrees | agrees |
| `clip` | 6970 | 85 differ | agrees | agrees | agrees | 85 differ |
| `cumulative` | 510 | 2 differ | 2 differ | 2 differ | agrees | 2 differ |
| `transpose` | 1020 | agrees | agrees | agrees | agrees | agrees |
| `swapaxes` | 1275 | 4 differ | agrees | agrees | no counterpart | agrees |
| `moveaxis` | 935 | 2 differ | 144 differ | 144 differ | agrees | 165 differ |
| `squeeze` | 850 | 325 differ | 2 differ | 2 differ | 85 differ | 2 differ |
| `expand_dims` | 1020 | 404 differ | agrees | agrees | agrees | agrees |
| `reshape` | 1190 | agrees | agrees | agrees | agrees | agrees |
| `concatenate` | 10116 | 222 differ, 1686 none | agrees | agrees | agrees | 177 differ |
| `stack` | 8430 | agrees | agrees | agrees | agrees | agrees |
| `hstack` | 1686 | 72 differ | agrees | agrees | no counterpart | no counterpart |
| `vstack` | 1686 | agrees | agrees | agrees | no counterpart | no counterpart |
| `dstack` | 1686 | agrees | agrees | agrees | no counterpart | no counterpart |
| `column_stack` | 1686 | agrees | agrees | agrees | no counterpart | no counterpart |
| `index` | 4420 | 456 differ | 957 differ | 957 differ | 2119 differ | 1359 differ |
| `tile` | 935 | 276 differ | 42 differ | 42 differ | agrees | 42 differ |
| `repeat` | 2720 | 93 differ | 138 differ | 138 differ | agrees | 529 differ |
| `pad` | 3570 | 777 differ, 1466 none | 478 differ | 478 differ | no counterpart | 262 differ, 2380 none |
| `diff` | 1700 | 4 differ | agrees | agrees | agrees | 172 differ |
| `searchsorted` | 340 | 4 differ | agrees | agrees | agrees | agrees |
| `like` | 510 | agrees | agrees | agrees | 0 differ, 425 none | agrees |
| `reduce_shape:all` | 2040 | 2 differ | 4 differ | 4 differ | agrees | 4 differ |
| `reduce_shape:amax` | 2040 | 167 differ | 4 differ | 4 differ | no counterpart | 4 differ |
| `reduce_shape:amin` | 2040 | 167 differ | 4 differ | 4 differ | no counterpart | 4 differ |
| `reduce_shape:any` | 2040 | 2 differ | 4 differ | 4 differ | agrees | 4 differ |
| `reduce_shape:argmax` | 2040 | agrees | 4 differ | 4 differ | agrees | 148 differ |
| `reduce_shape:argmin` | 2040 | agrees | 4 differ | 4 differ | agrees | 148 differ |
| `reduce_shape:average` | 2040 | no counterpart | 442 differ | 442 differ | no counterpart | no counterpart |
| `reduce_shape:count_nonzero` | 2040 | 85 differ, 1020 none | 4 differ | 4 differ | agrees | 4 differ |
| `reduce_shape:max` | 2040 | 773 differ | 4 differ | 4 differ | agrees | 4 differ |
| `reduce_shape:mean` | 2040 | 171 differ | agrees | agrees | agrees | agrees |
| `reduce_shape:median` | 2040 | 1031 differ | 468 differ | 468 differ | no counterpart | 634 differ |
| `reduce_shape:min` | 2040 | 773 differ | 4 differ | 4 differ | agrees | 4 differ |
| `reduce_shape:nanargmax` | 2380 | no counterpart | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | 2380 | no counterpart | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:nanmax` | 2380 | no counterpart | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:nanmean` | 2380 | 167 differ | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:nanmedian` | 2380 | 1031 differ | 2 differ | 2 differ | no counterpart | no counterpart |
| `reduce_shape:nanmin` | 2380 | no counterpart | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:nanpercentile` | 2380 | 1180 differ | 2 differ | 2 differ | no counterpart | no counterpart |
| `reduce_shape:nanprod` | 2380 | no counterpart | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:nanquantile` | 2380 | 1180 differ | 2 differ | 2 differ | no counterpart | no counterpart |
| `reduce_shape:nanstd` | 2380 | no counterpart | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:nansum` | 2380 | 167 differ | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:nanvar` | 2380 | no counterpart | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:percentile` | 2040 | 714 differ | 2 differ | 2 differ | no counterpart | no counterpart |
| `reduce_shape:prod` | 2040 | 903 differ | 4 differ | 4 differ | agrees | 4 differ |
| `reduce_shape:ptp` | 2040 | no counterpart | 4 differ | 4 differ | no counterpart | no counterpart |
| `reduce_shape:quantile` | 2040 | 714 differ | 2 differ | 2 differ | no counterpart | no counterpart |
| `reduce_shape:std` | 2040 | 171 differ | agrees | agrees | agrees | agrees |
| `reduce_shape:sum` | 2040 | 167 differ | 4 differ | 4 differ | agrees | 4 differ |
| `reduce_shape:var` | 2040 | 171 differ | agrees | agrees | agrees | agrees |

#### torch

| Rule | Call | Outcome | Count | Smallest call | NumPy | torch |
|---|---|---|---|---|---|---|
| `dot` | `torch.dot` | refused where NumPy answers | 1929 | `dot(a(), a())` | () | RuntimeError |
| `outer` | `torch.outer` | refused where NumPy answers | 7209 | `outer(a(), a())` | (1, 1) | RuntimeError |
| `vecdot` | `torch.linalg.vecdot` | other shape | 90 | `vecdot(a(0,), a(0, 1), axis=0)` | (1,) | (0,) |
| `vecdot` | `torch.linalg.vecdot` | refused where NumPy answers | 180 | `vecdot(a(0,), a(0, 2), axis=0)` | (2,) | RuntimeError |
| `vecdot` | `torch.linalg.vecdot` | answers where NumPy refuses | 3278 | `vecdot(a(), a(), axis=0)` | ValueError | () |
| `tensordot` | `torch.tensordot` | answers where NumPy refuses | 3256 | `tensordot(a(0,), a(1,), 1)` | ValueError | () |
| `clip` | `torch.clamp` | refused where NumPy answers | 85 | `clip(a(), None, None)` | () | RuntimeError |
| `cumulative` | `torch.cumsum` | other shape | 2 | `cumsum(a(), axis=0)` | (1,) | () |
| `swapaxes` | `torch.swapaxes` | answers where NumPy refuses | 4 | `swapaxes(a(), 0, 0)` | AxisError | () |
| `moveaxis` | `torch.moveaxis` | answers where NumPy refuses | 2 | `moveaxis(a(), 0, -1)` | AxisError | () |
| `squeeze` | `torch.squeeze` | answers where NumPy refuses | 325 | `squeeze(a(), axis=(0,))` | AxisError | () |
| `expand_dims` | `torch.unsqueeze` | refused where NumPy answers | 404 | `expand_dims(a(), ())` | () | TypeError |
| `concatenate` | `torch.cat` | answers where NumPy refuses | 222 | `concatenate([a(0,)], axis=1)` | AxisError | (0,) |
| `concatenate` | `torch.cat` | no counterpart | 1686 | `concatenate([], axis=None)` | ValueError | no counterpart |
| `hstack` | `torch.hstack` | answers where NumPy refuses | 72 | `hstack([a(0,), a(0, 0)])` | ValueError | (0, 0) |
| `index` | `a[key]` | other shape | 18 | `a(1, 0, 2)[0, :, array([0, 1])]` | (2, 0) | (0, 2) |
| `index` | `a[key]` | refused where NumPy answers | 291 | `a(0,)[::-1]` | (0,) | ValueError |
| `index` | `a[key]` | answers where NumPy refuses | 147 | `a()[..., ...]` | IndexError | () |
| `tile` | `torch.tile` | refused where NumPy answers | 276 | `tile(a(), 0)` | (0,) | TypeError |
| `repeat` | `torch.repeat_interleave` | refused where NumPy answers | 93 | `repeat(a(), 0, axis=0)` | (0,) | IndexError |
| `pad` | `torch.nn.functional.pad` | refused where NumPy answers | 762 | `pad(a(), 0, mode='edge')` | () | NotImplementedError |
| `pad` | `torch.nn.functional.pad` | answers where NumPy refuses | 15 | `pad(a(), -1, mode='constant')` | ValueError | () |
| `pad` | `torch.nn.functional.pad` | no counterpart | 1466 | `pad(a(), 0, mode='mean')` | () | no counterpart |
| `diff` | `torch.diff` | refused where NumPy answers | 4 | `diff(a(), n=0, axis=0)` | () | RuntimeError |
| `searchsorted` | `torch.searchsorted` | answers where NumPy refuses | 4 | `searchsorted(a(2, 0), a(2, 3))` | ValueError | (2, 3) |
| `reduce_shape:all` | `torch.all` | answers where NumPy refuses | 2 | `all(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:amax` | `torch.amax` | other shape | 75 | `amax(a(1,), axis=(), keepdims=False)` | (1,) | () |
| `reduce_shape:amax` | `torch.amax` | refused where NumPy answers | 90 | `amax(a(0,), axis=(), keepdims=True)` | (0,) | RuntimeError |
| `reduce_shape:amax` | `torch.amax` | answers where NumPy refuses | 2 | `amax(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:amin` | `torch.amin` | other shape | 75 | `amin(a(1,), axis=(), keepdims=False)` | (1,) | () |
| `reduce_shape:amin` | `torch.amin` | refused where NumPy answers | 90 | `amin(a(0,), axis=(), keepdims=True)` | (0,) | RuntimeError |
| `reduce_shape:amin` | `torch.amin` | answers where NumPy refuses | 2 | `amin(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:any` | `torch.any` | answers where NumPy refuses | 2 | `any(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:count_nonzero` | `torch.count_nonzero` | other shape | 84 | `count_nonzero(a(0,), axis=(), keepdims=False)` | (0,) | () |
| `reduce_shape:count_nonzero` | `torch.count_nonzero` | answers where NumPy refuses | 1 | `count_nonzero(a(), axis=(0,), keepdims=False)` | AxisError | () |
| `reduce_shape:count_nonzero` | `torch.count_nonzero` | no counterpart | 1020 | `count_nonzero(a(), axis=0, keepdims=True)` | () | no counterpart |
| `reduce_shape:max` | `torch.amax` | other shape | 75 | `max(a(1,), axis=(), keepdims=False)` | (1,) | () |
| `reduce_shape:max` | `torch.amax` | refused where NumPy answers | 90 | `max(a(0,), axis=(), keepdims=True)` | (0,) | RuntimeError |
| `reduce_shape:max` | `torch.amax` | answers where NumPy refuses | 2 | `max(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:max` | `torch.max` | refused where NumPy answers | 606 | `max(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:mean` | `torch.mean` | other shape | 165 | `mean(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:mean` | `torch.mean` | answers where NumPy refuses | 6 | `mean(a(), axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:median` | `torch.median` | refused where NumPy answers | 1027 | `median(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:median` | `torch.median` | answers where NumPy refuses | 4 | `median(a(), axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:min` | `torch.amin` | other shape | 75 | `min(a(1,), axis=(), keepdims=False)` | (1,) | () |
| `reduce_shape:min` | `torch.amin` | refused where NumPy answers | 90 | `min(a(0,), axis=(), keepdims=True)` | (0,) | RuntimeError |
| `reduce_shape:min` | `torch.amin` | answers where NumPy refuses | 2 | `min(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:min` | `torch.min` | refused where NumPy answers | 606 | `min(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:nanmean` | `torch.nanmean` | other shape | 165 | `nanmean(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:nanmean` | `torch.nanmean` | answers where NumPy refuses | 2 | `nanmean(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:nanmedian` | `torch.nanmedian` | refused where NumPy answers | 1027 | `nanmedian(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:nanmedian` | `torch.nanmedian` | answers where NumPy refuses | 4 | `nanmedian(a(), axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:nanpercentile` | `torch.nanquantile` | refused where NumPy answers | 1176 | `nanpercentile(a(), 50.0, axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:nanpercentile` | `torch.nanquantile` | answers where NumPy refuses | 4 | `nanpercentile(a(), 50.0, axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:nanquantile` | `torch.nanquantile` | refused where NumPy answers | 1176 | `nanquantile(a(), 0.5, axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:nanquantile` | `torch.nanquantile` | answers where NumPy refuses | 4 | `nanquantile(a(), 0.5, axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:nansum` | `torch.nansum` | other shape | 165 | `nansum(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:nansum` | `torch.nansum` | answers where NumPy refuses | 2 | `nansum(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:percentile` | `torch.quantile` | refused where NumPy answers | 710 | `percentile(a(), 50.0, axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:percentile` | `torch.quantile` | answers where NumPy refuses | 4 | `percentile(a(), 50.0, axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:prod` | `torch.prod` | refused where NumPy answers | 903 | `prod(a(), axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:quantile` | `torch.quantile` | refused where NumPy answers | 710 | `quantile(a(), 0.5, axis=(), keepdims=True)` | () | TypeError |
| `reduce_shape:quantile` | `torch.quantile` | answers where NumPy refuses | 4 | `quantile(a(), 0.5, axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:std` | `torch.std` | other shape | 165 | `std(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:std` | `torch.std` | answers where NumPy refuses | 6 | `std(a(), axis=0, keepdims=True)` | AxisError | () |
| `reduce_shape:sum` | `torch.sum` | other shape | 165 | `sum(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:sum` | `torch.sum` | answers where NumPy refuses | 2 | `sum(a(), axis=(0,), keepdims=True)` | AxisError | () |
| `reduce_shape:var` | `torch.var` | other shape | 165 | `var(a(0,), axis=(), keepdims=True)` | (0,) | (1,) |
| `reduce_shape:var` | `torch.var` | answers where NumPy refuses | 6 | `var(a(), axis=0, keepdims=True)` | AxisError | () |

#### JAX, 32-bit

| Rule | Call | Outcome | Count | Smallest call | NumPy | JAX, 32-bit |
|---|---|---|---|---|---|---|
| `cumulative` | `jnp.cumsum` | refused where NumPy answers | 2 | `cumsum(a(), axis=0)` | (1,) | ValueError |
| `moveaxis` | `jnp.moveaxis` | answers where NumPy refuses | 144 | `moveaxis(a(0, 0), (0, 1), (0, 0))` | ValueError | (0, 0) |
| `squeeze` | `jnp.squeeze` | refused where NumPy answers | 2 | `squeeze(a(), axis=0)` | () | ValueError |
| `index` | `a[key]` | other shape | 308 | `a(0,)[None, False]` | (1, 0, 0) | (1, 0, 1) |
| `index` | `a[key]` | refused where NumPy answers | 225 | `a()[None, True]` | (1, 1) | ValueError |
| `index` | `a[key]` | answers where NumPy refuses | 424 | `a(1,)[2]` | IndexError | () |
| `tile` | `jnp.tile` | refused where NumPy answers | 42 | `tile(a(0,), -1)` | (0,) | MLIRError |
| `repeat` | `jnp.repeat` | refused where NumPy answers | 87 | `repeat(a(0,), -1, axis=0)` | (0,) | TypeError |
| `repeat` | `jnp.repeat` | answers where NumPy refuses | 51 | `repeat(a(), 0, axis=3)` | AxisError | (0,) |
| `pad` | `jnp.pad` | refused where NumPy answers | 330 | `pad(a(), [(1,)], mode='edge')` | () | ValueError |
| `pad` | `jnp.pad` | answers where NumPy refuses | 148 | `pad(a(), -1, mode='edge')` | ValueError | () |
| `reduce_shape:all` | `jnp.all` | refused where NumPy answers | 4 | `all(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:amax` | `jnp.amax` | refused where NumPy answers | 4 | `amax(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:amin` | `jnp.amin` | refused where NumPy answers | 4 | `amin(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:any` | `jnp.any` | refused where NumPy answers | 4 | `any(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:argmax` | `jnp.argmax` | refused where NumPy answers | 4 | `argmax(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:argmin` | `jnp.argmin` | refused where NumPy answers | 4 | `argmin(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:average` | `jnp.average` | answers where NumPy refuses | 442 | `average(a(0,), axis=(), keepdims=True)` | ZeroDivisionError | (0,) |
| `reduce_shape:count_nonzero` | `jnp.count_nonzero` | refused where NumPy answers | 4 | `count_nonzero(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:max` | `jnp.max` | refused where NumPy answers | 4 | `max(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:median` | `jnp.median` | other shape | 2 | `median(a(), axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:median` | `jnp.median` | refused where NumPy answers | 466 | `median(a(0,), axis=0, keepdims=True)` | (1,) | ValueError |
| `reduce_shape:min` | `jnp.min` | refused where NumPy answers | 4 | `min(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanargmax` | `jnp.nanargmax` | refused where NumPy answers | 4 | `nanargmax(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:nanargmin` | `jnp.nanargmin` | refused where NumPy answers | 4 | `nanargmin(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:nanmax` | `jnp.nanmax` | refused where NumPy answers | 4 | `nanmax(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanmean` | `jnp.nanmean` | refused where NumPy answers | 4 | `nanmean(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanmedian` | `jnp.nanmedian` | other shape | 2 | `nanmedian(a(), axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:nanmin` | `jnp.nanmin` | refused where NumPy answers | 4 | `nanmin(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanpercentile` | `jnp.nanpercentile` | other shape | 2 | `nanpercentile(a(), 50.0, axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:nanprod` | `jnp.nanprod` | refused where NumPy answers | 4 | `nanprod(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanquantile` | `jnp.nanquantile` | other shape | 2 | `nanquantile(a(), 0.5, axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:nanstd` | `jnp.nanstd` | refused where NumPy answers | 4 | `nanstd(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nansum` | `jnp.nansum` | refused where NumPy answers | 4 | `nansum(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanvar` | `jnp.nanvar` | refused where NumPy answers | 4 | `nanvar(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:percentile` | `jnp.percentile` | other shape | 2 | `percentile(a(), 50.0, axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:prod` | `jnp.prod` | refused where NumPy answers | 4 | `prod(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:ptp` | `jnp.ptp` | refused where NumPy answers | 4 | `ptp(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:quantile` | `jnp.quantile` | other shape | 2 | `quantile(a(), 0.5, axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:sum` | `jnp.sum` | refused where NumPy answers | 4 | `sum(a(), axis=0, keepdims=True)` | () | ValueError |

#### JAX, 64-bit

| Rule | Call | Outcome | Count | Smallest call | NumPy | JAX, 64-bit |
|---|---|---|---|---|---|---|
| `cumulative` | `jnp.cumsum` | refused where NumPy answers | 2 | `cumsum(a(), axis=0)` | (1,) | ValueError |
| `moveaxis` | `jnp.moveaxis` | answers where NumPy refuses | 144 | `moveaxis(a(0, 0), (0, 1), (0, 0))` | ValueError | (0, 0) |
| `squeeze` | `jnp.squeeze` | refused where NumPy answers | 2 | `squeeze(a(), axis=0)` | () | ValueError |
| `index` | `a[key]` | other shape | 308 | `a(0,)[None, False]` | (1, 0, 0) | (1, 0, 1) |
| `index` | `a[key]` | refused where NumPy answers | 225 | `a()[None, True]` | (1, 1) | ValueError |
| `index` | `a[key]` | answers where NumPy refuses | 424 | `a(1,)[2]` | IndexError | () |
| `tile` | `jnp.tile` | refused where NumPy answers | 42 | `tile(a(0,), -1)` | (0,) | MLIRError |
| `repeat` | `jnp.repeat` | refused where NumPy answers | 87 | `repeat(a(0,), -1, axis=0)` | (0,) | TypeError |
| `repeat` | `jnp.repeat` | answers where NumPy refuses | 51 | `repeat(a(), 0, axis=3)` | AxisError | (0,) |
| `pad` | `jnp.pad` | refused where NumPy answers | 330 | `pad(a(), [(1,)], mode='edge')` | () | ValueError |
| `pad` | `jnp.pad` | answers where NumPy refuses | 148 | `pad(a(), -1, mode='edge')` | ValueError | () |
| `reduce_shape:all` | `jnp.all` | refused where NumPy answers | 4 | `all(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:amax` | `jnp.amax` | refused where NumPy answers | 4 | `amax(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:amin` | `jnp.amin` | refused where NumPy answers | 4 | `amin(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:any` | `jnp.any` | refused where NumPy answers | 4 | `any(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:argmax` | `jnp.argmax` | refused where NumPy answers | 4 | `argmax(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:argmin` | `jnp.argmin` | refused where NumPy answers | 4 | `argmin(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:average` | `jnp.average` | answers where NumPy refuses | 442 | `average(a(0,), axis=(), keepdims=True)` | ZeroDivisionError | (0,) |
| `reduce_shape:count_nonzero` | `jnp.count_nonzero` | refused where NumPy answers | 4 | `count_nonzero(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:max` | `jnp.max` | refused where NumPy answers | 4 | `max(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:median` | `jnp.median` | other shape | 2 | `median(a(), axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:median` | `jnp.median` | refused where NumPy answers | 466 | `median(a(0,), axis=0, keepdims=True)` | (1,) | ValueError |
| `reduce_shape:min` | `jnp.min` | refused where NumPy answers | 4 | `min(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanargmax` | `jnp.nanargmax` | refused where NumPy answers | 4 | `nanargmax(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:nanargmin` | `jnp.nanargmin` | refused where NumPy answers | 4 | `nanargmin(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:nanmax` | `jnp.nanmax` | refused where NumPy answers | 4 | `nanmax(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanmean` | `jnp.nanmean` | refused where NumPy answers | 4 | `nanmean(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanmedian` | `jnp.nanmedian` | other shape | 2 | `nanmedian(a(), axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:nanmin` | `jnp.nanmin` | refused where NumPy answers | 4 | `nanmin(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanpercentile` | `jnp.nanpercentile` | other shape | 2 | `nanpercentile(a(), 50.0, axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:nanprod` | `jnp.nanprod` | refused where NumPy answers | 4 | `nanprod(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanquantile` | `jnp.nanquantile` | other shape | 2 | `nanquantile(a(), 0.5, axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:nanstd` | `jnp.nanstd` | refused where NumPy answers | 4 | `nanstd(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nansum` | `jnp.nansum` | refused where NumPy answers | 4 | `nansum(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:nanvar` | `jnp.nanvar` | refused where NumPy answers | 4 | `nanvar(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:percentile` | `jnp.percentile` | other shape | 2 | `percentile(a(), 50.0, axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:prod` | `jnp.prod` | refused where NumPy answers | 4 | `prod(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:ptp` | `jnp.ptp` | refused where NumPy answers | 4 | `ptp(a(), axis=0, keepdims=True)` | () | ValueError |
| `reduce_shape:quantile` | `jnp.quantile` | other shape | 2 | `quantile(a(), 0.5, axis=(), keepdims=True)` | () | (1,) |
| `reduce_shape:sum` | `jnp.sum` | refused where NumPy answers | 4 | `sum(a(), axis=0, keepdims=True)` | () | ValueError |

#### array-api-strict

| Rule | Call | Outcome | Count | Smallest call | NumPy | array-api-strict |
|---|---|---|---|---|---|---|
| `outer` | `xp.linalg.outer` | refused where NumPy answers | 7209 | `outer(a(), a())` | (1, 1) | ValueError |
| `vecdot` | `xp.vecdot` | refused where NumPy answers | 924 | `vecdot(a(0,), a(0,), axis=0)` | () | ValueError |
| `vecdot` | `xp.vecdot` | answers where NumPy refuses | 42 | `vecdot(a(), a(1,), axis=-1)` | ValueError | () |
| `squeeze` | `xp.squeeze` | refused where NumPy answers | 85 | `squeeze(a(), axis=None)` | () | ValueError |
| `index` | `a[key]` | refused where NumPy answers | 2119 | `a()[True]` | (1,) | IndexError |
| `like` | `xp.zeros_like` | no counterpart | 425 | `zeros_like(a(), shape=2)` | (2,) | no counterpart |

#### MLX

| Rule | Call | Outcome | Count | Smallest call | NumPy | MLX |
|---|---|---|---|---|---|---|
| `vecdot` | `mx.vecdot` | other shape | 90 | `vecdot(a(0,), a(0, 1), axis=0)` | (1,) | (0,) |
| `vecdot` | `mx.vecdot` | refused where NumPy answers | 660 | `vecdot(a(0,), a(0, 0), axis=-1)` | (0,) | ValueError |
| `clip` | `mx.clip` | refused where NumPy answers | 85 | `clip(a(), None, None)` | () | ValueError |
| `cumulative` | `mx.cumsum` | refused where NumPy answers | 2 | `cumsum(a(), axis=0)` | (1,) | IndexError |
| `moveaxis` | `mx.moveaxis` | refused where NumPy answers | 165 | `moveaxis(a(), (), ())` | () | TypeError |
| `squeeze` | `mx.squeeze` | refused where NumPy answers | 2 | `squeeze(a(), axis=0)` | () | IndexError |
| `concatenate` | `mx.concatenate` | answers where NumPy refuses | 177 | `concatenate([a()], axis=0)` | ValueError | () |
| `index` | `a[key]` | refused where NumPy answers | 992 | `a()[True]` | (1,) | ValueError |
| `index` | `a[key]` | answers where NumPy refuses | 367 | `a(1,)[2]` | IndexError | () |
| `tile` | `mx.tile` | refused where NumPy answers | 42 | `tile(a(0,), -1)` | (0,) | ValueError |
| `repeat` | `mx.repeat` | refused where NumPy answers | 529 | `repeat(a(), 0, axis=0)` | (0,) | IndexError |
| `pad` | `mx.pad` | refused where NumPy answers | 125 | `pad(a(), [(1,)], mode='edge')` | () | TypeError |
| `pad` | `mx.pad` | answers where NumPy refuses | 137 | `pad(a(), -1, mode='edge')` | ValueError | () |
| `pad` | `mx.pad` | no counterpart | 2380 | `pad(a(), 0, mode='wrap')` | () | no counterpart |
| `diff` | `mx.diff` | refused where NumPy answers | 172 | `diff(a(), n=0, axis=0)` | () | IndexError |
| `reduce_shape:all` | `mx.all` | refused where NumPy answers | 4 | `all(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:amax` | `mx.max` | refused where NumPy answers | 4 | `amax(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:amin` | `mx.min` | refused where NumPy answers | 4 | `amin(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:any` | `mx.any` | refused where NumPy answers | 4 | `any(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:argmax` | `mx.argmax` | refused where NumPy answers | 148 | `argmax(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:argmin` | `mx.argmin` | refused where NumPy answers | 148 | `argmin(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:count_nonzero` | `mx.count_nonzero` | refused where NumPy answers | 4 | `count_nonzero(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:max` | `mx.max` | refused where NumPy answers | 4 | `max(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:median` | `mx.median` | refused where NumPy answers | 634 | `median(a(0,), axis=0, keepdims=True)` | (1,) | ValueError |
| `reduce_shape:min` | `mx.min` | refused where NumPy answers | 4 | `min(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:prod` | `mx.prod` | refused where NumPy answers | 4 | `prod(a(), axis=0, keepdims=True)` | () | IndexError |
| `reduce_shape:sum` | `mx.sum` | refused where NumPy answers | 4 | `sum(a(), axis=0, keepdims=True)` | () | IndexError |

The shapes of JAX's two modes are the same in every cell.

### Exceptions

The exception classes raised where NumPy refuses, by rule and by the kind shaperules gives NumPy's refusal; for JAX, which has a profile, by the kind its profile gives where that profile refuses the call too. `none` is where the library never refuses a call that NumPy refuses with that kind, and `no counterpart` where it has no call for the rule.

| Rule | Refusal kind | NumPy | torch | JAX, 32-bit | JAX, 64-bit | array-api-strict | MLX |
|---|---|---|---|---|---|---|---|
| `broadcast_arrays` | `broadcast` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `broadcast_to` | `broadcast-to` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `broadcast_to` | `broadcast-to-rank` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `broadcast` | `broadcast` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `clip` | `broadcast` | `ValueError` | `RuntimeError` | `TypeError`, `ValueError` | `TypeError`, `ValueError` | `ValueError` | `ValueError` |
| `clip` | `clip-bounds` | none | `RuntimeError` | none | none | none | `ValueError` |
| `column_stack` | `join-empty` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `column_stack` | `join-mismatch` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `column_stack` | `join-rank` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `concatenate` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `concatenate` | `join-empty` | `ValueError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `concatenate` | `join-mismatch` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | `ValueError` | `ValueError` |
| `concatenate` | `join-rank` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | `ValueError` | `ValueError` |
| `concatenate` | `join-scalar` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `IndexError` |
| `cumulative` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `diff` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `diff` | `diff-order` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `diff` | `diff-scalar` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `IndexError` |
| `dot` | `dot-core` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `dot` | `dot-vectors` | none | `RuntimeError` | none | none | no counterpart | no counterpart |
| `dstack` | `join-empty` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `dstack` | `join-mismatch` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `expand_dims` | `axis-not-integer` | none | `TypeError` | none | none | none | none |
| `expand_dims` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `expand_dims` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `hstack` | `join-empty` | `ValueError` | `RuntimeError` | `IndexError` | `IndexError` | no counterpart | no counterpart |
| `hstack` | `join-mismatch` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `hstack` | `join-rank` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `index` | `index-arrays-beside` | none | none | none | none | `IndexError` | none |
| `index` | `index-bool` | none | none | none | none | `IndexError` | none |
| `index` | `index-boolean` | none | none | none | none | none | `ValueError` |
| `index` | `index-broadcast` | `IndexError` | `IndexError` | `ValueError` | `ValueError` | `IndexError` | `ValueError` |
| `index` | `index-ellipsis` | `IndexError` | none | `IndexError` | `IndexError` | `IndexError` | `ValueError` |
| `index` | `index-every-axis` | none | none | none | none | `IndexError` | none |
| `index` | `index-list` | none | none | `TypeError` | `TypeError` | none | none |
| `index` | `index-mask-alone` | none | none | none | none | `IndexError` | none |
| `index` | `index-mask-shape` | `IndexError` | `IndexError` | `IndexError` | `IndexError` | `IndexError` | none |
| `index` | `index-negative-step` | none | `ValueError` | none | none | none | none |
| `index` | `index-out-of-bounds` | `IndexError` | `IndexError` | `IndexError`, `TypeError` | `IndexError`, `TypeError` | `IndexError` | `ValueError` |
| `index` | `index-sequence` | none | none | none | none | `IndexError` | none |
| `index` | `index-slice-bounds` | none | none | none | none | `IndexError` | none |
| `index` | `index-too-many` | `IndexError` | `IndexError` | `IndexError` | `IndexError` | `IndexError` | `ValueError` |
| `index` | `unclassified` | `IndexError` | `IndexError` | `TypeError` | `TypeError` | `IndexError` | `ValueError` |
| `inner` | `inner-core` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | no counterpart | `ValueError` |
| `like` | `negative-size` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | none | `ValueError` |
| `matmul` | `matmul-batch` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `matmul` | `matmul-core` | `ValueError` | `RuntimeError` | `TypeError`, `ValueError` | `TypeError`, `ValueError` | `ValueError` | `ValueError` |
| `matmul` | `matmul-scalar` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `moveaxis` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `moveaxis` | `axis-repeated` | `ValueError` | `IndexError`, `RuntimeError` | `TypeError`, `ValueError` | `TypeError`, `ValueError` | `ValueError` | none |
| `moveaxis` | `moveaxis-count` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | none |
| `moveaxis` | `moveaxis-one-axis` | none | none | none | none | none | `TypeError` |
| `outer` | `outer-vectors` | none | `RuntimeError` | none | none | `ValueError` | none |
| `pad` | `pad-empty-axis` | `ValueError` | none | `ValueError` | `ValueError` | no counterpart | `ValueError` |
| `pad` | `pad-mode` | none | `NotImplementedError` | none | none | no counterpart | none |
| `pad` | `pad-width` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | no counterpart | `TypeError`, `ValueError` |
| `reduce_shape:all` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `reduce_shape:all` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:amax` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | no counterpart | `IndexError` |
| `reduce_shape:amax` | `axis-repeated` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | no counterpart | `ValueError` |
| `reduce_shape:amax` | `reduce-empty` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | no counterpart | `ValueError` |
| `reduce_shape:amin` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | no counterpart | `IndexError` |
| `reduce_shape:amin` | `axis-repeated` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | no counterpart | `ValueError` |
| `reduce_shape:amin` | `reduce-empty` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | no counterpart | `ValueError` |
| `reduce_shape:any` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `reduce_shape:any` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:argmax` | `axis-not-integer` | `TypeError` | `TypeError` | `TypeError` | `TypeError` | `TypeError` | `TypeError` |
| `reduce_shape:argmax` | `axis-out-of-range` | `AxisError` | `IndexError` | `IndexError` | `IndexError` | `AxisError` | `IndexError`, `ValueError` |
| `reduce_shape:argmax` | `reduce-empty` | `ValueError` | `IndexError` | `ValueError` | `ValueError` | `ValueError` | none |
| `reduce_shape:argmax` | `reduce-empty-array` | none | none | none | none | none | `ValueError` |
| `reduce_shape:argmin` | `axis-not-integer` | `TypeError` | `TypeError` | `TypeError` | `TypeError` | `TypeError` | `TypeError` |
| `reduce_shape:argmin` | `axis-out-of-range` | `AxisError` | `IndexError` | `IndexError` | `IndexError` | `AxisError` | `IndexError`, `ValueError` |
| `reduce_shape:argmin` | `reduce-empty` | `ValueError` | `IndexError` | `ValueError` | `ValueError` | `ValueError` | none |
| `reduce_shape:argmin` | `reduce-empty-array` | none | none | none | none | none | `ValueError` |
| `reduce_shape:average` | `average-empty` | `ZeroDivisionError` | no counterpart | none | none | no counterpart | no counterpart |
| `reduce_shape:average` | `axis-out-of-range` | `AxisError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:average` | `axis-repeated` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:count_nonzero` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `reduce_shape:count_nonzero` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:max` | `axis-not-integer` | none | `IndexError`, `RuntimeError`, `TypeError` | none | none | none | none |
| `reduce_shape:max` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `reduce_shape:max` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:max` | `keepdims-no-axis` | none | `RuntimeError`, `TypeError` | none | none | none | none |
| `reduce_shape:max` | `reduce-empty` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:mean` | `axis-out-of-range` | `AxisError` | `IndexError` | `IndexError` | `IndexError` | `AxisError` | `IndexError` |
| `reduce_shape:mean` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:median` | `axis-not-integer` | none | `TypeError` | none | none | no counterpart | none |
| `reduce_shape:median` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | no counterpart | `IndexError` |
| `reduce_shape:median` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | no counterpart | `ValueError` |
| `reduce_shape:median` | `keepdims-no-axis` | none | `TypeError` | none | none | no counterpart | none |
| `reduce_shape:median` | `reduce-empty` | none | `IndexError` | `ValueError` | `ValueError` | no counterpart | `ValueError` |
| `reduce_shape:min` | `axis-not-integer` | none | `IndexError`, `RuntimeError`, `TypeError` | none | none | none | none |
| `reduce_shape:min` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `reduce_shape:min` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:min` | `keepdims-no-axis` | none | `RuntimeError`, `TypeError` | none | none | none | none |
| `reduce_shape:min` | `reduce-empty` | `ValueError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:nanargmax` | `axis-not-integer` | `TypeError` | no counterpart | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `reduce_shape:nanargmax` | `axis-out-of-range` | `AxisError` | no counterpart | `IndexError` | `IndexError` | no counterpart | no counterpart |
| `reduce_shape:nanargmax` | `reduce-empty` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanargmax` | `unclassified` | `AxisError`, `TypeError`, `ValueError` | no counterpart | none | none | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | `axis-not-integer` | `TypeError` | no counterpart | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | `axis-out-of-range` | `AxisError` | no counterpart | `IndexError` | `IndexError` | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | `reduce-empty` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanargmin` | `unclassified` | `AxisError`, `TypeError`, `ValueError` | no counterpart | none | none | no counterpart | no counterpart |
| `reduce_shape:nanmax` | `axis-out-of-range` | `AxisError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmax` | `axis-repeated` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmax` | `reduce-empty` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmean` | `axis-out-of-range` | `AxisError` | `IndexError`, `NotImplementedError` | `IndexError`, `ValueError` | `IndexError`, `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmean` | `axis-repeated` | `ValueError` | `NotImplementedError`, `RuntimeError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmedian` | `axis-not-integer` | none | `TypeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:nanmedian` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmedian` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmedian` | `keepdims-no-axis` | none | `TypeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:nanmedian` | `reduce-empty` | none | `IndexError` | none | none | no counterpart | no counterpart |
| `reduce_shape:nanmin` | `axis-out-of-range` | `AxisError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmin` | `axis-repeated` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanmin` | `reduce-empty` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanpercentile` | `axis-not-integer` | none | `TypeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:nanpercentile` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanpercentile` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanpercentile` | `reduce-empty-array` | none | `RuntimeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:nanprod` | `axis-out-of-range` | `AxisError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanprod` | `axis-repeated` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanquantile` | `axis-not-integer` | none | `TypeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:nanquantile` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanquantile` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanquantile` | `reduce-empty-array` | none | `RuntimeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:nanstd` | `axis-out-of-range` | `AxisError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanstd` | `axis-repeated` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nansum` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nansum` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanvar` | `axis-out-of-range` | `AxisError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:nanvar` | `axis-repeated` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:percentile` | `axis-not-integer` | none | `TypeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:percentile` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:percentile` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:percentile` | `quantile-empty` | `IndexError` | none | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `reduce_shape:percentile` | `reduce-empty-array` | none | `RuntimeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:percentile` | `unclassified` | `IndexError` | none | none | none | no counterpart | no counterpart |
| `reduce_shape:prod` | `axis-not-integer` | none | `TypeError` | none | none | none | none |
| `reduce_shape:prod` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `reduce_shape:prod` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:prod` | `keepdims-no-axis` | none | `TypeError` | none | none | none | none |
| `reduce_shape:ptp` | `axis-out-of-range` | `AxisError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:ptp` | `axis-repeated` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:ptp` | `reduce-empty` | `ValueError` | no counterpart | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:quantile` | `axis-not-integer` | none | `TypeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:quantile` | `axis-out-of-range` | `AxisError` | `IndexError`, `RuntimeError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:quantile` | `axis-repeated` | `ValueError` | none | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `reduce_shape:quantile` | `quantile-empty` | `IndexError` | none | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `reduce_shape:quantile` | `reduce-empty-array` | none | `RuntimeError` | none | none | no counterpart | no counterpart |
| `reduce_shape:quantile` | `unclassified` | `IndexError` | none | none | none | no counterpart | no counterpart |
| `reduce_shape:std` | `axis-out-of-range` | `AxisError` | `IndexError` | `IndexError` | `IndexError` | `AxisError` | `IndexError` |
| `reduce_shape:std` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:sum` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `reduce_shape:sum` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `reduce_shape:var` | `axis-out-of-range` | `AxisError` | `IndexError` | `IndexError` | `IndexError` | `AxisError` | `IndexError` |
| `reduce_shape:var` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `repeat` | `axis-out-of-range` | `AxisError` | `IndexError` | `IndexError`, `ValueError` | `IndexError`, `ValueError` | `AxisError` | `IndexError` |
| `repeat` | `negative-size` | `ValueError` | `IndexError`, `RuntimeError` | `TypeError` | `TypeError` | `ValueError` | `IndexError`, `ValueError` |
| `repeat` | `repeat-count` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | none |
| `repeat` | `repeat-one-count` | none | none | none | none | none | `TypeError` |
| `reshape` | `reshape-size` | `ValueError` | `RuntimeError` | `TypeError`, `ZeroDivisionError` | `TypeError`, `ZeroDivisionError` | `ValueError` | `ValueError` |
| `reshape` | `reshape-two-unknowns` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | `ValueError` | `ValueError` |
| `searchsorted` | `searchsorted-batch` | none | `RuntimeError` | none | none | none | none |
| `searchsorted` | `searchsorted-rank` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `squeeze` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError`, `ValueError` |
| `squeeze` | `axis-repeated` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `squeeze` | `squeeze-no-axis` | none | none | none | none | `ValueError` | none |
| `squeeze` | `squeeze-size` | `ValueError` | none | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `stack` | `axis-out-of-range` | `AxisError` | `IndexError` | `ValueError` | `ValueError` | `AxisError` | `IndexError` |
| `stack` | `join-empty` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `stack` | `stack-mismatch` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `swapaxes` | `axis-out-of-range` | `AxisError` | `IndexError` | `IndexError` | `IndexError` | no counterpart | `IndexError` |
| `tensordot` | `axis-out-of-range` | `IndexError` | `IndexError`, `RuntimeError` | `TypeError`, `ValueError` | `TypeError`, `ValueError` | `IndexError` | `IndexError`, `ValueError` |
| `tensordot` | `tensordot-size` | `ValueError` | `RuntimeError` | `TypeError`, `ValueError` | `TypeError`, `ValueError` | `ValueError` | `ValueError` |
| `tile` | `negative-size` | `ValueError` | `RuntimeError` | `MLIRError` | `MLIRError` | `ValueError` | `ValueError` |
| `tile` | `shape-not-a-tuple` | none | `TypeError` | none | none | none | none |
| `transpose` | `axis-out-of-range` | none | none | `ValueError` | `ValueError` | none | none |
| `transpose` | `axis-repeated` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | `ValueError` | `ValueError` |
| `transpose` | `transpose-count` | `ValueError` | `RuntimeError` | `TypeError`, `ValueError` | `TypeError`, `ValueError` | `ValueError` | `ValueError` |
| `vecdot` | `vecdot-axis` | none | none | none | none | `ValueError` | none |
| `vecdot` | `vecdot-batch` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `vecdot` | `vecdot-core` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |
| `vecdot` | `vecdot-scalar` | `ValueError` | none | `IndexError` | `IndexError` | `IndexError` | `ValueError` |
| `vstack` | `join-empty` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | no counterpart | no counterpart |
| `vstack` | `join-mismatch` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `vstack` | `join-rank` | `ValueError` | `RuntimeError` | `TypeError` | `TypeError` | no counterpart | no counterpart |
| `where` | `broadcast` | `ValueError` | `RuntimeError` | `ValueError` | `ValueError` | `ValueError` | `ValueError` |

### Element types

Cells compared with NumPy over the inputs both have: cells, cells that differ, cells with no call.

| Table | torch: cells, differ, no call | JAX, 32-bit: cells, differ, no call | JAX, 64-bit: cells, differ, no call | array-api-strict: cells, differ, no call | MLX: cells, differ, no call |
|---|---|---|---|---|---|
| unary | 867, 411, 153 | 1,003, 534, 17 | 1,003, 211, 17 | 736, 403, 224 | 784, 357, 176 |
| binary | 12,427, 5,447, 578 | 13,005, 5,145, 0 | 13,005, 1,566, 0 | 8,704, 4,544, 2,816 | 8,448, 1,737, 3,072 |
| reductions | 238, 91, 14 | 224, 143, 0 | 224, 46, 0 | 182, 47, 26 | 195, 103, 13 |
| methods | 0, 0, 602 | 182, 103, 420 | 182, 75, 420 | 0, 0, 559 | 0, 0, 559 |
| products | 1,734, 1,385, 0 | 1,734, 1,080, 0 | 1,734, 296, 0 | 1,024, 274, 512 | 1,280, 691, 256 |
| ints | 51,442, 27,693, 0 | 54,026, 26,062, 0 | 54,026, 12,848, 0 | 38,556, 16,900, 0 | 37,570, 11,420, 0 |
| result_type | 961, 394, 0 | 961, 589, 0 | 961, 112, 0 | 841, 469, 0 | 841, 317, 0 |
| result_type3 | 0, 0, 4,913 | 4,913, 3,775, 0 | 4,913, 906, 0 | 4,096, 3,207, 0 | 4,096, 2,793, 0 |
| can_cast | 196, 57, 0 | 196, 0, 0 | 196, 0, 0 | 169, 36, 0 | 169, 15, 0 |
| operators | 5,376, 1,911, 0 | 5,376, 1,491, 0 | 5,376, 270, 0 | 4,745, 2,002, 0 | 4,745, 798, 0 |
| zero_d | 20,160, 8,756, 0 | 20,160, 7,596, 0 | 20,160, 2,288, 0 | 15,795, 7,599, 1,755 | 15,210, 2,974, 2,340 |
| all | 93,401, 46,145, 6,260 | 101,780, 46,518, 437 | 101,780, 18,618, 437 | 74,848, 35,481, 5,892 | 73,338, 21,205, 6,416 |

#### torch

By what changes: refused where NumPy answers 37,033, narrower 5,929, answers where NumPy refuses 2,438, another type 495, wider 250.

| NumPy | torch | Cells | Tables | Example |
|---|---|---|---|---|
| bool | refused | 11,222 | ints 7,684, zero_d 1,509, binary 1,336, operators 666, unary 22, products 5 | `abs(bool)` |
| float64 | refused | 9,309 | ints 6,354, zero_d 1,281, binary 1,031, products 378, operators 140, unary 78, reductions 31, result_type 16 | `abs(py:float)` |
| float64 | float32 | 3,601 | ints 1,578, zero_d 984, binary 609, operators 237, unary 112, result_type 73, products 8 | `acos(int32)` |
| int64 | refused | 3,157 | ints 2,045, zero_d 484, binary 268, products 179, operators 134, result_type 20, unary 15, reductions 12 | `abs(py:int)` |
| float16 | refused | 2,496 | ints 2,158, zero_d 154, binary 142, products 30, operators 8, unary 4 | `frexp(bool (output 0))` |
| float32 | refused | 2,495 | ints 1,884, zero_d 306, binary 205, products 80, operators 18, unary 2 | `frexp(int16 (output 0))` |
| complex128 | refused | 2,385 | ints 836, zero_d 683, binary 361, products 354, operators 90, unary 36, result_type 20, reductions 5 | `acos(py:complex)` |
| uint64 | refused | 1,489 | ints 708, zero_d 357, binary 222, operators 119, products 53, result_type 18, unary 8, reductions 4 | `abs(uint64)` |
| uint32 | refused | 1,153 | ints 534, zero_d 279, binary 178, operators 95, products 41, result_type 14, unary 8, reductions 4 | `abs(uint32)` |
| int32 | refused | 922 | ints 320, zero_d 273, binary 147, operators 82, products 77, result_type 12, unary 11 | `frexp(bool (output 1))` |
| complex128 | complex64 | 864 | ints 260, zero_d 244, binary 177, operators 108, result_type 71, products 4 | `add(bool, py:complex)` |
| uint16 | refused | 847 | ints 390, zero_d 201, binary 134, operators 71, products 29, result_type 10, unary 8, reductions 4 | `abs(uint16)` |
| complex64 | refused | 761 | ints 312, zero_d 213, binary 124, products 72, operators 29, reductions 5, result_type 4, unary 2 | `rint(complex64)` |
| float64 | float16 | 638 | zero_d 364, binary 176, operators 56, result_type 34, products 8 | `add(int32, float16)` |
| refused | uint8 | 573 | ints 573 | `add(uint8, int -9223372036854775808)` |
| refused | int8 | 554 | ints 544, zero_d 10 | `add(int8, int -9223372036854775808)` |
| refused | int16 | 392 | ints 382, zero_d 10 | `add(int16, int -9223372036854775808)` |
| int16 | refused | 339 | ints 186, zero_d 87, products 41, binary 15, operators 10 | `fmax(int16, py:int)` |
| float32 | float16 | 334 | zero_d 196, binary 88, operators 28, result_type 18, products 4 | `add(int16, float16)` |
| float16 | float32 | 249 | unary 84, ints 56, zero_d 56, binary 53 | `acos(bool)` |
| refused | int32 | 230 | ints 220, zero_d 10 | `add(int32, int -9223372036854775808)` |
| int8 | refused | 204 | ints 108, zero_d 51, binary 25, products 11, operators 9 | `bitwise_left_shift(bool, bool)` |
| uint8 | refused | 158 | ints 95, zero_d 33, binary 15, products 11, operators 4 | `fmax(uint8, py:int)` |
| refused | uint16 | 136 | ints 136 | `bitwise_and(uint16, int -9223372036854775808)` |
| refused | complex128 | 124 | zero_d 76, binary 48 | `ldexp(bool, complex128)` |

55 more changes, of 1,513 cells, are in `tools/comparison.json`.

#### JAX, 32-bit

By what changes: narrower 29,204, refused where NumPy answers 10,958, answers where NumPy refuses 4,216, wider 1,249, another type 891.

| NumPy | JAX, 32-bit | Cells | Tables | Example |
|---|---|---|---|---|
| float64 | float32 | 13,948 | ints 6,188, zero_d 2,944, binary 2,365, result_type3 1,130, operators 505, products 302, unary 287, result_type 171, reductions 49, methods 7 | `abs(float64)` |
| complex128 | complex64 | 6,061 | result_type3 1,736, zero_d 1,410, ints 1,048, binary 841, products 386, operators 354, result_type 205, unary 68, reductions 8, methods 5 | `acos(complex128)` |
| int64 | int32 | 5,899 | ints 3,154, zero_d 1,147, binary 624, result_type3 332, operators 300, products 154, result_type 93, reductions 57, unary 28, methods 10 | `abs(int64)` |
| float64 | refused | 3,444 | ints 3,444 | `acos(int -9223372036854775808)` |
| bool | refused | 3,244 | ints 3,244 | `equal(bool, int -9223372036854775808)` |
| uint64 | uint32 | 1,743 | ints 636, zero_d 485, binary 264, operators 134, result_type3 91, products 54, result_type 40, reductions 15, unary 14, methods 10 | `abs(uint64)` |
| refused | complex64 | 1,264 | ints 492, zero_d 384, binary 372, unary 12, methods 4 | `deg2rad(complex64)` |
| float16 | float32 | 1,213 | ints 840, binary 138, zero_d 124, unary 111 | `acos(bool)` |
| float64 | float16 | 1,075 | zero_d 424, result_type3 228, binary 223, operators 64, products 64, ints 40, result_type 32 | `add(int32, float16)` |
| float16 | refused | 1,050 | ints 1,050 | `add(float16, int -2**1024 - 2**970 (about))` |
| float32 | refused | 960 | ints 960 | `add(float32, int -2**1024 - 2**970 (about))` |
| int64 | refused | 942 | ints 906, products 16, zero_d 16, reductions 4 | `argmax(complex64)` |
| float64 | int32 | 724 | zero_d 288, result_type3 180, binary 120, operators 56, products 48, result_type 32 | `add(int8, uint64)` |
| refused | uint32 | 664 | ints 664 | `add(uint32, int -2147483648)` |
| refused | uint8 | 628 | ints 628 | `add(uint8, int -2147483648)` |
| refused | int8 | 586 | ints 586 | `add(int8, int -2147483648)` |
| complex128 | refused | 553 | ints 552, reductions 1 | `median(complex128)` |
| float32 | float16 | 454 | zero_d 204, binary 100, result_type3 78, operators 32, products 24, result_type 16 | `add(int16, float16)` |
| refused | uint16 | 436 | ints 436 | `add(uint16, int -2147483648)` |
| uint64 | refused | 306 | ints 306 | `abs(int 9223372036854775808)` |
| refused | int16 | 302 | ints 302 | `add(int16, int -2147483648)` |
| refused | int32 | 284 | zero_d 120, binary 72, ints 52, operators 40 | `bitwise_and(int8, uint64)` |
| complex64 | refused | 241 | ints 240, reductions 1 | `median(complex64)` |
| not covered | refused | 102 | ints 102 | `abs(int -2**1024 - 2**970 (about))` |
| uint32 | refused | 92 | ints 92 | `add(uint32, int 2147483648)` |

29 more changes, of 303 cells, are in `tools/comparison.json`.

#### JAX, 64-bit

By what changes: narrower 6,368, answers where NumPy refuses 5,856, refused where NumPy answers 4,728, wider 1,491, another type 175.

| NumPy | JAX, 64-bit | Cells | Tables | Example |
|---|---|---|---|---|
| float64 | float32 | 3,808 | ints 1,860, zero_d 797, binary 584, result_type3 252, operators 119, unary 72, products 64, result_type 32, reductions 28 | `acos(int32)` |
| float64 | refused | 1,644 | ints 1,644 | `acos(int 9223372036854775808)` |
| bool | refused | 1,378 | ints 1,378 | `equal(int8, int -2**1024 - 2**970 (about))` |
| float16 | float32 | 1,261 | ints 898, binary 131, zero_d 124, unary 108 | `acos(bool)` |
| float64 | float16 | 1,087 | zero_d 424, result_type3 228, binary 223, operators 64, products 64, ints 52, result_type 32 | `add(int32, float16)` |
| complex128 | complex64 | 945 | result_type3 348, zero_d 268, binary 121, products 76, ints 52, operators 48, result_type 32 | `add(int32, complex64)` |
| refused | uint8 | 904 | ints 904 | `add(uint8, int -9223372036854775808)` |
| refused | complex128 | 900 | ints 424, binary 240, zero_d 226, unary 8, methods 2 | `deg2rad(complex128)` |
| refused | int8 | 862 | ints 862 | `add(int8, int -9223372036854775808)` |
| refused | uint16 | 712 | ints 712 | `add(uint16, int -9223372036854775808)` |
| refused | int16 | 578 | ints 578 | `add(int16, int -9223372036854775808)` |
| float16 | refused | 522 | ints 522 | `add(float16, int -2**1024 - 2**970 (about))` |
| refused | uint32 | 520 | ints 520 | `add(uint32, int -9223372036854775808)` |
| refused | complex64 | 508 | ints 212, zero_d 158, binary 132, unary 4, methods 2 | `deg2rad(complex64)` |
| float32 | refused | 480 | ints 480 | `add(float32, int -2**1024 - 2**970 (about))` |
| float32 | float16 | 454 | zero_d 204, binary 100, result_type3 78, operators 32, products 24, result_type 16 | `add(int16, float16)` |
| refused | uint64 | 420 | ints 420 | `add(uint64, int -9223372036854775808)` |
| refused | int32 | 304 | ints 304 | `add(int32, int -9223372036854775808)` |
| complex128 | refused | 301 | ints 276, products 12, zero_d 12, reductions 1 | `median(complex128)` |
| float16 | float64 | 192 | ints 182, binary 7, unary 3 | `rint(bool)` |
| uint64 | refused | 122 | ints 122 | `abs(int 9223372036854775808)` |
| complex64 | refused | 121 | ints 120, reductions 1 | `median(complex64)` |
| not covered | refused | 102 | ints 102 | `abs(int -2**1024 - 2**970 (about))` |
| refused | float64 | 57 | ints 52, binary 5 | `ldexp(int64, uint64)` |
| refused | float32 | 54 | ints 46, binary 8 | `ldexp(bool, uint64)` |

34 more changes, of 382 cells, are in `tools/comparison.json`.

#### array-api-strict

By what changes: refused where NumPy answers 35,017, answers where NumPy refuses 420, another type 44.

| NumPy | array-api-strict | Cells | Tables | Example |
|---|---|---|---|---|
| float64 | refused | 11,594 | ints 5,500, zero_d 2,466, binary 1,528, result_type3 1,171, operators 489, result_type 175, unary 166, products 70, reductions 29 | `abs(py:float)` |
| bool | refused | 11,351 | ints 6,492, zero_d 2,175, binary 1,727, operators 908, unary 43, products 4, reductions 2 | `abs(bool)` |
| complex128 | refused | 3,888 | result_type3 1,399, zero_d 788, ints 718, binary 471, operators 246, result_type 145, products 86, unary 33, reductions 2 | `acos(py:complex)` |
| int64 | refused | 2,640 | ints 2,158, zero_d 197, binary 85, result_type3 73, operators 46, products 42, unary 16, result_type 13, reductions 10 | `abs(py:int)` |
| float32 | refused | 2,041 | ints 804, zero_d 607, binary 300, result_type3 150, operators 80, unary 50, result_type 40, products 8, reductions 2 | `acos(int16)` |
| float16 | refused | 1,046 | ints 768, zero_d 124, binary 78, unary 76 | `acos(bool)` |
| complex64 | refused | 840 | result_type3 240, zero_d 240, ints 142, binary 108, operators 60, result_type 40, products 8, reductions 2 | `add(bool, complex64)` |
| int32 | refused | 274 | zero_d 123, result_type3 48, binary 34, ints 28, operators 24, products 8, result_type 8, unary 1 | `reciprocal(int32)` |
| uint64 | refused | 240 | zero_d 105, binary 34, ints 30, result_type3 30, operators 24, products 8, result_type 8, unary 1 | `reciprocal(uint64)` |
| int16 | refused | 230 | zero_d 105, binary 34, result_type3 30, operators 24, ints 20, products 8, result_type 8, unary 1 | `reciprocal(int16)` |
| int8 | refused | 219 | zero_d 102, binary 43, operators 29, ints 12, result_type3 12, products 8, result_type 8, unary 5 | `conj(bool)` |
| uint32 | refused | 198 | zero_d 99, binary 34, operators 24, result_type3 24, products 8, result_type 8, unary 1 | `reciprocal(uint32)` |
| uint16 | refused | 186 | zero_d 93, binary 34, operators 24, result_type3 18, products 8, result_type 8, unary 1 | `reciprocal(uint16)` |
| uint8 | refused | 174 | zero_d 87, binary 34, operators 24, result_type3 12, products 8, result_type 8, unary 1 | `reciprocal(uint8)` |
| refused | float64 | 106 | zero_d 70, ints 36 | `add(float64, int 2**1024 - 2**970 (about))` |
| not covered | refused | 96 | ints 96 | `abs(int -2**1024 - 2**970 (about))` |
| refused | complex128 | 80 | zero_d 66, ints 14 | `add(complex128, int 2**1024 - 2**970 (about))` |
| refused | float32 | 54 | ints 36, zero_d 18 | `add(float32, int 2**1024 - 2**970 (about))` |
| refused | int64 | 38 | zero_d 38 | `vecdot(int8, 0d:int64)` |
| True | False | 36 | can_cast 36 | `can_cast(bool, int8)` |
| refused | complex64 | 36 | zero_d 22, ints 14 | `add(complex64, int 2**1024 - 2**970 (about))` |
| refused | bool | 32 | ints 32 | `equal(float32, int 2**1024 - 2**970 (about))` |
| refused | int32 | 26 | zero_d 26 | `vecdot(int8, 0d:int32)` |
| refused | int16 | 14 | zero_d 14 | `vecdot(int8, 0d:int16)` |
| refused | uint64 | 14 | zero_d 14 | `vecdot(uint8, 0d:uint64)` |

12 more changes, of 28 cells, are in `tools/comparison.json`.

#### MLX

By what changes: narrower 11,569, refused where NumPy answers 8,154, answers where NumPy refuses 1,035, wider 298, another type 149.

| NumPy | MLX | Cells | Tables | Example |
|---|---|---|---|---|
| float64 | float32 | 6,607 | ints 3,188, zero_d 1,349, binary 990, result_type3 368, operators 345, unary 187, products 80, result_type 64, reductions 36 | `abs(py:float)` |
| bool | refused | 2,283 | ints 2,276, products 3, zero_d 3, operators 1 | `inner(bool, bool)` |
| float64 | refused | 2,201 | ints 1,350, result_type3 601, products 105, zero_d 96, result_type 47, unary 2 | `positive(py:float)` |
| int64 | int32 | 2,090 | ints 1,956, binary 57, reductions 24, zero_d 24, operators 17, unary 12 | `abs(py:int)` |
| complex128 | complex64 | 1,754 | ints 468, zero_d 390, binary 315, result_type3 300, operators 160, products 50, result_type 40, unary 31 | `acos(py:complex)` |
| complex128 | refused | 969 | result_type3 619, ints 108, products 105, zero_d 90, result_type 45, unary 2 | `expm1(py:complex)` |
| float64 | float16 | 756 | zero_d 312, result_type3 172, binary 136, operators 64, products 40, result_type 32 | `add(int32, float16)` |
| refused | complex64 | 601 | zero_d 210, ints 208, binary 120, operators 55, unary 8 | `deg2rad(complex64)` |
| float16 | refused | 560 | ints 498, result_type3 54, result_type 8 | `add(float16, int -2**1024 - 2**970 (about))` |
| float32 | refused | 560 | ints 438, result_type3 114, result_type 8 | `add(float32, int -2**1024 - 2**970 (about))` |
| complex64 | refused | 393 | result_type3 264, ints 108, result_type 20, unary 1 | `expm1(complex64)` |
| int64 | refused | 392 | products 114, zero_d 111, result_type3 73, ints 52, operators 31, result_type 9, unary 2 | `positive(py:int)` |
| float32 | float16 | 346 | zero_d 156, binary 68, result_type3 54, operators 32, products 20, result_type 16 | `add(int16, float16)` |
| refused | uint64 | 342 | ints 342 | `add(uint64, int -9223372036854775808)` |
| float16 | float32 | 278 | ints 90, unary 87, zero_d 62, binary 39 | `acos(bool)` |
| uint64 | refused | 208 | ints 106, result_type3 30, products 27, zero_d 27, operators 14, result_type 4 | `inner(bool, uint64)` |
| int32 | refused | 162 | result_type3 48, products 45, zero_d 45, operators 20, result_type 4 | `inner(bool, int32)` |
| int16 | refused | 102 | result_type3 30, products 27, zero_d 27, operators 14, result_type 4 | `inner(bool, int16)` |
| not covered | refused | 96 | ints 96 | `abs(int -2**1024 - 2**970 (about))` |
| uint32 | refused | 82 | result_type3 24, products 21, zero_d 21, operators 12, result_type 4 | `inner(bool, uint32)` |
| uint16 | refused | 62 | result_type3 18, products 15, zero_d 15, operators 10, result_type 4 | `inner(bool, uint16)` |
| refused | int32 | 46 | ints 46 | `pow(bool, int -9223372036854775808)` |
| int8 | refused | 42 | result_type3 12, products 9, zero_d 9, operators 8, result_type 4 | `inner(bool, int8)` |
| uint8 | refused | 42 | result_type3 12, products 9, zero_d 9, operators 8, result_type 4 | `inner(bool, uint8)` |
| int64 | float32 | 28 | ints 26, unary 2 | `reciprocal(int64)` |

35 more changes, of 203 cells, are in `tools/comparison.json`.

#### Each library against itself

A 0-d operand: the cells of the `zero_d` table that are not the cell of the same call with a 1-element array in the 0-d operand's place; a product's are apart, since `matmul` and `vecdot` take no operand without axes where they take one of one element. An operator: the cells of the `operators` table that are not the cell of the operator's function, `add` for `+` and `matmul` for `@`.

| Library | A 0-d operand changes a cell: of a ufunc | of a product | An operator differs from its function: with a Python number | with arrays alone |
|---|---|---|---|---|
| NumPy | 0 of 16,128 | 1,176 of 4,032 | 0 of 1,596 | 0 of 3,780 |
| torch | 3,351 of 34,776 | 1,438 of 8,694 | 389 of 2,394 | 21 of 8,463 |
| JAX, 32-bit | 0 of 41,400 | 2,718 of 10,350 | 0 of 2,622 | 0 of 10,143 |
| JAX, 64-bit | 0 of 41,400 | 2,718 of 10,350 | 0 of 2,622 | 0 of 10,143 |
| array-api-strict | 0 of 13,455 | 1,008 of 2,340 | 75 of 1,482 | 72 of 3,263 |
| MLX | 0 of 14,112 | 1,176 of 3,360 | 375 of 1,596 | 575 of 3,780 |

#### The types NumPy does not have

torch, `result_type` of an array of the type with an array of another:

- `bfloat16`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `bfloat16` → bfloat16; with `float16`, `float32` → float32; with `float64` → float64; with `complex64`, `complex32` → complex64; with `complex128` → complex128; with `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused.
- `complex32`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `float16`, `complex32` → complex32; with `uint16`, `uint32`, `uint64`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused; with `float32`, `complex64`, `bfloat16` → complex64; with `float64`, `complex128` → complex128.
- `float8_e4m3fn`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused; with `float8_e4m3fn` → float8_e4m3fn.
- `float8_e5m2`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused; with `float8_e5m2` → float8_e5m2.
- `float8_e4m3fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e5m2`, `float8_e5m2fnuz`, `float8_e8m0fnu` → refused; with `float8_e4m3fnuz` → float8_e4m3fnuz.
- `float8_e5m2fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e8m0fnu` → refused; with `float8_e5m2fnuz` → float8_e5m2fnuz.
- `float8_e8m0fnu`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `complex32`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz` → refused; with `float8_e8m0fnu` → float8_e8m0fnu.

JAX, 32-bit, `result_type` of an array of the type with an array of another:

- `bfloat16`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `bfloat16` → bfloat16; with `float16`, `float32`, `float64` → float32; with `complex64`, `complex128` → complex64; with `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e4m3fn`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e4m3fn` → float8_e4m3fn; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e5m2`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e5m2` → float8_e5m2; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e4m3fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e4m3fnuz` → float8_e4m3fnuz; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e5m2fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e5m2fnuz` → float8_e5m2fnuz; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e4m3b11fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e4m3b11fnuz` → float8_e4m3b11fnuz; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e3m4`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e3m4` → float8_e3m4; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e4m3`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e4m3` → float8_e4m3; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e8m0fnu` → refused.
- `float8_e8m0fnu`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e8m0fnu` → float8_e8m0fnu; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3` → refused.

JAX, 64-bit, `result_type` of an array of the type with an array of another:

- `bfloat16`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `bfloat16` → bfloat16; with `float16`, `float32` → float32; with `float64` → float64; with `complex64` → complex64; with `complex128` → complex128; with `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e4m3fn`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e4m3fn` → float8_e4m3fn; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e5m2`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e5m2` → float8_e5m2; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e4m3fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e4m3fnuz` → float8_e4m3fnuz; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e5m2fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e5m2fnuz` → float8_e5m2fnuz; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e4m3b11fnuz`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e4m3b11fnuz` → float8_e4m3b11fnuz; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e3m4`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e3m4`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e3m4` → float8_e3m4; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e4m3`, `float8_e8m0fnu` → refused.
- `float8_e4m3`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e4m3` → float8_e4m3; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e8m0fnu` → refused.
- `float8_e8m0fnu`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `float8_e8m0fnu` → float8_e8m0fnu; with `float16`, `float32`, `float64`, `complex64`, `complex128`, `bfloat16`, `float8_e4m3fn`, `float8_e5m2`, `float8_e4m3fnuz`, `float8_e5m2fnuz`, `float8_e4m3b11fnuz`, `float8_e3m4`, `float8_e4m3` → refused.

MLX, `result_type` of an array of the type with an array of another:

- `bfloat16`: with `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`, `uint32`, `uint64`, `bfloat16` → bfloat16; with `float16`, `float32` → float32; with `float64` → float64; with `complex64` → complex64.

### Every public name

The 118 names of `shaperules.__all__`:

- **Measured** (43): `arg_reduce` (through the grid of `reduce_shape` (`argmax`, `argmin`)), `broadcast`, `broadcast_arrays`, `broadcast_pair` (through the grid of `broadcast`), `broadcast_to`, `can_cast` (through element types), `clip`, `column_stack`, `concatenate`, `cumulative`, `diff`, `dot`, `dstack`, `DTYPES` (through element types), `dtypes` (through element types), `expand_dims`, `hstack`, `index`, `inner`, `like`, `matmul`, `moveaxis`, `outer`, `pad`, `product_dtype` (through element types), `reduce` (through the grid of `reduce_shape` (`sum`, `max`, `mean`)), `reduce_dtype` (through element types), `reduce_shape`, `repeat`, `reshape`, `result_type` (through element types), `searchsorted`, `squeeze`, `stack`, `swapaxes`, `tensordot`, `tile`, `transpose`, `ufunc_dtype` (through element types), `ufunc_dtypes` (through element types), `vecdot`, `vstack`, `where`.
- **Neutral, with no library behaviour** (46): `ANY`, `ANY_RUN`, `AnyDim`, `as_shape`, `Case`, `Cases`, `cases`, `Condition`, `Dim`, `dim`, `DimLike`, `dims`, `Doubt`, `Edit`, `Facts`, `facts`, `Floor`, `fmt`, `fmt_shape`, `Form`, `forms`, `fresh`, `IntArray`, `is_known`, `Known`, `Mask`, `Outcome`, `parse`, `PolyForm`, `Refusal`, `Refused`, `Repair`, `RuleError`, `Run`, `Shape`, `shape`, `ShapeLike`, `ShapeRefused`, `ShapeUnknown`, `Sizes`, `Split`, `substitute`, `substitute_shape`, `sym`, `Unknown`, `UnsupportedArgument`.
- **Not measured** (29): `Adapter`, `AdapterOp`, `AdapterStep`, `argpartition`, `argwhere`, `Bindings`, `Dialect`, `EdgeEdit`, `flatnonzero`, `FoundRule`, `function_shape`, `functions`, `GraphRepair`, `Layout`, `layout`, `library`, `match_pair`, `match_shapes`, `nonzero`, `normalize_axes`, `normalize_axis`, `partition`, `reduce_shape_names`, `repair_graph`, `repairs`, `requires`, `slice_length`, `StepEdit`, `synthesize_adapter`.

<!-- End of the generated part. -->

[issue #31]: https://github.com/sofeikov/shaperules/issues/31
