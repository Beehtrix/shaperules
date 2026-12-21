# Runs of axes: design

This page records how runs of axes are built, why, and what comes after the trial. How to use them is in the guide, under [Runs of axes](../guide/runs.md).

## What a run is

`("*B", "n", 3)` is some axes, then `n`, then 3. `B` names a tuple of sizes of any length, zero included. It is the same tuple wherever the name appears, as a size name is the same integer wherever it appears.

The three answers keep their meaning. `Known` and `Refused` hold for every length of every run and every assignment of every size. Anything less is `Unknown`.

Most library code is written for any number of leading axes, and a static client meets it as a `TypeVarTuple`: numty writes `F64[*Ts, K]`. Before runs, no rule could be asked about such an array, and `numpy.linalg`, `numpy.fft` and `einsum` with `...`, all "any leading axes, then a core", had nothing to be written on.

## Settled axes

One rule decides what can be proven:

> An axis is settled when it falls in the sizes written before the run, counted from the front, or in the sizes written after it, counted from the back.

In `(m, *B, n)`, axis 0 is `m` and axis -1 is `n` at every length of `B`. Axis 1 is the first size of `B`, or `n` when `B` is empty, so it is not settled. A rule that needs only settled axes answers as it would without a run. A rule that needs one that is not settled answers `Unknown` and names the axis.

How each rule in the trial applies it:

- **`broadcast`** aligns shapes at the last axis, so the sizes after each run, as far as the shortest of them reaches, are compared as any sizes are. If every shape that holds a run holds the same named run with as many sizes after it, the runs line up, and the sizes before them broadcast against each other. A shape without a run that is longer than those sizes reaches into the run. When the part that reaches in is all 1s, it stretches to the run if the run, with the sizes before it, is at least as long. That is a proof when the [rank facts](#facts-about-a-run) say so, and otherwise `Unknown` with that reading as `likely`. Anything else that meets a run, such as a size other than 1, a second run, or the same run at other axes, leaves the rank of the result unknown. The answer is `Unknown` with no likely reading, and its `Doubt` names the first axis, from the back, where a size of the run meets something.
- **`broadcast_to`** counts the sizes after a run from the back, as `broadcast` does. A size of the array that reaches the target's run fits it only as a 1, which is `Known` where the target has axes enough for the array at every length of the run. The array's own run fits a target that holds the same run with as many axes after it. Anything else is `Unknown`, most likely the target ([#99](https://github.com/sofeikov/shaperules/issues/99)). **`where`, `clip` and `broadcast_arrays`** broadcast their operands through `broadcast`, and take runs as it does.
- **`matmul`** needs each operand's last two axes after its run. Then the operand is a stack of matrices for every length of the run. The leading axes go through the same broadcasting with runs.
- **`dot`, `inner`, `vecdot` and `tensordot`** need each axis summed to be settled: in an operand with no run, or before or after the run. `dot` sums the last-but-one axis of `b`, which is settled only with two sizes after the run. An axis summed that could be out of range while the run is short gives `Unknown`, as does one in range at every length that falls in the run, though a pair after it that never fits is still refused. The result keeps the other axes of both operands for `dot`, `inner` and `tensordot`, so with a run in each it would hold two runs and is `Unknown`; `vecdot` broadcasts them with runs. Under a library whose `dot` takes only vectors, an operand with a run has one axis for some lengths of it, so that is `Unknown` unless the sizes written already make two. Under one whose `vecdot` broadcasts first, the operands broadcast whole with runs and the axis summed must be settled in the result.
- **The reductions** take settled axes. `axis=None` reduces the run too and leaves no axes. With `keepdims=True` and `axis=None`, the run would become as many 1s as it has axes, which has no spelling, so the answer is `Unknown`.
- **`index`** gives the items before `...` the sizes before the run, and the items after it the sizes after the run, counted from the back. Index arrays, masks, lists and bools take axes around the run as integers and slices do, and the run is among the axes `...` stands for, whatever its length. Their result goes where it would without the run: in their place when they stand together, and in front when anything separates them, `...` included, so `index((7, *Ts), IntArray((k,)))` is `(k, *Ts)`. An item or an array that would take an axis of the run gives `Unknown`, as an array in a key with no `...` on `(*B, 5)` does ([#92](https://github.com/sofeikov/shaperules/issues/92)). Positions on an empty axis are refused only where the result provably holds an element, which a run never proves.
- **`swapaxes`, `moveaxis`, `expand_dims`** take settled axes, and put new or moved axes at settled places of the result: an axis of the result counted from the front must land before the run, and one counted from the back after it. `transpose` reorders the run itself, so it answers `Unknown` but still refuses fewer axes than the sizes written.
- **`outer`** flattens both operands, and the number of elements of a shape with a run has no spelling, so it answers `Unknown` with the rank of its result, two, and `ANY` for an operand with a run, unless a size of 0 beside the run makes it `Known` ([#99](https://github.com/sofeikov/shaperules/issues/99)).
- **`stack` and `concatenate`** take shapes that hold one named run at the same place, with as many sizes after it. The sizes are met column by column as without runs, and the joined axis is settled. Shapes that hold the same run with different numbers of other axes are refused: their ranks differ at every length of the run. A run in one shape and none, or another run, in the next can still give one rank, so those stay `Unknown`.

## The questions and the answers taken

**1. Where the run lives.** In the tuple: `Run("B")` beside the sizes. `Shape` is `tuple[Dim | Run, ...]`, still one type, and a shape without a run is exactly what it was. `Sizes` is `tuple[Dim, ...]`, the type of a shape that has none. The other way, a second shape type and a second set of rules, would write every rule twice.

A rule that has not learned runs reads its shapes with `dims.ranked`, which raises `RunNotModelled` for a run. The `uses_facts` decorator, and the helper that undecorated rules use, turn that into `Unknown("<rule> does not take a run of axes yet: ...")`. So rules move over one at a time, and none is ever wrong about a run. Constructors that are not answers raise the error instead: `Layout`, `c_order`, `f_order`, `IntArray` and `Mask`.

This is breaking for a client that walks a `Known` shape and takes every entry for a size, but only once it passes a run in. Type checkers see it earlier: `Shape` now admits a `Run`, and code that needs sizes says `Sizes`.

**2. How many runs in one shape.** One. `(*A, *B)` has no fixed place for anything after `*A`, and PEP 646 allows one unpacked `TypeVarTuple` per tuple for the same reason. `as_shape` raises for two. A result that would need two, as `broadcast` of `(*B, n)` and `(*C, n)`, is `Unknown`.

**3. The number of elements.** Not built in the trial. `ravel` of `(*B, n)` and `reshape` to `(*B, -1)` need the product of a run as a size. The answer to build is an atom of `PolyForm` for it, `prod(*B)`, beside names and `Floor`, so that there is still one algebra. It is 1 for an empty run and can be 0. With it:

- `reshape` and `ravel` of a shape with a run have an answer: `(*B, n)` to `(-1,)` is `(prod(*B)*n,)`, and to `(*B, -1)` it keeps the run.
- "no size of `B` is 0" can be stated as a fact on the atom, and the reductions over a whole run that need an element can be proven.

It costs a third kind of atom in the canonical form, a substitution that takes a run's sizes, and the oracle's work to evaluate it. Until then those rules answer `Unknown`.

**4. Looking inside a run.** Not in the trial. `matmul(("*B", "k"), ("k",))` and `matmul(("*B", "k"), ("k", "m"))` are now answered directly because their results (`(*B,)` and `(*B, m)`) are rank-invariant for every length of `B`. Other cases such as `broadcast(("*B",), ("*B", "k"))` still need a proof by cases: `B` empty, or `B` with its last size taken out under a fresh name, `(*B', b)`. Each case has a known place for every axis. The cost:

- every rule that splits does its work twice, once per case;
- the answers must be joined back into a spelling with `*B`, so the second case's `(*B', b)` must be read as `(*B,)`;
- most splits leave a condition on `b`, as in `broadcast(("*B",), ("*B", "k"))`, valid when `B` is empty or its last size is `k` or 1. Nothing can state that as a fact yet.

So splitting pays once facts can speak about the sizes inside a run. The trial answers `Unknown`.

**5. A result that drops one end of a run.** `Unknown`. `reduce(("*B", "n"), axis=0)` with `rank_at_least("B", 1)` removes the first size of `B`. `B` without it has no spelling. It would need a run defined as a slice of another run, `B[1:]`, with its own algebra.

**6. Spelling in text.** `"*B, n, 3"` is `(Run("B"), "n", 3)`, and `"*?"` is `ANY_RUN`. `fmt_shape` prints the same, and `as_shape` reads it back. A run name has no spaces and does not start with `*`.

Reading text shapes was fixed along the way. `as_shape("(0, m*(m//2))")` stripped every parenthesis at both ends, the closing one of the last size too. Now one outer pair is stripped, and only when it encloses the whole text.

**7. The fast path.** A run is not an integer, so integer shapes take the path they took before. `as_shape` reads the sizes in one pass, and reads runs only when a size is refused. A rule checks for a run by type in one C loop, `Run in map(type, shape)`. `tools/benchmark.py` shows the times of 0.6.0, within the noise between runs.

## Facts about a run

A run can have no axes, as a name can be 0, and the matching fact is `Facts().rank_at_least("B", c)`: `B` has at least `c` axes. `broadcast` reads it where a shape of 1s reaches into a run. `Facts.holds(sizes, runs=...)` checks a run's length against it, for the oracle and for a client that checks an answer against a real array.

`ANY_RUN`, the run nothing is known about, is never taken for the same axes as another run, itself included. Facts cannot be stated about it.

## How it is checked

As the shape rules are: [Checked against NumPy](checked-against-numpy.md). On top of the sizes 0 to 3 for each name, the oracle in `tests/oracle.py` gives each run every tuple of length 0 to 3 with sizes 0 to 3, which is 85 tuples. Length 3 is where `matmul` first broadcasts a leading axis. With two runs in one example that is too many, so each run is given every tuple of length 0 to 2, 21 of them, and one tuple of length 3 drawn by Hypothesis.

A `Known` or a `Refused` answer is held to the real NumPy call at every one of those assignments that the facts allow. The likely reading of an `Unknown` is checked at large sizes, with runs of length 3. A run written `*H` in a test is given to the rule as `ANY_RUN` and to NumPy as each tuple, so a rule that takes `ANY_RUN` for anything in particular fails.

`tests/test_runs.py` holds each rule in the trial to NumPy this way. It also has the first reproduction of numty#411: the three revealed shapes of the `multinomial` code are `Known`, and the three wrong returns are `Unknown` with the axis named. Eleven bugs planted in the trial rules were each caught by these tests: in the rank fact of `broadcast`, settled axes, placing new axes, `index`, the core of `matmul`, the joins, `ANY_RUN` taken for itself, and a reduction over a whole run.

## Not in the trial

These answer `Unknown` for a run, or raise for one, and follow later:

- `reshape`, and `cumulative` with `axis=None`: need the product of a run (question 3). `outer` answers `Unknown` with the rank of its result, two, and `ANY` for an operand with a run.
- `cumulative` along an axis: no new design. It is settled axes, as `dot`, `inner`, `tensordot` and `vecdot` now are.
- `squeeze`, `hstack`, `vstack`, `dstack`, `column_stack` and the functions of `shaperules.functions`. Most depend on the rank, as `np.atleast_2d` does, and want the cases of question 4.
- Layouts: the strides of a run's axes would be a run of strides.

## Next

In order of what the clients need:

1. The product of a run (question 3), for `reshape`, `ravel`, the size `outer` leaves as `ANY`, and the reductions that need an element.
2. `squeeze` with an axis.
3. `einsum` with `...`, `numpy.linalg` and `numpy.fft`, written once, for any leading axes.
4. Facts about the sizes in a run, and then splitting a run by cases (question 4).
5. Layouts with a run.
