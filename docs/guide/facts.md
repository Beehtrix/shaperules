# Facts about names

A name stands for any size, 0 included, and a proof holds for every one of them. So `a[0]` on an axis of size `n` is not proven: it fails when `n` is 0. A client often knows more than that. An axis is never empty, a batch has at most 64 rows, a mask selects at most the elements of its axis.

A `Facts` object holds that knowledge. Every shape rule takes it as `facts=`, and so do the rules of [`shaperules.layout`](layouts.md), [`repairs`](repairs.md) and the comparisons of `shaperules.dims`. An answer that was `Unknown` for want of a bound becomes a proof:

```python
>>> import shaperules as sr
>>> f = sr.Facts().at_least("n", 1)
>>> sr.index(("n", 4), 0)
Unknown(reason='index 0 needs n to be at least 1', likely=Known(value=(4,)))
>>> sr.index(("n", 4), 0, facts=f)
Known(value=(4,))
>>> sr.reduce_shape("max", ("n", 3), axis=0, keepdims=False, facts=f)
Known(value=(3,))

```

With facts, `Known` and `Refused` hold for every assignment the facts allow. An assignment that breaks them is not the rule's concern. Without facts every shape rule answers as it always has.

The element-type rules (`result_type`, `can_cast`, `ufunc_dtype`, `ufunc_dtypes`, `reduce_dtype`, `product_dtype` and `dtypes.ufunc_method_dtype`) take no facts, since an element type depends on no size.

## Stating facts

`Facts()` holds none. Each method returns a new object with one more fact, so facts are built by chaining and can be shared freely:

| Method | Fact |
|---|---|
| `at_least(name, c)` | `name >= c`, for an integer `c` |
| `at_most(name, c)` | `name <= c`, for an integer `c` |
| `at_most(name, size)` | `name <= size`, for a size over other names, such as `"n"`, `"2*n"` or `"n - 1"` |
| `equal(name, c)` | `name == c`, for an integer `c`: `at_least` and `at_most` it |
| `equal(name, other)` | `name == other`, for another name: `at_most` it both ways |
| `equal(name, size)` | `name == size`, for a formula over other names, such as `"2*c"` or `"m + 1"` |
| `not_equal(name, c)` | `name != c`, for an integer `c`; `name != 0` is stored as `name >= 1` |
| `not_equal(name, other)` | `name != other`, for another name, stored in alphabetical order |
| `multiple_of(name, c)` | `c` divides `name` (`name % c == 0`), for a positive integer `c` |
| `rank_at_least(run, c)` | the [run of axes](runs.md) `run` has at least `c` axes |

A name is given as text or as the size `sym` or `fresh` returned. Integer bounds follow the same exact scalar integer rules as the shape rules ([Supported arguments](../reference/arguments.md)): a plain Python `int` or a signed or small unsigned NumPy integer scalar (`bool`, `np.bool_`, `IntEnum`, `np.uint64`, NumPy arrays and `__index__` objects raise `TypeError`). A name's facts apply wherever it appears, in any formula:

```python
>>> f = sr.Facts().at_least("n", 1).at_most("k", 5)
>>> f
Facts(n >= 1, k <= 5)
>>> sr.fmt_shape(sr.index(("n", 4), slice(1, None), facts=f).unwrap())
'(n-1, 4)'
>>> sr.fmt_shape(sr.index(("k",), slice(0, 5), facts=f).unwrap())
'(k,)'

```

Two `Facts` with the same facts are equal and hash alike, whatever the order they were stated in. A `Facts` pickles, to send it to a worker process or keep it in a cache, and `copy` returns the object itself, since it cannot change.

## What the facts imply

When the facts are stated, the bounds they imply are worked out. `k >= 3` with `k <= n` makes `n` at least 3, `n != 0` is stored as `n >= 1`, `n >= 1` with `n != 1` makes `n` at least 2, and `n >= 1` with `4` dividing `n` makes `n` at least 4:

```python
>>> f = sr.Facts().at_least("k", 3).at_most("k", "n")
>>> f.low("n"), f.high("k")
(3, None)
>>> sr.Facts().not_equal("n", 0)
Facts(n >= 1)
>>> sr.Facts().at_least("n", 1).multiple_of("n", 4).low("n")
4

```

Facts that contradict each other raise `shaperules.facts.Contradiction`, a `ValueError`, then, rather than give a rule nothing to prove things about — whether two bounds cross, a fixed size fails a divisor (`n == 6` and 4 divides `n`), or two equalities clash (`b == 2*c` and `b == 3`):

```python
>>> sr.Facts().at_least("k", 3).at_most("k", "n").at_most("n", 2)
Traceback (most recent call last):
    ...
shaperules.facts.Contradiction: the facts contradict each other: n would be at least 3 and at most 2

```

A fact `name <= size` is followed into the facts about the names of the size, so a contradiction through a difference of names is found too: `n <= m - k` with `m <= k` makes `n` at most `k - k`, which is 0:

```python
>>> sr.Facts().at_least("n", 1).at_most("n", "m - k").at_most("m", "k")
Traceback (most recent call last):
    ...
shaperules.facts.Contradiction: the facts contradict each other: n would be at least 1 and at most 0

```

The check is sound and not complete, as the bounds below are: facts it accepts may still allow no assignment, but the bounds it gives each name never have a least above the greatest.

## A name fixed to a value

Bounds alone do not see that `n*m` is `m` when `n` is 1, or that `b` is even when `b == 2*c`: the interval of `n*m - m` is not $[0, 0]$. A name the facts fix, to an integer, to another name or to a formula over other names, is written as its value before any proof, so every rule uses it:

```python
>>> one = sr.Facts().at_least("n", 1).at_most("n", 1)
>>> sr.dims.equal(sr.parse("n*m"), sr.sym("m"), facts=one)
True
>>> sr.fmt_shape(sr.broadcast(("n*m",), ("m",), facts=one).unwrap())
'(m,)'
>>> same = sr.Facts().equal("n", "m")
>>> same
Facts(n <= m, m <= n)
>>> sr.fmt_shape(sr.reshape(("n", "k"), ("m*k",), facts=same).unwrap())
'(k*m,)'
>>> twice = sr.Facts().equal("b", "2*c")
>>> sr.fmt_shape(sr.reshape(("b",), (2, -1), facts=twice).unwrap())
'(2, b//2)'
>>> sr.fmt_shape(sr.squeeze(("b", 3), facts=twice).unwrap())
'(b, 3)'

```

A size fixed to 1 stretches as a 1 does in every broadcast, `broadcast_to`, `broadcast_pair` and the leading axes of `matmul` included. So does a size the bounds leave only 1 or the value a size beside it is fixed to: with `n == 0` and `m <= 1`, `m` is 0 or 1, and the two broadcast to `n` at every assignment:

```python
>>> sr.broadcast_to(("n",), (3,), facts=one)
Known(value=(3,))
>>> sr.fmt(sr.broadcast_pair("n", "m", facts=sr.Facts().equal("n", 0).at_most("m", 1)).unwrap())
'n'

```

A name is fixed to an integer when its least and greatest size are that integer, however the facts said so, to another name when each is at most the other, and to a formula when `equal` sets it; a condition `n == m` or `b == 2*c` of a rule's [cases](answers.md#the-cases) gives the same facts through `Condition.as_facts`. Names fixed to one another are written as the first of them in alphabetical order. Where two sizes are one size only by the facts, as `n*m` and `m` above, the answer gives the one written without a fixed name, the first where both have one; it is always one of the sizes given, and a size the facts were not needed for stays as it was written. `Facts.simplify(size)` writes a size as the proofs see it:

```python
>>> sr.fmt(same.simplify("n*k - m"))
'k*m-m'
>>> sr.fmt(twice.simplify("b + 1"))
'2*c+1'

```

## Not equal and divisibility

Two facts say what bounds cannot: `not_equal(name, value)` rules out one integer or another name, and `multiple_of(name, c)` says `c` divides `name`. `squeeze` reads `n != 1` to keep an axis (or refuse an explicit `axis=0`), `broadcast` refuses two names at least 2 that differ, `reshape` with `-1` reads a divisor to settle the hole, and `Cases.under(facts)` drops the cases either rules out:

```python
>>> sr.fmt_shape(sr.squeeze(("n", 3), facts=sr.Facts().not_equal("n", 1)).unwrap())
'(n, 3)'
>>> sr.squeeze(("n", 3), axis=0, facts=sr.Facts().not_equal("n", 1)).refusal.kind
'squeeze-size'
>>> sr.broadcast(("n",), ("m",), facts=sr.Facts().at_least("n", 2).at_least("m", 2).not_equal("n", "m")).refusal.kind
'broadcast'
>>> sr.fmt_shape(sr.reshape(("d",), (4, -1), facts=sr.Facts().multiple_of("d", 4)).unwrap())
'(4, d//4)'
>>> attn = sr.Facts().multiple_of("d", 4).at_least("b", 1).at_least("s", 1)
>>> sr.fmt_shape(sr.reshape(("b", "s", "d"), ("b", "s", 4, -1), facts=attn).unwrap())
'(b, s, 4, d//4)'

```

`Condition.as_facts` returns these facts too, so the whole condition of a branch such as `if n != 1:`, `if n != m:` or `assert d % 4 == 0` becomes `Facts`:

```python
>>> sr.cases.compare("n", "!=", 1).as_facts()
Facts(n != 1)
>>> sr.cases.compare("n", "!=", "m").as_facts()
Facts(m != n)
>>> sr.cases.divides("d", 4).as_facts()
Facts(d % 4 == 0)
>>> sr.cases.compare("b", "==", "2*c").as_facts()
Facts(b == 2*c)

```

## A mask's length

The number of elements a `Mask` selects is a name of its own, and nothing ties it to the mask's shape. Stating that it is at most the size of the axis makes the rest of the axis, `n - k`, a size that is never negative:

```python
>>> n = sr.sym("n")
>>> mask = sr.Mask((n,))
>>> rest = sr.index((n,), ~mask).unwrap()[0]
>>> sr.dims.bounds(rest)
(None, None)
>>> sr.dims.bounds(rest, sr.Facts().at_most(mask.length, n))
(0, None)

```

## Where the facts are read

Every proof about sizes goes through a few checks in `shaperules.dims`: `at_least`, `at_most`, `never_negative`, `never_positive`, `can_be`, `equal`, `unequal` and `bounds`. Each takes `facts=` too. Called from inside a rule they read the rule's facts, so a client that writes its own rule on top of these checks gets the facts by calling it from a rule, or by passing them.

The bounds are worked out one name at a time, with each `name <= size` fact tried in place of the name. They are sound and not complete: a chain of `name <= size` facts is followed two steps, and a product of two names is bounded only by the bounds of each.

`Facts.holds(sizes)` says whether an assignment satisfies the facts, for a client or a test that checks an answer against a real run. `holds(sizes, runs={"B": (2, 3)})` checks the length of each run given too. Each size is an integer that is not negative, as `substitute` takes it: a float or a bool raises `TypeError`, and a negative integer `ValueError`.

```python
>>> f = sr.Facts().at_least("n", 1).at_most("k", "n")
>>> f.holds({"n": 4, "k": 2}), f.holds({"n": 0, "k": 0})
(True, False)

```

## Next

- [The three answers](answers.md#facts-and-branches): the cases of an `Unknown` become facts for the branch that tests them.
- [Runs of axes](runs.md#a-run-can-be-empty): `rank_at_least`, for a run that has an axis.
- [Layouts](layouts.md): facts settle whether a view is contiguous, and whether two views overlap.
- [API reference](../reference/api.md#facts): each method of `Facts`.
