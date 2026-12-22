# The three answers

Every rule returns one of three objects. Together they are the type `Outcome`. This page says what each one claims, what an `Unknown` carries for a caller that wants more than "it depends", and how to read an answer in code.

| Answer | Fields | What it claims |
|---|---|---|
| **Known**{ .sr-known } | `value` | NumPy succeeds and gives exactly this result, for every assignment of the names. |
| **Refused**{ .sr-refused } | `refusal` | NumPy raises, for every assignment of the names. |
| **Unknown**{ .sr-unknown } | `reason`, `likely` | Nothing. The result depends on sizes the rule was not told. |

An assignment gives every name a non-negative integer. "For every assignment" includes the awkward ones: a name that is 0, a name that is 1, two names with the same value.

`Known` and `Refused` are proofs, and a caller can act on either. What to do with an `Unknown` depends on the caller: [Writing a client](clients.md) works through one that asks NumPy and one that reads `likely`.

```python
>>> import shaperules as sr

```

## Known

`Known.value` is the result. For a shape rule it is a shape, for `broadcast_pair`, `match_pair` and `slice_length` it is one size, and for the element-type rules it is a name such as `'float32'`, a tuple of names, or a `bool`.

```python
>>> sr.matmul((2, "n"), ("n", 5))
Known(value=(2, 5))

```

The product of a `(2, n)` matrix and an `(n, 5)` matrix is `(2, 5)` whatever `n` is, so the answer is `Known` although `n` is not.

## Refused

`Refused.refusal` is a `Refusal`:

| Field | Holds |
|---|---|
| `kind` | A stable identifier of the check that failed, such as `'broadcast'` or `'axis-out-of-range'`. Branch on this. |
| `message` | The reason in words. `str(refusal)` gives the same text. |
| `raises` | The name of the exception NumPy raises on a single-fault call: `'ValueError'`, `'IndexError'`, `'AxisError'`, `'TypeError'`, `'OverflowError'` (a Python int that does not fit its type, `int-overflow`, or a shape-text or `tile` product past `intp`, `argument-overflow`) or `'ZeroDivisionError'` (`average` of an empty result, `average-empty`). [Refusals](../reference/refusals.md) gives the exception of each kind. Under [JAX](jax.md#the-exceptions) and [torch](torch.md#the-exceptions) it is the class that library raises, such as `'RuntimeError'`. |
| `axis` | The axis at fault, for a refusal about one axis, else `None`: the axis as written for `'axis-out-of-range'` and `'axis-repeated'`, and the axis where the sizes disagree for `'broadcast'` and the joins, counted from the end for the two that broadcast. It is `None` for these where each axis fits on its own and no sizes fit them all at once: the message lists the axes. A caller that writes its own message reads it here. |
| `sizes` | The sizes that met and never fit, for a refusal about sizes, else `()`. |
| `measured` | True when `raises` was read from a library's generated tables for these element types, and not given by the rule. It is left out of the repr and of `==`. |

```python
>>> answer = sr.reduce((4, 5), axis=2)
>>> answer.refusal.kind
'axis-out-of-range'
>>> answer.refusal.raises
'AxisError'
>>> print(answer.refusal)
axis 2 is out of bounds for an array of 2 dimensions

```

`AxisError` is `numpy.exceptions.AxisError`. It is a subclass of both `ValueError` and `IndexError`.

The message is written by shaperules and is not NumPy's message. A client that wants to show NumPy's own words makes the call and lets NumPy raise. Every `kind` is listed in the [refusals reference](../reference/refusals.md).

A refusal can be proven with names in the shapes. `n + 2` and `n + 3` are never equal, and neither can be 1:

```python
>>> sr.broadcast(("n + 2",), ("n + 3",)).refusal.kind
'broadcast'

```

## Unknown

`Unknown` means the rule could prove neither of the other two. `reason` says what the answer depends on.

```python
>>> answer = sr.matmul((2, "n"), ("m", 5))
>>> answer.reason
'the inner sizes of the product must be equal: n and m'

```

With every size a plain integer, a shape rule answers `Unknown` only where the shapes do not decide what NumPy does. The answer then turns on the element type, as `nanmean` of an array with no axes does, or on the NumPy version, as `median` over no axes with an empty axis kept does. [Shape rules](shape-rules.md#reduce_shape) shows both. Everywhere else the tests require a `Known` or a `Refused` when every size drawn is an integer.

### The likely reading

`Unknown.likely` is for a caller that wants a best reading all the same. It is what holds once the doubt is set aside:

- the call is assumed to be valid;
- no name is assumed to be 0 or 1, or equal to another name.

`likely` is a `Known`, a `Refused`, or `None` when there is no single best reading. It is not a proof. The three cases, on one axis of a broadcast:

```python
>>> sr.broadcast(("n",), (3,)).likely
Known(value=(3,))

>>> sr.broadcast(("n",), ("m",)).likely is None
True

>>> sr.broadcast(("n",), ("n - 1",)).likely.refusal.kind
'broadcast'

```

In the first, the call is valid only when `n` is 3 or 1, and the result is `(3,)` both times. In the second, the call is valid when the two are equal or when one of them is 1, and the result is `(n,)` in some of those cases and `(m,)` in others, so there is no one reading. In the third, the sizes are never equal, and the call works only when `n` is 1 or 2. For any other `n` it raises, so the likely reading is a refusal.

A call that fits only where a name is 0 or 1 is likely refused for the same reason, whichever rule makes the check: an axis of 0 against one of `n`, an inner size 1 against `n`, `squeeze` of an axis of size `n`, `n` elements into `(n, n)`, an axis of `n*m` against one of 7, a reduction with no identity over an axis of `2 - m`, which is empty at `m = 2`, the one size where neither name is 0 or 1:

```python
>>> sr.broadcast((0,), ("n",)).likely.refusal.kind
'broadcast'
>>> sr.squeeze(("n", 3), 0).likely.refusal.kind
'squeeze-size'
>>> sr.reshape(("n",), ("n", "n")).likely.refusal.kind
'reshape-size'
>>> sr.broadcast(("n*m",), (7,)).likely.refusal.kind
'broadcast'
>>> sr.reduce(("2 - m",), None, needs_elements=True).likely.refusal.kind
'reduce-empty'

```

A check that refuses unless the array is empty reads the other way. `repeat` and `tile` refuse a negative count only for an array with an element, so on an axis of `2 - m` the likely reading is the result, and on an axis of `n` it is the refusal. Under [facts](facts.md), a name they fix is read as its value, and a name they hold below 2 cannot be read as 2 or more, so the likely reading takes nothing from it. One element into `(-1, k)` fits only at `k = 1`, so it is likely refused, but with `k <= 1` it is likely the result:

```python
>>> sr.repeat(("2 - m",), -1, axis=0).likely
Known(value=(0,))
>>> sr.repeat(("n",), -1, axis=0).likely.refusal.kind
'negative-size'
>>> sr.reshape((1,), (-1, "k")).likely.refusal.kind
'reshape-size'
>>> sr.fmt_shape(sr.reshape((1,), (-1, "k"), facts=sr.Facts().at_most("k", 1)).likely.value)
'(?, k)'

```

Sizes that are never equal at any assignment are refused outright where neither can be 1, as `2*n` and `2*m + 1` are, one even and the other odd:

```python
>>> sr.broadcast(("2*n",), ("2*m + 3",)).refusal.kind
'broadcast'

```

A likely reading is wrong for some assignments by construction. Slicing off the first row gives `n-1` rows unless there are no rows to begin with:

```python
>>> answer = sr.index(("n", 4), slice(1, None))
>>> answer.reason
'the slice selects n-1 elements only when the axis, of size n, is long enough'
>>> sr.fmt_shape(answer.likely.value)
'(n-1, 4)'

```

At `n = 0` NumPy gives `(0, 4)`, and `n-1` would be -1. So a client that must match NumPy cannot act on `likely`. A type checker can, because `(n-1, 4)` is what the author of `a[1:]` means.

### The doubts, axis by axis

The likely reading is one policy. A caller with a policy of its own reads `doubts` and `partial` in its place. A rule that answers `Unknown` because sizes met and it could not say whether they fit lists each such place as a `Doubt`, and gives the shape of the result with a `Doubt` at each axis it could not decide:

```python
>>> answer = sr.broadcast(("m", 2), ("n",), ("k", "n"))
>>> for doubt in answer.doubts:
...     print(doubt.kind, doubt.axis, [sr.fmt(size) for size in doubt.sizes], doubt.likely)
broadcast -2 ['m', 'k'] None
broadcast -1 ['2', 'n'] Known(value=2)

>>> answer.partial == answer.doubts
True

```

Both axes are in doubt here. In a matrix product the inner sizes leave no axis in the result, so their doubt is in `doubts` and not in `partial`:

```python
>>> answer = sr.matmul(("b", "n", "k"), ("b", "m", "p"))
>>> [doubt.kind for doubt in answer.doubts]
['matmul-core']
>>> [sr.fmt(size) for size in answer.partial]
['b', 'n', 'p']

```

A `Doubt` has the kind of the refusal it would be if the sizes turned out not to fit, the sizes that met, the axis as that refusal counts it, and its own likely reading. That reading follows the policy above: where the sizes fit only where one of them is 1, as `n` and `n - 1` do, or only where a name is 0 or 1, as `0` and `n` do, the likely reading of that axis is the refusal:

```python
>>> doubt = sr.broadcast(("n",), ("n - 1",)).doubts[0]
>>> doubt.likely.refusal.kind
'broadcast'
>>> sr.broadcast((0,), ("n",)).doubts[0].likely.refusal.kind
'broadcast'

```

Every rule whose answer turns on sizes that may not fit gives doubts:

- the broadcasts: `broadcast`, `broadcast_pair`, `match_pair`, `broadcast_arrays`, `broadcast_to`, `where` and `clip`;
- `matmul` and the products: `dot`, `inner`, `vecdot` and `tensordot`;
- the joins: `concatenate`, `stack`, `hstack`, `vstack`, `dstack` and `column_stack`;
- `index`, for its masks and index arrays.

Each doubt's kind is the refusal the rule would give, such as `dot-core`, `tensordot-size` or `join-mismatch`. An `Unknown` of another sort, such as a size that may be 0, has none, and its `partial` is `None`. The doubts are not in the repr of an `Unknown`, which shows the reason and the likely reading.

### The cases

The reason says in words what the answer depends on. `cases` says it as data: for which sizes the call works, and what it returns then. Each case is a condition on the names and the answer where it holds, and exactly one holds at every assignment:

```python
>>> answer = sr.broadcast(("n",), (3,))
>>> for case in answer.cases.expanded():
...     print(case.when, "->", case.then)
n == 3 or n == 1 -> Known(value=(3,))
n != 1 and n != 3 -> Refused(refusal=Refusal(kind='broadcast', ...))

```

A case can be a full answer where `likely` is a guess. Slicing off the first row is `n-1` rows, or none at all:

```python
>>> for case in sr.index(("n", 4), slice(1, None)).cases.expanded():
...     print(case.when, "->", sr.fmt_shape(case.then.value))
n >= 1 -> (n-1, 4)
n == 0 -> (0, 4)

```

#### Writing a guard

`cases.valid` is the condition under which NumPy does not raise. It prints as a Python expression over the names, so a client that wants a run-time check for what was not proven writes it into the code:

```python
>>> answer = sr.broadcast(("n", "m"), (3, 4))
>>> guard = answer.cases.valid
>>> print(guard)
(n == 3 or n == 1) and (m == 4 or m == 1)
>>> print(f"assert {guard}, 'a does not broadcast with b'")
assert (n == 3 or n == 1) and (m == 4 or m == 1), 'a does not broadcast with b'

```

A name Python does not read as one, such as the length of a mask that `fresh` named `k#1`, is printed between backticks, `` `k#1` == 3 ``. Python refuses that text, where it would read `k#1 == 3` as `k` and the rest as a comment; a `display` given to `guard.text(display)` names it for the program.

The guard can also be checked without printing it, at the sizes a program meets:

```python
>>> guard.holds({"n": 1, "m": 4}), guard.holds({"n": 2, "m": 4})
(True, False)

```

#### Places in doubt

The two axes above are two places, each with its own cases, joined by "and". `cases.splits` lists them, and `cases.parts` is the result with a `Split` at each:

```python
>>> [len(split.cases) for split in answer.cases.splits]
[2, 2]

```

They are not multiplied out, so a call with many axes in doubt has many short lists, not one long one. `expanded()` multiplies them out for a caller that wants one list.

#### Facts and branches

`condition.under(facts)` says whether facts settle a condition: True, False, or None when they do not. `cases.under(facts)` drops the cases the facts rule out, and a rule given facts answers with the one case they leave:

```python
>>> answer = sr.reshape(("n",), (2, -1))
>>> for case in answer.cases.expanded():
...     print(case.when, "->", case.then)
n % 2 == 0 -> Known(value=(2, ...))
n % 2 != 0 -> Refused(refusal=Refusal(kind='reshape-size', ...))
>>> sr.fmt_shape(answer.cases.under(sr.Facts().at_least("n", 4).at_most("n", 4)).value)
'(2, n//2)'

```

The other way, a test the code makes becomes facts for the branch it guards. `as_facts` turns a condition into `Facts` where facts can say it — bounds, `n != c`, `d % c == 0`, `b == 2*c`, and those joined by "and" — and answers None where they cannot, as for `n == 1 or n == 3`, `n % 2 != 0` or `n != m`:

```python
>>> answer = sr.index(("n", 4), 0)
>>> for case in answer.cases.expanded():
...     print(case.when, "->", case.then)
n >= 1 -> Known(value=(4,))
n == 0 -> Refused(refusal=Refusal(kind='index-out-of-bounds', ...))
>>> branch = answer.cases.splits[0].cases[0].when   # inside `if n >= 1:`
>>> sr.index(("n", 4), 0, facts=branch.as_facts())
Known(value=(4,))

```

!!! note "The cases are a trial"

    `broadcast` (and `where`, `clip` and `broadcast_arrays`, which are broadcasts), `broadcast_to`, `matmul`, `dot`, `inner`, `vecdot`, `tensordot`, `concatenate`, `stack`, `hstack`, `vstack`, `column_stack`, `dstack`, the reductions that need an element (`reduce`, `arg_reduce`, `reduce_shape`), `diff`, `tile`, `repeat`, `pad`, `index` with integers and slices, `squeeze`, `reshape`, and `partition` and `argpartition` for their `kth` write them. Every other rule leaves `cases` as None, and so do these where a size is `ANY` or a shape holds a run of axes. They are written the first time they are read, since writing them costs more than the rule. The design and its limits are in [Cases: design](../internals/cases.md).

## Reading an answer in code

The three classes are frozen dataclasses. Tell them apart with `isinstance` or with a `match` statement:

```python
>>> def describe(answer):
...     match answer:
...         case sr.Known(value):
...             return f"known: {sr.fmt_shape(value)}"
...         case sr.Refused(refusal):
...             return f"refused ({refusal.kind}): NumPy raises {refusal.raises}"
...         case sr.Unknown(likely=sr.Known(value)):
...             return f"unknown, likely {sr.fmt_shape(value)}"
...         case sr.Unknown(reason=reason):
...             return f"unknown: {reason}"

>>> describe(sr.matmul((2, "n"), ("n", 5)))
'known: (2, 5)'
>>> describe(sr.matmul((2, 3), (4, 5)))
'refused (matmul-core): NumPy raises ValueError'
>>> describe(sr.matmul((2, 3), ("n", 5)))
'unknown, likely (2, 5)'
>>> describe(sr.matmul((2, "n"), ("m", 5)))
'unknown: the inner sizes of the product must be equal: n and m'

```

Answers compare with `==`, which is convenient in tests:

```python
>>> sr.result_type("int8", "uint8") == sr.Known("int16")
True
>>> sr.broadcast(("n", 1), (3,)) == sr.Known(sr.shape("n", 3))
True

```

## unwrap and best

Two methods cover the common ways of using an answer without matching on it.

`unwrap` is for a caller that accepts proofs only. It returns the value of a `Known` and raises for the other two: `ShapeRefused` for a `Refused`, `ShapeUnknown` for an `Unknown`. Both are subclasses of `RuleError`.

```python
>>> sr.broadcast((3, 1), (4,)).unwrap()
(3, 4)

>>> sr.broadcast((3,), (4,)).unwrap()
Traceback (most recent call last):
    ...
shaperules.outcome.ShapeRefused: shapes (3,) (4,) do not broadcast: they disagree at axis -1

>>> sr.broadcast(("n",), ("m",)).unwrap()
Traceback (most recent call last):
    ...
shaperules.outcome.ShapeUnknown: sizes at axis -1 must be equal or 1: n and m

```

`ShapeRefused` carries the refusal and `ShapeUnknown` carries the reason:

```python
>>> try:
...     sr.broadcast((3,), (4,)).unwrap()
... except sr.ShapeRefused as error:
...     print(error.refusal.kind, error.refusal.raises)
broadcast ValueError

```

`best` is for a caller that wants a value where there is one to be had. It returns the value of a `Known`, the likely value of an `Unknown` whose likely reading is a `Known`, and `None` otherwise.

```python
>>> sr.broadcast((3, 1), (4,)).best()
(3, 4)
>>> sr.broadcast(("n",), (3,)).best()
(3,)
>>> sr.broadcast(("n",), ("m",)).best() is None
True
>>> sr.broadcast((3,), (4,)).best() is None
True

```

`best` returns `None` for a refusal and for a doubt with no likely value alike. A caller that needs to tell those apart matches on the answer.

## Answers and exceptions

A rule answers `Refused` when the library would raise for the shapes or element types given. On a call with one fault, `refusal.raises` names the exact exception class the library raises; on a call that violates two or more rules at once, the rule returns `Refused` for one of those faults without promising which fault the library checks first. It raises an exception itself when the question is malformed: a size that is negative, a formula that does not parse. An argument in a form the rules do not support—such as a float, a `bool`, a `np.bool_`, a `np.uint64`, a NumPy array, an integer outside the rule's supported range, a generator, a set or a string for an index item—raises `sr.UnsupportedArgument`, a `TypeError`, before the rule reads anything: [Supported arguments](../reference/arguments.md) lists the forms each kind of argument takes across the shape rules, `shaperules.dtypes` and `shaperules.layout`. The helpers outside the rules (`dim`, `sym`, `Run`, `fresh`, `as_shape`, `fmt`, `substitute`, `parse`, `IntArray`, `Mask`, `Layout` and `Facts`) enforce the same exact types, raising `TypeError` for an unsupported type and `ValueError` for a malformed value.

```python
>>> sr.reduce((3,), axis=True)
Traceback (most recent call last):
    ...
shaperules.outcome.UnsupportedArgument: reduce: axis must be None, an int or signed/small NumPy integer in [-2**31, 2**31 - 1], or a tuple of them, not bool True

>>> sr.index((3,), "x")
Traceback (most recent call last):
    ...
shaperules.outcome.UnsupportedArgument: index: key must be an index item (an int or NumPy integer in intp, a Python bool, a slice of integers, forms or None, None, ..., an IntArray, a Mask, or a non-empty flat list of plain ints or plain bools) or a tuple of them, not str 'x'

>>> sr.slice_length(3, slice(None, None, 0))
Traceback (most recent call last):
    ...
ValueError: slice step cannot be zero

```

## Next

- [Writing a client](clients.md): which answers to act on, for a client at run time and for a static one.
- [Facts about names](facts.md): what a caller knows about the names, given to a rule.
- [Refusals](../reference/refusals.md): every `kind`, with the exception it names.
- [Design](../internals/design.md): why there are three answers and not two.
