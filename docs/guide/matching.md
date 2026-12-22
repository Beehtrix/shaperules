# Matching shapes

The rules answer before a call, from shapes with names in them. A client that holds the arrays has the other half: concrete shapes, `(8, 6)` and `(3, 16)`, and the shapes the code was written for, `(batch, 2*c)` and `(c, out)`. It asks whether the arrays fit, and what the names are if they do. `sr.match_shapes` answers that, with the same three answers a rule gives.

```python
>>> import shaperules as sr
>>> sr.match_shapes(
...     {"x": ("batch", "2*c"), "w": ("c", "out")},
...     {"x": (8, 6), "w": (3, 16)},
... )
Known(value=Bindings(dims={'batch': 8, 'c': 3, 'out': 16}, runs={}))

```

A runtime checker, a guard that a type checker writes for a function, or a lazy array layer that records calls each needs this, and each would otherwise write it again. It is arithmetic over the shapes alone: no NumPy, no other library, nothing run.

## The answers

The patterns and the concrete shapes are two mappings with the same operand names. A pattern is anything `as_shape` reads; a concrete shape is a tuple or a list of integers, as `arr.shape` is.

- `Known(Bindings(...))`: every name is bound, every run of axes too, and every axis holds under the bindings. `Bindings.dims` maps each name to its size and `Bindings.runs` each run's name to its axes, both read-only and sorted by name.
- `Refused(refusal)`: no sizes of the names make the shapes fit. The refusal's `kind` starts with `match-`, and its message names the operand, the axis, the size or formula expected, the size found and the binding it conflicts with.
- `Unknown(reason)`: the shapes fit for some sizes, and they do not fix every name. The reason names the names left, the axes that hold them and the names bound so far. There is no likely reading, since no one set of sizes is more likely than another.

```python
>>> print(sr.match_shapes(
...     {"x": ("batch", "2*c"), "w": ("c", "out")},
...     {"x": (8, 5), "w": (3, 16)},
... ).refusal)
x axis 1: 5 is not 2*c for any size c: c would be 5/2
>>> sr.match_shapes({"x": ("a + b",)}, {"x": (5,)})
Unknown(reason='the shapes do not fix a, b: x axis 0 is 5 = a+b', likely=None)

```

A missing or an extra operand, a concrete shape that is not a tuple or a list, or a size that is not an integer is a mistake in the call, not a mismatch: it raises `ValueError` or `TypeError`, as the other functions of the library do.

## How each axis is matched

The rank comes first. A pattern without a run must have as many axes as the shape. One with a run must have at most as many, and the run takes the axes between those written before it, counted from the front, and those written after it, counted from the back. Every operand's rank is checked before any size.

Then the operands are read in order, each axis from the first:

- An integer must be the size. `ANY`, written `"?"`, takes any size and binds nothing.
- A name takes the size the first time it is met, and must be that size wherever it is met again, in any operand.
- A formula whose names are all bound is evaluated, and must be the size. A formula that is negative under its bindings, as `n - 1` is at `n = 0`, is refused.
- A formula of one name not yet bound, `2*n`, `n + 1`, `2*n - 1`, is solved for that name: the size less the constant must be a multiple of the factor, and the name must not come out negative.
- Any other formula waits for its names to be bound by other axes, and is tried again each time a name is. One that no sizes of its names can give is refused at once: `a + b + 2` is never 1, and `2*a + 2*b` is never odd.

```python
>>> patterns = {"x": ("*B", "n", "2*c"), "w": ("c", "out")}
>>> sr.match_shapes(patterns, {"x": (4, 7, 8, 6), "w": (3, 16)})
Known(value=Bindings(dims={'c': 3, 'n': 8, 'out': 16}, runs={'B': (4, 7)}))
>>> print(sr.match_shapes(patterns, {"x": (4, 7, 8, 6), "w": (4, 16)}).refusal)
w axis 0: 4 is not c, with c = 3 from x axis 3
>>> print(sr.match_shapes({"x": ("n", "n + 1")}, {"x": (3, 5)}).refusal)
x axis 1: 5 is not n+1, which is 4 with n = 3 from x axis 0
>>> sr.match_shapes({"x": ("a + b",), "y": ("a",)}, {"x": (5,), "y": (2,)})
Known(value=Bindings(dims={'a': 2, 'b': 3}, runs={}))

```

The last needed both operands: `a + b` waited until `y` bound `a`, and then fixed `b`.

Axes that still wait once no name can be bound are solved together. A name is bound where only one size fits it. A product of names, `h*w`, or a division, `(n + 1)//2`, often fits several sizes, and then the answer is `Unknown`.

```python
>>> sr.match_shapes({"x": ("a + b", "a - b")}, {"x": (10, 2)})
Known(value=Bindings(dims={'a': 6, 'b': 4}, runs={}))
>>> sr.match_shapes({"x": ("a*a",)}, {"x": (9,)})
Known(value=Bindings(dims={'a': 3}, runs={}))
>>> type(sr.match_shapes({"x": ("h*w",)}, {"x": (12,)})).__name__
'Unknown'

```

## Runs of axes

A named run, `*B`, takes its axes the first time it is met and must be the same tuple wherever it is met again, as a name must be one size. `ANY_RUN`, written `"*?"`, takes any axes and binds nothing. A shape holds at most one run, so where its axes start and stop is fixed by the rank of the concrete shape.

```python
>>> print(sr.match_shapes({"x": ("*B", "n"), "y": ("*B", "n")}, {"x": (2, 3), "y": (3, 3)}).refusal)
y: *B is (3,), not (2,) from x
>>> sr.match_shapes({"x": ("*?", "n")}, {"x": (1, 2, 3)})
Known(value=Bindings(dims={'n': 3}, runs={}))

```

## Sizes already known, and facts

`known` gives sizes already bound, from the scope the shapes come from: a class's sizes, or the arguments of a function whose result is being checked. `known_runs` does the same for runs. Each is checked like a binding of the patterns, a conflict names it, and each is in the result.

```python
>>> print(sr.match_shapes({"out": ("batch", "out")}, {"out": (8, 15)}, known={"batch": 8, "out": 16}).refusal)
out axis 1: 15 is not out, with out = 16 from known

```

`facts` takes [facts about the names](facts.md). The bindings must keep to them, as `Facts.holds` checks them; under an `Unknown`, the names bound so far must. Where axes still wait, the facts help to solve them, so a name in a pattern can be bound with their help. A name the facts fix but no pattern holds is not in the result.

```python
>>> print(sr.match_shapes({"x": ("n",)}, {"x": (0,)}, facts=sr.Facts().at_least("n", 1)).refusal)
n = 0 from x axis 0 breaks Facts(n >= 1)
>>> sr.match_shapes({"x": ("a + b",)}, {"x": (5,)}, facts=sr.Facts().equal("a", 2))
Known(value=Bindings(dims={'a': 2, 'b': 3}, runs={}))

```

## The refusals

Each refusal is shaperules' own, not a library's, and names `ValueError` in `raises`, the class a runtime checker would raise. `axis` is the axis of the concrete shape, counted from the front, and `sizes` the size expected and the size found, for the kinds about one axis. [Refusals](../reference/refusals.md#matching-shapes) lists the kinds.

```python
>>> refusal = sr.match_shapes({"x": ("batch", "2*c"), "w": ("c", "out")}, {"x": (8, 5), "w": (3, 16)}).refusal
>>> refusal.kind, refusal.axis, sr.fmt(refusal.sizes[0]), refusal.sizes[1]
('match-divisible', 1, '2*c', 5)

```

## Next

- [Runs of axes](runs.md): how a run is written and which axes it settles.
- [Facts about names](facts.md): the facts `match_shapes` checks the bindings against.
- [Writing a client](clients.md): a lazy array layer and a type checker as clients of the rules.
- [API reference](../reference/api.md#matching-shapes): `match_shapes` and `Bindings`.
