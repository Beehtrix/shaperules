# From tested to proven

A `Known` answer claims that NumPy returns its shape at every assignment of the names. The rules are written to be proofs of that, and [Checked against NumPy](checked-against-numpy.md) holds them to NumPy at the sizes 0 to 3. That is evidence. It is not a second proof, since a claim can be right at 0 to 3 and wrong later.

For three rules, `broadcast`, `index` with integers and slices, and `reduce`, the tests now do more. For each question they compute a finite set of assignments such that agreeing with NumPy on all of them means agreeing with NumPy at every assignment. Then the test is the second proof. This page states what that rests on, the theorem and its proof, and what is outside it. The code is in `tests/deciding.py` and `tests/test_deciding.py`.

Sizes are quoted as the library writes them, in code: `(n+1)//2`. In the formulas `//` is floor division, written with floor brackets: $\lfloor (n+1)/2 \rfloor$.

## Why the sizes 0 to 3 are not enough

The small sizes miss two things.

**Pieces they never enter.** NumPy's result changes where a size crosses a constant: 1 for broadcasting, the bound of a slice, the integer of an index. A size such as `k-3` is 0 at every size of `k` up to 3, so the tests never saw it be 1. A size such as `m//4+1` reaches 4, the length that `a[3]` needs, only at $m = 12$, past the limit of 12 the tests set on a size.

**Formulas that agree on small sizes and differ later.** The number of rows of `np.sum(a, axis=0)` for an `(n, 2*m+1)` array is `2*m+1`. A wrong rule that answered `2*m+1+m//4` would agree with NumPy at $m = 0, 1, 2, 3$ and be wrong from 4 on. `test_the_example_of_the_issue` makes that claim: the small sizes accept it, the deciding set refuses it at $m = 4$.

## What is trusted: what NumPy compares

For each NumPy call the test writes down which comparisons NumPy makes on the sizes of the operands. This is `Compares` in `tests/deciding.py`:

- for each axis, the constants $c$ for which NumPy may ask $s < c$ of its size $s$ (asking $s = c$ is asking $s < c$ and $s < c + 1$);
- for each axis, a divisor $q$, the step of a slice; 1 elsewhere;
- the pairs of axes whose sizes NumPy compares with each other.

A **piece** is a set of operand sizes on which every one of these comparisons comes out the same.

> **Assumption.** On one piece, NumPy either raises one class of exception throughout, or returns a shape of one rank whose every axis is a constant or one formula
>
> $$\left\lfloor \frac{a s + b}{q} \right\rfloor$$
>
> of one operand size $s$, with $q$ that axis's divisor.

This is the one thing trusted about NumPy. For the calls of the trial:

| Call | What it compares |
|---|---|
| `np.broadcast_shapes` | Each size with 1. The sizes that meet on one axis, with each other. |
| `np.sum` | Nothing. |
| `np.max` | Each size with 0. |
| `a[i]` | The size of the axis `i` takes with `i + 1` (with `-i` when `i` is negative). |
| `a[start:stop:step]` | The size of the axis it takes with each bound (`b + 1`, or `-b` when negative) and with `abs(start) + abs(stop) + 1`. The length divides by `abs(step)`. |
| A key with more indices than axes, or two `...` | Nothing: it is refused whatever the sizes. |

Each line is a function beside the rule's test, and each is tested on its own at large sizes, which the rules cannot be:

- `test_what_broadcast_compares`: up to four sizes, each of 0 to 5, 8, 9, 57, 58 and 1000, in every combination.
- `test_what_one_index_compares`: every integer from -5 to 5 and every slice with bounds from -6 to 6 or `None` and steps -3 to 3, at every size of the axis up to 80 and at 1000 and 1001.
- `test_what_index_compares` and `test_what_reduce_compares`: keys and axes as the property tests draw them, on up to three axes of sizes up to 40 and 60.

Each groups the results by piece and asserts one exception class or one formula per axis in each. Leaving out a constant fails them: without `abs(start) + abs(stop) + 1`, `a[-6:5]` has length $11 - s$ on part of a piece and 0 on the rest.

## Which questions

A question is in the argument when:

1. **Every size is increasing**: every term but the constant has a positive coefficient. Every size the tests draw is: `n-1`, `2*n+1`, `(n+1)//2`, `n*m`, `(n+2)*m`. Division keeps its dividend so already.
2. **Every pair NumPy compares is settled or solved.** The difference of the two sizes is a constant, or never 0 (its constant is not a multiple of the other coefficients, as `2*n - 2*m + 1`), or it can be solved for a name: a name that appears in it once, alone, with the coefficient 1 or -1, so that $\text{difference} = 0$ is $\text{name} = h$ for an increasing $h$. `n == m`, `n == 2*m + 1`, `m == n//2 + 1` are solved this way. `n*m == k` and `n//2 == m//3` are not.

A question outside is reported as not decided and keeps its test on small sizes.

## The set

Some numbers first, for a size $f$:

- $Q(f)$, its **period**: the least common multiple, over its divisions, of the divisor times the period of the dividend. $Q(n) = 1$, $Q(\lfloor (n+1)/2 \rfloor) = 2$, $Q(m \lfloor n/2 \rfloor) = 2$, $Q(\lfloor (\lfloor n/2 \rfloor + m)/3 \rfloor) = 6$.
- $c_0$, its constant term.
- Its **degree** in a name, a division counted with the degree of its dividend. `n*m + n` has degree 1 in `n`; `(n*n + 1)//2` has degree 2.

For each name $x$ of the question:

| Number | What it is |
|---|---|
| $T$ | The largest $Q(f) \cdot \max(0, c - c_0)$ over the comparisons $f < c$ of an operand size $f$ that mentions $x$, the comparison $f < 0$ included, since a size must not be negative. |
| $M$ | The least common multiple of $Q(f) \cdot q$ over the operand sizes $f$ that mention $x$, with $q$ the divisor of the axis, and of $Q$ of each size of the answer that mentions $x$. |
| $d$ | For `Known`, the largest degree in $x$ of the operand sizes and of the sizes of the answer. For `Refused`, 0. |
| $E$ | The sum, over the pairs compared that are not settled, of the degree in $x$ of their difference. |

The name takes the values 0 to

$$T + M\,(d + 1 + E) - 1.$$

The **grid** is every combination of those values. The **deciding set** is the grid, and for each pair solved, the deciding set of the smaller question in which the name is replaced by its $h$, with $h \ge 0$ added as a size. Assignments where a size is negative are dropped: there is no array to make.

Three examples:

- `np.sum` over axis 0 of `(n, 2*m+1)`, `Known (2*m+1,)`. Nothing is compared, so $T = 0$. $M = 1$, $d = 1$, $E = 0$. Each name takes 0 and 1: four assignments.
- `a[-6::2]` of `(n+6,)`, `Known (3,)`. The axis is compared with 6 and 7, so $T = 1 \cdot \max(0, 7 - 6) = 1$. The step makes $M = 2$. $d = 1$, the degree of `n+6`. $n$ takes 0 to 4.
- `broadcast((n,), (1,))`, `Known (n,)`. $n$ is compared with 1 and 2, so $T = 2$. The pair `n`, `1` is compared, so $E = 1$. $M = 1$, $d = 1$. $n$ takes 0 to 4, and the smaller question `n == 1` adds $n = 1$.

The cost grows as the product, over the names, of $T + M\,(d + 1 + E)$, and with each pair solved. A question that needs more than 20,000 assignments is reported as tested and not decided. Large sizes cost nothing to build: the arrays are views with zero strides (`np.broadcast_to` of one element).

## The theorem

> **Theorem.** Take a question in the argument, and a `Known` or `Refused` answer to it. Grant the assumption for its NumPy call. If the answer agrees with NumPy at every assignment of the deciding set, it agrees with NumPy at every assignment of non-negative integers to the names.

"Agrees" means: for `Known`, NumPy returns that shape, `ANY` matching any size; for `Refused`, NumPy raises that class. An assignment at which a size is negative agrees by definition, since it is not a call.

### Three lemmas

Throughout, $x$ is one name and every other name is held at a value, any value.

**Lemma 1 (thresholds).** Let $f$ be increasing. Either $f$ does not change with $x$, or $f - c_0 \ge \lfloor x / Q(f) \rfloor$ for every $x$. So once $x \ge Q(f) \cdot \max(0, c - c_0)$, whether $f < c$ no longer changes as $x$ grows.

*Proof.* By the build of $f$. The name $x$ itself is at least $\lfloor x / 1 \rfloor$. A name held at a value does not change. A term is a positive coefficient times atoms. If an atom that does not change is 0, so is the term. If no atom changes with $x$, neither does the term. Otherwise, by induction each atom that changes is at least $\lfloor x / Q(\text{atom}) \rfloor$. When $x \ge Q(\text{term})$, every atom of the term is at least 1 and one is at least $\lfloor x / Q(\text{term}) \rfloor$, so the term is at least that. When $x < Q(\text{term})$, $\lfloor x / Q(\text{term}) \rfloor$ is 0 and the term is at least 0. A sum of terms and a constant at least 0, which is how a dividend is kept, is at least the term that changes. A division $\lfloor P / q \rfloor$ of such a $P$ is at least $\lfloor \lfloor x / Q(P) \rfloor / q \rfloor = \lfloor x / (q\,Q(P)) \rfloor$. For the last part: if $f$ changes with $x$, then $f \ge c_0 + (c - c_0) = c$ from that point on. ∎

**Lemma 2 (periods).** Let $f$ be any size and $M$ a multiple of $Q(f)$. For each remainder $r$ from 0 to $M - 1$, $f$ at $x = M t + r$ is a polynomial in $t$ of degree at most the degree of $f$ in $x$, and $f(M t + r) - f(r)$ is a multiple of $M / Q(f)$.

*Proof.* By the build of $f$. A name and a constant are such polynomials. Sums and products of them are. They keep the congruence: each atom's change is a multiple of $M / Q(\text{atom})$, so of $M / Q(f)$, and if $a' - a$ and $b' - b$ are multiples of $K$, so are $(a' + b') - (a + b)$ and $a' b' - a b$. For a division $\lfloor P / q \rfloor$, $q\,Q(P)$ divides $M$, so $P(M t + r) - P(r)$ is a multiple of $M / Q(P)$, which is a multiple of $q$. So $P$ has one remainder $\rho$ modulo $q$ along the whole class, and $\lfloor P / q \rfloor = (P - \rho) / q$ is a polynomial of the same degree. Its change is a multiple of $M / (q\,Q(P))$. ∎

So on such a class, NumPy's $\lfloor (a s + b) / q \rfloor$ is a polynomial in $t$ of degree at most that of $s$, when $q\,Q(s)$ divides $M$. That is why $M$ includes the divisor of each axis.

**Lemma 3 (one line).** Take the line of $x$, the other names held, and a remainder $r$ modulo $M$. Let $t$ count the values of $x$ at least $T$ with that remainder. Leave out the values where a pair compared, not settled, is equal although it is not equal at all of them. Then at most $E$ values are left out, and if the answer agrees at $d + 1$ of the others, it agrees at all of the others.

*Proof.* By Lemma 1 and the choice of $T$, every comparison with a constant, the sign of each size included, comes out the same at all these values. By Lemma 2, the difference of a pair compared is a polynomial in $t$ of degree at most its degree in $x$. It is 0 at every value, or at no more values than its degree, and those are the values left out. So the values not left out lie in one piece. On it, by the assumption and Lemma 2, NumPy raises one class throughout or returns one rank with every axis a polynomial in $t$ of degree at most $d$. The answer's sizes are polynomials of degree at most $d$ too. Agreeing is then the same at every value (a wrong class, a shape against a raise, or the other way round) or is the vanishing of differences of polynomials of degree at most $d$. A polynomial of degree at most $d$ that vanishes at $d + 1$ values is 0. ∎

### The proof

By induction on the number of names. With none, the grid is the one assignment there is.

Let $Z$ be the assignments at which some pair compared, not settled, is equal. A pair solved for a name $y$ is equal exactly where $y = h$. Those assignments are the smaller question with $y$ replaced by $h$, which has one name fewer and is in the argument again: its sizes are checked to be increasing. By induction, agreeing on its deciding set means agreeing at all of them. So the answer agrees on all of $Z$.

Now let $B$ be the number of values a name $x$ takes in the grid, $T + M\,(d + 1 + E)$. Take any line of $x$, the other names held at any values, and suppose the answer agrees where $x < B$ on it. Then it agrees on the whole line. The values below $T$ are below $B$. In each class at or above $T$, the first $d + 1 + E$ values are below $B$, and at most $E$ of them are left out, so the answer agrees at $d + 1$ that are not. By Lemma 3 it agrees at every value of the class not left out, and the values left out are in $Z$.

Suppose the answer agrees on the grid. Number the names $x_1$ to $x_k$. By induction on $j$, the answer agrees where $x_{j+1}$ to $x_k$ are in the grid and $x_1$ to $x_j$ are anything. For $j = 0$ that is the grid. From $j$ to $j + 1$: take such an assignment with $x_{j+1}$ anything, and the line of $x_{j+1}$ through it. Where $x_{j+1}$ is below its $B$, that line is in the set for $j$, so the answer agrees on the whole line. At $j = k$ that is every assignment. ∎

### What the proof does not use

It does not use that the rule is right, nor how it works. It does not use the sizes 0 to 3. The degrees and the divisors of the answer are part of the set, so a wrong answer of higher degree, or with a new divisor, gets a larger set. `test_a_claim_wrong_only_past_the_small_sizes_is_caught` relies on that: it adds `x//q` for `q` from 4 to 9, or `x*(x-1)*(x-2)*(x-3)`, to an axis of a `Known` answer, checks that the sizes 0 to 3 accept the wrong claim, and checks that its deciding set refuses it. A set cut short of what the claim needs fails that test.

## What is outside

- **`Unknown`** claims nothing, so there is nothing to decide. Its cases are a claim, and the tests hold them at an assignment in every piece of the question, which is more than the sizes 0 to 3 but not a proof: the conditions of the cases are comparisons NumPy does not make, and they are not in the set.
- **Equalities not solved**: `n*m == k`, or two divisions. In a run of 20,000 drawn questions to each rule, these left about 3% of the `Known` and `Refused` answers to `broadcast` undecided. Every `Known` and `Refused` answer to `index` and `reduce` was decided.
- **The rules outside the trial.** They have no `Compares` yet. The table below says which rules are decided.
- **Runs of axes and facts.** Neither is in the trial.
- **The assumption.** It is tested at sizes up to 1000, not proven. It is a statement about NumPy short enough to read, and NumPy is the reference.
- **Platform and version**: as on [Checked against NumPy](checked-against-numpy.md#versions).

## A solver instead

The other route is a specification of each NumPy function, and a proof of each rule against it by an SMT solver or in Lean. That would cover what the grid leaves out: equalities between products, the cases of an `Unknown`, and facts. It would also move the trust from NumPy to the specification, which is longer than a line of comparisons and is not NumPy. The grid keeps NumPy as the reference. (shaperules does use Z3 inside its size proof layer, not to replace NumPy as the oracle.)

## The pieces the small sizes never enter

`tools/unreached_pieces.py` reports, for questions drawn as the property tests draw them, every piece of each question and the pieces that the assignments of 0 to 3 never enter, leaving out sizes over 12 as those tests do:

```sh
uv run python -m tools.unreached_pieces
```

On 2,000 questions it gives:

| Rule | Questions | Not worked out | Pieces | Never entered | Questions with one | Of those, `Known` or `Refused` |
|---|---|---|---|---|---|---|
| `broadcast` | 797 | 194 | 3,867 | 651 | 93 | 50 |
| `index` | 643 | 0 | 957 | 92 | 78 | 0 |
| `reduce` | 560 | 0 | 935 | 6 | 6 | 4 |

"Not worked out" are the questions with an equality not solved. What it finds is of three kinds:

- **A size less a constant**, `k-3`, is 0 at every size of `k` up to 3. Its pieces of 1 and of 2 or more are never entered. Most of the `broadcast` findings are this.
- **A division grows slowly.** `m//4+1` reaches 4, the length `a[3]` needs, at $m = 12$, past the limit of 12.
- **A bound past 3.** `a[-2::-2]` on an axis of `k-1` asks whether the axis is at least 3, which `k` up to 3 never makes it.

Each kind has a pinned test, `test_what_the_report_found`. Beyond those, the `Known` and `Refused` answers among the findings are decided by the tests of the trial, which enter every piece. Every `index` finding in the draw was answered `Unknown`, so it has only its cases to test.

## Rule by rule

| Rule | NumPy call | Answers |
|---|---|---|
| `broadcast` | `np.broadcast_shapes` | Decided, except where an equality is not solved. |
| `reduce` | `np.sum` | Decided. |
| `reduce` with `needs_elements=True` | `np.max` | Decided. |
| `index` with integers, slices, `None` and `...` | `a[key]` | Decided. |
| Every other rule | | Tested at the sizes 0 to 3. |

The decided tests draw 150 questions per rule. A long run draws more:

```sh
SHAPERULES_DECIDED_EXAMPLES=20000 uv run pytest tests/test_deciding.py
```

A run of 20,000 per rule found no answer that disagrees with NumPy.
