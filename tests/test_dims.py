"""The size algebra: every claim holds for every assignment of the names."""
from __future__ import annotations

import itertools
import os
import pickle
import time

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import shaperules as sr
from shaperules import ANY, dims, forms
from shaperules.dims import Dim

from .oracle import NAMES, formulas

# SHAPERULES_EXAMPLES=20000 makes a long run; the default keeps the suite to seconds.
RUNS = settings(max_examples=int(os.environ.get("SHAPERULES_EXAMPLES", "500")), deadline=None)
ASSIGNMENTS = [dict(zip(NAMES, values, strict=True)) for values in itertools.product(range(5), repeat=len(NAMES))]

sizes = formulas().map(lambda text: sr.ANY if text.startswith("h") else sr.parse(text))


def value(d: Dim, at: dict[str, int]) -> int | None:
    """What a size stands for under an assignment; None for `ANY`."""
    if d is ANY:
        return None
    if isinstance(d, int):
        return d
    return forms.evaluate(d, at)  # type: ignore[arg-type]


@RUNS
@given(sizes, sizes)
def test_arithmetic_is_arithmetic_on_values(a: Dim, b: Dim) -> None:
    for name, function, reference in [
        ("add", dims.add, lambda x, y: x + y),
        ("sub", dims.sub, lambda x, y: x - y),
        ("mul", dims.mul, lambda x, y: x * y),
    ]:
        result = function(a, b)
        if result is ANY:
            continue
        for at in ASSIGNMENTS:
            x, y = value(a, at), value(b, at)
            if x is None or y is None:
                # Only a product with a known 0 is known without both operands.
                assert name == "mul" and result == 0
                continue
            assert value(result, at) == reference(x, y), (name, a, b, at)


@RUNS
@given(sizes, st.integers(1, 6))
def test_floordiv_is_floordiv_on_values(a: Dim, divisor: int) -> None:
    result = dims.floordiv(a, divisor)
    if result is ANY:
        return
    for at in ASSIGNMENTS:
        x = value(a, at)
        assert x is not None
        assert value(result, at) == x // divisor, (a, divisor, at)


@RUNS
@given(sizes, sizes)
def test_exact_div_times_the_divisor_is_the_dividend(a: Dim, b: Dim) -> None:
    quotient = dims.exact_div(a, b)
    if quotient is None:
        return
    for at in ASSIGNMENTS:
        x, y = value(a, at), value(b, at)
        assert x is not None and y is not None
        if y != 0:
            assert value(quotient, at) * y == x, (a, b, at)  # type: ignore[operator]


@RUNS
@given(sizes, sizes)
def test_equal_and_unequal_are_proofs(a: Dim, b: Dim) -> None:
    values = [(value(a, at), value(b, at)) for at in ASSIGNMENTS]
    if dims.equal(a, b):
        assert all(x == y for x, y in values)
    if dims.unequal(a, b):
        assert all(x != y for x, y in values)
    assert not (dims.equal(a, b) and dims.unequal(a, b))


def test_unequal_reads_parity_divisions_and_powers() -> None:
    # Issue #166: an even size never equals an odd one, `n + 1` is past `n//2`, and `b*b` is never 5.
    assert dims.unequal("2*n", "2*m+1") and dims.unequal("3*n + 1", "6*m + 2")
    assert dims.unequal("n + 1", "n//2") and dims.unequal("n + 2", "(n+2)//2")
    assert not dims.unequal("n", "n//2") and not dims.unequal("2*n", "2*m")
    assert not dims.can_be("b*b", 5) and not dims.can_be("2*b*b + 1", 7) and not dims.can_be("b*b*c*c", 8)
    assert dims.can_be("b*b", 4) and dims.can_be("b*b*c", 5)
    for n, m, b, c in itertools.product(range(12), repeat=4):
        assert 2 * n != 2 * m + 1 and n + 1 != n // 2 and b * b != 5 and b * b * c * c != 8


@RUNS
@given(sizes, st.integers(-2, 8))
def test_bounds_are_proofs(a: Dim, bound: int) -> None:
    # A formula is a size only where it is not negative.
    values = [v for at in ASSIGNMENTS if (v := value(a, at)) is not None and v >= 0]
    if dims.at_least(a, bound):
        assert all(v >= bound for v in values)
    if dims.at_most(a, bound):
        assert all(v <= bound for v in values)
    if not dims.can_be(a, bound):
        assert all(v != bound for v in values)


@RUNS
@given(sizes)
def test_a_size_has_one_spelling(a: Dim) -> None:
    assert sr.parse(sr.fmt(a)) == a
    assert sr.dim(a) == a
    if not isinstance(a, (int, sr.AnyDim)):
        assert forms.from_repr(repr(a)) == a


@RUNS
@given(sizes, st.fixed_dictionaries({}, optional={name: st.integers(0, 4) for name in NAMES}))
def test_substitute_agrees_with_evaluation(a: Dim, part: dict[str, int]) -> None:
    try:
        reduced = sr.substitute(a, part)
    except ValueError:
        return
    if a is ANY:
        assert reduced is ANY
        return
    for at in ASSIGNMENTS:
        if any(at[name] != size for name, size in part.items()):
            continue
        if reduced is not ANY:
            assert value(reduced, at) == value(a, at), (a, part, at)


def test_spellings() -> None:
    assert sr.fmt(sr.parse("n + n")) == "2*n"
    assert sr.fmt(sr.parse("2*(n+1)")) == "2*n+2"
    assert sr.fmt(sr.parse("(2*n+2)//4")) == "(n+1)//2"
    assert sr.parse("(n+2)//2") == sr.parse("n//2+1")
    assert sr.fmt(sr.parse("(n+5)//2")) == "(n+1)//2+2"
    assert sr.fmt(sr.parse("(n-1)//2")) == "(n+1)//2-1"
    assert sr.fmt(sr.parse("(4*n+2)//2")) == "2*n+1"
    assert sr.fmt(sr.parse("h*w*2")) == "2*h*w"
    assert sr.fmt(sr.parse("n - n")) == "0"
    assert sr.parse("3") == 3
    assert sr.parse("?") is ANY
    assert sr.fmt(sr.parse("n*m+1")) == "m*n+1"
    assert sr.fmt(sr.parse("(h+2)*(w+2)")) == "h*w+2*h+2*w+4"
    assert sr.fmt(sr.parse("n//2*3")) == "3*(n//2)"
    assert sr.fmt(sr.parse("m*(n//2) - n//2")) == "m*(n//2)-(n//2)"
    assert sr.fmt(sr.parse("(n//2 + 1)//3")) == "(n+2)//6"
    assert sr.fmt(sr.parse("(-n)//2 + n")) == "n//2"
    assert sr.fmt(sr.parse("(n*m + 1)//2")) == "(m*n+1)//2"
    assert sr.parse("pkg.mod.N") == sr.sym("pkg.mod.N")
    assert sr.fmt_shape(sr.as_shape("batch, n, 3")) == "(batch, n, 3)"
    assert sr.fmt_shape(sr.shape("n")) == "(n,)"
    assert sr.fmt_shape(()) == "()"
    assert sr.as_shape("()") == ()


@pytest.mark.parametrize("text", ["", "n +", "n / 2", "n // 0", "n // m", "n ** 2", "-3", "-n-1", "f(n)", "1.5"])
def test_not_a_formula(text: str) -> None:
    with pytest.raises(ValueError):
        sr.parse(text)


def test_dim_refuses_what_is_not_a_size() -> None:
    with pytest.raises(ValueError):
        sr.dim(-1)
    with pytest.raises(TypeError):
        sr.dim(True)
    with pytest.raises(TypeError):
        sr.dim(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sr.sym("two words")


def test_any_is_one_object_and_equals_nothing() -> None:
    assert sr.AnyDim() is ANY
    assert pickle.loads(pickle.dumps(ANY)) is ANY
    assert not dims.equal(ANY, ANY)
    assert not dims.unequal(ANY, ANY)
    assert dims.mul(ANY, 0) == 0


def test_fresh_names_differ() -> None:
    a, b = sr.fresh("mask"), sr.fresh("mask")
    assert a != b
    # No formula a caller writes can spell a fresh name, and its text is refused, not read as `mask` (#151).
    with pytest.raises(ValueError, match="not a size formula"):
        sr.parse(sr.fmt(a))
    assert dims.equal(a, a)
    assert not dims.equal(a, b) and not dims.unequal(a, b)


def test_names() -> None:
    assert dims.names(sr.parse("2*n+m")) == ("m", "n")
    assert dims.names(sr.shape("n", 3, "h*w", "?")) == ("h", "n", "w")
    assert sr.is_known(3) and not sr.is_known(sr.sym("n"))


def test_from_repr_accepts_only_forms() -> None:
    form = sr.parse("m*((n+1)//2) + 3")
    assert forms.from_repr(repr(form)) == form
    # The spellings from before 0.6.0, which a client may have stored.
    assert forms.from_repr("LinForm(coeffs=(('n', 1),), const=-2)") == sr.parse("n-2")
    assert forms.from_repr("MonoForm(coeff=2, vars=('h', 'w'))") == sr.parse("2*h*w")
    old = "DivForm(inner=LinForm(coeffs=(('n', 1),), const=1), div=2, plus=3)"
    assert forms.from_repr(old) == sr.parse("(n+1)//2+3")
    # A form written out of order is read to its one spelling.
    assert forms.from_repr("PolyForm(terms=(((), 1), (('n', 'm'), 2), (('n', 'm'), -1)))") == sr.parse("m*n+1")
    with pytest.raises(ValueError):
        # Only the public class names: a text is not evaluated.
        forms.from_repr("_LinForm(coeffs=(('n', 1),), const=-2)")
    not_forms = [
        "__import__('os')",
        "LinForm(1, 2)",
        "LinForm(coeffs=(), const=1.5)",
        "Other(coeffs=(), const=1)",
        "(",
        "PolyForm(terms=((('n',), 1, 2),))",
        "PolyForm(terms=(((Floor(inner=PolyForm(terms=()), div=0),), 1),))",
        "PolyForm(terms=(((Other(),), 1),))",
    ]
    for text in not_forms:
        with pytest.raises(ValueError):
            forms.from_repr(text)


def test_wild_names_prove_nothing() -> None:
    a, b = sr.parse("u+1"), sr.parse("u")
    assert forms.provably_ne(a, b)
    assert not forms.provably_ne(a, b, is_wild=lambda name: name == "u")
    assert forms.never_size(forms.neg(sr.parse("n+1")))
    assert forms.never_size(forms.neg(sr.parse("n*m+1")))
    assert not forms.never_size(forms.neg(sr.parse("n")))


def test_equal_polynomials_are_one_form() -> None:
    assert sr.dim("(n + k)*m") == sr.dim("m*n + k*m")
    assert sr.dim("(n + 1)*(n - 1)") == sr.dim("n*n - 1")
    assert sr.dim("(n + 1)*m - m") == sr.dim("n*m")
    assert sr.dim("(n + 1)*m - n*m") == sr.dim("m")
    assert sr.dim("(h + 2)*(w + 2) - h*w - 2*h - 2*w") == 4


def test_differences_with_one_sign_are_proofs() -> None:
    assert dims.unequal(sr.dim("(h + 2)*(w + 2)"), sr.dim("h*w"))
    assert dims.unequal(sr.dim("n*m + 1"), sr.dim("n*m"))
    # Equal where m is 0: proven only for a caller that rules zero out.
    a, b = sr.dim("(n + 1)*m"), sr.dim("n*m")
    assert not dims.unequal(a, b)
    assert forms.provably_ne(a, b, nonzero=True)
    # n//2 is 0 at n = 1, so a division proves nothing there.
    assert not forms.provably_ne(sr.dim("m*(n//2) + m"), sr.dim("m"), nonzero=True)
    assert dims.at_least(sr.dim("n*m + 2"), 2)
    assert not dims.can_be(sr.dim("2*n*m + 2*n + 1"), 4)


def test_exact_division_by_a_polynomial() -> None:
    assert dims.exact_div("n*m + n + m + 1", "n + 1") == sr.dim("m + 1")
    assert dims.exact_div("(h + 2)*(w + 2)*b", "w + 2") == sr.dim("b*h + 2*b")
    assert dims.exact_div("n*m + 1", "n + 1") is None
    assert dims.exact_div("2*n*m + 2", "2") == sr.dim("n*m + 1")
    assert dims.exact_div("m*(n//2)", "n//2") == sr.dim("m")


def test_a_form_too_large_is_any() -> None:
    names = [f"a{i}" for i in range(7)]
    total = dims.prod(f"{x} + 1" for x in names)
    assert total is ANY  # 2**7 terms
    assert isinstance(dims.prod(f"{x} + 1" for x in names[:6]), sr.PolyForm)


def form(text: str) -> sr.PolyForm:
    out = sr.dim(text)
    assert isinstance(out, sr.PolyForm)
    return out


def test_a_shift_stops_at_the_term_limit() -> None:
    # Issue #187: each name of a term written as `x + 2` doubles the term; past `forms.MAX_TERMS` the shift gives up.
    two = {"n": 2, "m": 2}
    assert forms.shifted(form("n*m"), two) == form("(n + 2)*(m + 2)")
    assert forms.shifted(form("(n + 1)//2 + m"), two) == form("(n + 3)//2 + m + 2")
    untouched = form("n*m")
    assert forms.shifted(untouched, {"k": 2}) is untouched
    names = [f"a{i}" for i in range(24)]
    six = forms.shifted(form("*".join(names[:6])), dict.fromkeys(names, 2))
    assert six is not None and len(six.terms) == 64
    for count in (7, 24):
        assert forms.shifted(form("*".join(names[:count])), dict.fromkeys(names, 2)) is None
    # Like terms merge as they are written: 40 names, each 2 more, are 41 terms, not 80.
    wide = [f"x{i}" for i in range(40)]
    assert forms.shifted(form("+".join(wide)), dict.fromkeys(wide, 2)) == form("+".join(wide) + " + 80")


@RUNS
@given(sizes, st.integers(1, 3))
def test_a_shift_is_the_substitution(a: Dim, step: int) -> None:
    if not isinstance(a, sr.PolyForm):
        return
    by = dict.fromkeys(forms.names(a), step)
    written = forms.substitute(a, {x: forms.add(forms.atom(x), forms.const(step)) for x in by})
    assert forms.shifted(a, by) == written, (a, step)


@RUNS
@given(sizes, sizes, st.integers(1, 3), st.integers(-2, 2))
def test_the_bounds_and_signs_of_a_difference_are_proofs(a: Dim, b: Dim, divisor: int, c: int) -> None:
    # Issue #187: a division subtracted, or beside the name it divides, is read at the end of its range the sign needs.
    for difference in (
        dims.sub(a, dims.floordiv(b, divisor)),
        dims.sub(dims.floordiv(a, divisor), b),
        dims.add(dims.sub(a, b), c),
    ):
        if difference is ANY:
            continue
        values = [value(difference, at) for at in ASSIGNMENTS]
        least, most = min(values), max(values)  # type: ignore[type-var]
        low, high = dims.bounds(difference)
        assert low is None or least >= low, (difference, low)  # type: ignore[operator]
        assert high is None or most <= high, (difference, high)  # type: ignore[operator]
        if dims.never_negative(difference):
            assert least >= 0, difference  # type: ignore[operator]
        if dims.never_positive(difference):
            assert most <= 0, difference  # type: ignore[operator]
        if isinstance(difference, sr.PolyForm) and forms.never_size(difference):
            assert most < 0, difference  # type: ignore[operator]


@RUNS
@given(sizes, sizes)
def test_a_size_read_as_a_name_or_a_line_is_that_size(a: Dim, b: Dim) -> None:
    # Issue #187: one reader for a name and one for `a*name + c`, for any value, in place of five copies.
    for d in (a, b, dims.sub(a, b)):
        name, line = forms.as_name(d), forms.as_linear(d)
        if name is not None:
            assert line == (name, 1, 0), (d, line)
        if line is None:
            continue
        who, slope, c = line
        assert slope != 0, d
        for at in ASSIGNMENTS:
            assert value(d, at) == slope * at[who] + c, (d, line, at)


def test_the_name_and_line_readers() -> None:
    n = sr.dim("n")
    assert forms.as_name(n) == "n"
    for other in (3, ANY, sr.dim("2*n"), sr.dim("n + 1"), sr.dim("n*m"), sr.dim("n//2"), "n"):
        assert forms.as_name(other) is None, other
    assert forms.as_linear(n) == ("n", 1, 0)
    assert forms.as_linear(dims.sub("2*n", 3)) == ("n", 2, -3)
    assert forms.as_linear(dims.sub(1, "n")) == ("n", -1, 1)
    for other in (3, ANY, sr.dim("n*m"), sr.dim("n + m"), sr.dim("n//2"), sr.dim("n*n + 1"), "n"):
        assert forms.as_linear(other) is None, other


def test_a_division_beside_the_name_it_divides_is_bounded() -> None:
    # Issue #187: `bounds` read `n` and `n//2` each on its own, and found no bound for `n - n//2`.
    assert forms.relaxed(form("n - n//2"), upper=False) == (form("n"), 2)
    assert forms.relaxed(form("n - n//2"), upper=True) == (form("n + 1"), 2)
    assert forms.relaxed(form("n + m"), upper=False) is None
    assert dims.bounds("n - n//2") == (0, None) and dims.bounds("n//2 - n") == (None, 0)
    assert dims.bounds("n - 2*(n//2)") == (0, 1) and dims.bounds("m*(n//2) - m*n + 3") == (None, 3)
    assert sr.Facts().at_least("n", 2).bounds(sr.dim("n - n//2")) == (1, None)
    assert dims.unequal("n - n//2 + 1", 0) and dims.unequal("n + 1", "n//2")
    assert sr.broadcast_to((1,), ("n - n//2",)) == sr.Known((sr.dim("n - n//2"),))
    assert sr.like((3,), ("n - n//2",)) == sr.Known((sr.dim("n - n//2"),))
    # Below 0 whatever `n` and `m` are: a size never is.
    with pytest.raises(ValueError, match="always is"):
        sr.parse("m*(n//2) - m*n - 1")


def test_the_sign_of_a_difference() -> None:
    # Issue #187: one sign test, for a difference of sizes, where `at_least(value, 0)` holds for every size.
    n = sr.dim("n")
    assert dims.never_negative(0) and dims.never_positive(0) and not dims.never_negative(-1) and dims.never_positive(-1)
    assert dims.at_least(ANY, 0) and not dims.never_negative(ANY) and not dims.never_positive(ANY)
    assert not dims.never_negative(dims.sub(n, 1)) and dims.never_negative(dims.sub(n, 1), sr.Facts().at_least("n", 1))
    assert dims.never_positive(dims.neg(n)) and not dims.never_positive(dims.sub(1, n))
    # `-2*m` alone has no least value; with each name written as its least size plus a new name, `m*q + 1` has.
    rows, two = sr.dim("m*n - 2*m + 1"), sr.Facts().at_least("n", 2)
    assert dims.bounds(rows, two) == (None, None)
    assert dims.never_negative(rows, two) and dims.never_positive(dims.neg(rows), two)
    assert not dims.never_negative(rows) and not dims.never_negative(rows, sr.Facts().at_least("n", 1))


def test_a_product_of_many_names_is_answered_at_once() -> None:
    # Issue #187: the likely reading wrote out a product of d names, each 2 more, in 2**d terms: 0.7 s at 17 names.
    names = tuple(f"a{i}" for i in range(24))
    start = time.perf_counter()
    reshaped = sr.reshape(names, ("m",))
    reduced = sr.arg_reduce(("*".join(names),), 0)
    assert time.perf_counter() - start < 1
    assert isinstance(reshaped, sr.Unknown) and reshaped.likely == sr.Known((sr.dim("m"),))
    assert isinstance(reduced, sr.Unknown) and reduced.likely == sr.Known(())


@st.composite
def expressions(draw: st.DrawFn, depth: int = 2) -> str:
    """A formula with sums and products nested, as text."""
    if depth == 0:
        return draw(st.sampled_from([*NAMES, "1", "2", "3"]))
    left = draw(expressions(depth - 1))
    right = draw(expressions(depth - 1))
    return f"({left}){draw(st.sampled_from(['+', '-', '*']))}({right})"


@RUNS
@given(expressions(), expressions())
def test_polynomials_equal_everywhere_are_one_form(a: str, b: str) -> None:
    # Two polynomials of degree at most 4 in each of three names that agree
    # at every point of {0..4}**3 are the same polynomial.
    x, y = _value(a), _value(b)
    vx = [_at(x, at) for at in ASSIGNMENTS]
    vy = [_at(y, at) for at in ASSIGNMENTS]
    assert (vx == vy) == (x == y), (a, b, x, y)


def _value(text: str) -> Dim | int:
    """A formula that may be negative somewhere, read without the size check."""
    import ast

    return sr.dims._fold(ast.parse(text, mode="eval").body, text)


def _at(d: Dim | int, at: dict[str, int]) -> int:
    if isinstance(d, int):
        return d
    assert d is not ANY
    return forms.evaluate(d, at)  # type: ignore[arg-type]


def test_a_division_beside_a_multiple_of_its_dividend_is_folded() -> None:
    # (a*x + b*(x//p) + c) // d is one formula where d divides a*p + b and the rest is one quotient (#151).
    assert sr.dim("(n + n//2)//3") == sr.dim("n//2")
    assert sr.dim("((n+m)//2 + n + m)//3") == sr.dim("(n+m)//2")
    assert sr.dim("(2*n + n//3)//7") == sr.dim("n//3")
    assert sr.dim("(n + 1 + (n+1)//2)//3") == sr.dim("(n+1)//2")
    assert sr.broadcast(("(n + n//2)//3",), ("n//2",)) == sr.Known((sr.dim("n//2"),))
    assert sr.dim("(n + n//2 + 1)//3") == sr.dim("n//2")
    # Not folded where the quotient of the rest changes with `x`: (n + n//2 + 2)//3 is n//2 at 0 and n//2 + 1 at 1.
    assert sr.fmt(sr.dim("(n + n//2 + 2)//3")) == "(n+n//2+2)//3"
    for a, b, c, p, d, k in itertools.product(range(4), range(5), range(7), range(2, 5), range(2, 8), range(3)):
        text = f"({a}*(n+{k}) + {b}*((n+{k})//{p}) + {c})//{d}"
        size = sr.dim(text)
        for n in range(3 * p * d):
            assert sr.substitute(size, {"n": n}) == (a * (n + k) + b * ((n + k) // p) + c) // d, (text, n)


def test_sym_requires_readable_identifier_names() -> None:
    # `sym` and `Run` require valid dot-separated Python identifiers that are not keywords.
    for name in ("if", "None", "lambda", "True", "n.if", "3", "n+1", "k#1"):
        with pytest.raises(ValueError, match="not a size name"):
            sr.sym(name)
        with pytest.raises(ValueError, match="not a run name"):
            sr.Run(name)
    for name in ("n", "n_1", "pkg.mod.N", "match", "_"):
        assert sr.parse(sr.fmt(sr.sym(name))) == sr.sym(name)
    assert dims._readable("pkg.mod.N") and not dims._readable("n.if") and not dims._readable("k#1")


def test_a_division_negative_at_every_size_is_refused() -> None:
    # `(-a-1)//2` is -1, -1, -2, -2, ... as `-a-1` is always negative, and both are refused (#164).
    for text in ("-a-1", "(-a-1)//2", "(-a*b-1)//2", "a//2 - a - 1", "((-a-1)//2 - 1)//3", "(-a-1)//3 + a//5"):
        with pytest.raises(ValueError, match="this formula always is"):
            sr.dim(text)
    # Formulas of either sign are taken: 0 at `a` of 0 or 1, or at `n` of 6.
    assert sr.fmt(sr.dim("(1-a)//2")) == "-a+(a+1)//2"
    assert sr.fmt(sr.dim("n//2 - n//3 - 1")) == "n//2-(n//3)-1"
    assert sr.dim("(a-5)//2") == sr.dim("(a+1)//2 - 3")


@RUNS
@given(sizes, sizes, st.integers(0, 3))
def test_never_size_is_a_proof(a: Dim, b: Dim, c: int) -> None:
    difference = dims.sub(dims.sub(a, b), c)
    for divisor in (1, 2, 3):
        form = difference if divisor == 1 else dims.floordiv(difference, divisor)
        if isinstance(form, sr.PolyForm) and forms.never_size(form):
            assert all(forms.evaluate(form, at) < 0 for at in ASSIGNMENTS), (form, divisor)


def test_a_slice_bound_beside_an_axis_of_63_or_64_terms() -> None:
    # `size + bound` past `forms.MAX_TERMS` terms is ANY, which no condition mentions: no cases, no crash (#164).
    n, k = sr.dim("n"), sr.dim("k")
    bounds = [
        slice(None, n),
        slice(dims.sub(1, n), None),
        slice(None, dims.sub(n, 1)),
        slice(dims.sub(k, n), None),
        slice(n, None, 2),
        slice(n, k),
    ]
    for count in (63, 64):
        size = "+".join(f"x{i}" for i in range(count))
        for item in bounds:
            for facts in (None, sr.Facts().at_least("n", 1)):
                answer = sr.index((size,), item, facts=facts)
                assert isinstance(answer, (sr.Known, sr.Unknown)), (count, item)
                cases = getattr(answer, "cases", None)
                if cases is None:
                    continue
                for at in itertools.islice(itertools.product(range(2), range(3), range(4)), 0, None, 5):
                    sizes = {f"x{i}": at[0] for i in range(count)} | {"n": at[1] + (facts is not None), "k": at[2]}
                    parts = (None if p is None else sr.substitute(p, sizes) for p in (item.start, item.stop, item.step))
                    want = np.zeros(at[0] * count)[slice(*parts)].shape
                    assert cases.at(sizes) == sr.Known(want), (count, item, sizes)


def test_unequal_with_pairwise_not_equal_facts() -> None:
    f = sr.Facts().not_equal("n", "m")
    assert dims.unequal("n", "m", f)
    assert dims.unequal("m", "n", f)
    assert dims.unequal("n + 1", "m + 1", f)
    assert dims.unequal("2*n", "2*m", f)
    aliased = sr.Facts().equal("m", "k").not_equal("n", "m")
    assert dims.unequal("n", "k", aliased)
    # Tier 2 Z3 fallback for nonlinear expressions.
    assert dims.unequal("n*n", "m*m", f)
    assert dims.unequal("n*k + 1", "m*k + 1", f.at_least("k", 1))
    # Still False when equality is possible.
    assert not dims.unequal("n//2", "m//2", f)
    assert not dims.unequal("n*k + 1", "m*k + 1", f)
