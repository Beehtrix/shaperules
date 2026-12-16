"""Graph repair: edits at earlier nodes proved by walking the edited chain forward."""
from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

import shaperules as sr
from shaperules.chains import Chain, Ref, Step

from .oracle import SIZES, satisfiable


def _run_rule(step: Step, arrays: dict[str | int, np.ndarray[Any, Any]], sizes: dict[str, int]) -> Any:
    """Execute one shape-rule step on NumPy arrays under an assignment of sizes."""
    from shaperules.chains import _resolve

    args = tuple(_resolve(arg, arrays) for arg in step.args)
    kwargs = {key: _resolve(value, arrays) for key, value in step.kwargs.items()}

    def concrete(value: Any) -> Any:
        if isinstance(value, tuple):
            if all(not isinstance(x, (slice, type(None), np.ndarray, bool)) for x in value):
                try:
                    return tuple(sr.substitute_shape(value, sizes))
                except (TypeError, ValueError):
                    pass
            return tuple(concrete(x) for x in value)
        if isinstance(value, list):
            return [concrete(x) for x in value]
        return value

    args = concrete(args)
    kwargs = concrete(kwargs)
    rule = step.rule
    if rule == "broadcast":
        shapes = np.broadcast_shapes(*[a.shape for a in args])
        return np.zeros(shapes)
    if rule == "matmul":
        return np.matmul(args[0], args[1])
    if rule in ("reduce", "reduce_shape"):
        name = "sum" if rule == "reduce" else args[0]
        axis = kwargs.get("axis", args[1] if rule == "reduce" and len(args) > 1 else args[2] if len(args) > 2 else None)
        keepdims = kwargs.get("keepdims", False)
        array = arrays[_ref_key(step, 0 if rule == "reduce" else 1)]
        return getattr(np, name if name not in ("amax", "amin") else name)(array, axis=axis, keepdims=keepdims)
    if rule == "transpose":
        return np.transpose(args[0], axes=kwargs.get("axes", args[1] if len(args) > 1 else None))
    if rule == "swapaxes":
        return np.swapaxes(
            args[0],
            kwargs.get("axis1", args[1] if len(args) > 1 else None),
            kwargs.get("axis2", args[2] if len(args) > 2 else None),
        )
    if rule == "moveaxis":
        return np.moveaxis(
            args[0],
            kwargs.get("source", args[1] if len(args) > 1 else None),
            kwargs.get("destination", args[2] if len(args) > 2 else None),
        )
    if rule == "squeeze":
        return np.squeeze(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else None))
    if rule == "expand_dims":
        return np.expand_dims(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else None))
    if rule == "reshape":
        return np.reshape(args[0], kwargs.get("newshape", args[1]) if len(args) > 1 else kwargs["newshape"])
    if rule == "index":
        return args[0][args[1]] if len(args) > 1 else args[0][kwargs["key"]]
    if rule == "concatenate":
        return np.concatenate(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else 0))
    if rule == "stack":
        return np.stack(args[0], axis=kwargs.get("axis", args[1] if len(args) > 1 else 0))
    raise AssertionError(f"test executor does not know {rule}")


def _ref_key(step: Step, arg_index: int) -> str | int:
    value = step.args[arg_index]
    assert isinstance(value, Ref)
    return value.to


def _assignments(chain: Chain, expect: sr.Shape | None) -> Iterator[dict[str, int]]:
    names: set[str] = set()
    shapes = list(chain.inputs.values()) + ([expect] if expect is not None else [])
    for shape in shapes:
        for dim in shape:
            if not isinstance(dim, sr.Run):
                names.update(sr.dims.names(dim))
    ordered = sorted(names)
    for values in itertools.product(SIZES[:3], repeat=len(ordered)):
        yield dict(zip(ordered, values, strict=True))


def hold_repair(chain: Chain, repair: sr.GraphRepair, facts: sr.Facts | None = None) -> None:
    """Execute the repaired graph on NumPy and hold every claimed shape."""
    for sizes in _assignments(chain, repair.result):
        if facts is not None and not (facts.holds(sizes) and satisfiable(facts, sizes)):
            continue
        arrays: dict[str | int, np.ndarray[Any, Any]] = {}
        for name, shape in chain.inputs.items():
            concrete = sr.substitute_shape(shape, sizes)
            arrays[name] = np.zeros(concrete)
        for index, step in enumerate(repair.chain.steps):
            try:
                result = _run_rule(step, arrays, sizes)
            except Exception as error:  # pragma: no cover - a failure is reported below
                raise AssertionError(f"step {index} {step} raised at {sizes}: {error!r}") from error
            claimed = sr.substitute_shape(repair.shapes[index], sizes)
            assert np.shape(result) == claimed, f"step {index} at {sizes}: {np.shape(result)} != {claimed}"
            arrays[index] = np.asarray(result)
        assert np.shape(arrays[len(repair.chain.steps) - 1]) == sr.substitute_shape(repair.result, sizes)


def test_a_transpose_with_the_wrong_axes() -> None:
    chain = Chain({"x": ("n", "k")}, [Step("transpose", Ref("x"), (0,))])
    found = sr.repair_graph(chain, expect=("n", "k"))
    assert found
    assert found[0].edits[0].step == 0
    assert found[0].edits[0].after == Step("transpose", Ref("x"), (0, 1))
    assert found[0].result == sr.shape("n", "k")
    assert str(found[0]) == "node 0 (transpose): axes (0,) -> (0, 1)"
    hold_repair(chain, found[0])


def test_a_dropped_keepdims_is_found_upstream() -> None:
    inputs = {"x": ("B", "H", "T", "D"), "w": ("B", "H", "D", "K")}
    good = Chain(
        inputs,
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=True),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    bad = Chain(
        inputs,
        [
            Step("reduce", Ref("x"), axis=-1, keepdims=False),
            Step("broadcast", Ref(0), Ref("x")),
            Step("matmul", Ref(1), Ref("w")),
        ],
    )
    found = sr.repair_graph(bad, expect=("B", "H", "T", "K"))
    assert found
    assert found[0].edits[0].step == 0
    assert found[0].edits[0].after == good.steps[0]
    assert found[0].result == sr.shape("B", "H", "T", "K")
    assert found[0].shapes[0] == sr.shape("B", "H", "T", 1)
    assert any(repair.chain.steps == good.steps for repair in found)
    hold_repair(bad, found[0])


def test_mutations_of_axis_arguments() -> None:
    x = {"x": ("B", "H", "T", "D")}
    cases = [
        (
            Chain(x, [Step("swapaxes", Ref("x"), 1, 2)]),
            Chain(x, [Step("swapaxes", Ref("x"), 0, 1)]),
            ("B", "T", "H", "D"),
        ),
        (
            Chain(x, [Step("moveaxis", Ref("x"), 1, 3)]),
            Chain(x, [Step("moveaxis", Ref("x"), 2, 0)]),
            ("B", "T", "D", "H"),
        ),
        (
            Chain(x, [Step("reduce", Ref("x"), axis=1)]),
            Chain(x, [Step("reduce", Ref("x"), axis=2)]),
            ("B", "T", "D"),
        ),
        (
            Chain(x, [Step("expand_dims", Ref("x"), -1)]),
            Chain(x, [Step("expand_dims", Ref("x"), 0)]),
            ("B", "H", "T", "D", 1),
        ),
    ]
    for good, bad, expect in cases:
        found = sr.repair_graph(bad, expect=expect)
        assert found, (bad.steps, expect)
        assert any(all(r.chain.steps[i] == good.steps[i] for i in range(len(good.steps))) for r in found), (
            bad.steps,
            found,
        )
        hold_repair(bad, found[0])


def test_a_squeeze_of_the_wrong_axis() -> None:
    chain = Chain({"x": ("B", 1, "T")}, [Step("squeeze", Ref("x"), axis=0)])
    found = sr.repair_graph(chain, expect=("B", "T"))
    assert found
    assert found[0].edits[0].after == Step("squeeze", Ref("x"), axis=1)
    hold_repair(chain, found[0])


def test_a_dropped_none_in_an_index() -> None:
    chain = Chain({"x": ("B", "T", "D")}, [Step("index", Ref("x"), (slice(None), slice(None), slice(None)))])
    found = sr.repair_graph(chain, expect=("B", 1, "T", "D"))
    assert found
    assert found[0].edits[0].after.args[1] == (slice(None), None, slice(None), slice(None))
    hold_repair(chain, found[0])


def test_a_wrong_reduction_axis_and_facts() -> None:
    chain = Chain({"x": ("n", "k")}, [Step("reduce", Ref("x"), axis=0)])
    found = sr.repair_graph(chain, expect=("n",))
    assert any(r.chain.steps[0] == Step("reduce", Ref("x"), axis=1) for r in found)
    # Facts can resolve a candidate that needs a size to be 1.
    sq = Chain({"x": ("n", "k")}, [Step("squeeze", Ref("x"), axis=0)])
    assert sr.repair_graph(sq, facts=sr.Facts().at_least("n", 2)) == ()


def test_a_valid_graph_needs_no_edit() -> None:
    chain = Chain({"x": ("n", "k")}, [Step("transpose", Ref("x"), (1, 0))])
    found = sr.repair_graph(chain, expect=("k", "n"))
    assert found[0].edits == ()
    assert str(found[0]) == "no edit"
    assert found[0].result == sr.shape("k", "n")
    assert found[0].chain is chain
    assert sr.repair_graph(chain) == (found[0],)


def test_no_repair_and_errors() -> None:
    chain = Chain({"x": (2, 3)}, [Step("matmul", Ref("x"), ("x",))])
    assert sr.repair_graph(chain, expect=(4, 5)) == ()
    with pytest.raises(ValueError):
        sr.repair_graph(chain, max_edits=2)
    with pytest.raises(TypeError):
        sr.repair_graph("not a chain")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sr.repair_graph(chain, facts="not facts")  # type: ignore[arg-type]


def test_expect_with_any_and_runs_match() -> None:
    chain = Chain({"x": ("n", "k")}, [Step("transpose", Ref("x"), (0,))])
    found = sr.repair_graph(chain, expect=(sr.ANY, "k"))
    assert found
    assert found[0].result == sr.shape("n", "k")


def test_every_returned_repair_is_a_proof_under_numpy() -> None:
    # The same soundness check against NumPy as `repairs`, over a few graphs.
    graphs = [
        Chain(
            {"x": ("B", "T", "D")},
            [Step("moveaxis", Ref("x"), 2, 1), Step("reshape", Ref(0), ("B", "D*T"))],
        ),
        Chain(
            {"x": ("B", "T", "D"), "y": ("B", "T", "D")},
            [Step("broadcast", Ref("x"), Ref("y")), Step("reduce", Ref(0), axis=-1, keepdims=True)],
        ),
    ]
    for chain in graphs:
        for repair in sr.repair_graph(chain):
            hold_repair(chain, repair)
