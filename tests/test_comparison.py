"""The page of what torch and JAX do differently is the one `tools/comparison.json` renders.

The comparison itself needs torch and JAX and runs in its own CI job
(`tools/compare_libraries.py --check`). This file needs neither: it checks
that the page and the data agree, and that the data is of the grid as it
is written now.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def load() -> Any:
    spec = importlib.util.spec_from_file_location("compare_libraries", ROOT / "tools" / "compare_libraries.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_libraries"] = module
    spec.loader.exec_module(module)
    return module


compare = load()
DATA = json.loads(compare.JSON.read_text())


def test_the_page_is_rendered_from_the_comparison() -> None:
    page = compare.generated_part(compare.PAGE.read_text())
    assert page == compare.render(DATA), (
        "docs/internals/other-libraries.md differs from tools/comparison.json: "
        "run python tools/compare_libraries.py --render"
    )


def test_every_library_is_measured() -> None:
    assert sorted(DATA["libraries"]) == sorted(compare.libraries.NAMES)


def test_the_comparison_is_of_this_grid() -> None:
    # A rule added to the grid, or an argument, without measuring again.
    grid = {rule.name: sum(1 for _ in rule.cases()) for rule in compare.RULES}
    assert DATA["libraries"]["numpy"]["grid"] == grid
    for name, entry in DATA["libraries"].items():
        assert len(entry["rows"]) == len(compare.ROWS), name
        if name != "numpy":
            assert set(entry["shapes"]) == set(grid), name


def test_the_parts_hold_every_measurement() -> None:
    # CI checks the two parts of `--only` apart: what is in neither is compared with both.
    parts = [key for keys in compare.PARTS.values() for key in keys]
    assert len(parts) == len(set(parts))
    for name, entry in DATA["libraries"].items():
        assert set(entry) - set(parts) == {"title", "version", "types", "narrowed"}, name
        assert set(parts) - set(entry) == ({"shapes"} if name == "numpy" else {"grid"}), name


def test_the_page_has_no_examples_to_run() -> None:
    # The default suite runs every page as doctests, without torch or JAX.
    assert ">>>" not in compare.PAGE.read_text()


def test_every_public_name_is_classed() -> None:
    import shaperules as sr

    classed = compare.public_names()
    assert sorted(name for names in classed.values() for name in names) == sorted(sr.__all__)


def test_rule_shards_partition_the_grid() -> None:
    names = [rule.name for rule in compare.RULES]
    for count in (1, 2, 4, 8):
        shards = compare.rule_shards(count)
        assert len(shards) == count
        combined = [rule.name for shard in shards for rule in shard]
        assert sorted(combined) == sorted(names)
        assert len(combined) == len(names)


def test_word_tells_can_cast_booleans_from_complex64() -> None:
    names = {code: name for name, code in compare.generator.ALL_CODES.items()}
    assert compare._word("T", names, "can_cast") == "True"
    assert compare._word("F", names, "can_cast") == "False"
    assert compare._word("F", names, "binary") == "complex64"
    assert compare._word("F", names, "result_type") == "complex64"
    numpy_entry = DATA["libraries"]["numpy"]
    for name, entry in DATA["libraries"].items():
        if name == "numpy":
            continue
        found = compare.compare_types(numpy_entry, entry)
        for key, (_, tables, _) in found.groups.items():
            if "True" in key or "False" in key:
                assert set(tables) == {"can_cast"}, (name, key, tables)
    assert all("→ False" not in line for line in compare._more_types(DATA))
