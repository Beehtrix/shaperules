"""Hooks of the documentation build, named by `hooks:` in `mkdocs.yml`.

They do three things, under `mkdocs build` and `mkdocs serve` alike:

- show every example that starts with `>>>` as a console session (`pycon`), with prompts, input
  and output told apart, and colour the `Known`, `Refused` and `Unknown` of its output;
- fill in the table of one question asked of four libraries (`<!-- sr:compare -->`);
- replace the counts a page quotes, written `{sr:rules}`, `{sr:jax}`, `{sr:torch}`, `{sr:mlx}`
  and `{sr:examples}`, with the numbers counted now.

The Python side of the comparison table is `docs/javascripts/sr_live.py`: this file imports it so
a page and its table cannot disagree.
"""
from __future__ import annotations

import doctest
import importlib.util
import json
import re
import sys
from html import escape
from pathlib import Path
from types import ModuleType
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src"

# A fence of Python whose first line is a prompt.
CONSOLE = re.compile(r"^([ \t]*)(`{3,})python([^\n`]*)\n(?=[ \t]*>>> )", re.MULTILINE)
OUTPUT = re.compile(r'(<span class="go">)(.*?)(</span>)', re.DOTALL)
ANSWER = re.compile(r"\b(Known|Refused|Unknown)\(")
COUNT = re.compile(r"\{sr:(\w+)\}")

_live: ModuleType | None = None


def live() -> ModuleType:
    """`docs/javascripts/sr_live.py`, imported with `src` on the path."""
    global _live
    if _live is None:
        if str(SOURCE) not in sys.path:
            sys.path.insert(0, str(SOURCE))
        spec = importlib.util.spec_from_file_location("sr_live", ROOT / "docs" / "javascripts" / "sr_live.py")
        assert spec is not None and spec.loader is not None
        _live = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_live)
    return _live


def counts(docs: Path) -> dict[str, str]:
    """The numbers a page may quote."""
    sr = live().sr
    parser = doctest.DocTestParser()
    examples = sum(len(parser.get_examples(page.read_text())) for page in docs.rglob("*.md"))
    return {
        "rules": str(len(sr.library("numpy").held)),
        "jax": str(len(sr.library("jax").held)),
        "torch": str(len(sr.library("torch").held)),
        "mlx": str(len(sr.library("mlx").held)),
        "examples": f"{examples:,}",
    }


def cell(answer: dict[str, Any]) -> str:
    """One answer of the comparison table."""
    kind = answer["kind"]
    if kind == "known":
        text, title = answer["value"], "Known"
    elif kind == "refused":
        text, title = f"raises {answer['raises']}", answer["message"]
    else:
        text, title = "Unknown", answer["reason"]
    return f'<td><span class="sr-pill sr-{kind}" title="{escape(title)}">{escape(text)}</span></td>'


def comparison() -> str:
    """The table of one question asked of four libraries."""
    module = live()
    head = "".join(f"<th>{escape(name)}</th>" for name, _, _ in module.LIBRARIES)
    rows = []
    for row in module.compare():
        differ = len({json.dumps(answer, sort_keys=True) for answer in row["answers"]}) > 1
        cells = "".join(cell(answer) for answer in row["answers"])
        mark = ' class="sr-compare__differs"' if differ else ""
        rows.append(f"<tr{mark}><td><code>{escape(row['call'])}</code></td>{cells}</tr>")
    return (
        '<div class="sr-compare"><table><thead><tr><th>The question</th>'
        f"{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def on_page_markdown(markdown: str, page: Any, config: Any, files: Any) -> str:
    markdown = CONSOLE.sub(r"\1\2pycon\3\n", markdown)
    if "<!-- sr:compare -->" in markdown:
        markdown = markdown.replace("<!-- sr:compare -->", comparison())
    if COUNT.search(markdown):
        known = counts(Path(config["docs_dir"]))
        markdown = COUNT.sub(lambda found: known.get(found.group(1), found.group(0)), markdown)
    return markdown


def on_page_content(html: str, page: Any, config: Any, files: Any) -> str:
    def word(found: re.Match[str]) -> str:
        return f'<span class="sr-out sr-out--{found.group(1).lower()}">{found.group(1)}</span>('

    return OUTPUT.sub(lambda line: line.group(1) + ANSWER.sub(word, line.group(2)) + line.group(3), html)
