"""`docs/extraction-passes.md` quotes the numbers the code uses.

The page is where a person reads what each extraction pass does, so a constant changed in the code
and not on the page would mislead without anything failing. Two checks, both read from the source
as text (nothing is imported, so a developer's `.env` cannot change the answer):

- every ``| `module.NAME` | value | … |`` row says what the code says;
- every number a pass's module names at its top level has a row, so a new one is written down.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DOC = REPO_ROOT / "docs" / "extraction-passes.md"
SRC = REPO_ROOT / "src" / "doc_assistant"

#: The passes' modules: the page lists every number each one names.
PASS_MODULES = (
    "cache",
    "chunking",
    "citations",
    "column_order",
    "extractors",
    "figures",
    "health",
    "metadata_enrich",
    "metadata_extractor",
    "pdf_fonts",
    "reading",
    "record",
    "reference_entry",
    "regions",
    "self_statements",
    "table_rules",
    "tables",
)

#: The calls a number is written through; any other (``chr(0x2212)``) makes something else.
_NUMBER_CALLS = frozenset({"int", "float", "str", "os.getenv"})

_ROW = re.compile(r"^\| `(\w+)\.(\w+)` \| ([\d.]+) \|", re.MULTILINE)


def _number(node: ast.expr | None) -> float | None:
    """The number an expression spells: a literal, ``1 << 30``, or the default of
    ``int(os.getenv("NAME", "2000"))``. None for anything else."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, int | float):
            return float(node.value)
        if isinstance(node.value, str) and re.fullmatch(r"\d+(\.\d+)?", node.value):
            return float(node.value)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.LShift):
        left, right = _number(node.left), _number(node.right)
        return None if left is None or right is None else float(int(left) << int(right))
    if isinstance(node, ast.Call) and node.args and ast.unparse(node.func) in _NUMBER_CALLS:
        return _number(node.args[-1])
    return None


def _constants(path: Path) -> dict[str, float]:
    """The upper-case names a module sets to a number at its top level."""
    out: dict[str, float] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target: ast.expr = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        else:
            continue
        value = _number(node.value)
        if isinstance(target, ast.Name) and target.id.isupper() and value is not None:
            out[target.id] = value
    return out


def _in_code(module: str) -> dict[str, float]:
    return _constants(SRC / "config.py" if module == "config" else SRC / "ingest" / f"{module}.py")


def _in_doc() -> dict[tuple[str, str], float]:
    text = DOC.read_text(encoding="utf-8")
    return {(m, name): float(value) for m, name, value in _ROW.findall(text)}


def test_every_number_on_the_page_is_the_codes() -> None:
    rows = _in_doc()
    assert rows, "no constant row read from the page: did its tables change shape?"
    code = {module: _in_code(module) for module in {m for m, _ in rows}}
    wrong = {
        f"{module}.{name}": (value, code[module].get(name))
        for (module, name), value in rows.items()
        if code[module].get(name) != value
    }
    assert not wrong, f"docs/extraction-passes.md disagrees with the code (page, code): {wrong}"


def test_every_number_a_pass_names_is_on_the_page() -> None:
    rows = _in_doc()
    missing = [
        f"{module}.{name}"
        for module in PASS_MODULES
        for name in _in_code(module)
        if (module, name) not in rows
    ]
    assert not missing, (
        f"not in docs/extraction-passes.md: {missing}. Add a row to the pass's table "
        "(name, value, what it is for)."
    )
