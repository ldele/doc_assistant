"""The table finder on fifteen recorded pages from open-access papers (ADR-071, idea 5).

Each page is replayed from what the finder reads (``tests/fixtures/tables``), so no PDF is
needed. A change to the finder that places fewer body cells in the right column than it did when
it was built fails here, as a locked setting fails an experiment that does worse.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pytest

from doc_assistant.ingest import table_rules

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "tables"
GRIDS: dict[str, dict[str, Any]] = json.loads(
    (FIXTURES / "grids.json").read_text(encoding="utf-8")
)
_DASHES = "[" + "".join(chr(c) for c in range(0x2010, 0x2016)) + chr(0x2212) + "]"


def _norm(cell: str) -> str:
    """Spaces, commas and the dash family set aside, so a cell compares on what it says."""
    return re.sub(r"[\s,]", "", re.sub(_DASHES, "-", unicodedata.normalize("NFKC", cell)))


def _replay(name: str) -> Any:
    sys.path.insert(0, str(FIXTURES))
    try:
        from capture import ReplayPage
    finally:
        sys.path.remove(str(FIXTURES))
    data = json.loads((FIXTURES / "pages" / f"{name}.json").read_text(encoding="utf-8"))
    return ReplayPage(data)


def _placed(tables: list[table_rules.FoundTable], header: int, want: list[list[str]]) -> int:
    """Body cells in the right column, for the found table that places the most."""
    best = 0
    for t in tables:
        rows = [[_norm(c) for c in r] for r in t.rows]
        placed = 0
        for w in want[header:]:
            target = [_norm(c) for c in w]
            placed += max(
                (
                    sum(1 for i, c in enumerate(target) if c and i < len(r) and r[i] == c)
                    for r in rows
                ),
                default=0,
            )
        best = max(best, placed)
    return best


@pytest.mark.parametrize("name", sorted(GRIDS))
def test_the_finder_places_at_least_its_recorded_cells(name: str) -> None:
    grid = GRIDS[name]
    found = table_rules.find_on_page(_replay(name))
    assert found.read, "the page sets a table caption, so it is read"
    placed = _placed(found.tables, grid["header_rows"], grid["rows"])
    assert placed >= grid["cells_placed_at_least"], (name, placed)


def test_the_fixtures_together_place_what_the_build_measured() -> None:
    """The total the ADR reports, so a drop on one page is not hidden by a gain on another."""
    total = sum(
        _placed(table_rules.find_on_page(_replay(n)).tables, g["header_rows"], g["rows"])
        for n, g in GRIDS.items()
    )
    assert total >= sum(g["cells_placed_at_least"] for g in GRIDS.values())
