"""Table extraction (Feature 4a, ADR-071): tables read between rules, spliced into their page.

A post-extraction layer over a PDF's cached markdown. The text extractor flattens a table into
ambiguous lines; this module re-reads the *source PDF* with the finder in ``table_rules`` (a
table is the stretch between horizontal rules), renders each table as a GitHub-flavoured markdown
table, and splices it into the cached ``.md`` **on its own page**, after its caption, in a
per-page block the chunker keeps whole (``tables_marker.TABLE_BLOCK_RE``).

Why splice rather than sidecar (the one allowed exception to "sidecar by default", ADR-043):
tables are *text-shaped*. Splicing keeps the "open the .md and see everything" property, and each
table becomes retrievable passage content with its rows and columns intact. The extractor's own
text of the table is left where it is: received text is never removed (ADR-043).

Design choices
--------------
* **Pure rendering.** Finding opens the PDF; rendering and splicing are string transforms.
* **Idempotent splice.** Every block this module wrote is stripped before splicing again, so
  ``splice == splice∘splice``. A cache written before ADR-071 (one block after the last page,
  ``<!-- tables:pdfplumber:begin -->``) is stripped the same way.
* **Per-table marker.** ``<!-- table-extracted-by: rules page=N table=M -->`` for traceability;
  the extraction record counts tables by it.
* **Checked, never silently wrong** (ADR-071 point 7): a table the finder is unsure of is left
  out of the passages and reported in :class:`TableFindings` for the record.
* **The enrichment never mutates the chunk store.** It writes the cache only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import structlog

log = structlog.get_logger(__name__)

# Minimum shape for a table: two rows, two columns with something in them, no prose-sized cell.
MIN_ROWS = 2
MIN_COLS = 2
MAX_CELL_CHARS = 500

#: The engine named in this module's markers.
ENGINE = "rules"

_TABLE_MARKER = "<!-- table-extracted-by: rules page={page} table={index} -->"
_PAGE_BLOCK_BEGIN = "<!-- table:rules:page={page}:begin -->"
_PAGE_BLOCK_END = "<!-- table:rules:page={page}:end -->"

# This module's per-page blocks, with the newline the splice put before each.
_PAGE_BLOCK_RE = re.compile(
    r"\n?<!--\s*table:rules:page=\d+:begin\s*-->.*?<!--\s*table:rules:page=\d+:end\s*-->",
    re.DOTALL,
)
# The single block caches written before ADR-071 carry after their last page.
_LEGACY_BLOCK_RE = re.compile(
    r"\n*<!-- tables:pdfplumber:begin -->.*?<!-- tables:pdfplumber:end -->\n*",
    re.DOTALL,
)


# ============================================================
# Dataclasses
# ============================================================


@dataclass
class ExtractedTable:
    """One table detected on one PDF page.

    ``rows`` is a list of rows, each a list of cell strings, single-line and markdown-safe.
    """

    page: int  # 1-based page number
    index: int  # 1-based table number within the document
    rows: list[list[str]]

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def n_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)


@dataclass
class TableFindings:
    """What the finder made of a document, for the splice and the extraction record."""

    tables: list[ExtractedTable] = field(default_factory=list)
    #: Pages the finder read (a page is read when it sets a table caption).
    pages_read: list[int] = field(default_factory=list)
    #: Tables found but failing a check, left out of the passages: ``{"page", "reasons"}``.
    uncertain: list[dict[str, Any]] = field(default_factory=list)
    #: Table captions that own no table on their page: ``{"page", "caption"}``.
    captions_without_table: list[dict[str, Any]] = field(default_factory=list)


# ============================================================
# Cell / table rendering
# ============================================================


def _clean_cell(value: Any) -> str:
    """Normalise a cell to a single-line markdown-safe string."""
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", r"\|")
    return re.sub(r"\s+", " ", text).strip()


def _normalise_rows(raw_rows: list[list[Any]]) -> list[list[str]]:
    """Clean every cell and pad ragged rows to a uniform column count."""
    cleaned = [[_clean_cell(c) for c in row] for row in raw_rows if row is not None]
    width = max((len(r) for r in cleaned), default=0)
    return [r + [""] * (width - len(r)) for r in cleaned]


def _is_meaningful(rows: list[list[str]]) -> bool:
    """A genuine data table: minimum shape, some content, no prose-sized cell, and data in at
    least ``MIN_COLS`` columns."""
    width = max((len(r) for r in rows), default=0)
    if len(rows) < MIN_ROWS or width < MIN_COLS:
        return False
    if not any(cell for row in rows for cell in row):
        return False
    if any(len(cell) > MAX_CELL_CHARS for row in rows for cell in row):
        return False
    non_empty_cols = sum(
        1 for col in range(width) if any(col < len(row) and row[col] for row in rows)
    )
    return non_empty_cols >= MIN_COLS


def render_table_markdown(table: ExtractedTable) -> str:
    """One ``ExtractedTable`` as a marked GitHub-flavoured markdown table (first row = header)."""
    marker = _TABLE_MARKER.format(page=table.page, index=table.index)
    width = table.n_cols
    rows = [r + [""] * (width - len(r)) for r in table.rows]
    lines = [
        marker,
        "| " + " | ".join(rows[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    lines += ["| " + " | ".join(row) + " |" for row in rows[1:]]
    return "\n".join(lines)


# ============================================================
# Splice / strip (idempotent)
# ============================================================


def has_spliced_tables(markdown: str) -> bool:
    """True if any table block (this module's, or a pre-ADR-071 one) is spliced in."""
    return bool(_PAGE_BLOCK_RE.search(markdown) or _LEGACY_BLOCK_RE.search(markdown))


def strip_spliced_tables(markdown: str) -> str:
    """Remove every spliced table block. No-op when none is present."""
    if not has_spliced_tables(markdown):
        return markdown
    text = _PAGE_BLOCK_RE.sub("", markdown)
    if _LEGACY_BLOCK_RE.search(text):
        text = _LEGACY_BLOCK_RE.sub("\n", text).rstrip() + "\n"
    return text


def splice_tables(markdown: str, tables: list[ExtractedTable]) -> str:
    """``markdown`` with each page's tables placed on that page, after its caption.

    Idempotent: blocks already present are stripped first. An empty ``tables`` strips and adds
    nothing. A page the text carries no marker for gets its block at the end of the text.
    """
    from .tables_marker import _page_span, _place_block_in_span

    text = strip_spliced_tables(markdown)
    by_page: dict[int, list[ExtractedTable]] = {}
    for t in tables:
        by_page.setdefault(t.page, []).append(t)
    for page in sorted(by_page, reverse=True):  # last page first: earlier spans do not move
        body = "\n\n".join(render_table_markdown(t) for t in by_page[page])
        block = (
            _PAGE_BLOCK_BEGIN.format(page=page)
            + "\n"
            + body
            + "\n"
            + _PAGE_BLOCK_END.format(page=page)
        )
        span = _page_span(text, page)
        if span is None:
            text = text.rstrip() + "\n\n" + block + "\n"
            continue
        start, end = span
        text = text[:start] + _place_block_in_span(text[start:end], block) + text[end:]
    return text


# ============================================================
# Finding (impure: opens the PDF)
# ============================================================


def find_tables(pdf_path: str, pages: list[int] | None = None) -> TableFindings:
    """Every table in the PDF, with what the record needs to say about them.

    With ``pages`` None, every page that sets a table caption is read, and any other for a table
    that needs none (`table_rules.find_on_page`). With a list, exactly those (1-based) pages are
    read, caption or not. A page that raises is logged and skipped.

    A page saved turned is stood upright first, as the text extractor does (KI-119): its words
    and rules are stored sideways, and a table's rows would be read as columns.
    """
    from .pdf_fonts import open_pdf
    from .table_rules import find_on_page

    out = TableFindings()
    wanted = None if pages is None else set(pages)
    if wanted is not None and not wanted:
        return out
    with open_pdf(pdf_path) as doc:
        for page in doc:
            if page.rotation:
                page.remove_rotation()
        for number, page in enumerate(doc, start=1):
            if wanted is not None and number not in wanted:
                continue
            try:
                previous = doc[number - 2] if number > 1 else None
                found = find_on_page(page, gated=wanted is None, previous=previous)
            except Exception as e:  # one odd page must not cost the document its tables
                log.warning("table_page_failed", page=number, pdf=str(pdf_path), error=str(e))
                continue
            if not found.read:
                continue
            out.pages_read.append(number)
            for t in found.tables:
                rows = _normalise_rows(t.rows)
                if _is_meaningful(rows):
                    out.tables.append(
                        ExtractedTable(page=number, index=len(out.tables) + 1, rows=rows)
                    )
            out.uncertain += [{"page": number, "reasons": u.reasons} for u in found.uncertain]
            out.captions_without_table += [
                {"page": number, "caption": c[:120]} for c in found.captions_without_table
            ]
    return out


def extract_tables_from_pages(pdf_path: str, pages: list[int]) -> list[ExtractedTable]:
    """The tables on exactly the given (1-based) pages."""
    return find_tables(pdf_path, pages).tables


def extract_tables(pdf_path: str) -> list[ExtractedTable]:
    """The tables of a PDF, from every page that sets a table caption. ``[]`` when none."""
    return find_tables(pdf_path).tables
