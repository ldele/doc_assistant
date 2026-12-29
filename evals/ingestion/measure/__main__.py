"""One entry point for the ingestion measures: `python -m evals.ingestion.measure <command>`.

    list                 the categories, their report and their re-run command
    fetch <set>          fetch a document set by manifest (`--verify-only` checks what is there)
    index-home HOME      index the PDF set into a new scratch data home, for the measures that
                         read a library (references, metadata-and-warnings, passages, pdf-text)
    text-formats         score the HTML, EPUB, DOCX and ODT readers (`--quick` for the subset)
    pdf-tables           score the PDF table finder (pieces, cells, publisher XML)
    pdf-figures          score the PDF figure finder and its captions (publisher XML)
    references HOME      score the reference parser's entry counts, on an indexed home
    marked-lists HOME    read each list back from the pages, between two marks (ADR-077)
    metadata-and-warnings HOME   score the extraction record's warnings, on an indexed home
    passages HOME        retrieval of long-table values once tables are cut, on an indexed home
    pdf-text HOME        body text, reading order and added text against the publishers' XML

Each command takes `--help`. The reports are in evals/ingestion/<category>.md.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

from .common import pin_utf8_stdout

#: Category -> (report, state). A category with no command yet says what is missing.
CATEGORIES: dict[str, tuple[str, str]] = {
    "text-formats": ("text-formats.md", "measured"),
    "pdf-tables": ("pdf-tables.md", "measured"),
    "pdf-figures": ("pdf-figures.md", "measured"),
    "references": ("references.md", "measured; reads a home (index-home)"),
    "marked-lists": ("references.md", "measured; reads a home (index-home)"),
    "metadata-and-warnings": ("metadata-and-warnings.md", "measured; reads a home"),
    "passages": ("passages.md", "measured; reads a home (--wide-docx)"),
    "pdf-text": ("pdf-text.md", "measured; reads a home"),
}


def _commands() -> dict[str, Callable[[list[str]], int]]:
    from . import (
        fetch,
        home,
        marked_lists,
        metadata_warnings,
        passages,
        pdf_figures,
        pdf_tables,
        pdf_text,
        references,
        text_formats,
    )

    return {
        "fetch": fetch.main,
        "index-home": home.main,
        "text-formats": text_formats.main,
        "pdf-tables": pdf_tables.main,
        "pdf-figures": pdf_figures.main,
        "references": references.main,
        "marked-lists": marked_lists.main,
        "metadata-and-warnings": metadata_warnings.main,
        "passages": passages.main,
        "pdf-text": pdf_text.main,
    }


def main(argv: list[str]) -> int:
    pin_utf8_stdout()
    commands = _commands()
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "list":
        for name, (report, state) in CATEGORIES.items():
            runnable = "yes" if name in commands else "no"
            print(f"{name:24} runnable: {runnable:3}  {state:28} evals/ingestion/{report}")
        return 0
    command = commands.get(argv[0])
    if command is None:
        print(f"unknown command {argv[0]!r}; try `list`", file=sys.stderr)
        return 2
    return command(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
