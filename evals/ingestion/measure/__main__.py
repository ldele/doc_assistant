"""One entry point for the ingestion measures: `python -m evals.ingestion.measure <command>`.

    list                 the categories, their report and their re-run command
    fetch <set>          fetch a document set by manifest (`--verify-only` checks what is there)
    text-formats         score the HTML, EPUB, DOCX and ODT readers (`--quick` for the subset)
    pdf-tables           score the PDF table finder (pieces, cells, publisher XML)
    pdf-figures          score the PDF figure finder and its captions (publisher XML)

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
    "references": ("references.md", "scorer not yet moved in"),
    "metadata-and-warnings": ("metadata-and-warnings.md", "scorer not yet moved in"),
    "passages": ("passages.md", "probe not yet moved in"),
    "pdf-text": ("pdf-text.md", "no truth yet"),
}


def _commands() -> dict[str, Callable[[list[str]], int]]:
    from . import fetch, pdf_figures, pdf_tables, text_formats

    return {
        "fetch": fetch.main,
        "text-formats": text_formats.main,
        "pdf-tables": pdf_tables.main,
        "pdf-figures": pdf_figures.main,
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
