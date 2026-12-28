"""CLI entrypoint for ingest: ``--rebuild`` | ``--path P`` | ``--files P…`` plus ``--dry-run``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from doc_assistant import config
from doc_assistant.ingest import _resolve_walk_root, main
from doc_assistant.ingest.rebuild import RebuildRefusedError
from doc_assistant.ingest.workers import lower_process_priority


def _cli() -> None:
    # `python -m doc_assistant.ingest` is a program entrypoint (not a library import),
    # so it configures logging here — the only place src/ does, and only when run as a
    # program. Without it the converted progress events would be silenced (ADR-003).
    from doc_assistant.logging_config import configure_logging

    configure_logging(json=config.LOG_JSON, level=config.LOG_LEVEL)
    # This process does nothing but index, so all of it goes behind the user's other work.
    lower_process_priority()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe the vector store and re-embed everything",
    )
    parser.add_argument(
        "--skip-cleanup",
        action="store_true",
        help="Skip the orphan cleanup pass",
    )
    parser.add_argument(
        "--path",
        type=str,
        default=None,
        help=(
            "Limit ingest to one file or subdirectory. Accepts an absolute path, "
            "a path relative to CWD, or a path relative to DOCS_PATH. "
            "Orphan cleanup is skipped when --path is set."
        ),
    )
    parser.add_argument(
        "--files",
        type=str,
        nargs="+",
        default=None,
        metavar="P",
        help=(
            "Ingest exactly these files (absolute paths). An explicit selection: it overrides a "
            "file's `excluded` flag, skips orphan cleanup, and is mutually exclusive with "
            "--path and --rebuild."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Print the ingest plan (would_add / would_reembed / skip_unchanged / excluded) and "
            "exit WITHOUT loading the embedding model or opening Chroma."
        ),
    )
    parser.add_argument(
        "--workers",
        default=None,
        help=(
            "How much of this machine extraction may use: off | light | balanced | full, or an "
            "explicit number. Defaults to the saved setting (light). Output-neutral — it "
            "changes how long ingest takes, never what it produces. `DOC_INGEST_WORKERS` "
            "overrides it."
        ),
    )
    args = parser.parse_args()
    # --files / --path / --rebuild are mutually exclusive (main() re-checks; fail fast here too).
    chosen = [
        name
        for name, on in (
            ("--files", args.files),
            ("--path", args.path),
            ("--rebuild", args.rebuild),
        )
        if on
    ]
    if len(chosen) > 1:
        parser.error(f"{' and '.join(chosen)} are mutually exclusive")
    file_paths = [Path(p) for p in args.files] if args.files else None
    try:
        _resolve_walk_root(args.path)
    except FileNotFoundError as e:
        parser.error(str(e))
    try:
        stats = main(
            force_rebuild=args.rebuild,
            skip_cleanup=args.skip_cleanup,
            scope=args.path,
            files=file_paths,
            dry_run=args.dry_run,
            workers=args.workers,
        )
    except RebuildRefusedError as e:
        sys.stderr.write(f"{e}\n")
        sys.exit(1)
    # A script that runs this must be able to tell a run in which nothing could be read.
    if stats.get("error") and not stats.get("added") and not stats.get("skipped"):
        sys.exit(1)


if __name__ == "__main__":
    _cli()
