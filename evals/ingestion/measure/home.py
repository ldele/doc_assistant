"""A scratch data home: the PDF set indexed by the app, for the measures that read a library.

    uv run python -m evals.ingestion.measure index-home HOME [--quick] [--wide-docx] [--corpus DIR]

The references and the metadata-and-warnings measures score what indexing *stored*: the cached
markdown, the metadata and the extraction record with its warnings. Those are written inside
indexing (`ingest.record.write_record`, with a database session), so the honest source is a
library the app indexed, not a copy of its passes. This command makes one: it copies the PDF set
into `HOME/sources/` (keeping `eval/`, `unseen1/`, `unseen2/`) and runs the app's own indexer,
`python -m doc_assistant.ingest`, with `DOC_DATA_DIR=HOME`. `--wide-docx` adds the two DOCX reports
of the text-format set whose wide tables the passages measure asks about (`WIDE_DOCX`).

The indexer runs with `PYTHONPATH` set to this checkout's `src/`, so a home built from a worktree
at an earlier commit is indexed by that commit's code: one home per arm of a before and after.

Guards: HOME may not be the repository's `data/` (the installed app opens it) nor inside it, and
must be an ASCII path (the vector store cannot persist under a non-ASCII one, KI-11). Any model
call goes to a local Ollama: the run sets `LLM_PROVIDER=ollama` and blanks the Anthropic key, so
a measure never bills the API. Indexing the 52 papers takes some minutes (embedding included).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import subprocess  # nosec B404 - runs the app's own indexer, fixed arguments
import sys
from pathlib import Path
from typing import Any

from .common import REPO, corpus_root

REAL_LIBRARY = (REPO / "data").resolve()

#: The quick subset of the PDF set for a home, one paper per failure kind the references and
#: warnings measures have shown: a retitled paper (gpipe), an author-year list (mpnn), a "Table N
#: shows" page (resnet), a table page missed that tables_missed names (dpr), years stored too
#: early (U05, V03), table pages missed with no caption to see (U10, V08), a cut title (U09), a
#: Frontiers first page and a list short by one (V04), a list short by two (V07), a list with no
#: heading (V12).
QUICK = (
    "eval/dpr_karpukhin_2020.pdf",
    "eval/gpipe_huang_2018.pdf",
    "eval/mpnn_gilmer_2017.pdf",
    "eval/resnet_he_2015.pdf",
    "unseen1/U05_",
    "unseen1/U09_",
    "unseen1/U10_",
    "unseen2/V03_",
    "unseen2/V04_",
    "unseen2/V07_",
    "unseen2/V08_",
    "unseen2/V12_",
)


#: The text-format set's two DOCX reports with long, wide tables (ADR-072's NPOS and FAIR).
WIDE_DOCX = (
    "docx/zenodo-4623713-Report_NPOS_F_Data_Stewardship_V1.1_20210319.docx",
    "docx/zenodo-7225070-Report_FAIR Data Steward in Lifesciences_v4.docx",
)


def key_of(filename: str) -> str:
    """`U01_plos_0359542.pdf` -> `U01`; an eval paper keeps its stem."""
    stem = Path(filename).stem
    return stem.split("_")[0] if stem[:1] in "UV" and stem[1:3].isdigit() else stem


def check_home(home: Path) -> Path:
    home = home.resolve()
    if home == REAL_LIBRARY or REAL_LIBRARY in home.parents:
        raise SystemExit(f"refusing {home}: the repository's data/ is the owner's library")
    if not str(home).isascii():
        raise SystemExit(f"refusing {home}: the vector store needs an ASCII path (KI-11)")
    return home


def open_library(home: Path) -> sqlite3.Connection:
    """The home's library.db, read-only."""
    db_path = check_home(home) / "library.db"
    if not db_path.exists():
        raise SystemExit(f"no library at {home}: build one with `index-home {home}`")
    db = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def documents(home: Path) -> list[dict[str, Any]]:
    """Each indexed document: key, id, filename, its cached markdown path."""
    with open_library(home) as db:
        rows = db.execute("select id, filename, source_cache from documents").fetchall()
    return [
        {
            "key": key_of(r["filename"]),
            "id": r["id"],
            "filename": r["filename"],
            "cache": r["source_cache"],
        }
        for r in rows
    ]


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m evals.ingestion.measure index-home")
    p.add_argument("home", help="the new data home (ASCII path, e.g. local/homes/eval-HEAD)")
    p.add_argument("--quick", action="store_true", help="only the quick subset (QUICK)")
    p.add_argument("--wide-docx", action="store_true", help="add the two WIDE_DOCX reports")
    p.add_argument("--corpus", metavar="DIR", help="the folder holding pdf/ and formats/")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    home = check_home(Path(args.home))
    corpus = corpus_root(args.corpus)
    pdfs = sorted((corpus / "pdf").glob("*/*.pdf"))
    if args.quick:
        pdfs = [p for p in pdfs if any(f"{p.parent.name}/{p.name}".startswith(q) for q in QUICK)]
    if not pdfs:
        print("no PDF in the corpus folder: run `fetch pdf` first", file=sys.stderr)
        return 1
    if (home / "library.db").exists():
        print(f"{home} already holds a library; choose a new folder", file=sys.stderr)
        return 1
    sources = [(pdf, f"{pdf.parent.name}/{pdf.name}") for pdf in pdfs]
    if args.wide_docx:
        for name in WIDE_DOCX:
            if not (corpus / "formats" / name).exists():
                print(f"absent: formats/{name} (run `fetch text-formats`)", file=sys.stderr)
                return 1
            sources.append((corpus / "formats" / name, name))
    for src, rel in sources:
        dest = home / "sources" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    env = {
        **os.environ,
        "DOC_DATA_DIR": str(home),
        "PYTHONPATH": str(REPO / "src"),
        "LLM_PROVIDER": "ollama",
        "LLM_MODEL": os.environ.get("PV_EVAL_OLLAMA_MODEL", "llama3.1:8b"),
        # A blank, not a key: no measure may bill the API.
        "ANTHROPIC_API_KEY": "disabled-for-measure",  # pragma: allowlist secret
    }
    print(f"indexing {len(sources)} documents into {home} (model calls, if any, go to Ollama)")
    done = subprocess.run(  # nosec B603 - the app's indexer, no user input in the arguments
        [sys.executable, "-m", "doc_assistant.ingest"], env=env, cwd=REPO, check=False
    )
    return done.returncode
