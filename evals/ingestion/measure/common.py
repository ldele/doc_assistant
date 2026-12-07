"""Paths and licence rules shared by the ingestion measures.

The documents are never in the repository: they are fetched by manifest into a corpus folder,
`local/public-corpus/` by default (gitignored), or the folder named by `--corpus` or the
`PV_EVAL_CORPUS` environment variable. Truth lives in the repository under `truth/`, except the
notes of files whose licence does not allow re-hosting their sentences, which live in
`<corpus>/truth-local/`. Outputs go to `<corpus>/outputs/`, never into the repository.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
INGESTION = REPO / "evals" / "ingestion"
TRUTH = INGESTION / "truth"
MANIFESTS = INGESTION / "corpus"

#: Licences under which a note may quote the document's sentences in this public repository
#: (with the attribution the manifest carries). Anything else keeps its note in truth-local/.
COMMITTABLE_LICENCES = frozenset(
    {"CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "public-domain", "OGL-UK-3.0", "PSF-2.0"}
)


def corpus_root(arg: str | None = None) -> Path:
    """The corpus folder: the argument, else `PV_EVAL_CORPUS`, else `local/public-corpus/`."""
    chosen = arg or os.environ.get("PV_EVAL_CORPUS")
    return Path(chosen).resolve() if chosen else REPO / "local" / "public-corpus"


def outputs_dir(corpus: Path) -> Path:
    return corpus / "outputs"


def local_truth(corpus: Path) -> Path:
    return corpus / "truth-local"


def pin_utf8_stdout() -> None:
    """Windows consoles default to cp1252; every entry point prints UTF-8 (CONTEXT section 9)."""
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
