"""Open the vector stores in a process of its own, to see whether they can be read (ADR-062).

A damaged store does not always fail with an error: some damage makes the vector-store library end
the whole process (measured 2026-12-24: a store whose ``header.bin`` holds garbage exits with heap
corruption). So the engine asks a child: it opens each store, counts it and searches it once, and
the engine reads the outcome, a sudden end included. The child also lets go of every file when it
ends, which a repair needs, since Windows refuses to rename an open one (KI-77).

Run as ``python -m doc_assistant.services.index_probe <store> …`` in development and as
``doc-assistant-api --check-index <store> …`` in the installed engine (``apps/api/__main__``).
"""

from __future__ import annotations

import re
import subprocess  # nosec B404
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import structlog

log = structlog.get_logger(__name__)

#: The installed engine's argument for this check, handled before anything else is imported.
FLAG = "--check-index"
#: How long the child may take. Reading an index is seconds; this only bounds a stuck drive.
TIMEOUT_S = 180.0

_READY = "PROBE ready"
_OK = "PROBE ok"
_FAILED = "PROBE failed: "
_NO_MEMORY = "PROBE out of memory"

#: SQLite's codes in the store library's messages that are no damage: in use, locked, read-only, a
#: drive that does not answer, a full disk, a file that cannot be opened.
_NO_DAMAGE = (5, 6, 8, 10, 13, 14)
_CODE = re.compile(r"\(code: (\d+)\)")
#: What the store library needs beside an index's own size: loading a healthy one of 14 MB failed
#: with 850 MB for the whole process and passed with 900 (2026-12-24).
_SPARE_MEMORY = 256 * 1024 * 1024


@dataclass(frozen=True)
class Probe:
    """``unknown``: the check itself could not run, which says nothing about the stores."""

    outcome: Literal["sound", "damaged", "unknown"]
    detail: str = ""


def _command(stores: list[Path]) -> list[str]:
    paths = [str(s) for s in stores]
    if getattr(sys, "frozen", False):
        return [sys.executable, FLAG, *paths]
    return [sys.executable, "-m", "doc_assistant.services.index_probe", *paths]


def probe(stores: list[Path]) -> Probe:
    """Read ``stores`` in a child process and say how it went. Never raises."""
    if not stores:
        return Probe("sound")
    try:
        done = subprocess.run(  # nosec B603  # this program's own executable, list-form
            _command(stores),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_S,
            # No console window on Windows; the flag does not exist elsewhere.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("index_check_did_not_run", error=str(e))
        return Probe("unknown", f"the check did not finish ({type(e).__name__})")
    result = read_outcome(done.stdout, done.returncode)
    log.info("index_checked", outcome=result.outcome, detail=result.detail or None)
    return result


def read_outcome(output: str, code: int) -> Probe:
    """What a child's lines and exit code mean. Damage is only claimed once the child had loaded
    the vector-store library and was reading the stores."""
    lines = output.splitlines()
    if _OK in lines:
        return Probe("sound")
    if _READY not in lines:
        return Probe("unknown", f"the check could not start (exit code {code})")
    if _NO_MEMORY in lines:
        return Probe("unknown", "there was not enough memory to check it")
    failed = next((x for x in lines if x.startswith(_FAILED)), None)
    if failed is not None:
        said = failed.removeprefix(_FAILED)
        code_said = _CODE.search(said)
        if code_said is not None and int(code_said.group(1)) & 0xFF in _NO_DAMAGE:
            return Probe("unknown", said)
        return Probe("damaged", said)
    return Probe("damaged", f"reading it ends the program (exit code {code & 0xFFFFFFFF:#x})")


def _say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _memory_is_short(stores: list[str]) -> bool:
    """Whether there is too little memory to load these stores. A store that fails to load for
    want of memory says the same as a damaged one, and the moment a check runs is after an engine
    that died, which short memory is one reason for. Asked by taking it: the only answer that
    counts a limit on this process as well as what the computer has left."""
    index = sum(f.stat().st_size for s in stores for f in Path(s).rglob("*.bin"))
    try:
        taken = bytearray(2 * index + _SPARE_MEMORY)
    except MemoryError:
        return True
    del taken
    return False


def _read(store: str) -> None:
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=store, settings=Settings(anonymized_telemetry=False))
    for collection in client.list_collections():
        if not collection.count():
            continue
        one = collection.get(limit=1, include=["embeddings"])["embeddings"]
        if one is not None and len(one):
            collection.query(query_embeddings=list(one[:1]), n_results=1, include=[])


def main(stores: list[str]) -> int:
    """The child: read every store once. Exit 0 when all could be read."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    import chromadb  # noqa: F401  # a library that cannot load is not a damaged index

    _say(_READY)
    # Said before reading: a store that ends the process says nothing after.
    if _memory_is_short(stores):
        _say(_NO_MEMORY)
    try:
        for store in stores:
            _read(store)
    except MemoryError:
        _say(_NO_MEMORY)
        return 1
    except BaseException as e:  # the store library raises its panics outside Exception
        if _memory_is_short(stores):
            _say(_NO_MEMORY)
        first = (str(e).strip().splitlines() or [""])[0]
        _say(_FAILED + (first or type(e).__name__))
        return 1
    _say(_OK)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
