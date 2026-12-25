"""The address under which SQLite opens a file read-only.

``mode=ro`` exists only in SQLite's address form, and an address put together by hand is wrong for
some folders: ``Path.as_uri`` gives a network folder a server part, which SQLite refuses with a
plain error (so a healthy library on a shared drive read as a damaged one), and ``file:`` followed
by the bare path ends at the first ``#`` or ``?`` in a folder's name.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote


def sqlite_uri(path: Path, mode: str = "ro") -> str:
    """``path`` for ``sqlite3.connect(..., uri=True)``. The server part is always empty: a network
    folder keeps its two slashes behind it (``file:////server/share/...``)."""
    posix = path.absolute().as_posix()
    if not posix.startswith("/"):
        posix = f"/{posix}"  # a drive letter: file:///C:/...
    return f"file://{quote(posix, safe='/:')}?mode={mode}"
