"""What the database layer raises about the library file itself."""

from __future__ import annotations

from pathlib import Path


class LibraryMissingError(FileNotFoundError):
    """The library that was asked for is not there, and making a new one was not asked for."""

    def __init__(self, folder: Path) -> None:
        super().__init__(f"no library.db in {folder}")
        self.folder = folder
