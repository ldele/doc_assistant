"""Papers renumbered outside the app: what a person wrote stays with the paper it was written on.

By its path alone, a file renamed to a name another document had took that document's place, with
its notes, folders and typed titles (review of 2026-12-24).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
from sqlalchemy import select

from doc_assistant import config, ingest
from doc_assistant.db.models import Document as DBDocument
from doc_assistant.db.session import session_scope
from doc_assistant.ingest import moved, reread
from doc_assistant.ingest.cache import get_cache_path, source_record_path
from doc_assistant.ingest.rebuild import RebuildRefusedError

from .test_ingest_moves_and_rebuilds import _close_the_app, _store, _write, library

__all__ = ["library"]  # the fixture


def _papers(library: Path, *names: str) -> None:
    """One paper a name, its text says which (*paper 01*), and a note on each saying the same. Of
    different lengths, as papers are."""
    for name in names:
        _write(library / f"{name}.md", f"This is paper {name}." + " And more." * int(name))
    ingest.main(workers=1)
    with session_scope() as session:
        for doc in session.scalars(select(DBDocument)):
            doc.notes = f"paper {Path(doc.filename).stem}"


def _shift(library: Path, *moves: tuple[str, str]) -> None:
    for old, new in moves:
        (library / f"{old}.md").rename(library / f"{new}.md")


def _notes_and_places() -> dict[str, str]:
    """``{note: file name}``, after checking that every note is on the paper it speaks of, and that
    a document with a file is found under that file's name with that file's text."""
    out: dict[str, str] = {}
    with session_scope() as session:
        rows = [
            (d.id, d.doc_hash, d.notes, d.filename, d.source_original)
            for d in session.scalars(select(DBDocument))
        ]
    for doc_id, doc_hash, note, filename, source in rows:
        for store in (config.CHROMA_PATH, config.PC_CHROMA_PATH):
            got = _store(store).get(
                where={"doc_hash": doc_hash}, include=["documents", "metadatas"]
            )
            text = " ".join(got["documents"])
            assert text, f"{filename} has no passages"
            if note is not None:
                assert note in text, f"the note {note!r} is on another paper: {filename}"
            assert {m["document_id"] for m in got["metadatas"]} == {doc_id}
            assert {m["source_original"] for m in got["metadatas"]} == {source}
        if Path(source).exists() and note is not None:
            assert note in Path(source).read_text(encoding="utf-8")
        out[str(note)] = str(filename)
    return out


def _forget_the_bytes(library: Path) -> None:
    """As a library indexed before 2026-12-24 and run once since: size and date, no SHA-256."""
    for source in library.glob("*.md"):
        record = source_record_path(get_cache_path(source))
        data = json.loads(record.read_text(encoding="utf-8"))
        record.write_text(json.dumps({**data, "sha256": None}), encoding="utf-8")


def _made_room(library: Path) -> dict[str, str]:
    _shift(library, ("03", "04"), ("02", "03"), ("01", "02"))
    _write(library / "01.md", "A new one at the front.")
    return {"paper 01": "02.md", "paper 02": "03.md", "paper 03": "04.md", "None": "01.md"}


def _closed_the_gap(library: Path) -> dict[str, str]:
    (library / "01.md").unlink()
    _shift(library, ("02", "01"), ("03", "02"))
    return {"paper 01": "01 (replaced).md", "paper 02": "01.md", "paper 03": "02.md"}


def _swapped(library: Path) -> dict[str, str]:
    _shift(library, ("01", "x"), ("02", "01"), ("x", "02"))
    return {"paper 01": "02.md", "paper 02": "01.md", "paper 03": "03.md"}


@pytest.mark.parametrize("what_they_did", [_made_room, _closed_the_gap, _swapped])
@pytest.mark.parametrize("how", ["run", "bytes not recorded", "app first", "rebuild"])
def test_a_note_stays_with_its_paper(
    library: Path, what_they_did: Callable[[Path], dict[str, str]], how: str
) -> None:
    _papers(library, "01", "02", "03")
    if how == "bytes not recorded":
        _forget_the_bytes(library)
    expected = what_they_did(library)
    if how == "app first":  # *Ingest selected*: it reads the files and moves no document
        ingest.main(files=sorted(library.glob("*.md")), workers=1)
    if how == "rebuild":
        _close_the_app()
    ingest.main(force_rebuild=how == "rebuild", workers=1)
    assert _notes_and_places() == expected

    _close_the_app()
    ingest.main(workers=1)
    assert _notes_and_places() == expected, "a second run changes nothing"


def test_an_unfiled_paper_whose_name_was_taken_goes_as_a_deleted_one_does(library: Path) -> None:
    _papers(library, "01", "02")
    with session_scope() as session:
        for doc in session.scalars(select(DBDocument)):
            doc.notes = None
    (library / "01.md").unlink()
    _shift(library, ("02", "01"))
    ingest.main(workers=1)
    assert _notes_and_places() == {"None": "01.md"}


def test_an_older_version_set_aside_keeps_what_was_written_on_it(library: Path) -> None:
    """The bytes are the old version's, and so is the note: it is not put on a text it was not
    written about."""
    _papers(library, "01")
    (library / "old").mkdir()
    (library / "01.md").rename(library / "old" / "01.md")
    _write(library / "01.md", "Another version with other words.")
    ingest.main(workers=1)
    with session_scope() as session:
        places = {d.source_original: d.notes for d in session.scalars(select(DBDocument))}
    assert places == {
        str((library / "old" / "01.md").resolve()): "paper 01",
        str((library / "01.md").resolve()): None,
    }


def test_a_file_changed_in_place_keeps_its_document_beside_a_copy_of_the_old_one(
    library: Path,
) -> None:
    """A PDF marked up in a reader: other bytes, the same text. The backup is only a copy."""
    _papers(library, "01")
    paper = library / "01.md"
    before = paper.read_bytes()
    (library / "01 - Copy.md").write_bytes(before)
    paper.write_bytes(b"\xef\xbb\xbf" + before)  # read as the same text
    os.utime(paper, (1_900_000_000, 1_900_000_000))
    ingest.main(workers=1)
    with session_scope() as session:
        rows = [(d.filename, d.notes) for d in session.scalars(select(DBDocument))]
    assert ("01.md", "paper 01") in rows


@pytest.mark.parametrize("stop_at", range(1, 14))
def test_moves_cut_short_are_ended_at_the_next_start(
    library: Path, monkeypatch: pytest.MonkeyPatch, stop_at: int
) -> None:
    """The program ends at any one of the steps that write; the next start finishes the rest."""
    _papers(library, "01", "02", "03")
    expected = _made_room(library)
    calls: list[str] = []

    def counted(name: str, real: Callable[..., object]) -> Callable[..., object]:
        def step(*args: object, **kw: object) -> object:
            calls.append(name)
            if len(calls) == stop_at:
                raise KeyboardInterrupt
            return real(*args, **kw)

        return step

    with monkeypatch.context() as cut:
        cut.setattr(moved, "_write_plan", counted("plan", moved._write_plan))
        cut.setattr(moved, "_relabel_passages", counted("passages", moved._relabel_passages))
        cut.setattr(moved.registry, "follow_move", counted("list", moved.registry.follow_move))
        cut.setattr(moved.os, "replace", counted("text", os.replace))
        with pytest.raises(KeyboardInterrupt):
            ingest.main(workers=1)
    _close_the_app()
    reread.settle_all()
    ingest.main(workers=1)
    assert _notes_and_places() == expected
    assert not (Path(config.CACHE_PATH) / ".moving").exists()


def test_a_moved_files_text_moves_with_it(library: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Deleted and read again before: a renamed folder of a thousand papers was read whole."""
    from doc_assistant.ingest import cache

    _papers(library, "01", "02", "03")
    _shift(library, ("03", "04"), ("02", "03"), ("01", "02"))
    read: list[str] = []
    real = cache.extract_into
    monkeypatch.setattr(
        cache, "extract_into", lambda p, *a, **kw: read.append(p.name) or real(p, *a, **kw)
    )
    ingest.main(workers=1)
    assert read == []
    assert _notes_and_places() == {"paper 01": "02.md", "paper 02": "03.md", "paper 03": "04.md"}


# --- a rebuild and the documents without their file ------------------------------------------- #


def test_a_rebuild_keeps_the_passages_of_a_filed_paper_whose_file_is_gone(library: Path) -> None:
    _papers(library, "01", "02")
    (library / "01.md").unlink()
    _close_the_app()
    ingest.main(force_rebuild=True, workers=1)
    assert _notes_and_places() == {"paper 01": "01.md", "paper 02": "02.md"}


def test_a_rebuild_is_refused_when_passages_could_not_be_read_again(library: Path) -> None:
    """Neither the file nor its saved text: the search index holds the only copy."""
    _papers(library, "01", "02")
    (library / "01.md").unlink()
    get_cache_path(library / "01.md").unlink()
    _close_the_app()
    with pytest.raises(RebuildRefusedError, match="1 document has neither a file nor a saved"):
        ingest.main(force_rebuild=True, workers=1)
    assert _notes_and_places() == {"paper 01": "01.md", "paper 02": "02.md"}


def test_an_old_cache_two_files_shared_says_nothing_of_either(library: Path) -> None:
    """Until 2026-12-20 `paper.md` and `paper.txt` shared `paper.md` in the cache. What lies there
    now is one's alone, and the other's row still names it."""
    _write(library / "paper.md", "This is paper md.")
    _write(library / "paper.txt", "This is paper txt, a longer one.")
    ingest.main(workers=1)
    with session_scope() as session:
        for doc in session.scalars(select(DBDocument)):
            doc.notes = f"paper {doc.format}"
            if doc.format == "txt":
                doc.source_cache = str(get_cache_path(library / "paper.md"))
    (library / "sub").mkdir()
    for name in ("paper.md", "paper.txt"):
        (library / name).rename(library / "sub" / name)
    ingest.main(workers=1)
    assert _notes_and_places() == {"paper md": "paper.md", "paper txt": "paper.txt"}
