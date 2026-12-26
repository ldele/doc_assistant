"""`/library` and the commands that name a document, over a small database.

`/library` used to print every document with the start of its id, which was the only way to learn
what `/cites` and its like wanted. The list is short now and shows no id, so those commands take a
title: both halves are pinned here.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from doc_assistant.answer.commands import LIBRARY_SHOWN, execute_command, library_command
from doc_assistant.db import session as session_mod
from doc_assistant.db.models import Base, Document, DocumentMeta
from doc_assistant.db.session import session_scope
from doc_assistant.library import newest_documents


@pytest.fixture(autouse=True)
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod, "_SessionLocal", sessionmaker(bind=engine, autoflush=False, future=True)
    )
    yield
    engine.dispose()


def _add(n: int, *, title: str | None = None, **over: object) -> str:
    doc_id = f"{n:08d}-document-under-test"
    values: dict[str, object] = {
        "id": doc_id,
        "filename": f"file{n}.pdf",
        "source_original": f"/library/file{n}.pdf",
        "doc_hash": f"h{n}",
        "format": "pdf",
        "title": title,
        "chunk_count": 5,
        "extraction_health": "healthy",
        "added_at": datetime(2026, 1, 1) + timedelta(days=n),
        **over,
    }
    with session_scope() as session:
        session.add(Document(**values))
    return doc_id


def test_the_list_is_short_newest_first_and_counts_the_rest() -> None:
    for n in range(LIBRARY_SHOWN + 4):
        _add(n, title=f"Paper {n}")
    text, listing = library_command("")
    assert listing is not None
    assert [d.title for d in listing.documents][:2] == ["Paper 13", "Paper 12"]
    assert len(listing.documents) == LIBRARY_SHOWN
    assert (listing.matching, listing.total) == (14, 14)
    assert "Paper" not in text, "the window lists them under the text: not twice"
    assert "00000013" not in text, "no internal id"


def test_a_filter_counts_what_matches_and_the_whole() -> None:
    _add(1, title="Fine")
    _add(2, title="Bad", extraction_health="broken", chunk_count=0)
    _add(3, title="Book", format="epub")
    _add(4, title="Put away", is_archived=True)
    text, listing = library_command("broken")
    assert listing is not None
    assert [d.title for d in listing.documents] == ["Bad"]
    assert (listing.matching, listing.total, listing.health) == (1, 3, "broken")
    assert "**3 documents**" in text and "**1** of them is broken" in text
    _, books = library_command("epub")
    assert books is not None and [d.title for d in books.documents] == ["Book"]
    assert library_command("nonsense") == (
        "Unknown library filter: `nonsense`. Try `/help`.",
        None,
    )


def test_an_empty_library_lists_nothing_and_says_so() -> None:
    text, listing = library_command("")
    assert listing is not None and listing.documents == [] and listing.matching == 0
    assert "no documents yet" in text


def test_a_row_shows_the_persons_own_title_and_else_the_file_name() -> None:
    edited = _add(1, title="As extracted")
    _add(2)
    with session_scope() as session:
        session.add(DocumentMeta(document_id=edited, title_override="As I call it"))
    found, _ = newest_documents(5)
    assert [d.title for d in found] == ["file2.pdf", "As I call it"]


def test_the_document_commands_take_a_title() -> None:
    _add(1, title="Pointer Networks")
    _add(2, title="Recurrent Entity Networks")
    assert "Pointer Networks" in execute_command("document", "00000001")
    assert "**file1.pdf**" in execute_command("cites", "pointer")
    several = execute_command("similar", "networks")
    assert "2 documents match" in several and "- Recurrent Entity Networks" in several
    assert "No document found matching `transformers`" in execute_command("graph", "transformers")


def test_a_title_is_not_taken_for_an_id() -> None:
    """A title longer than an id was looked up as one and "could not be loaded"; a short word that
    happens to start one document's id opened that document."""
    long_title = "Neural Message Passing for Quantum Chemistry"
    _add(1, title=long_title, id="b6b34285-dd3b-470a-92ad-36439c29e561", filename="gilmer.pdf")
    _add(2, title="The B Side")
    assert "## gilmer.pdf" in execute_command("document", long_title.lower())
    assert "**file2.pdf**" in execute_command("cites", "b")
    for named in ("b6b34285", "b6b34285-dd3b-470a-92ad-36439c29e561"):
        assert "## gilmer.pdf" in execute_command("document", named)
