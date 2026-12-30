"""A person's keywords beside the ones the app finds (ADR-078): added, removed, put back, and all
of it still there when the app's words are found again."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

import doc_assistant.db.session as session_mod
from doc_assistant import config
from doc_assistant.db.models import (
    Base,
    Concept,
    ConceptAlias,
    Document,
    Keyword,
    RemovedKeyword,
    Tag,
)
from doc_assistant.db.session import session_scope
from doc_assistant.ingest.cleanup import hand_over, touched_by_a_person
from doc_assistant.knowledge.keywords import extract_keywords
from doc_assistant.library import keyword_edits as edits
from doc_assistant.library.documents import get_document_details, list_documents
from doc_assistant.library.keyword_edits import PaperKeywords

ATTENTION = "attention heads attend. wsj parsing. attention heads. wsj parsing. attention heads."
TRANSLATION = "alignment model. alignment aligns. lstm decoder. alignment model. lstm decoder."


@pytest.fixture
def lib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    engine = create_engine(f"sqlite:///{tmp_path / 'library.db'}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod,
        "_SessionLocal",
        sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True),
    )
    (tmp_path / "cache").mkdir()
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path / "cache")
    monkeypatch.setattr(config, "DOCS_PATH", tmp_path)
    yield tmp_path
    engine.dispose()


def _paper(home: Path, name: str, text: str = "") -> str:
    cache = home / "cache" / f"{name}.md"
    cache.write_text(text, encoding="utf-8")
    with session_scope() as session:
        doc = Document(
            filename=f"{name}.pdf",
            source_original=str(home / f"{name}.pdf"),
            source_cache=str(cache),
            doc_hash=f"hash-{name}",
            format="pdf",
        )
        session.add(doc)
        session.flush()
        return str(doc.id)


def _find() -> None:
    extract_keywords(apply=True, force=True, top_k=15, ngram_max=1, min_chars=3)


def _shown(doc_id: str) -> list[str]:
    return next(d.keywords for d in list_documents() if d.id == doc_id)


@pytest.fixture
def two(lib: Path) -> tuple[str, str]:
    ids = _paper(lib, "attention", ATTENTION), _paper(lib, "translation", TRANSLATION)
    _find()
    return ids


def test_what_a_person_did_survives_the_apps_words_found_again(two: tuple[str, str]) -> None:
    """The three failures the decision was made on: an added word the app has elsewhere was lost, a
    removed one came back, and two spellings stood side by side."""
    paper, other = two
    edits.add_keyword("alignment", [paper])
    edits.add_keyword("LSTM", [paper])
    assert "wsj" in _shown(paper)
    edits.remove_keyword(paper, "wsj")
    before = edits.paper_keywords(paper)

    _find()

    assert edits.paper_keywords(paper) == before
    assert before is not None and before.own == ["alignment", "LSTM"]
    assert "wsj" not in _shown(paper) and before.removed == ["wsj"]
    # One spelling, the person's, on the paper where the app found the word.
    assert "LSTM" in _shown(other) and "lstm" not in _shown(other)


def test_a_removed_word_leaves_a_gap_and_goes_back_to_its_place(two: tuple[str, str]) -> None:
    paper, _ = two
    start = _shown(paper)
    word = start[1]
    after = edits.remove_keyword(paper, word.upper())
    assert after is not None
    assert (after.found, after.removed) == ([w for w in start if w != word], [word])
    _find()
    assert _shown(paper) == after.found
    back = edits.put_back_keyword(paper, word)
    assert back is not None and (back.found, back.removed) == (start, [])


def test_a_word_is_removed_from_one_paper_only(lib: Path) -> None:
    a, b = _paper(lib, "a"), _paper(lib, "b")
    edits.add_keyword("vision", [a, b])
    edits.remove_keyword(a, "vision")
    assert (_shown(a), _shown(b)) == ([], ["vision"])


def test_making_an_app_word_yours_shows_it_once_and_removing_it_keeps_it_away(
    two: tuple[str, str],
) -> None:
    paper, _ = two
    word = _shown(paper)[0]
    edits.add_keyword(word, [paper])
    words = edits.paper_keywords(paper)
    assert words is not None and words.own == [word] and word not in words.found
    after = edits.remove_keyword(paper, word)
    assert after is not None and (after.own, after.removed) == ([], [word])
    _find()
    assert word not in _shown(paper)


def test_a_removed_word_written_again_is_yours_and_no_longer_listed_as_removed(
    two: tuple[str, str],
) -> None:
    paper, _ = two
    edits.remove_keyword(paper, "wsj")
    edits.add_keyword("WSJ", [paper])
    words = edits.paper_keywords(paper)
    assert words is not None and (words.own, words.removed) == (["WSJ"], [])
    # Taken off again, it is still away when the app finds its words.
    edits.remove_keyword(paper, "wsj")
    _find()
    assert "wsj" not in [w.casefold() for w in _shown(paper)]


def test_the_first_spelling_stays_until_the_word_is_on_no_paper(lib: Path) -> None:
    a, b = _paper(lib, "a"), _paper(lib, "b")
    assert edits.add_keyword("  \u00c9poque   moderne ", [a]) == edits.KeywordAdded(
        "\u00c9poque moderne", 1, 0
    )
    # Accents too: SQLite's own lower() would call these two words.
    assert edits.add_keyword("\u00e9poque Moderne", [a, b]) == edits.KeywordAdded(
        "\u00c9poque moderne", 1, 1
    )
    for paper in (a, b):
        edits.remove_keyword(paper, "\u00c9POQUE MODERNE")
    assert edits.add_keyword("\u00e9poque moderne", [a]).word == "\u00e9poque moderne"


def test_what_is_no_keyword_is_refused(lib: Path) -> None:
    a = _paper(lib, "a")
    with pytest.raises(ValueError, match="Write a word"):
        edits.add_keyword("  ", [a])
    with pytest.raises(ValueError, match="at most 80"):
        edits.add_keyword("x" * 81, [a])
    with pytest.raises(LookupError):
        edits.add_keyword("vision", ["nothing"])
    assert edits.paper_keywords("nothing") is None
    assert edits.remove_keyword("nothing", "x") is None
    assert edits.put_back_keyword("nothing", "x") is None
    assert edits.put_back_keyword(a, "never there") == PaperKeywords()


def test_a_library_without_any_word_from_the_app(lib: Path) -> None:
    from doc_assistant.library.summary import summarise_collection

    a, b = _paper(lib, "a"), _paper(lib, "b")
    assert edits.paper_keywords(a) == PaperKeywords()
    assert summarise_collection().found.keywords.on_record == 0
    edits.add_keyword("vision", [a])
    summary = summarise_collection()
    assert (summary.found.keywords.on_record, summary.found.keywords.none_on_record) == (1, 1)
    assert [d.id for d in list_documents(issue="no_keywords")] == [b]
    details = get_document_details(a)
    assert details is not None and details.keywords == ["vision"]


def test_a_concept_counts_the_persons_words_and_the_graph_gets_none(two: tuple[str, str]) -> None:
    from doc_assistant.library.keywords import (
        _all_keyword_names,
        get_keyword_family,
        list_keyword_families,
    )

    paper, _ = two
    with session_scope() as session:
        concept = Concept(label="Recurrent network", source="manual")
        concept.aliases.append(ConceptAlias(alias="lstm"))
        session.add(concept)
        session.flush()
        concept_id = str(concept.id)
    edits.add_keyword("LSTM", [paper])
    one = get_keyword_family(concept_id)
    assert one is not None and one.doc_count == 2
    assert [f.doc_count for f in list_keyword_families()] == [2]
    names = _all_keyword_names()
    assert "LSTM" in names and "lstm" not in names
    edits.remove_keyword(paper, "wsj")
    assert "wsj" not in _all_keyword_names()
    with session_scope() as session:
        assert session.scalar(select(func.count()).select_from(Concept)) == 1


def test_two_rows_of_one_file_keep_what_was_removed(two: tuple[str, str], lib: Path) -> None:
    paper, _ = two
    edits.remove_keyword(paper, "wsj")
    second = _paper(lib, "second", ATTENTION)
    _find()
    assert "wsj" in _shown(second)
    with session_scope() as session:
        row, kept = session.get(Document, paper), session.get(Document, second)
        assert row is not None and kept is not None
        assert touched_by_a_person(session, row) and not touched_by_a_person(session, kept)
        hand_over(session, row, kept)
    words = edits.paper_keywords(second)
    assert words is not None and words.removed == ["wsj"] and "wsj" not in words.found


def test_a_deleted_paper_takes_its_words_along(two: tuple[str, str]) -> None:
    paper, other = two
    edits.add_keyword("vision", [paper])
    edits.remove_keyword(paper, "wsj")

    with session_scope() as session:
        doc = session.get(Document, paper)
        assert doc is not None
        session.delete(doc)
    with session_scope() as session:
        assert session.scalar(select(func.count()).select_from(RemovedKeyword)) == 0
    assert "vision" not in _shown(other)


def test_the_routes(lib: Path) -> None:
    from apps.api.main import create_app

    a, b = _paper(lib, "a"), _paper(lib, "b")

    class _Controller:
        def chunk_count(self) -> int:
            return 0

    client = TestClient(create_app(controller=_Controller()))  # type: ignore[arg-type]
    add = "/api/library/keywords"
    r = client.post(add, json={"word": " Vision ", "document_ids": [a, b]})
    assert (r.status_code, r.json()) == (200, {"word": "Vision", "added": 2, "already": 0})
    r = client.post(add, json={"word": "vision", "document_ids": [a]})
    assert r.json() == {"word": "Vision", "added": 0, "already": 1}
    refused = client.post(add, json={"word": " ", "document_ids": [a]})
    assert (refused.status_code, refused.json()["detail"]) == (422, "Write a word first.")
    assert client.post(add, json={"word": "x", "document_ids": ["no"]}).status_code == 404
    listed = {d["id"]: d for d in client.get("/api/library/documents").json()}
    assert (listed[a]["own_keywords"], listed[a]["keywords"]) == (["Vision"], ["Vision"])
    words = f"/api/library/documents/{a}/keywords"
    assert client.get(words).json() == {"own": ["Vision"], "found": [], "removed": []}
    gone = client.post(f"{words}/remove", json={"word": "VISION"})
    assert gone.json() == {"own": [], "found": [], "removed": []}
    assert client.post(f"{words}/put-back", json={"word": "vision"}).status_code == 200
    assert client.get("/api/library/documents/no/keywords").status_code == 404


def test_a_label_on_no_paper_changes_no_spelling(lib: Path) -> None:
    a = _paper(lib, "a")
    with session_scope() as session:
        doc = session.get(Document, a)
        assert doc is not None
        doc.keywords.append(Keyword(name="lstm", source="extracted"))
    edits.add_keyword("LSTM", [a])
    edits.remove_keyword(a, "lstm")
    with session_scope() as session:
        assert session.scalar(select(func.count()).select_from(Tag)) == 0
    back = edits.put_back_keyword(a, "LSTM")
    assert back is not None and back.found == ["lstm"]
