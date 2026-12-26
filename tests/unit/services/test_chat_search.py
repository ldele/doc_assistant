"""Search inside past chats (`services.chat_search`): which chats, which turns, which words."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest

from doc_assistant.db.models import AnswerRecord
from doc_assistant.db.session import session_scope
from doc_assistant.services.chat_search import (
    MAX_CHARS,
    MAX_CHATS,
    MAX_EXCERPTS,
    ChatSearch,
    search_chats,
)
from doc_assistant.services.conversations import set_conversation_meta

START = datetime(2026, 7, 13, 10, 0, 0)


@pytest.fixture(autouse=True)
def temp_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from doc_assistant.db import session as session_mod
    from doc_assistant.db.models import Base

    engine = create_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}", future=True)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(session_mod, "_engine", engine)
    monkeypatch.setattr(
        session_mod, "_SessionLocal", sessionmaker(bind=engine, autoflush=False, future=True)
    )
    yield
    engine.dispose()


def _turn(
    session_id: str | None, question: str, answer: str, minute: int = 0, *, rewritten: str = ""
) -> str:
    with session_scope() as session:
        row = AnswerRecord(
            session_id=session_id,
            query=rewritten or question,
            original_query=question if rewritten else None,
            answer=answer,
            created_at=START + timedelta(minutes=minute),
        )
        session.add(row)
        session.flush()
        return str(row.id)


def _ids(found: ChatSearch) -> list[str]:
    return [c.session_id for c in found.chats]


def test_finds_what_an_answer_says_and_names_its_turn():
    _turn("s1", "How do eyes heal?", "In fish they do.")
    second = _turn("s1", "Which fish?", "The zebrafish regrows its retina in weeks.", 1)
    _turn("s2", "Something else", "Nothing here.", 2)

    found = search_chats("ZEBRAFISH")

    assert _ids(found) == ["s1"]
    chat = found.chats[0]
    assert (chat.title, chat.turn_count, chat.matches) == ("How do eyes heal?", 2, 1)
    said = chat.excerpts[0]
    assert (said.record_id, said.where) == (second, "answer")
    assert (said.before, said.match, said.after) == (
        "The ",
        "zebrafish",
        " regrows its retina in weeks.",
    )


def test_a_question_is_searched_as_it_was_asked_not_as_it_was_rewritten():
    _turn("s1", "first", "a")
    _turn("s1", "and in mice?", "b", 1, rewritten="Does the retina regrow in mice?")

    assert search_chats("in mice?").chats[0].excerpts[0].where == "question"
    assert search_chats("retina regrow") == ChatSearch()


def test_the_words_stand_together_whatever_line_or_style_is_between_them():
    _turn("s1", "q", "They use **active** `learning`,\nthen\nstop.")

    said = search_chats("active learning, then stop").chats[0].excerpts[0]
    assert said.match == "active learning, then stop"
    assert search_chats("learning active") == ChatSearch()


def test_case_is_ignored_beyond_plain_letters():
    _turn("s1", "q", "Un RÉSUMÉ en français.")
    _turn("s2", "q", "A resume, unaccented.", 1)

    assert _ids(search_chats("résumé")) == ["s1"]
    assert _ids(search_chats("FRANÇAIS")) == ["s1"]


@pytest.mark.parametrize("text", ["50%", "a_b", "back\\slash", "[1].*"])
def test_signs_are_looked_for_as_typed(text: str):
    _turn("s1", "q", f"It says {text} here.")
    _turn("s2", "q", "It says 50 a-b backslash [1] here.", 1)

    assert _ids(search_chats(text)) == ["s1"]


def test_a_deleted_chat_is_not_searched_and_an_archived_one_is():
    for sid in ("kept", "gone", "archived"):
        _turn(sid, "q", "the zebrafish")
    _turn(None, "q", "the zebrafish")
    set_conversation_meta("gone", deleted=True)
    set_conversation_meta("archived", archived=True)

    assert sorted(_ids(search_chats("zebrafish"))) == ["archived", "kept"]

    set_conversation_meta("gone", deleted=False)
    assert "gone" in _ids(search_chats("zebrafish"))


def test_the_newest_matching_turn_comes_first_and_the_rest_is_said_not_counted():
    for i in range(MAX_CHATS + 1):
        _turn(f"s{i}", "q", "the zebrafish", i)
    _turn("s0", "q", "again the zebrafish", 99)

    found = search_chats("zebrafish")
    assert _ids(found) == ["s0", *(f"s{i}" for i in range(MAX_CHATS, 1, -1))]
    assert found.more is True
    assert found.chats[0].matches == 2

    set_conversation_meta("s1", deleted=True)
    assert search_chats("zebrafish").more is False


def test_every_matching_turn_is_counted_and_the_first_ones_are_quoted_in_order():
    ids = [_turn("s1", "q", f"zebrafish {i}", i) for i in range(5)]

    chat = search_chats("zebrafish").chats[0]
    assert chat.matches == 5
    assert [e.record_id for e in chat.excerpts] == ids[:MAX_EXCERPTS]


def test_the_first_question_gives_way_to_its_answer_unless_the_chat_has_its_own_title():
    _turn("s1", "What is a zebrafish?", "A zebrafish is small.")
    assert search_chats("zebrafish").chats[0].excerpts[0].where == "answer"

    set_conversation_meta("s1", title="Fish")
    chat = search_chats("zebrafish").chats[0]
    assert (chat.title, chat.excerpts[0].where) == ("Fish", "question")


def test_an_excerpt_is_cut_at_whole_words_and_reads_as_plain_text():
    before, after = "alpha beta " * 30, " gamma delta" * 30
    _turn("s1", "q", f"## Head\n{before}**the zebrafish**{after}")

    said = search_chats("zebrafish").chats[0].excerpts[0]
    assert said.before.startswith("…") and said.before.endswith("beta the ")
    assert said.after.startswith(" gamma") and said.after.endswith("…")
    words = set((said.before + said.after).replace("…", " ").split())
    assert words <= {"alpha", "beta", "the", "gamma", "delta"}


@pytest.mark.parametrize("text", ["", "  ", "z", " z "])
def test_too_little_to_look_for_finds_nothing(text: str):
    _turn("s1", "z", "z z z")
    assert search_chats(text) == ChatSearch()


def test_a_very_long_request_is_looked_for_by_its_opening():
    text = "word " * 100
    _turn("s1", "q", text)
    assert len(text) > MAX_CHARS
    assert _ids(search_chats(text + "never written")) == ["s1"]


def test_no_chats_yet():
    assert search_chats("zebrafish") == ChatSearch()


def test_the_line_under_a_tables_headings_is_not_quoted():
    _turn("s1", "Compare them", "| Name | Limit |\n| :--- | --- |\n| BM25 | words only |")
    (excerpt,) = search_chats("bm25").chats[0].excerpts
    assert "-" not in excerpt.before
    assert excerpt.before.split() == ["Name", "Limit"]
