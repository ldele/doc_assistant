"""The words a person puts on a paper or takes off it (ADR-078).

A paper has two lists: the person's words, and the ones the app found (`knowledge.keywords`).
They are kept apart, so that finding the app's words again never undoes what a person did:

* **the person's words** are rows of ``tags``, the labels a person puts on a document. The screen
  calls them keywords; nothing else writes that table;
* **a removed word** is a row of ``removed_keywords``, which the extractor skips. It holds the
  word's place, so that *Put back* returns it there.

Every screen reads the two lists through :func:`shown_keywords`: the person's first, each word
once, in the person's spelling. Capitals and extra spaces never make two words. The comparison is
Python's ``casefold``, not SQLite's ``lower``, which leaves accented letters as they are.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import structlog
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from doc_assistant.db.models import (
    Document,
    Keyword,
    RemovedKeyword,
    Tag,
    document_keywords,
    document_tags,
)
from doc_assistant.db.session import session_scope

log = structlog.get_logger(__name__)

#: A keyword is a word or a short phrase. A longer text is a slip of the clipboard.
MAX_KEYWORD_CHARS = 80


@dataclass(frozen=True)
class PaperKeywords:
    """One paper's words. ``removed``: the app's words a person took off it, for *Put back*."""

    own: list[str] = field(default_factory=list)
    found: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class KeywordAdded:
    """``word`` as it is shown from now on; ``already``: papers that had it as the person's."""

    word: str
    added: int
    already: int


def clean_word(word: str) -> str:
    """The word as it is kept. ``ValueError`` when nothing is left, or it is too long."""
    cleaned = " ".join(word.split())
    if not cleaned:
        raise ValueError("Write a word first.")
    if len(cleaned) > MAX_KEYWORD_CHARS:
        raise ValueError(f"A keyword has at most {MAX_KEYWORD_CHARS} characters.")
    return cleaned


def word_key(word: str) -> str:
    """What makes two spellings the same word."""
    return " ".join(word.split()).casefold()


def spellings(session: Session) -> dict[str, str]:
    """How the person writes each of their words, by its key."""
    return {word_key(name): name for name in session.scalars(select(Tag.name))}


def in_order(own: Iterable[str]) -> list[str]:
    return sorted(own, key=word_key)


def shown_keywords(
    own: Iterable[str], found: Iterable[str], spelled: Mapping[str, str]
) -> list[str]:
    """A paper's keywords as every screen shows them: the person's, then the app's others."""
    if not spelled:
        return list(found)
    mine = in_order(own)
    keys = {word_key(w) for w in mine}
    return mine + [spelled.get(word_key(w), w) for w in found if word_key(w) not in keys]


def removed_keys(session: Session, document_id: str) -> set[str]:
    """The words taken off this paper, which the extractor must not put back."""
    return set(
        session.scalars(
            select(RemovedKeyword.word_key).where(RemovedKeyword.document_id == document_id)
        )
    )


def paper_keywords(document_id: str) -> PaperKeywords | None:
    """This paper's words, or ``None`` when it is not in the library."""
    with session_scope() as session:
        return _read(session, document_id)


def _read(session: Session, document_id: str) -> PaperKeywords | None:
    doc = session.get(Document, document_id)
    if doc is None:
        return None
    session.flush()
    spelled = spellings(session)
    own = in_order(t.name for t in doc.tags)
    keys = {word_key(w) for w in own}
    found = session.scalars(
        select(Keyword.name)
        .join(document_keywords, document_keywords.c.keyword_id == Keyword.id)
        .where(document_keywords.c.document_id == document_id)
        .order_by(document_keywords.c.rank.asc().nulls_last(), Keyword.name)
    )
    removed = session.execute(
        select(RemovedKeyword.word_key, RemovedKeyword.name)
        .where(RemovedKeyword.document_id == document_id)
        .order_by(RemovedKeyword.removed_at, RemovedKeyword.name)
    )
    return PaperKeywords(
        own=own,
        found=shown_keywords(own, found, spelled)[len(own) :] if spelled else list(found),
        removed=[spelled.get(key, name) for key, name in removed if key not in keys],
    )


def add_keyword(word: str, document_ids: Iterable[str]) -> KeywordAdded:
    """Put a word on these papers as the person's own. The first spelling used stays.

    ``ValueError`` for a word that is none, ``LookupError`` when no paper is in the library."""
    cleaned = clean_word(word)
    wanted = set(document_ids)
    with session_scope() as session:
        known = {i for i in session.scalars(select(Document.id)) if i in wanted}
        if not known:
            raise LookupError("no such document")
        name = spellings(session).get(word_key(cleaned), cleaned)
        tag = session.scalar(select(Tag).where(Tag.name == name))
        if tag is None:
            tag = Tag(name=name)
            session.add(tag)
            session.flush()
        have = set(
            session.scalars(
                select(document_tags.c.document_id).where(document_tags.c.tag_id == tag.id)
            )
        )
        new = sorted(known - have)
        if new:
            session.execute(
                document_tags.insert(), [{"document_id": i, "tag_id": tag.id} for i in new]
            )
        added = KeywordAdded(word=name, added=len(new), already=len(known & have))
    log.info("keyword_added", added=added.added, already=added.already)
    return added


def remove_keyword(document_id: str, word: str) -> PaperKeywords | None:
    """Take a word off this paper, whoever put it there. One of the app's is remembered, so that it
    stays away. ``None`` when the paper is not in the library."""
    key = word_key(word)
    with session_scope() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            return None
        for tag in [t for t in doc.tags if word_key(t.name) == key]:
            doc.tags.remove(tag)
            session.flush()
            _drop_unused_tag(session, tag)
        links = session.execute(
            select(Keyword, document_keywords.c.score, document_keywords.c.rank)
            .join(document_keywords, document_keywords.c.keyword_id == Keyword.id)
            .where(document_keywords.c.document_id == document_id)
        ).all()
        for keyword, score, rank in links:
            if word_key(keyword.name) != key:
                continue
            session.merge(
                RemovedKeyword(
                    document_id=document_id,
                    word_key=key,
                    name=keyword.name,
                    score=score,
                    rank=rank,
                )
            )
            session.execute(
                delete(document_keywords).where(
                    document_keywords.c.document_id == document_id,
                    document_keywords.c.keyword_id == keyword.id,
                )
            )
        session.expire(doc)
        log.info("keyword_removed", document_id=document_id)
        return _read(session, document_id)


def _drop_unused_tag(session: Session, tag: Tag) -> None:
    """A word on no paper any more takes its spelling with it: written again, it is new."""
    used = session.scalar(
        select(func.count()).select_from(document_tags).where(document_tags.c.tag_id == tag.id)
    )
    if not used:
        session.delete(tag)
        session.flush()


def put_back_keyword(document_id: str, word: str) -> PaperKeywords | None:
    """Return a removed word to the app's list, at its place. ``None``: no such paper."""
    with session_scope() as session:
        if session.get(Document, document_id) is None:
            return None
        gone = session.get(RemovedKeyword, (document_id, word_key(word)))
        if gone is not None:
            keyword = session.scalar(select(Keyword).where(Keyword.name == gone.name))
            if keyword is None:
                keyword = Keyword(name=gone.name, source="extracted")
                session.add(keyword)
                session.flush()
            session.execute(
                document_keywords.insert().values(
                    document_id=document_id,
                    keyword_id=keyword.id,
                    score=gone.score,
                    rank=gone.rank,
                )
            )
            session.delete(gone)
            log.info("keyword_put_back", document_id=document_id)
        return _read(session, document_id)


__all__ = [
    "MAX_KEYWORD_CHARS",
    "KeywordAdded",
    "PaperKeywords",
    "add_keyword",
    "in_order",
    "paper_keywords",
    "put_back_keyword",
    "remove_keyword",
    "removed_keys",
    "shown_keywords",
    "spellings",
    "word_key",
]
