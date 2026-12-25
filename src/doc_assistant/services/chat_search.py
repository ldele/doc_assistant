"""Search inside past chats: the words of their questions and answers, not only their titles.

The search window finds a chat by its title from the list it already holds; what the chats *say*
is only in the answer records, so that part is asked of the engine here. It writes nothing and
stores nothing: no index, no copy of the text.

**Why no index.** A chat grows with use, not with the library, and SQLite reads the answers fast
enough to look at every one: the figures at 2,000 chats are in `docs/performance.md`. An index
would be a second copy of everything the person ever asked, to keep right on every turn.

**How.** Two steps, so a common word costs no more than a rare one:

1. *Which chats.* SQLite narrows the records with ``LIKE``, newest first, and each one it passes
   is checked here against the exact pattern. The walk stops once enough chats are found.
2. *Where in them.* Only the chosen chats' turns are read again, for the excerpts and the counts.

``LIKE`` ignores case for plain letters only, so any other character is a wildcard to it and the
exact check decides. The words asked for must appear together and in order, as in a title search;
line breaks and the marks that style an answer (``**bold**``) between them do not count.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from sqlalchemy import func, literal_column, or_, select
from sqlalchemy.orm import Session

from doc_assistant.db.models import AnswerRecord, ConversationMeta
from doc_assistant.db.session import session_scope
from doc_assistant.services.conversations import chat_title

#: Shorter than this matches nearly every answer, so nothing is looked for.
MIN_CHARS = 2
#: A longer request is looked for by its opening. A wire-size bound; nobody types this much.
MAX_CHARS = 200
#: Chats returned, and turns quoted under each: what a search window can show at once.
MAX_CHATS = 8
MAX_EXCERPTS = 2
#: Characters kept on each side of the match, before cutting back to a whole word.
_BEFORE = 50
_AFTER = 90

#: The marks that style an answer, which a reader does not see.
_MARKS = r"[*`~]"
#: What may stand between two words of the request.
_GAP = r"[\s*_`~|#>]+"


@dataclass(frozen=True)
class ChatExcerpt:
    """One turn that says it: the words found, with a few on each side, as plain text."""

    record_id: str
    where: Literal["question", "answer"]
    before: str
    match: str
    after: str


@dataclass(frozen=True)
class ChatHit:
    """One chat that says it. ``matches`` counts its turns, more than ``excerpts`` may show."""

    session_id: str
    title: str
    last_at: datetime
    turn_count: int
    matches: int
    excerpts: list[ChatExcerpt] = field(default_factory=list)


@dataclass(frozen=True)
class ChatSearch:
    """The chats found, the one with the newest matching turn first. ``more``: others match too."""

    chats: list[ChatHit] = field(default_factory=list)
    more: bool = False


def _pieces(word: str) -> list[str]:
    """A typed word where a mark may cut it: ``learning,`` is written ``**learning**,``."""
    return re.findall(r"\w+|\W", word)


def _pattern(words: list[str]) -> re.Pattern[str]:
    whole = (f"{_MARKS}*".join(re.escape(p) for p in _pieces(w)) for w in words)
    return re.compile(_GAP.join(whole), re.IGNORECASE)


def _like(words: list[str]) -> str:
    """The same request as SQLite can narrow it: never misses a match, may let others through."""

    def one(c: str) -> str:
        if c in "%_\\":
            return f"\\{c}"
        return c if c.isascii() else "_"

    return f"%{'%'.join(''.join(map(one, p)) for w in words for p in _pieces(w))}%"


def _unmarked(text: str) -> str:
    text = re.sub(r"^\s*(?:#{1,6}|>)\s+", " ", text, flags=re.MULTILINE)
    text = re.sub(r":?-{3,}:?", " ", text)  # the line under a table's headings
    return re.sub(_MARKS, "", text).replace("|", " ")


def _plain(text: str) -> str:
    """An answer's text as it reads: no styling marks, one line, the space at its ends kept."""
    return re.sub(r"\s+", " ", _unmarked(text))


def _excerpt(
    record_id: str, where: Literal["question", "answer"], text: str, found: re.Match[str]
) -> ChatExcerpt:
    start, end = found.span()
    before, after = text[max(0, start - _BEFORE) : start], text[end : end + _AFTER]
    if start > _BEFORE:  # begin at a whole word
        before = "…" + re.sub(r"^\S*\s+", "", before)
    if end + _AFTER < len(text):  # and end at one
        after = re.sub(r"\s+\S*$", "", after) + "…"
    return ChatExcerpt(
        record_id,
        where,
        before=_plain(before).lstrip(),
        match=_plain(found.group()),
        after=_plain(after).rstrip(),
    )


def _chats_saying(session: Session, words: list[str], limit: int) -> list[str]:
    """Up to ``limit`` chats with a turn that says it, the newest matching turn first."""
    pattern, like = _pattern(words), _like(words)
    deleted = select(ConversationMeta.session_id).where(ConversationMeta.deleted_at.is_not(None))
    asked = func.coalesce(AnswerRecord.original_query, AnswerRecord.query)
    found: dict[str, None] = {}
    rows = session.execute(
        select(AnswerRecord.session_id, asked, AnswerRecord.answer)
        .where(AnswerRecord.session_id.is_not(None))
        .where(AnswerRecord.session_id.not_in(deleted))
        .where(or_(AnswerRecord.answer.like(like, escape="\\"), asked.like(like, escape="\\")))
        # The table's own order, newest first. Sorting on the date would read every record whole
        # before the first one comes back, and the walk could not stop early.
        .order_by(literal_column("answer_records.rowid").desc())
        .execution_options(yield_per=50)
    )
    for sid, question, answer in rows:
        if sid in found or not (pattern.search(answer) or pattern.search(question)):
            continue
        found[str(sid)] = None
        if len(found) == limit:
            break
    rows.close()
    return list(found)


def search_chats(text: str) -> ChatSearch:
    """The chats whose questions or answers say ``text``, each with its first matching turns.

    A deleted chat is never searched; an archived one is, as in the title search. ``more`` says
    that other chats match too: they are not counted, since counting would read them all."""
    words = text[:MAX_CHARS].split()
    if len("".join(words)) < MIN_CHARS:
        return ChatSearch()
    with session_scope() as session:
        found = _chats_saying(session, words, MAX_CHATS + 1)
        chosen = found[:MAX_CHATS]
        if not chosen:
            return ChatSearch()
        names = {
            str(sid): title
            for sid, title in session.execute(
                select(ConversationMeta.session_id, ConversationMeta.title_override).where(
                    ConversationMeta.session_id.in_(chosen)
                )
            ).all()
        }
        turns: dict[str, list[tuple[str, str, str, datetime]]] = {sid: [] for sid in chosen}
        for rid, sid, question, answer, at in session.execute(
            select(
                AnswerRecord.id,
                AnswerRecord.session_id,
                func.coalesce(AnswerRecord.original_query, AnswerRecord.query),
                AnswerRecord.answer,
                AnswerRecord.created_at,
            )
            .where(AnswerRecord.session_id.in_(chosen))
            .order_by(AnswerRecord.created_at.asc())
        ).all():
            turns[str(sid)].append((str(rid), question, answer, at))
    pattern = _pattern(words)
    hits = [_hit(sid, names.get(sid), turns[sid], pattern) for sid in chosen]
    return ChatSearch(chats=hits, more=len(found) > MAX_CHATS)


def _hit(
    session_id: str,
    own_title: str | None,
    turns: list[tuple[str, str, str, datetime]],
    pattern: re.Pattern[str],
) -> ChatHit:
    excerpts = []
    for i, (record_id, question, answer, _) in enumerate(turns):
        in_question, in_answer = pattern.search(question), pattern.search(answer)
        # The first question is the chat's title already, so its answer says more.
        if in_question and not (i == 0 and not own_title and in_answer):
            excerpts.append(_excerpt(record_id, "question", question, in_question))
        elif in_answer:
            excerpts.append(_excerpt(record_id, "answer", answer, in_answer))
    return ChatHit(
        session_id=session_id,
        title=chat_title(own_title, turns[0][1]),
        last_at=turns[-1][3],
        turn_count=len(turns),
        matches=len(excerpts),
        excerpts=excerpts[:MAX_EXCERPTS],
    )
