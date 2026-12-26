"""``TurnEvent`` — the tagged union ``handle_message`` streams.

Streamed ``Token``s and ``Step`` status updates, terminating in a ``Result`` that wraps the
finished ``TurnResult`` — or in a ``Failure`` when the answer could not be produced."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from doc_assistant.chat_controller.views import TurnResult

# ============================================================
# TurnEvent — a tagged union streamed by handle_message
# ============================================================


@dataclass
class Token:
    """One streamed answer-token delta."""

    text: str


#: What a turn is doing, in order: the follow-up is read with the chat so far (a model call, so
#: skipped on a first question), the library is searched, passages were found and the answer is
#: being written, and, after its last word, the claims are checked (with the reviewer's call when
#: a signal asks for it). Every renderer words them for itself.
StepPhase = Literal["reading", "searching", "found", "checking"]


@dataclass
class FoundDocument:
    """One document the search found passages in."""

    document_id: str | None
    filename: str
    passages: int


@dataclass
class Step:
    """A progress status update. Advisory; renderers may show it. Sent when the step *starts*,
    except ``found``, which carries what the search brought."""

    name: str
    status: str
    phase: StepPhase | None = None
    #: ``searching``, ``found``: how many documents the turn's folders or concept hold; ``None`` =
    #: all of the library's.
    scope_documents: int | None = None
    #: ``found``: the passages, and the documents they come from, best ranked first.
    passages: int | None = None
    documents: list[FoundDocument] = field(default_factory=list)
    #: ``found``: the documents searched do not seem to cover the question
    #: (`read_surface.in_library`), so ``documents`` are only the nearest. The answer is written.
    little: bool = False


@dataclass
class Result:
    """The terminal event: the finished TurnResult."""

    result: TurnResult


@dataclass
class Failure:
    """The terminal event of a turn that stopped before it finished: one sentence the reader can
    act on, naming the engine that failed. Never a traceback; the log has that."""

    message: str


TurnEvent = Token | Step | Result | Failure
