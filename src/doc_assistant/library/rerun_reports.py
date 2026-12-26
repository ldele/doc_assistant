"""The report of a document's last *Re-run…*, kept with the document (ROADMAP 121).

`library.reingest.rerun` is the only writer: :func:`begin` before the first part, :func:`finish`
after the last. The document page reads it, so a report can be opened after the re-run's dialog,
the indexing list and the app itself have closed. A row begun and never finished is a re-run the
engine stopped in the middle of, and :class:`RerunReportView` says so. Writing it never fails a
re-run.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import structlog

from doc_assistant.db.models import RerunReport, _utcnow
from doc_assistant.db.session import session_scope

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class RerunReportView:
    """One document's last re-run. ``finished_at`` is ``None`` while it works, or when the engine
    stopped before its end. ``outcomes`` holds ``(part, status, detail)``."""

    document_id: str
    parts: tuple[str, ...]
    started_at: datetime
    finished_at: datetime | None
    outcomes: tuple[tuple[str, str, str], ...]


def begin(document_id: str, parts: Sequence[str]) -> None:
    """A re-run of ``document_id`` starts: it replaces the report of the one before."""
    try:
        with session_scope() as session:
            row = session.get(RerunReport, document_id) or RerunReport(document_id=document_id)
            row.parts_json = json.dumps(list(parts))
            row.started_at = _utcnow()
            row.finished_at = None
            row.outcomes_json = "[]"
            session.add(row)
    except Exception as e:
        log.warning("rerun_report_failed", document_id=document_id, error=str(e))


def finish(document_id: str, outcomes: Sequence[tuple[str, str, str]]) -> None:
    """The re-run ended: keep what each part did."""
    try:
        with session_scope() as session:
            row = session.get(RerunReport, document_id)
            if row is None:
                return
            row.finished_at = _utcnow()
            row.outcomes_json = json.dumps([list(o) for o in outcomes], ensure_ascii=False)
    except Exception as e:
        log.warning("rerun_report_failed", document_id=document_id, error=str(e))


def last_report(document_id: str) -> RerunReportView | None:
    """The document's last re-run, or ``None`` when it was never re-run since reports are kept."""
    with session_scope() as session:
        row = session.get(RerunReport, document_id)
        if row is None:
            return None
        return RerunReportView(
            document_id=document_id,
            parts=tuple(json.loads(row.parts_json)),
            started_at=row.started_at,
            finished_at=row.finished_at,
            outcomes=tuple((str(p), str(s), str(d)) for p, s, d in json.loads(row.outcomes_json)),
        )
