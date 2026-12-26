"""Tests for ``doc_assistant.services.export`` — the conversation/dev export + per-turn log.

Pure renderers (user vs dev markdown, the structured log event) on plain data, plus
the thin file-I/O boundary against a tmp dir. No DB / Chroma / LLM / network.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from doc_assistant.services.export import (
    ExportSource,
    ExportTurn,
    UnsafeExportName,
    append_log_event,
    check_session_id,
    log_event,
    render_conversation_markdown,
    render_turn_markdown,
    write_markdown,
)


def _turn() -> ExportTurn:
    return ExportTurn(
        question="What is BM25?",
        answer="BM25 is a ranking function [1].",
        standalone_query="define BM25 ranking function",
        sources=[
            ExportSource(
                n=1, filename="bm25.pdf", page=3, reranker_score=0.81, excerpt="BM25 ..."
            ),
            ExportSource(
                n=2,
                filename="fig.pdf",
                page=5,
                reranker_score=0.40,
                is_figure=True,
                image_path="/data/figures/x/page5_fig0.png",
                excerpt="Figure 2: the curve.",
            ),
        ],
        reviewer_summary="faithfulness 4/5 · hedging 3/5",
        failure_tag="none",
        token_input=1200,
        token_output=180,
        latency_ms=842.0,
        model_name="claude-haiku-4-5",
        embedding_model="bge-base",
        record_id="abcdef1234567890",
    )


# ============================================================
# User transcript (clean)
# ============================================================


def test_render_turn_user_is_clean_no_scores():
    md = render_turn_markdown(_turn(), index=1, dev=False)
    assert "**You:** What is BM25?" in md
    assert "BM25 is a ranking function" in md
    assert "- [1] bm25.pdf, p.3" in md
    assert "- [2] fig.pdf, p.5 🖼" in md  # figure marker
    # The clean transcript hides dev internals.
    assert "0.81" not in md
    assert "Telemetry" not in md
    assert "rewritten" not in md


# ============================================================
# Dev bundle (verbose)
# ============================================================


def test_render_turn_dev_has_scores_figures_reviewer_telemetry():
    md = render_turn_markdown(_turn(), index=1, dev=True)
    assert "record `abcdef12`" in md  # short record id
    assert "_rewritten →_ `define BM25 ranking function`" in md
    assert "| 1 | bm25.pdf | 3 | 0.810 |" in md  # per-source reranker score
    assert "![Figure 2: the curve.](/data/figures/x/page5_fig0.png)" in md  # embedded figure
    assert "**Reviewer:** faithfulness 4/5 · hedging 3/5 · failure_tag `none`" in md
    assert "model `claude-haiku-4-5`" in md and "1200 in + 180 out tok" in md


def test_render_conversation_header_and_empty():
    md = render_conversation_markdown([_turn(), _turn()], title="Sess", dev=False)
    assert md.startswith("# Sess")
    assert "2 turn(s) · transcript." in md
    empty = render_conversation_markdown([], dev=True)
    assert "No turns to export yet" in empty


def test_verdict_renders_in_dev_and_rolls_up_in_summary():
    t = _turn()
    t.verdict = "pass — faithfulness 4/5"
    # per-turn dev render shows the verdict line
    assert "**Verdict:** pass — faithfulness 4/5" in render_turn_markdown(t, dev=True)
    # the conversation header carries a verdict roll-up table (dev only)
    convo = render_conversation_markdown([t], title="S", dev=True)
    assert "## Verdict summary" in convo and "pass — faithfulness 4/5" in convo
    # ...but the clean user transcript stays verdict-free
    assert "Verdict summary" not in render_conversation_markdown([t], dev=False)


# ============================================================
# Structured log event
# ============================================================


def test_log_event_shape():
    ev = log_event(_turn())
    assert ev["n_sources"] == 2
    assert ev["n_figures"] == 1
    assert ev["top_score"] == 0.81
    assert ev["record_id"] == "abcdef1234567890"
    assert ev["failure_tag"] == "none"


def test_log_event_no_sources_top_score_none():
    ev = log_event(ExportTurn(question="q", answer="a"))
    assert ev["n_sources"] == 0 and ev["top_score"] is None


# ============================================================
# File I/O boundary (tmp dir)
# ============================================================


def test_write_markdown(tmp_path: Path):
    p = write_markdown("out.md", "# hi\n", export_dir=tmp_path)
    assert p == tmp_path / "out.md"
    assert p.read_text(encoding="utf-8") == "# hi\n"


# The session id comes from the client and goes into file names: one that is not a plain
# token must be refused before anything is written (the T-049 security replay).
_BAD_SESSION_IDS = ["", "../evil", "..", "a/b", "a\\b", "C:evil", "/abs", "a b", "a.b", "x" * 129]


@pytest.mark.parametrize("sid", ["1734790000000-k3x9qa", "S1", "chat_2-a", "x" * 128])
def test_check_session_id_accepts_stored_shapes(sid: str):
    assert check_session_id(sid) == sid


@pytest.mark.parametrize("sid", _BAD_SESSION_IDS)
def test_check_session_id_refuses_unsafe(sid: str):
    with pytest.raises(UnsafeExportName):
        check_session_id(sid)


@pytest.mark.parametrize("sid", _BAD_SESSION_IDS)
def test_append_log_event_refuses_unsafe_session_id(tmp_path: Path, sid: str):
    root = tmp_path / "exports"
    with pytest.raises(UnsafeExportName):
        append_log_event(sid, {"a": 1}, export_dir=root)
    assert [p for p in tmp_path.rglob("*") if p != root] == []  # nothing written anywhere


@pytest.mark.parametrize("name", ["", "..", "../out.md", "sub/out.md", "sub\\out.md", "C:out.md"])
def test_write_markdown_refuses_a_name_outside_the_dir(tmp_path: Path, name: str):
    root = tmp_path / "exports"
    with pytest.raises(UnsafeExportName):
        write_markdown(name, "# hi\n", export_dir=root)
    assert [p for p in tmp_path.rglob("*") if p != root] == []


def test_write_markdown_refuses_an_absolute_path(tmp_path: Path):
    root = tmp_path / "exports"
    with pytest.raises(UnsafeExportName):
        write_markdown(str(tmp_path / "out.md"), "# hi\n", export_dir=root)
    assert not (tmp_path / "out.md").exists()


def test_append_log_event_jsonl_appends_and_stamps(tmp_path: Path):
    append_log_event("S1", {"a": 1}, export_dir=tmp_path)
    append_log_event("S1", {"a": 2}, export_dir=tmp_path)
    lines = (tmp_path / "session-S1.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2  # appended, not overwritten
    first = json.loads(lines[0])
    assert first["a"] == 1 and "ts" in first  # event preserved + timestamped


def test_a_server_that_reported_no_counts_is_not_zero_tokens() -> None:
    """KI-85, in the debug export: nothing was counted, which is not a count of zero."""
    turn = dataclasses.replace(_turn(), token_input=0, token_output=0)
    md = render_turn_markdown(turn, dev=True)
    assert "tokens not reported" in md and "0 in + 0 out" not in md
