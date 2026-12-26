"""Turn view models — the pure render payload.

No UI-framework types cross this line: every frontend renders the same value objects.
``apps/api/models/chat.py`` mirrors these one-for-one onto the wire."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

# ADR-025 F2 / A7b: the scope lives with its record shape and its reader, so the stores can read it
# without importing the controller. Re-exported here: every turn view model is in this module.
from doc_assistant.answer.retrieval_scope import ScopeConcept, ScopeFolder, ScopeView
from doc_assistant.library.models import LibraryListing
from doc_assistant.services.turn_details import RecordsView, TurnClaim

__all__ = [
    "ClaimView",
    "ScopeConcept",
    "ScopeFolder",
    "ScopeView",
    "SourceEpistemics",
    "SourceEvalSummary",
    "SourceView",
    "TurnResult",
    "UsageView",
]

# ============================================================
# View models (pure render payload — no UI framework types)
# ============================================================


@dataclass(frozen=True)
class SourceEpistemics:
    """One source's epistemic assessment for the always-on D3 strip (ADR-027). ``coverage`` is the
    most-cautionary claim class in the source's chunk (``corroborated``/``unique``/``contested``,
    or ``None`` = not assessed); ``superseded`` flags a superseded-trend claim; ``year`` is the
    doc's publication year. Always attached (D3 is not gated by the D2/E3 influence toggle)."""

    coverage: str | None
    superseded: bool
    n_claims: int
    year: int | None


@dataclass(frozen=True)
class SourceEvalSummary:
    """Strip-level freshness for the D3 source-evaluation surface (ADR-027). ``graph_version`` is
    the build stamp the epistemics sidecar was computed under; ``stale`` is True when the concept
    graph has since been rebuilt without re-running ``compute_epistemics`` (the strip says so, not
    hides it). ``None`` on ``TurnResult`` = no sidecar / 0-doc — the strip degrades to nothing."""

    graph_version: str | None
    stale: bool


@dataclass
class SourceView:
    """One retrieved source, render-ready (side panel / sources block)."""

    n: int
    citation: str  # format_citation(doc, n)
    excerpt: str  # ~800-char side-panel preview (with trailing "..." when truncated)
    figure_path: str | None  # resolved PNG path (local desktop render); never crosses the API
    chunk_key: str | None  # ADR-2; the 7d marker join key
    markers: list[str] = field(default_factory=list)  # PR-M1: contested / superseded_trend (D2)
    figure_id: str | None = None  # PR-M3: the id the web/API renders via GET /api/figures/{id}
    reranker_score: float = 0.0  # per-source rerank score (D3 strip signal, ADR-027)
    evaluation: SourceEpistemics | None = None  # always-on per-source assessment (D3)
    filename: str | None = None  # the source's file name, as retrieval recorded it (the eval)
    # A2 (security.md S5): the kinds of text addressed to an AI that the passage carries
    # (``source_checks.addressed_to_ai``). Empty = no pattern matched, not "safe".
    addressed_to_ai: list[str] = field(default_factory=list)


@dataclass
class ClaimView:
    """A flagged claim needing adjudication (clean claims are not surfaced)."""

    claim_id: str
    n: int
    text: str
    # Presentation label only — the persisted marker is unchanged. See
    # ``chat_controller.helpers._claim_badge`` (KI-37) for why "unsupported" split in two.
    badge: str  # "uncited" | "unresolved citation" | "weakly grounded"


@dataclass
class UsageView:
    turn_input: int
    turn_output: int
    session_total: int
    cost_usd: float | None  # this turn's cost; None where Provenote has no price for it
    is_local: bool
    # ADR-060: the cost line for a provider Provenote has no price for (every provider but Claude
    # that is not local), e.g. "Billed by Groq; Provenote does not know its price." None otherwise.
    billing: str | None = None


@dataclass
class TurnResult:
    """The full render payload for one turn. Renderers map fields to widgets only —
    no business logic. The markdown blocks are pre-rendered by the pure formatters."""

    answer: str  # the raw answer text (no appended blocks)
    mode: Literal["ai", "human"]
    sources: list[SourceView]
    flagged_claims: list[ClaimView]
    usage: UsageView
    standalone_query: str  # post-rewrite query actually searched
    record_id: str | None  # provenance id (for /review, /export-record)
    # Pre-rendered markdown blocks (built by the existing pure formatters):
    provenance_card_md: str
    claim_review_md: str
    sources_md: str
    usage_md: str
    citation_note_md: str  # "" when citations are clean
    # A written export file to offer for download (set by the /export slash command;
    # None otherwise). Lets the renderer attach a download widget without re-deriving
    # dispatch — preserves the original /export behaviour across the UI split.
    download_path: Path | None = None
    # ADR-025 F2 — the retrieval scope this turn ran under; None = the whole library. The
    # renderer MUST surface this whenever it is set: an answer drawn from a subset of the
    # corpus that doesn't say so is the failure this feature was built to prevent.
    scope: ScopeView | None = None
    # ADR-027 D3 — strip-level freshness for the always-on source-evaluation surface (per-source
    # assessment rides on each SourceView.evaluation). None = no sidecar / 0-doc → no strip.
    source_eval: SourceEvalSummary | None = None
    # Which path answered the turn: ``rag`` (retrieval and a model), ``evidence`` (human
    # synthesis mode), ``no_sources`` (retrieval found nothing, no model asked), ``library``
    # (the rule-based records router), ``command`` (a slash command) or ``claim_edit``. Read by
    # the eval harness's ``route`` scorer; not sent to the window today.
    route: str = "rag"
    # A2: every web address in the passages this answer was given, leaving out passages that
    # address an AI (a planted link is not a source's link). The renderer shows an answer's
    # link as a link only when its address is here; any other link is plain text.
    source_links: list[str] = field(default_factory=list)
    # A8a (G2): `/mode <name>`'s offer to the window: ``("continue", mode_id)`` opens *Continue in
    # a new chat* prefilled with that mode; ``("set", mode_id)`` sets the start screen's chip.
    mode_offer: tuple[Literal["continue", "set"], str] | None = None
    # A8b (`turn_details`): every claim of the answer with its marker and cited passages, for the
    # highlights in the text (G4); empty on a turn with no claims (evidence only, records, none).
    claims: list[TurnClaim] = field(default_factory=list)
    # A8b: a rule-answered turn's lookup, for *What it looked up*; None on every other turn.
    records: RecordsView | None = None
    # `/library`'s documents, each a door to it; None on every other turn.
    library: LibraryListing | None = None
    # A8b: what the answer carried (the record's `context_json`: A5's counts, A8a's carried
    # exchanges), the mode that wrote it and the turn's prompt version, for *How this answer was
    # made*. None where the turn recorded none.
    context: dict[str, Any] | None = None
    chat_mode: str | None = None
    prompt_version: str | None = None
    # The person stopped the answer: ``answer`` is what was written by then (or ""), unchecked.
    stopped: bool = False
    # The answer is citation markers and nothing else (KI-96): the window says so under it.
    only_citations: bool = False
