"""Slash-command parsing and response formatting.

Handles /library, /document, /help, /cites, /cited-by, /graph commands. The lookup commands
(/folder, /concept, /document by title) are answered by `record_lookups` (A6).
Returns markdown strings — the UI layer decides how to display them.

No UI framework imports in this module.
"""

import re
from collections.abc import Callable

from doc_assistant.answer.query_router import health_badge
from doc_assistant.answer.record_lookups import find_documents
from doc_assistant.library import (
    CitationEdge,
    CitationGraph,
    DocumentDetails,
    LibraryListing,
    LibrarySummary,
    SimilarPaper,
    SimilarPapers,
    cited_by,
    cites_out,
    count_documents,
    find_document_by_short_id,
    get_document_details,
    graph_subgraph,
    library_summary,
    newest_documents,
    similar_papers,
)

# ============================================================
# Formatters
# ============================================================


def _count_line(counts: dict[str, int], name: Callable[[str], str]) -> str:
    """ "26 healthy, 2 broken": the largest first, so the common case is read first."""
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{n:,} {name(key)}" for key, n in ordered)


def format_library_message(summary: LibrarySummary, listing: LibraryListing) -> str:
    """The words of ``/library``: the counts, and what a filter left out.

    The titles are not repeated here: the window draws ``listing`` under this text, each title a
    door to its document. Health is named only when a document is not healthy."""
    if summary.total_documents == 0:
        return "Your library has no documents yet. Add some from the Library."
    noun = "document" if summary.total_documents == 1 else "documents"
    lines = [
        f"**{summary.total_documents:,} {noun}**, {summary.total_chunks:,} passages: "
        f"{_count_line(summary.by_format, str.upper)}."
    ]
    if set(summary.by_health) - {"healthy"}:
        # No health recorded is a gap in the record, not a verdict on the text.
        named = {"unknown": "with no health recorded"}
        lines.append(
            f"Text extraction: {_count_line(summary.by_health, lambda h: named.get(h, h))}."
        )
    asked = listing.health or (listing.format.upper() if listing.format else None)
    if asked is not None:
        verb = "is" if listing.matching == 1 else "are"
        lines.append(
            f"**{listing.matching:,}** of them {verb} {asked}."
            if listing.matching
            else f"None of them is {asked}."
        )
    return "\n\n".join(lines)


def format_document_details(details: DocumentDetails | None) -> str:
    """Build markdown for a single document detail view."""
    if details is None:
        return "Document not found."

    d = details
    lines = [f"## {d.filename}"]
    lines.append("")
    lines.append(f"**Health:** {health_badge(d.extraction_health)}")
    lines.append(f"**Format:** {d.format.upper()}")
    lines.append(f"**Chunks:** {d.chunk_count or 0}")
    if d.page_count:
        lines.append(f"**Pages:** {d.page_count}")
    if d.extractor_used:
        lines.append(f"**Extracted with:** {d.extractor_used}")
    lines.append("")

    if d.title:
        lines.append(f"**Title:** {d.title}")
    if d.authors:
        lines.append(f"**Authors:** {d.authors}")
    if d.year:
        lines.append(f"**Year:** {d.year}")
    if d.doi:
        lines.append(f"**DOI:** {d.doi}")
    lines.append("")

    if d.folders:
        lines.append(f"**Folders:** {', '.join(d.folders)}")
    if d.keywords:
        lines.append(
            f"**Keywords:** {', '.join(d.keywords[:10])}"
            + (f" (and {len(d.keywords) - 10} more)" if len(d.keywords) > 10 else "")
        )
    lines.append("")

    lines.append(f"**Document ID:** `{d.id}`")
    lines.append(f"**Source:** `{d.source_original}`")
    lines.append(f"**Hash:** `{d.doc_hash}`")
    lines.append("")

    if d.notes:
        lines.append("### Notes")
        lines.append(d.notes)
        lines.append("")

    if d.ingestion_history:
        lines.append("### Ingestion history")
        for event in d.ingestion_history[:10]:
            ts = event["timestamp"].strftime("%Y-%m-%d %H:%M") if event["timestamp"] else "?"
            lines.append(
                f"- {ts}: **{event['event_type']}** "
                f"(extractor: {event.get('extractor') or '-'}, "
                f"chunks: {event.get('chunks_produced') or '-'}, "
                f"health: {event.get('health_status') or '-'})"
            )
            if event.get("notes"):
                lines.append(f"  - notes: {event['notes']}")

    return "\n".join(lines)


def help_message() -> str:
    """Return the /help response."""
    return """## Available commands

- `/library` — how many documents there are, and the ten added last
- `/library broken` (or `marginal`, `healthy`) — the same, for one state of the extracted text
- `/library pdf` (or `epub`, etc.) — the same, for one type of file
- `/document <id or title>` — one document: details by ID (first 8 chars), or its record by title
- `/folder <name>` — the documents in a folder; `/folder` alone lists the folders
- `/concept <name>` — a concept you have taken on, with its forms and chosen definition
- `/cites <title>` — citations this document makes
- `/cited-by <title>` — documents in the library that cite this one
- `/graph <title>` — small citation subgraph around this document
- `/similar <title>` — the documents that stand out as close to it
- `/bibtex` — render the whole library as BibTeX (writes to `docs/library.bib` from the CLI)
- `/export-record <id>` — export the full provenance record for one answer as JSON
- `/export` — download this conversation as a clean markdown transcript
- `/export-debug` — dev bundle (sources + scores + figures + reviewer + log) → `data/exports/`
- `/records` — list the most recent answer records
- `/review [id]` — run the LLM reviewer on a past answer; no id reviews the most recent
- `/synthesis` — show the current synthesis mode (`human` evidence-only vs `ai` dual-layer)
- `/mode` — list the chat modes; `/mode <name>` sets an empty chat's mode, else offers a new chat
- `/help` — this message

Anything else is treated as a normal question to the library.

_One command per message — chaining (e.g. `/cites X then /similar X`)
is not supported; the parser treats everything after the command as a
single argument._
"""


# ============================================================
# Citation formatters
# ============================================================


def _ref_one_line(e: CitationEdge) -> str:
    """One-line markdown for an outgoing citation."""
    parts: list[str] = []
    if e.target_authors:
        a = e.target_authors[:50] + ("…" if len(e.target_authors) > 50 else "")
        parts.append(a)
    if e.target_year is not None:
        parts.append(f"({e.target_year})")
    if e.target_title:
        t = e.target_title[:80] + ("…" if len(e.target_title) > 80 else "")
        parts.append(f"*{t}*")
    if e.target_doi:
        parts.append(f"[doi:{e.target_doi}]")
    line = " ".join(parts) if parts else (e.raw_text or "(unparsed)")
    line = f"🔗 **`{e.target_document_id[:8]}`** {line}" if e.target_document_id else f"  {line}"
    return f"- {line}"


def format_cites_out(filename: str, edges: list[CitationEdge]) -> str:
    """Build markdown for `/cites <id>`."""
    if not edges:
        return (
            f"**{filename}** — no citations extracted yet. In the Library, open this "
            "document and choose *Re-run…* → *References*."
        )

    internal = [e for e in edges if e.target_document_id]
    external = [e for e in edges if not e.target_document_id]

    lines = [f"## {filename} cites {len(edges)} works"]
    lines.append(f"_{len(internal)} resolved to library docs · {len(external)} external_")
    lines.append("")

    if internal:
        lines.append(f"### 🔗 In library ({len(internal)})")
        lines.append("")
        for e in internal:
            lines.append(_ref_one_line(e))
        lines.append("")

    cap = 30
    if external:
        lines.append(f"### External ({len(external)})")
        lines.append("")
        for e in external[:cap]:
            lines.append(_ref_one_line(e))
        if len(external) > cap:
            lines.append(f"_…and {len(external) - cap} more._")

    return "\n".join(lines)


def format_cited_by(filename: str, rows: list[tuple[str, str, str | None]]) -> str:
    """Build markdown for `/cited-by <id>`."""
    if not rows:
        return (
            f"**{filename}** — no library documents cite this one yet. "
            "Either none of its citing papers is in your library, or their reference lists "
            "have not been read. In the Library, *Re-run…* → *References* reads them again."
        )
    lines = [f"## {len(rows)} library document(s) cite {filename}"]
    lines.append("")
    for src_id, src_fn, raw in rows:
        snippet = (raw or "")[:120] + ("…" if raw and len(raw) > 120 else "")
        lines.append(f"- `{src_id[:8]}` **{src_fn}** — {snippet}")
    return "\n".join(lines)


def format_similar(filename: str, found: SimilarPapers | None) -> str:
    """Build markdown for `/similar <id>`: the sidebar's *Similar papers* in words (ADR-080)."""
    if found is None or found.state == "no_text":
        return f"**{filename}** has no text to compare with the other documents."
    if found.state == "working":
        return (
            f"The app is still comparing the documents, so it cannot say yet what is similar to "
            f"**{filename}**. Ask again in a moment."
        )
    if found.state == "alone":
        return f"**{filename}** is the only document in your library."

    def line(p: SimilarPaper) -> str:
        title = f" — *{p.title}*" if p.title else ""
        cited = " (cites it)" if p.cites_it else " (cited by it)" if p.cited_by_it else ""
        return f"- `{p.document_id[:8]}` **{p.filename}**{title}{cited}"

    lines: list[str] = []
    if found.close:
        n = found.n_close
        lines += [f"## {n} document{'' if n == 1 else 's'} similar to {filename}", ""]
        lines += [line(p) for p in found.close]
        if n > len(found.close):
            lines.append(f"- and {n - len(found.close)} more")
        if found.nearest:
            lines += ["", "The nearest others, less close:", ""]
    else:
        lines += [f"No document stands out as similar to **{filename}**. The nearest:", ""]
    lines += [line(p) for p in found.nearest]
    return "\n".join(lines)


def format_graph(filename: str, graph: CitationGraph) -> str:
    """Build markdown for `/graph <id>` — Mermaid subgraph for small N."""
    if not graph.nodes or len(graph.nodes) == 1:
        return (
            f"**{filename}** has no internal citation edges yet. They appear once the "
            "reference lists of documents in your library resolve to each other; in the "
            "Library, *Re-run…* → *References* reads a document's list again."
        )

    if len(graph.nodes) > 25:
        return (
            f"## {filename} — citation subgraph\n\n"
            f"_{len(graph.nodes)} nodes, {len(graph.edges)} edges._ "
            "Too large for inline rendering. Use the data API "
            "(`library.graph_subgraph`) for visualization."
        )

    lines = [f"## {filename} — citation subgraph", "", "```mermaid", "graph LR"]
    for n in graph.nodes:
        nid = n.id[:8]
        label = (n.filename or "")[:30].replace('"', "'")
        if n.is_center:
            lines.append(f'  {nid}["**{label}**"]:::center')
        else:
            lines.append(f'  {nid}["{label}"]')
    for e in graph.edges:
        lines.append(f"  {e.source[:8]} --> {e.target[:8]}")
    lines.append("  classDef center fill:#fef3c7,stroke:#92400e,stroke-width:2px;")
    lines.append("```")
    return "\n".join(lines)


# ============================================================
# Command dispatcher
# ============================================================

#: How many documents ``/library`` names. A reading bound for a chat reply, not tuned to a corpus:
#: the Library is the place to read the whole list.
LIBRARY_SHOWN = 10

_HEALTH_FILTERS = frozenset(["broken", "marginal", "healthy"])
_FORMAT_FILTERS = frozenset(["pdf", "epub", "html", "htm", "docx", "txt", "md", "odt", "rtf"])


def parse_command(message: str) -> tuple[str, str] | None:
    """Parse a slash command. Returns (command, arg) or None."""
    msg = message.strip()
    if not msg.startswith("/"):
        return None
    parts = msg[1:].split(maxsplit=1)
    cmd = parts[0].lower() if parts else ""
    arg = parts[1].strip().lower() if len(parts) > 1 else ""
    return cmd, arg


def library_listing(arg: str) -> LibraryListing | None:
    """What ``/library [filter]`` lists, or ``None`` for a filter it does not know."""
    health = arg if arg in _HEALTH_FILTERS else None
    format_filter = arg if arg in _FORMAT_FILTERS else None
    if arg and health is None and format_filter is None:
        return None
    documents, matching = newest_documents(LIBRARY_SHOWN, health=health, format=format_filter)
    total = matching if not arg else count_documents()
    return LibraryListing(
        total=total, matching=matching, documents=documents, format=format_filter, health=health
    )


def library_command(arg: str) -> tuple[str, LibraryListing | None]:
    """``/library``'s words, and the documents the window lists under them."""
    listing = library_listing(arg)
    if listing is None:
        return f"Unknown library filter: `{arg}`. Try `/help`.", None
    return format_library_message(library_summary(), listing), listing


#: An id, or its first eight characters or more. A shorter word is a title's ("decade", "b"), and
#: so is anything longer than an id.
_ID_START = re.compile(r"[0-9a-f-]{8,36}")


def _find_one(arg: str) -> tuple[str | None, str]:
    """The document a command names by its title, its file name or the start of its id: its id, or
    ``None`` and what to say."""
    full_id = find_document_by_short_id(arg) if _ID_START.fullmatch(arg) else None
    if full_id:
        return full_id, ""
    found = find_documents(arg)
    if len(found) == 1:
        return found[0].document_id, ""
    if not found:
        return None, f"No document found matching `{arg}`. The Library lists them all."
    lines = [f"{len(found):,} documents match “{arg}”:", ""]
    lines += [f"- {d.title}" for d in found[:LIBRARY_SHOWN]]
    if len(found) > LIBRARY_SHOWN:
        lines.append(f"- …and {len(found) - LIBRARY_SHOWN:,} more")
    lines += ["", "Ask again with more of the title."]
    return None, "\n".join(lines)


def execute_command(
    cmd: str, arg: str, *, provider: str | None = None, model: str | None = None
) -> str:
    """Execute a parsed command, returning a markdown response.

    ``provider`` and ``model`` are the ones that answer in the app now: ``/review`` follows them
    (ADR-011) unless a reviewer is pinned, so text answered on this computer is not sent away."""
    if cmd == "help":
        return help_message()

    if cmd == "synthesis":
        from doc_assistant.config import SYNTHESIS_MODE

        if SYNTHESIS_MODE == "human":
            return (
                "**Synthesis mode: `human`** — the assistant returns the *evidence* "
                "(retrieved passages) only; the interpretation is yours. No AI synthesis "
                "is generated. *Synthesis mode* in Settings → Retrieval switches it for your "
                "session."
            )
        return (
            "**Synthesis mode: `ai`** — dual-layer answers: deterministic *evidence* plus "
            "a labelled AI *interpretation* segmented into claims you can accept / reject / "
            "edit (flagged claims carry retrieval-derived markers). *Synthesis mode* in "
            "Settings → Retrieval switches to evidence only for your session."
        )

    if cmd == "bibtex":
        from doc_assistant.library.bibtex import export_bibtex

        text = export_bibtex()
        entry_count = text.count("\n@")
        return (
            f"### BibTeX export — {entry_count} entries\n\n"
            "```bibtex\n"
            f"{text}"
            "```\n"
            "_Copy the block above into a `.bib` file to use it elsewhere._"
        )

    if cmd in ("export-record", "export_record"):
        import json as _json

        from doc_assistant.integrity.provenance import find_record_by_short_id, get_record

        if not arg:
            return (
                "Usage: `/export-record <id>` — id is the 8-char prefix "
                "from any answer's provenance card."
            )
        prov = get_record(arg) if len(arg) >= 36 else find_record_by_short_id(arg)
        if prov is None:
            return f"No answer record matching `{arg}`. Try `/records` to list recent answers."
        return (
            f"### Answer record `{prov.id[:8]}`\n\n"
            "```json\n"
            f"{_json.dumps(prov.to_json_dict(), indent=2, ensure_ascii=False)}\n"
            "```"
        )

    if cmd == "records":
        from doc_assistant.integrity.provenance import list_recent_records

        records = list_recent_records(limit=20)
        if not records:
            return "No answer records yet. Ask a content question to generate one."
        lines = [f"## {len(records)} recent answer record(s)\n"]
        for r in records:
            ts = r.created_at.strftime("%Y-%m-%d %H:%M") if r.created_at else "?"
            q = (r.query or "")[:80] + ("…" if r.query and len(r.query) > 80 else "")
            lines.append(f"- `{r.id[:8]}` · {ts} · {q}")
        return "\n".join(lines)

    if cmd == "review":
        from doc_assistant.integrity.provenance import (
            find_record_by_short_id,
            get_record,
            list_recent_records,
        )
        from doc_assistant.integrity.reviewer import (
            persist_review,
            review_answer,
            reviewer_kind,
        )
        from doc_assistant.providers.llm import (
            get_reviewer_client,
            resolve_reviewer,
            reviewer_available,
        )

        reviewer_provider, reviewer_model = resolve_reviewer(provider, model)
        if not reviewer_available(reviewer_provider):
            return (
                f"`/review` asks a model, and `{reviewer_provider}` has no key saved. Add one in "
                "Settings → Provider & model, or pick a model that runs on this computer."
            )
        if not arg:
            # No id → review the most recent answer.
            recent = list_recent_records(limit=1)
            if not recent:
                return (
                    "No answers to review yet. Ask a question first, then run "
                    "`/review` (or `/review <id>` to target a specific answer)."
                )
            prov = recent[0]
        else:
            prov = get_record(arg) if len(arg) >= 36 else find_record_by_short_id(arg)
            if prov is None:
                return f"No answer record matching `{arg}`. Try `/records` to list recent answers."
        try:
            result = review_answer(prov, get_reviewer_client(provider, model))
            persist_review(
                prov.id,
                result,
                reviewer_kind=reviewer_kind(reviewer_provider),
                model_name=reviewer_model,
            )
        except Exception as e:
            return f"Reviewer failed: {type(e).__name__}: {e}"
        if result.error:
            return f"Reviewer error: {result.error}"
        notes = f"\n\n> {result.notes}" if result.notes else ""
        return (
            f"## Reviewer assessment for `{prov.id[:8]}`\n\n"
            f"- **faithfulness:** {result.faithfulness}/5\n"
            f"- **citation density:** {result.citation_density}/5\n"
            f"- **hedging adequacy:** {result.hedging_adequacy}/5\n"
            f"- **unsupported claims:** {result.unsupported_claims_count}"
            f"{notes}"
        )

    if cmd == "library":
        return library_command(arg)[0]

    if cmd == "document":
        if not arg:
            return "Usage: `/document <title>` — words of its title, or the start of its ID."
        full_id, unfound = _find_one(arg)
        if full_id is None:
            return unfound
        details = get_document_details(full_id)
        if not details:
            return f"Could not load details for `{arg}`."
        return format_document_details(details)

    if cmd in ("cites", "cited-by", "cited_by", "graph", "similar"):
        if not arg:
            return f"Usage: `/{cmd} <title>` — words of its title, or the start of its ID."
        full_id, unfound = _find_one(arg)
        if full_id is None:
            return unfound
        details = get_document_details(full_id)
        filename = details.filename if details else arg
        if cmd == "cites":
            return format_cites_out(filename, cites_out(full_id))
        if cmd in ("cited-by", "cited_by"):
            return format_cited_by(filename, cited_by(full_id))
        if cmd == "graph":
            return format_graph(filename, graph_subgraph(full_id, depth=1))
        if cmd == "similar":
            return format_similar(filename, similar_papers(full_id))

    return f"Unknown command: `/{cmd}`. Try `/help`."
