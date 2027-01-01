"""Library router — composed from its three sub-domains.

``/api/library/*`` covers three separate things, and they were one 300-line module until this
split: ``documents`` (the browser: list, chunks, connections, metadata, delete), ``folders``
(ADR-025 F1 organisation) and ``keywords`` (tag families, ADR-015). Each is its own module with
its own ``APIRouter``; this file only composes them so ``main.create_app`` keeps calling
``app.include_router(library.router)`` unchanged.

The three path prefixes (``/documents``, ``/folders``, ``/keyword-families``) are disjoint, so
include order carries no route-matching meaning here — it is the pre-split declaration order,
kept so the diff reads as a move. Order *within* each module is still load-bearing and was
preserved verbatim.
"""

from __future__ import annotations

from fastapi import APIRouter

from apps.api.routers.library import (
    abstract,
    document_health,
    documents,
    extraction_record,
    folders,
    in_library,
    keyword_edits,
    keywords,
    needs_a_look,
    reference_list,
    spacing,
    summary,
    text_checks,
)

router = APIRouter()
router.include_router(documents.router)
router.include_router(folders.router)
router.include_router(keywords.router)
# ADR-056: the letter-spacing block and the ignore list. Its paths sit under
# /documents/{id}/spacing and /spacing, which no other module's routes reach.
router.include_router(spacing.router)
# ROADMAP 112: the Summary layout's counts, at /summary, which no other module's routes reach.
router.include_router(summary.router)
# A2b: the document page's text-check block, under /documents/{id}/text-check.
router.include_router(text_checks.router)
# 0.9.0: what indexing found in a document, under /documents/{id}/extraction-record.
router.include_router(extraction_record.router)
# Interface review item 13: what a document says it is about, under /documents/{id}/abstract.
router.include_router(abstract.router)
# What *healthy* means and why, under /documents/{id}/health and /flagged.
router.include_router(document_health.router)
# The search window's *In your library?*, at /in-library, which no other module's routes reach.
router.include_router(in_library.router)
# ROADMAP 127: the documents a person should look at, and the older ones to read again.
router.include_router(needs_a_look.router)
# ADR-077: marking a paper's reference list on its pages, under /documents/{id}/reference-list.
router.include_router(reference_list.router)
# ADR-078: a person's keywords, under /documents/{id}/keywords and /keywords.
router.include_router(keyword_edits.router)

__all__ = [
    "abstract",
    "document_health",
    "documents",
    "extraction_record",
    "folders",
    "in_library",
    "keyword_edits",
    "keywords",
    "needs_a_look",
    "reference_list",
    "router",
    "spacing",
    "summary",
    "text_checks",
]
