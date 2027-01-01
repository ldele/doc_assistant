<!-- status: active · updated: 2027-01-01 (similar papers in the sidebar; *Connections* is *Cited by*); 2026-12-30 (the metadata block); 2026-12-24 (references linked when the cited paper arrives); 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f2-library · template: 2.0.0 -->

# FEATURE-017 — Read a document's page: connections, figures, references

- **State:** shipped
- **Since:** 2026-08

## What it does

Opening a document shows its page: metadata, its passages, the documents it is related to or
cites, its figures with their descriptions, and its reference list. A missing part says why it is
missing.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Connections list the documents that cite this one, and are empty, not an error, for a bare document | shipped | `tests/integration/api/test_api_library.py::test_document_connections_route_returns_bundle`, `::test_document_connections_route_empty_bundle_for_bare_doc`; `apps/desktop/src/lib/library/connections.test.ts` |
| The sidebar lists the papers that stand out as similar, or the three nearest, and keeps the list while its papers are opened | shipped | `tests/integration/library/test_similar_papers.py`, `apps/desktop/src/lib/library/similar.test.ts` |
| The references block lists the whole bibliography | shipped | `tests/integration/api/test_api_library.py::test_document_references_route_lists_the_whole_bibliography` |
| The metadata has its own block, with a mark on what is missing or doubtful; a missing DOI is said, not marked | building | `apps/desktop/src/lib/library/documentpage.test.ts` |
| The keywords have their own block, edited in place (FEATURE-020) | building | driven, `docs/release-ux-checklist.md` |
| Figures come in page order, each described or saying why not | shipped | `tests/unit/library/test_library_figures.py::test_figures_come_back_in_page_order`, `::test_known_skip_reasons_are_translated_for_a_user`, `::test_not_yet_described_says_so` |
| A described figure can be retrieved in an answer | shipped | `tests/unit/library/test_library_figures.py::test_a_described_figure_is_retrievable` |
| Figure descriptions in an installed library | **uncertain** | — only the `scripts/` runner makes them (roadmap row 109) |
| A citation resolves to the right paper | **uncertain** | `tests/unit/ingest/test_citation_precision.py::test_one_substituted_word_makes_it_a_different_paper`; linked again when the cited paper arrives, `tests/integration/library/test_reference_links.py` |

## Links

- **Decided by:** [ADR-070](../decisions/ADR-070-one-figure-per-caption.md) — a figure in pieces is one figure; [ADR-072](../decisions/ADR-072-a-long-table-is-cut-into-row-groups.md) — a long table
- **Built to:** [feature-4b-figure-detection](../specs/feature-4b-figure-detection.md); [table-figure-future-work](../specs/table-figure-future-work.md)
- **Roadmap:** row 27 (tables), row 109 (derived layers in the installed app), row 32
- **Known issues:** KI-59 — the bibliography cut; KI-44 — a sidecar and retrieval
