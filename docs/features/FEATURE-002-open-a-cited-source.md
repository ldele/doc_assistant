<!-- status: active · updated: 2026-12-19 (module paths, ADR-067); 2026-12-16 · class: living · tags: f2-library · template: 2.0.0 -->

# FEATURE-002 — Open a cited passage in its document

- **State:** shipped
- **Since:** 2026-09-01

## What it does

From a citation, the user opens the document beside the Library and lands on the page the passage
comes from, or reads the passage highlighted inside the text around it. When the file has moved or
has no pages, the pane says so instead of failing.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| A PDF page comes back as an image; a page outside the document is refused, naming the range | shipped | `tests/integration/api/test_api_source_viewer.py::test_a_page_comes_back_as_png_bytes`, `::test_a_page_outside_the_document_is_a_404_naming_the_range` |
| A cited passage opens on the page its text starts on | shipped | `tests/unit/library/test_source_view.py::test_resolution_is_on_the_passage_start_not_its_end`, `tests/integration/api/test_api_source_viewer.py::test_a_located_chunk_returns_its_document_and_page` |
| A cited figure opens on its stored page | shipped | `tests/integration/api/test_api_source_viewer.py::test_a_cited_figure_locates_by_its_stored_page` |
| A moved file and a format without pages each get a sentence, not an error | shipped | `tests/integration/api/test_api_source_viewer.py::test_a_document_whose_file_moved_is_a_200_that_says_so`, `::test_a_format_without_pages_is_not_pageable`; `apps/desktop/src/lib/library/sourceviewer.test.ts` |
| *In context*: the passage inside a window of its text, never cut mid-word | shipped | `tests/unit/library/test_chunk_context.py::test_the_window_never_opens_or_closes_mid_word`; `apps/desktop/src/lib/chat/chunkcontext.test.ts` |
| A page that repeats the one before no longer makes the jump land one page early | **uncertain** | `tests/unit/ingest/test_reading.py::test_a_page_repeating_the_one_before_is_read_again_from_the_pdf`; a library indexed before 2026-11-28 keeps the old page until its documents are read again (KI-57) |
| The cited passage highlighted on the page image | planned | — roadmap row 24 |

## Links

- **Decided by:** [ADR-050](../decisions/ADR-050-source-viewer-page-rendering.md) — pages rendered on the server, the page found in the cache; [ADR-068](../decisions/ADR-068-what-the-reader-leaves-out-of-a-passage-is-recorded.md) — a repeated page is read again (point 4); [ADR-061](../decisions/ADR-061-an-indexed-library-opens-where-it-is.md) — the viewer reads the file where the library found it
- **Roadmap:** row 18 (shipped), row 24 (highlight on the page), row 32 (chunk to parent to document)
- **Known issues:** KI-57 — fixed; older caches keep the early page until re-read
