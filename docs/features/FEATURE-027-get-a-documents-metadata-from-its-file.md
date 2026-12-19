<!-- status: active · updated: 2026-12-19 · class: living · tags: f1-ingestion · template: 2.0.0 -->

# FEATURE-027 — Get a document's title, authors, year and DOI from its file

- **State:** shipped
- **Since:** 2026-05

## What it does

When a document is indexed, the app reads its title, authors, year and DOI from the document's own
text, so the library can list, sort and cite it without the user typing them. A field the document
does not print stays blank rather than guessed.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| The title is the paper's own, not a journal banner, a running header, a link or a copyright line | shipped | `tests/unit/ingest/test_metadata_extractor.py::test_a_manuscript_banner_above_the_title_is_not_the_title`, `::test_page_furniture_is_never_a_title`, `::test_title_skips_publisher_copyright_line` |
| The authors come from the block under the title; a sentence, an affiliation or an e-mail line is never stored as them | shipped | `tests/unit/ingest/test_metadata_extractor.py::test_a_sentence_is_never_stored_as_the_authors`, `::test_authors_rejects_affiliation_line`, `::test_authors_rejects_email_line` |
| The year is the publication year: *published* over *accepted*, never a year the text cites; a year in the file name only fills a blank | shipped | `tests/unit/ingest/test_metadata_extractor.py::test_published_year_beats_accepted_year`, `::test_year_ignores_citation_years_in_the_abstract`, `::test_filename_year_fills_in_but_never_overrides_the_document` |
| The DOI is read from a link or as printed, whole even when a line break cuts it | shipped | `tests/unit/ingest/test_metadata_extractor.py::test_doi_from_url`, `::test_doi_bare`, `::test_a_doi_cut_by_a_line_break_is_rejoined_when_the_document_prints_it_whole` |
| The journal's own DOI line at the foot of the first page, or repeated across pages, gives the DOI; a footnote's does not | shipped | `tests/unit/ingest/test_self_statements.py::test_a_doi_in_the_first_pages_footer_is_the_documents_own`, `::test_a_footnote_at_the_foot_of_the_page_is_a_cited_work` |
| A version-of-record date gives the year, and the paper's own citation settles its authors | shipped | `tests/unit/ingest/test_self_statements.py::test_the_version_of_record_dates_the_paper_not_its_preprint`, `::test_an_editor_printed_before_the_authors_is_not_the_author` |
| A year, authors or DOI the document contradicts are named, never changed; a typed value is not checked | shipped | `tests/unit/ingest/test_extraction_record.py::test_each_value_the_document_contradicts_is_named`, `::test_a_typed_value_is_the_users_and_is_not_checked` |
| A journal name is not taken for the title | **uncertain** | measured 2026-12-17 on the 52 public papers: 48 titles right, 1 padded with the journal's banner, 1 cut, 2 blank (KI-54) |
| How often each field is right | **uncertain** | measured 2026-12-19 on the 52 public papers: first author 51, year 48, DOI 20 (32 blank, none wrong) |

## Links

- **Decided by:** [ADR-049](../decisions/ADR-049-ingestion-adapters-and-external-metadata.md) — a catalogue's metadata is a separate slot; [ADR-013](../decisions/ADR-013-document-metadata-editing.md) — the user's edit wins over what is read
- **Studied in:** [metadata-and-warnings](../../evals/ingestion/metadata-and-warnings.md) — each field scored against OpenAlex on the public papers
- **Roadmap:** row 28 (more fields, planned)
- **Known issues:** KI-54 — a journal name can be read as the title
