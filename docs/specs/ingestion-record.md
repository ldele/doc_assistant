<!-- status: built · updated: 2026-12-29 (record version 9: a marked reference list); 2026-12-28 (a killed run's last steps go to the next run); 2026-12-24 (the one line above the abstract); 2026-12-22 (the document page folds a missing or stale record into one line); 2026-12-19 (record version 8: year, authors and DOI against what the document states); 2026-12-05 (a page names a table by the finder's caption test); 2026-12-04 (a DOCX records the tables its text carries); 2026-12-03 (record version 7: a re-run that stores fewer references than it replaced is named); 2026-12-02 (a title that is page text is named); 2026-12-02 (record version 6: the title checked against the first page); 2026-12-02 (record version 5: the year checked against the newest references); 2026-12-02 (record version 4: the body's citations checked against the list); 2026-11-30 (record version 3, ADR-071 accepted); 2026-11-29 (the dropped-descriptions warning); 2026-11-28 (built in 0.9.0 session 3: the backend, then the three screens after the wireframe was approved as drawn; the installed-build cost measured 2026-11-28) · class: living -->

# Spec: indexing reads the whole document, and says what it found

> The executor brief for 0.9.0 session 3 (`docs/plans/PLAN_2026-11-27_release-0.9.0-ingestion.md`,
> decision 3). Target executor: **Claude Code**. Reads, and must not re-litigate: ADR-043 (received
> content is never rewritten; a table splice is the cache's one allowed exception, `ingest/tables.py`),
> ADR-047 (identity is the source file), ADR-048 (per-part re-runs), the Enrichment-Layer Pattern.
> The faults this record is built to show are measured in
> `docs/reviews/REVIEW_2026-11-27_extraction-faults.md` (local-only).

## As built (2026-11-27, the backend half)

- **Built:** the splice in `cache.load_or_extract` with `_table_fingerprint`; `ingest/record.py`
  (states, warnings, write, prune, reads); the index run's `_read_whole_documents`; `reingest.rerun`
  writes a `rerun` record; `GET …/extraction-record` with its TypeScript type and client. Tests:
  `tests/unit/ingest/test_extraction_record.py` (16), `tests/integration/api/test_api_extraction_record.py` (3).
- **The screens, built the same day** after the owner approved the wireframe as drawn:
  `FileOutcome.warning` and the run's `found` (the indexing window's row: the record's line after
  the passage count, the first warning tinted with its icon); `library.summary.RecordCounts` and
  six issues (`references_heading_only`, `_none`, `_few`, `_not_looked_for`, `figures_uncaptioned`,
  `tables_missed`), rendered as count rows under each pass; `WhatIndexingFound.svelte` under the
  document header, in the page index, its words shaped in `lib/library/extractionRecord.ts`.
  **Departs from the drawing:** the metadata fix reads *Edit metadata*, the control's name
  everywhere else (GLOSSARY), not *Edit details*. Driven in the Vite preview over a scratch data
  home (light and dark), with a fifth paper indexed through the engine for the queue row.
- **Measured on three public papers in a new data home** (2026-11-27, this machine, CPU): figures
  0.35–0.53 s, the table splice 0.75–1.60 s, references 0.02–0.06 s per document, so about 1.5–2 s
  per paper next to tens of seconds of text extraction. The table rows reach both vector stores.
  **On the installed build** (2026-11-28, the frozen engine on torch 2.14.1+cpu, the three
  public RG-012 papers): 0.2-0.7 s per paper for the three passes, every record complete, the queue
  rows carrying the record line and its first warning. Recorded in `docs/performance.md` § Ingest.
- **Record version 2** (2026-11-28, ADR-068): `text.reading` says what the reading changed in the
  passages (hyphens kept, pages read again, figure texts and running lines left out), from the
  `<name>.md.reading.json` sidecar. A version-1 record reads it as not recorded.
- **A seventh warning and issue** (2026-11-29, ADR-070): `figures_descriptions_dropped`, first in
  the list; the summary shows its count row only when it is not zero.
- **A table block sits after the last page** (`splice_tables` appends), so its passages carry the
  last page's number. Placing each table on its page is a later fix.
- **Record version 3** (2026-11-30, ADR-071, accepted): tables are found between their
  horizontal rules (`ingest/table_rules.py`) and spliced on their own page, so the item above no
  longer holds. `tables` gains `uncertain_pages` and
  `captions_without_table`, read from `.tables.json` version 2 (version 1 still reads, as none);
  an eighth warning and issue, `tables_uncertain`, after `tables_missed`, shown in the summary only
  when not zero; a page whose table was set aside is not also counted as missed. Rule 4's
  fingerprint now hashes `table_rules` and PyMuPDF's version instead of pdfplumber's.
- **Record version 4** (2026-12-02): the first cross-check, two readings of the same text checked
  against each other. `references` gains `numbered` (most entries open with their number) and
  `cited_up_to` (`citations.cited_up_to`: the highest number the body cites in brackets, read
  before the list and outside table rows, kept only when the cited numbers fill
  `CITED_SHARE` (half) of 1..N). A ninth warning and issue, `references_short_of_cited`, before
  `references_none`, shown in the summary only when not zero; when it fires, `references_none`,
  `references_heading_only` and `references_few` do not, so a document says one thing about its
  list. On the 52 public papers it names two, both real: U08's list, never found (KI-101), and
  U09's, one entry short; it misses V07 and V12 (two and one short), whose last entries the body
  never cites in brackets. A record written before version 4 has no `cited_up_to` and warns as
  before.
- **Record version 5** (2026-12-02): the second cross-check, the document's year against its own
  reference list. `references` gains `newest_years`, the newest `LATER_REFERENCES` (two) entry
  years and no more. A tenth warning and issue, `year_before_references`, after
  `metadata_missing`, on the summary's Metadata card under *Year*, shown only when not zero, its
  fix the metadata editor. **The one warning that reads beside the record:** `as_dict` takes the
  document's year as it stands (its override, else what extraction found), so a correction in
  the editor clears it with no re-run; `latest_records` joins `DocumentMeta` for it. On the 52
  public papers it names one, V03 (stored 2021, published 2026; three entries after 2022). It
  cannot see U04, U06 and V09 (stored 2025, published 2026: one 2026 entry each, no different
  from a paper citing work in press) nor U05 (stored 2024, newest entries 2024).
- **Record version 6** (2026-12-02): the third cross-check, the title against the head of the
  first page (of the whole text when it has no pages). `metadata` gains `opening`: that head as
  letters and digits only, case folded, at most `OPENING_CHARS` (1,000), so spacing, line breaks,
  hyphenation and punctuation cannot read as a different title. It stays out of the API. An
  eleventh warning and issue, `title_not_on_first_page`, after `year_before_references`, on the
  Metadata card under *Title*, shown only when not zero, its fix the metadata editor. It reads
  beside the record like the year: `as_dict` takes the **machine's** title as it stands
  (`Document.title`, which a catalogue import overwrites), and **none when the user typed one**: a
  scan's misread title is what the editor is there to correct, and the page would disagree with
  the correction. On the 52 public papers it flags none of the 50 stored titles, 2,571 of the
  2,600 pairings of a page with another paper's title, and one of the 28 manifest titles given as
  a catalogue would: GPipe's, the title of an earlier version of the paper. Extracted titles are
  read from the first page, so it rarely fires on them; what it catches is a title read past the
  first page, and an imported title that belongs to another file. A record written before
  version 6 has no `opening` and warns as before.
- **A title that is page text** (2026-12-02, no new field): a twelfth warning and issue,
  `title_is_boilerplate`, before `title_not_on_first_page`, which it holds back so one fault is
  named once. It reads the same machine title through the extractor's own test
  (`metadata_extractor.is_boilerplate_title`, the rule that skips a heading such as *Disclaimer*,
  a lead-in ending in a colon, a funder's manuscript banner, a link), so the list is defined once.
  It exists because indexing fills a blank title and never replaces one: a title an older
  extractor or a catalogue stored stays until *Re-run… > Metadata*, which is its fix. The
  extractor learned two shapes with it: PubMed Central's *NIH/HHS Public Access* and *Author
  Manuscript* banners, and a candidate that is only a link or a DOI. On the 52 public papers the
  extractor's output is unchanged and nothing is named.
- **Record version 7** (2026-12-03, KI-102): *Re-run… > References* replaces a document's
  rows wholesale, so a run that stores fewer than it replaced loses the rest. `references` gains
  `replaced`, the rows the run replaced (0 when indexing a new document). A thirteenth warning and
  issue, `references_fewer_than_before`, after `figures_descriptions_dropped`, on the References
  card only when not zero; the re-run's own row says it too (*… — N were stored before*). It
  informs and never refuses, and it has no fix button: another run would read the same text. It
  stays while the pass is carried and goes at the next references run. A record written before
  version 7 has no `replaced` and never warns.
- **Record version 8** (2026-12-19): three more cross-checks, each stored value against what the
  document states about itself outside its title block. `metadata` gains `stated`
  (`self_statements.self_statements`): the `years` by where they are stated (`record`, `citation`,
  `issue`, `copyright`), the `first_author` its own citation or running line names, and the `doi`
  its pages print as furniture. Warnings and issues `year_disagrees`, `authors_disagree` and
  `doi_disagrees`, on the Metadata card under their fields, shown only when not zero. They read
  beside the record like the title does, and a year or authors the user typed are never checked.
  The fix is *Re-run… > Metadata*, because the extractor reads the same statements since the same
  day. Only strong statements accuse a year: a copyright line alone is often a template's or the
  venue's on a preprint, and the year inside a DOI was dropped for false alarms. Indexing fills
  blanks and never replaces a value, so on a library indexed earlier these warnings are what finds
  an old wrong one, once the document has been indexed or re-run with this version. A record
  written before version 8 has no `stated` and never warns. Scores:
  `evals/ingestion/metadata-and-warnings.md`.
- **Record version 9** (2026-12-29, ADR-077): `references` gains `mark`: `read` when the list came from
  the place a person marked, `lost` when that place no longer fits and the app's own list was used,
  null without a mark. `replaced` counts only rows of the same source, so marking a list, or going back
  to the app's own, never warns *fewer than before*.
- **A killed run** (2026-12-28, KI-121): the passes run after every file is read, so a run that died
  before them left its documents without a record for good. Each document is marked in the commit that
  stores its row (`unfinished_documents`, `ingest/unfinished.py`), the mark goes with its record, and
  the next index run takes what is still marked, twice at most. A document with neither a mark nor a
  record was indexed before 0.9.0 and is processed only when the user asks.

## Goal

An indexed document has its figures, its reference list and its tables, the same as *Re-run…*
gives it. Each document also carries a **record** of what indexing found and what it didn't, with
the parser's own reasons. A warning reads the record, so the app can say "a references heading, but
no entries" without knowing what kind of document it is.

## Hard constraints

1. **One copy of each pass.** Indexing calls the functions *Re-run… › Figures* and *› References*
   call (`reingest._rerun_figures`, `_rerun_references`), and the table splice `scripts/extract_tables.py`
   performs (`tables.extract_tables` + `splice_tables`). No second implementation.
2. **A pass never fails an ingest.** As with `_fill_missing_metadata`: a pass that raises is
   recorded as `error` with its reason, and the document stays indexed.
3. **Tables enter the passages in the same run.** The splice happens in `cache.load_or_extract`
   between extraction and the cache write, so the chunks are cut from the spliced text and the
   document's `doc_hash` covers its tables. Splicing after chunking would leave the chunks a run
   behind the cache.
4. **The fingerprint covers the splice.** A PDF's `document_fingerprint` hashes the bytecode of
   `ingest/tables.py` and `ingest/regions.py` and pdfplumber's version. A change to table detection
   then re-reads PDFs, as a change to the extractor does (KI-40). **Consequence:** on the upgrade to
   0.9.0 every PDF reads as *to read again* and is re-read. The CHANGELOG's *Install* note says so, with
   the cost.
5. **Sidecar, additive, idempotent.** The record is a new table that `create_all` makes. It never
   touches the chunk store or the document's text. Re-running a pass writes a new record; it never
   edits an old one.
6. **Robustness contract.** At 0 documents there are no records and the summary says *nothing indexed
   yet*. At 10,000 the summary reads the latest record per document in one grouped query, never one
   query per document. The record's warnings are document-derived (a share of the document's own
   pages), never a constant tuned to the owner's library.

## The record

Table `extraction_records`, one row **per document per run**: an index run, or a *Re-run…* of any
part. The newest row per document is the current one. Older rows are kept so a fix's before and
after can be read (sessions 4 and 5). At most `RECORDS_KEPT` (5) per document; a write prunes beyond
that.

| Column | Type | What it is |
|---|---|---|
| `id` | str (uuid) | |
| `document_id` | FK `documents.id`, cascade | |
| `doc_hash` | str | the text the record describes. A record whose hash is not the document's current one is **stale**, and the reads say so |
| `run_kind` | `index` \| `rerun` | what wrote it |
| `record_version` | int | the shape of `detail_json` (1) |
| `document_type` | str, nullable | **the slot for a later session.** Always null here, and nothing reads it |
| `references_state` | state | see below |
| `figures_state` | state | |
| `tables_state` | state | |
| `detail_json` | text (JSON) | the counts and reasons below |
| `created_at` | datetime | |

**A state** is one of: `found` (the pass ran and found at least one) · `none_found` (it ran and
found nothing, with a reason) · `partial` (it ran and found something, but the record names a gap:
a heading with fewer entries than the parser expects, pages naming a table none was extracted
from) · `skipped` (not applicable: not a PDF, the file not reachable, with the reason; tables are
read from a DOCX too) · `error`
(it raised; the reason is the exception's type and message) · `not_run` (no recorded run has looked
for it). **Each row is complete:** a run that did not run a pass (a *Re-run… › References* alone)
copies that pass's state and section from the newest row, marked `carried_from` with that row's
date, so the newest row always says everything and the summary counts its columns directly.

**`detail_json`** (version 1), every key always present:

```json
{
  "text": {"pages": 14, "chars": 61234, "empty_pages": [], "source": "extracted"},
  "metadata": {"title": true, "authors": false, "year": true, "doi": true},
  "references": {"heading": true, "entries": 38, "without_year": 1, "matched": 4,
                 "notes": ["…the parser's own notes, verbatim…"], "seconds": 0.1, "reason": null},
  "figures": {"found": 6, "cropped": 5, "with_caption": 4, "caption_only": 1,
              "seconds": 0.7, "reason": null},
  "tables": {"extracted": 2, "pages_naming_a_table": [5, 9], "pages_without_one": [9],
             "seconds": 1.3, "reason": null}
}
```

`metadata` is what the document has **after** the catalogue import and the blank-filling (ADR-049),
so the record says what the user will see. `tables.seconds` is the splice's time, measured where
it runs (in the extraction worker), and travels with the cache as a small sidecar file beside the
`.md` (`<name>.tables.json`), so the record can read it after the loop.

## The warnings (what each reads)

A warning is a predicate over the current record, defined once in `ingest/record.py` and used by the
document page, the queue row and the summary, so their counts cannot disagree.

| Warning | Reads | Says |
|---|---|---|
| `figures_descriptions_dropped` | `figures.descriptions_dropped > 0` (a paid description whose figure area changed) | *N figure descriptions dropped because the figure areas changed* |
| `references_fewer_than_before` | `references.replaced > entries` (record version 7): the run replaced more rows than it stored | *N references found, where M were stored before* (*No references found, …*) |
| `references_short_of_cited` | `cited_up_to >= REFERENCES_FEW`, `entries < cited_up_to`, and the list is `numbered` or empty (beside an author-year list, bracketed numbers are footnotes). A lower bound: an entry the body never cites in brackets is not missed by it | *The text cites references up to [N], but only M were found* (or *none were*) |
| `references_none` | `references_state == none_found`, and not `references_short_of_cited` | *No reference list found* + the parser's note |
| `references_heading_only` | `references.heading` and `entries == 0` | *A references heading, but no entries* |
| `references_few` | `partial`: `0 < entries < REFERENCES_FEW` (5) | *Only N references found* |
| `figures_uncaptioned` | `figures.found > 0` and `with_caption < found` | *N figures without a caption* |
| `tables_missed` | `pages_without_one` not empty. A page *names a table* when a line of it is a table caption by the table finder's own test (`table_rules.TABLE_CAPTION_PATTERN`): *Table 4 summarizes…* is a sentence, not a caption (2026-12-05) | *Pages N, M name a table that wasn't extracted* |
| `metadata_missing` | any of `metadata.*` false | *No authors* (each field named) |
| `year_before_references` | the document's year **now** (not stored: an edit clears it at once), and `newest_years[1] > year + YEAR_SLACK` (1), on a `found` or `partial` list. Two entries, because one can be a misread (a *2030 Agenda* in a title, an access date) | *Year Y, but two of its references are from Z or later* |
| `year_disagrees` | the machine's year **now** (none when typed) is none of `metadata.stated.years`, and one of those is a citation, an issue line or a version-of-record date (which alone settles it) | *Year Y, but its own citation says Z* (*its journal line says*, *its version of record is dated*) |
| `authors_disagree` | the machine's authors **now** (none when typed) do not hold `stated.first_author`, letters only and without accents | *The authors don't include X, the first author in the document's own citation* |
| `doi_disagrees` | the DOI **now** is not `stated.doi` | *The DOI is A, but the document's pages print B* |
| `title_is_boilerplate` | the machine's title **now** (none when the user typed one) fails `is_boilerplate_title`: a heading the extractor skips, a lead-in ending in a colon, a manuscript banner, a link | *The title "T" is page text, not a title* |
| `title_not_on_first_page` | the machine's title **now** (none when the user typed one), and under `TITLE_ON_OPENING` (half) of its letters and digits found in `metadata.opening`, in order, in runs of at least four, around the place it agrees most | *The title is not on the first page* (*on the start of the text* for a document with no pages) |
| `text_empty_pages` | `empty_pages` covers ≥ 20 % of `pages` | *N pages have no text* |
| `stale` | `doc_hash` ≠ the document's | *Recorded for an earlier reading of this file* |

`REFERENCES_FEW` and the 20 % share are **structural** (named in `record.py` with why), not tuned:
five is below any real paper's reference list, and the share is of the document's own pages.
`CITED_SHARE` is a share of 1..N for the same reason: every entry of a numbered list is cited, so
real citations fill most of it, and a stray bracket (an interval, an exponent) leaves it empty.
`LATER_REFERENCES` (2) is a count of independent readings, not a size: no single misread entry
can produce two. `YEAR_SLACK` (1) is a preprint's lag: a paper posted late in a year cites work
whose record is dated the next. `TITLE_ON_OPENING` (half) is a majority, as `CITED_SHARE` is: a
scan's misread letters cost a title a few characters (0.54 on the worst seen), another paper's
title shares little but common words. `OPENING_CHARS` bounds the record, not the check: the
furthest a public paper's title ends is 467 characters in.

## Where it is shown (the wireframe decides the layout)

Drawn in [`docs/wireframes/extraction-record.md`](../wireframes/extraction-record.md) (four
screens); the screens are built after the owner's markup of it.

1. **The queue's finished row** (walk item 17's first form): the row of a document indexed this run
   says what was found in one line (*38 references · 6 figures · 2 tables*) and names its first
   warning.
2. **The document page:** a section *What indexing found* listing the record, its warnings and when
   it was written, with *Re-run…* beside a warning that a re-run can address. With no current record
   that part is one line, shared with the text check. The record is also summed up in one line
   above the abstract, and the section opens with the health check, for every document
   (`docs/wireframes/document-page.md`, amended 2026-12-24).
3. **The Library summary:** *not looked for* becomes a count. A document with no record is *not looked
   for* (indexed before 0.9.0, until it is re-read); one with a record is counted by its state. Each
   warning is an issue (`ISSUES`), so *Show the N* opens exactly those documents.

## The route

`GET /api/library/documents/{id}/extraction-record` → the current record (the newest), its
warnings, and `stale`; `404` for an unknown document; `{"record": null}` for a document never
recorded. The summary's existing route gains the per-state counts. The queue row reads the record
through the run's finished-file outcome (`ingest.run.FileOutcome`), which gains the one-line
summary, so the queue needs no second request.

## Test cases (the guard tests)

1. Indexing a PDF with a reference list, a figure and a table writes one record with all three
   `found`, and the chunks contain the table's rows.
2. A pass that raises leaves the document indexed and the record's state `error` with the reason.
3. A non-PDF records figures and tables `skipped` ("PDF-only"), references from its text. A DOCX
   is the exception for tables: they come with its text, so it records `found` with their count
   or `none_found`, never a missed table (a DOCX has no pages to name one on).
4. `references_heading_only` fires on a heading with no entries; `references_none` on no heading.
5. A change to a function in `tables.py` changes the PDF fingerprint and not the EPUB one.
6. *Re-run… › References* writes a new record with `references` fresh and figures carried from
   the previous record (`carried_from` set); tables are read from the cache as it stands.
7. More than `RECORDS_KEPT` runs leave exactly that many rows.
8. The summary at 0 documents has no record counts and says so; at N documents with no records,
   every one is *not looked for*.
9. A record whose `doc_hash` is not the document's reads as `stale`.

## Cost

Measured in session 2 on this machine, in memory (the review's *Cost per pass*): figures 0.74 s per
document (median), the table pages and tables about 1.35 s on average, references 3 ms. Added to an
average 47 s of text extraction, that is about 5 s per document, or roughly 14 hours on top of 130 at
10,000 documents. Session 3 re-measures it on the installed build and writes the result to
`docs/performance.md`.

## Out of scope

The document type (the slot only). Fixing any extraction fault (sessions 4 and 5). The in-depth
track (session 6). The VLM figure descriptions, which cost money per figure and never run at
indexing (ADR-048, KI-4).
