<!-- status: active · updated: 2026-12-04 · class: append-only -->

# DEVLOG — doc_assistant

Real-time development log. One entry per logical change.
Append only — never edit past entries.

Format: What changed | Why | Rejected alternatives | What it opens

> **This file keeps at most 20 entries** (`devlog_max_entries = 20` in `scripts/conventions.toml`,
> cpc rule 13b, user standard 2026-09-10; `tests/unit/test_doc_sizes.py` pins the same number).
> Past 20, one batch cuts it to the newest 10 (`devlog_rotate_to`, cpc 1.12.0, since 2026-09-29).
> Rotate with `python tools/conventions/rungate.py rotate --root . --file devlog --write` (the shim —
> calling `tools/conventions/cpc/rotate.py` directly fails under `.venv`; corrected 2026-09-16) — it moves the
> oldest entries **verbatim** into the highest-numbered archive, or starts the next one when that is
> past `archive_max_tokens`, and verifies the bytes; then update the range below by hand (cpc ticket
> T-003), and check a new archive's title (cpc 1.12.0 titles every new one "archive 001"). A day may
> be split across two files at the cut. Every archived heading is listed in
> [`docs/archive/DEVLOG-INDEX.md`](archive/DEVLOG-INDEX.md). Older entries, newest-first, unedited:
> **2026-11-20 (3) → 2026-11-27 (5)** in [`docs/archive/DEVLOG-archive-011.md`](archive/DEVLOG-archive-011.md)
> (rotated 2026-11-27: 12 entries, and 2026-11-30: 12 more) ·
> **2026-11-05 (3) → 2026-11-20 (2)** in [`docs/archive/DEVLOG-archive-010.md`](archive/DEVLOG-archive-010.md)
> (rotated 2026-11-09: 11 entries, 2026-11-12: 11 more, 2026-11-16: 11 more, 2026-11-20: 11 more, and 2026-11-23: 11 more) ·
> **2026-10-24 → 2026-11-05 (2)** in [`docs/archive/DEVLOG-archive-009.md`](archive/DEVLOG-archive-009.md)
> (rotated 2026-10-31: 11 entries, 2026-11-02: 11 more, 2026-11-05: 11 more, and 2026-11-06: 11 more) ·
> **2026-09-30 (3) → 2026-10-22** in [`docs/archive/DEVLOG-archive-008.md`](archive/DEVLOG-archive-008.md)
> (rotated 2026-10-17: 11 entries, 2026-10-21: 11 more, and 2026-10-27: 11 more) ·
> **2026-09-07 → 2026-09-30 (2)** in [`docs/archive/DEVLOG-archive-007.md`](archive/DEVLOG-archive-007.md)
> (rotated 2026-09-30, the first batch: 11 entries, and 2026-10-09: 11 more) ·
> **2026-08-12 (1) → 2026-09-04 (2)** (the first 2026-09-02 and 2026-09-04 entries are unnumbered) in [`docs/archive/DEVLOG-archive-006.md`](archive/DEVLOG-archive-006.md)
> (rotated 2026-09-04, 2026-09-10, four times on 2026-09-16, on 2026-09-17, 2026-09-18, 2026-09-20, twice on 2026-09-21, twice on 2026-09-22 and on 2026-09-29) ·
> **2026-08-08 (1) → 2026-08-11 (4)** in [`docs/archive/DEVLOG-archive-005.md`](archive/DEVLOG-archive-005.md)
> (rotated 2026-08-30) ·
> **2026-08-05 → 2026-08-07** in [`docs/archive/DEVLOG-archive-004.md`](archive/DEVLOG-archive-004.md)
> (rotated 2026-08-28) · **2026-08-02 → 2026-08-03** in
> [`docs/archive/DEVLOG-archive-003.md`](archive/DEVLOG-archive-003.md) (rotated 2026-08-26 — this
> row was missing until 2026-08-28) · **2026-07-15 → 2026-08-01** in
> [`docs/archive/DEVLOG-archive-002.md`](archive/DEVLOG-archive-002.md)
> (rotated 2026-08-15) · **2026-05-21 → 2026-07-14** in
> [`docs/archive/DEVLOG-archive-001.md`](archive/DEVLOG-archive-001.md) (rotated 2026-07-21).
>
> **The 4,000-line cap in `tests/unit/test_doc_sizes.py` stays as the backstop** (an entry cap cannot
> see an entry that is itself an ADR in disguise). When either trips, rotate — **do not raise
> the cap.** The cap exists because this log reached 8,244 lines before anyone noticed: every entry
> is individually small and correct, so unbounded growth is invisible per commit.

---

## 2026-12-04 (4) — a table's box stops at its own foot, not the page's footer rule

**What.** `ingest/table_rules.py` `_foot_holds_no_row`: when the stretch between a table's last
two rules holds text and every line of it is a single cell, the box stops at the rule above (a
group keeps at least two rules). The open foot already refuses one-cell lines under a box of three
rules or more, so the line stays out. One test, a link under the table and a footer rule below
(fails on HEAD).

PLOS prints each table's own DOI link (`….t001`) under its foot rule, and the page's footer rule,
the same width, lies further down: the two paired and the link became the table's last row
(ADR-071 cause 3). Measured as in (3), HEAD against the working tree on all 52 public PDFs: 3 pages
change. U01's Tables 1 and 3 lose the link row (row count right 78 to 80 of 86 against the XML,
cell precision 0.944 to 0.945; the hand grid of U01 p9 11 of 11 rows, was 11 of 12); U06 p14 loses
a *Continued on next page* row.

**Why.** The last fault of that kind in the XML misses (entry (3)'s Opens).

**Rejected.** Stopping at a line that is a link: a table of software or datasets wraps its links,
and the stretch rule also drops a lone note or *Continued* line. Telling the page's footer rule
apart by its running line below: the reading pass finds running lines per document, not per page.

**Opens.** A table whose real last row fills one cell, alone between its last two rules, now ends
above it. None seen on the 52.

## 2026-12-04 (3) — a table cell on two lines stays one cell

**What.** `ingest/table_rules.py` `grid()`: a line that fills fewer columns than the row above,
all filled there, folds into it when it sits in the tighter of two clearly different line gaps
(as before, `_tight_gap`) **or** its centre-to-centre distance from the line above is shorter than
the table's row pitch by more than `WRAP_MARGIN` (0.05) of a line. The row pitch is the median
distance at which a line starts a row (fills a column the line above leaves empty, or every
column). Either way it fills no column the line just above leaves empty, so a formula's exponent
does not bring the next row up. Three tests: V04's spacing and the exponent (both fail on HEAD), a
row with an empty cell at the row pitch (a guard).

Measured by running HEAD's finder and the new one on all 52 public PDFs (`public-corpus/eda/
ext_tables_run.py`), scored against the publishers' XML (`ext_tables_score.py`): tables found 97
to 98 of 102 (V07 Table 1, uncertain before), cell recall 0.907 to 0.925, precision 0.919 to
0.944, row count right on 67 of 85 to 78 of 86; no XML table got worse. Hand grids: V04 p5 rows 5
to 11 of 11, V06 p5 2 to 6 of 6, the other 13 unchanged. Of the 16 pages that change, those
outside the XML read by eye: U10 pp107, 110, 112, 113 better; U10 p111 worse (one wrapped line);
SPECTER2 p8 a different wrong split; RAG p7 now uncertain where it joined two questions.

**Why.** Nine of the 18 XML tables with wrong row counts had a cell's second line as a row: those
house styles pad rows by 1.38 to 1.73 times the wrapped gap, under the old 1.8.

**Rejected.** The smallest row-start distance as the pitch (U07 p7's two-line labels carry the
next row); edge-to-edge gaps (line heights shift them: U09's Constant row folded); dropping the
gap split when its one wide gap is under the heads (it folds U12 p4 and DeepSpeech2's heads
right). Fitted on V04 and V06; V07, U07, U08 and U10 were not looked at first.

**Opens.** An evenly set body under padded heads still folds every line with an empty cell (kept;
never seen wrong on the 52). Left: a DOI footer under two PLOS tables, row-group labels set
between rows (V03, U05, U08), U08's two tables in one wrap. In the PDF fingerprint; the
CHANGELOG's *every PDF is changed* line covers it.

## 2026-12-04 — `dompurify` 3.5.1: two high advisories in the app's answer sanitiser

**What changed.** `apps/desktop/package-lock.json` only: `dompurify` 3.4.17 → 3.5.1
(`npm update dompurify`, inside `package.json`'s `^3.4.15`; no 3.4.x carries the fix).
**Found by:** the local `npm audit --audit-level=high` before a push — two `SAFE_FOR_TEMPLATES`
bypasses (GHSA-qm7q-q8h9-jg8q, GHSA-hrxw-jjj6-2g2j) rated high.

**Why.** The app never sets `SAFE_FOR_TEMPLATES` (`Markdown.svelte` passes `FORBID_TAGS` only),
so the bypass does not reach it, but CI's audit fails at high and the sanitiser cleans every chat
answer (security S-3). Checked: `npm audit` 0; `svelte-check` 0 errors over 311 files; 477 unit
tests; a production build; `tests/unit/test_desktop_security_config.py` (9); and, in the browser
pane, 3.5.1 with the app's own options on hostile input — an `onerror` handler, a `javascript:`
link, a script, a form and a style block removed, links, a table and code kept.

**Rejected.** Pinning `package.json` to `^3.5.1`: the lockfile already holds the version CI
installs, and the earlier bump changed only the lock.

## 2026-12-04 — DOCX tables are kept, as grids in their place

**What.** `extractors.extract_docx` walks the body in order (`iter_inner_content`), paragraphs
and tables. A table that reads as a grid (two rows, two columns holding text, no cell over 500
characters: the PDF finder's limits, repeated because `ingest` imports `extractors`, a test keeps
them equal) becomes a markdown table framed `table:docx:table=N:begin/end` with a per-table
marker. A merged cell shows its text once. A table that is not a grid (a one-row strip, a box, a
page layout) gives its cells' text as paragraphs. A "Table N" paragraph just above a grid is
joined to it by one newline, as the PDF splice sets a caption, so the chunker keeps caption and
grid in one passage. `tables_marker.TABLE_BLOCK_RE` also matches `table=N` blocks. The record
reads a DOCX's tables from its text: `found` with the count or `none_found`, never missed (no
pages to name one on); other non-PDF formats stay `skipped`. Tests: the grid in its place, the
box kept as text, a table longer than a passage kept whole with its caption, the limits, the
record (all fail on HEAD).

Checked on a fresh data home: a generated DOCX indexes with `tables: found, 1` and one passage
holding caption and grid. On 125 DOCX files from other producers on this machine (counts only):
no errors, no paragraph of the old output lost, 110 unchanged, 15 gain 21 grids; 12 one-row
tables become paragraphs.

**Why.** The old reader walked paragraphs only, so every DOCX table was silently dropped: its
text never reached the passages.

**Rejected.** Splicing DOCX tables like the PDF ones: the PDF splice repairs text the extractor
flattened; a DOCX holds its tables, so the extractor reads them where they are. A frame with a
fake page number: a DOCX has no pages, and the record would report pages it does not have.

**Opens.** Every DOCX is *changed* once. A table nested in a cell gives only its text. A caption
set below its table is not joined. Grids of long cells (one here: 9 rows of ~150 characters) make
a passage over the parent size, as a PDF table does.

---

## 2026-12-03 (7) — a caption set across two columns is read whole

**What.** `ingest/figures.py`: `caption_continuations` (pure) finds the blocks that carry a
caption on into the next columns: a block that starts on the caption's first line (within half
a line), lies wholly to its right, is set in the caption's type size (the size most of its
characters use, `_block_size`), is not a caption itself, and is no taller than the caption by
more than a line. `_caption_blocks` joins them onto the caption text; the caption's rectangle
stays its own block's, so figure regions do not move. Tests: the join, four kinds of
neighbouring block that must not join, another caption beside it, three columns, and the
wiring through `_caption_blocks` (fails on HEAD).

Measured on the public papers, HEAD vs the working tree on all 53 documents: 18 captions
change (the three Nature-family papers), each only gains text; 288 are unchanged; no region,
kind or method changes; time 30.0 s vs 28.8 s. Against the publishers' XML for the 18 journal
papers (`public-corpus/eda/ext_jats_measure.py`): captions with word recall of at least 0.9 go
from 60 to 78 of 86, mean recall 0.877 to 0.965, precision unchanged (mean 0.991).

**Why.** The measurement against the XML showed the shortest captions were all cut at the
column's end: the file holds each column of a page-wide caption as its own block.

**Rejected.** Joining when the caption ends mid-sentence: a column can end on a full stop and
go on (*C Projected loss…*). Widening the caption's rectangle over both columns: it changes how
figures gather their pieces, a separate change to measure.

**Opens.** Stored captions change only through *Re-run… > Figures* or indexing again. A caption
carried on below a figure's own column (not beside it) is not joined.

---

## 2026-12-03 (6) — bold-author lists and broken-up author-year lists are read whole

**What.** `ingest/citations.py`, author-year lists:
- a bold first author opens an entry (`**Berlew EE** ,`, `**World Health Organization** .`), and
  is split off when run into a line; so do undotted initials, a particle inside a surname
  (`Gil de Paz A.`) and a Latin-1 capital (`Öztürk-Çolak A`);
- an entry may end on a number, a DOI or a link (`PMID: 32048687`), not only a stop (`_ENTRY_END`);
- a footer `17 of 20` is furniture, like a lone page number;
- entries run onto one line split where a number meets a surname and initials with a year soon
  after (`3359 Finkelman I., Brosch N., 2011`);
- entries just above the heading, and past a heading that ended the section, are the list's own
  when at least three run in a row (`OUTSIDE_RUN_MIN`), the second kind only if it carries the
  list's alphabetical order on;
- running lines go before the list is read: `reading.without_running_lines`, ADR-068's definition.
Nine tests on made-up lists; six fail on HEAD, three guard what must not be taken.

The truth file gained U04-U06 and V04-V06 from the publishers' lists at Crossref (all 406 entries
found in the PDFs) and V10's 52 from the page layout (outside the repo,
EXTERNAL-REFS-2026-12-03.md). Public set: 48 of 50 within tolerance (from 44), 2,611 of 2,616
references recovered (from 2,456); the eLife papers read 135, 101 and 58 (were 90, 55, 41), V10
52 (was 5). The owner's library, read-only: each changed list read against HEAD; lists gain whole
entries, and every entry a list lost is a running line.

**Why.** The Crossref check showed the parser well short on lists the hand count had left out.

**Rejected.** Splitting at any capital after a number (`SPIE 4841 Instrument Design`); taking any
author-shaped paragraph outside the section (an appendix's list of studies).

**Opens.** A year with a letter (`2019a`) is not read as a year. Entries run together with no bold
and no surname-initials form stay joined (V04, one entry).

---

## 2026-12-03 (5) — four splits in an author-year list

**What.** `ingest/citations.py`, the bulleted (author-year) branch of `_split_refs`:
- the text before the first bullet is kept: the reader bullets some entries and not others, and
  the list's first entries were dropped when they were not;
- a name with a spacing accent (`Koutn´ık`, `J¨urgen`: the PDF sets the accent as a character of
  its own) opens an entry (`_SPACING_ACCENTS` in `_AUTHOR_OPENING`);
- a lone page number or a page marker between two entries is not the end of the first, so the
  entry after a page break is split off, and the page number is dropped from the entry's text;
- a bullet opening on a lowercase word after an entry cut mid-sentence carries the entry on
  (`- database gdb-17. …`), unless the word opens a surname (`van`, `von`, `de` …).
Five tests on made-up lists; four fail on HEAD, the fifth guards the surname particle.

`mpnn_gilmer_2017` reads 37, which the PDF's layout gives too (an entry's first line at the
column's edge): the truth file's 44 was wrong and is corrected (outside the repo). Against the
corrected truth, public set: 42 of 43 papers within tolerance (from 41), references recovered
2,154 of 2,158 (from 2,145); `rnn_regularization_zaremba_2014` now reads its 34, and only `V07`
is left out. The owner's library, read-only: each changed list read against HEAD; every change
is an entry recovered, an entry rejoined or a page number taken out of an entry's text.

**Why.** The two papers left short of their truth after 2026-12-03 (3), both author-year; the
four faults are shapes of the markdown reader, not of a paper.

**Rejected.** Joining every lowercase bullet: a surname particle opens real entries. Treating a
running header between two entries as furniture too: its text varies by paper, and no rule
names it safely.

**Opens.** Entries the reader runs together in one paragraph (no bullet, no line between them)
are kept as one long entry; splitting them needs the year-then-capital pattern the numbered
branch does not use. `V07`'s two empty entries are an extraction fault.

---

## 2026-12-03 (4) — a references re-run that stores fewer than it replaced says so (KI-102)

**What.** `reingest._rerun_references` counts the rows it replaces before deleting them and
passes `replaced` to the extraction record (version 7). A new warning,
`references_fewer_than_before` (*47 references found, where 50 were stored before*), and the
summary issue of the same name, on the References card only when not zero (*Lost references when
re-read*). The re-run's own line adds *— N were stored before*, and a run that finds none no
longer says *previous references cleared* when there were none. No fix button: another run reads
the same text. Tests: the warning's three cases (fewer, as many, a record without the fact), an
integration run that cuts the list from the cached text and re-runs, the summary's issue-filter
check, the frontend row and `fixFor`.

Live on the scratch home: three dummy rows added to U08's stored list, *Re-run… > References*
through the scratch API: the row, the record, the summary count and the document page all named
it; a second run replaced 47 with 47 and the warning went.

**Why.** KI-102's second piece. A re-run replaces a list wholesale by design, and the parser can
read less than an earlier text gave (a doubled text layer, a list before its heading): the loss
was silent.

**Rejected.** Refusing a shorter list, or keeping the old rows beside the new: a re-run is asked
for to replace what an earlier parse got wrong, and inform-don't-block is the house rule. Keeping
the replaced rows so the user can put them back: the seam for it is `replaced`, but that is a
store of its own, for when a real case asks.

**Opens.** The rows a run replaced are not kept, so the warning cannot offer them back.

---

## 2026-12-03 (3) — a numbered list set after the next section is read

**What.** `ingest/citations.py` `_list_set_after`: when the references section holds no list (its
paragraphs are mostly unnumbered and mostly without a year), entries 1, 2, 3, ... are looked for
after the section's end, in either marker style, and taken when at least three are found and most
carry a year. Reading order can set a figure, a table and the next section (*Conclusion*) between
the heading and entry 1, so the section ended before the list began. Three tests on a made-up page:
the list is read; a list of steps after the section is not; an author-year list is kept over a
numbered list after it. The first fails on HEAD.

Found by putting the current parser beside the stored rows of the owner's library (read-only):
most documents with no stored references now read a list, and a few stored lists would get
shorter on a re-run. Each of those was traced: every revision since `ef2b545` reads the same, so
the cached text differs from what was parsed when the rows were stored, not the parser. One is
this shape (its stored entries all read again, numbered without a gap). One has a doubled text
layer (KI-102). One sets author-year entries before its heading, which no rule claims safely.
HEAD against the new module: nothing changes on the 53 of the scratch home; on the owner's
library only the document above.

**Why.** A re-run of References replaces a document's rows wholesale (`reingest.py`), so a list
the parser no longer finds is lost at the next re-run.

**Rejected.** Taking a numbered list after the section whatever the section holds: an author-year
list followed by a numbered appendix would be replaced. Requiring a year on every entry found: a
link-only entry has none (2026-12-03 (2)).

**Opens.** A re-run that would store fewer references than it replaces says nothing about it;
the record shows the new count only (KI-102).

---

## 2026-12-03 (2) — a reference entry set past its heading, or only a link, is kept

**What.** `ingest/citations.py` keeps three more shapes. A number the list skips is looked for
after the section's end, as a paragraph opening with that number, and put back after the entry
before it (`_skipped_entries`; the search for one entry is now `_entry_at`, shared with
`_entries_after`). A numbered entry that is only a link (software, a dataset) is kept, where the
year-or-DOI-or-60-characters floor dropped it; an unnumbered short line still goes. And a page
marker inside an entry is taken out of its text. Five tests on made-up lists; three fail on HEAD.

HEAD's module against the new one on every cached document: on the 53 of the scratch home U09
goes 59 to 60 (entry 57 sat behind a publisher's note) and V12 95 to 96 (entry 80 is a GitHub
link); nothing else changes (within tolerance 38 to 40 of 43 papers; references recovered 2,144
to 2,146 of 2,165). On the owner's library two lists gain entries, each read and checked as a
real reference; the marker strip changes stored text only, no count.

**Why.** The misses left after KI-101, traced paper by paper against the hand counts.

**Rejected.** Searching past the end for every number, not only skipped ones: `_entries_after`
already does that for the numbers after the last, and stops at the first gap. Keeping link-only
entries without a number: a stray URL line under the heading would read as a reference. Fixing
V07's two empty entries here: the text layer has no words for them.

**Opens.** A stored list changes on *Re-run… > References*. Two public misses stay: V07 (an
extraction fault) and two author-year lists whose count is an estimate.

---

## 2026-12-03 — a reference list set in a table, or split by another column, is read (KI-101)

**What.** `ingest/citations.py` reads two shapes it lost. A references heading the markdown
reader set inside a table cell is read back as a list: the columns from the heading's onward, row
by row, under a heading at a line start (parsing only; the stored text is unchanged). And a
numbered list whose section ends at another heading goes on: each next number is looked for as a
paragraph opening after it, and the search stops at the first number the text does not print. A
number printed twice (`16. 16.`) is one opening. Four new tests on a made-up page. Also: the
table finder's speed pass gets its `performance.md` §2 ledger row, owed since 2026-12-02 (3).

HEAD's module against the new one on every cached document: on the 53 of the scratch home only
U08 changes, 0 to 47 of its 47 (within tolerance 37 to 38 of 43 papers; references recovered
2,097 to 2,144 of 2,165). On the owner's library two documents gain the entries their list prints
after a Methods heading, each up to the highest number the text prints. Live on the scratch home:
*Re-run… > References* on U08 went from *none found* to 47, and the cross-check's warning cleared.

**Why.** KI-101, the main catch of the citations cross-check (entry (4) of 2026-12-02).

**Rejected.** Keeping the reader's table pass off a references page: the layout path that runs
has no table switch, and editing its boxes ties this to pymupdf4llm's internals. Unrolling the
table alone: U08's entries 4 to 47 sit between the other column's headings, so it would read
three. Reading every numbered line to the end: an appendix list could be read in; the numbering
stops at its first gap.

**Opens.** A stored list changes only on *Re-run… > References*; the documents the summary counts
under *Cite more references than were found* are the ones to re-run. A table holding fewer than
three entries still reads as one, the splitter's existing floor.

---

## 2026-12-02 (7) — a title that is page text is named, and two more shapes skipped

**What.** The extractor skips two more shapes it must never take as a title: PubMed Central's
*NIH/HHS Public Access* and *Author Manuscript* banners (Europe PMC's *Funders Group* with them),
and a candidate that is only a link or a DOI. A new warning and summary issue,
`title_is_boilerplate`, names a stored machine title that fails the extractor's own test
(`is_boilerplate_title`, so the list is defined once): *The title "Disclaimer" is page text, not
a title*. Its fix is *Re-run… > Metadata*. It holds back the first-page warning, so one fault is
named once; a typed title is not checked. Frontend: a Metadata-card row under *Title*, shown only
when not zero. Four new tests and two extended.

HEAD's extractor against the new one, on every cached document: the 53 of the scratch home are
unchanged; on the owner's library four titles change, each from a banner or a DOI link to the
real title, and the warning names the two stored titles that are page text.

**Why.** Indexing fills a blank title and never replaces one, so a title an older extractor
stored stays; and today's extractor would have read the banner on three manuscripts and the link
on one if they were re-run or added now.

**Rejected.** A second list for the warning: two lists drift. Re-reading every stored title at
indexing: it would overwrite catalogue values (ADR-049's order). Matching "Public Access" anywhere
in a candidate: a real title can hold the phrase; the banner is the whole line.

**Opens.** One scanned thesis's text layer prints every word twice, so its title reads doubled:
a reading fault, not boilerplate, logged here at its first sighting.

---

## 2026-12-02 (6) — a document's title checked against its first page

**What.** The third cross-check. The record keeps the head of the first page as letters and
digits only, at most 1,000 (`metadata.opening`, record version 6). The warning and summary issue
`title_not_on_first_page` fire when under half the title's letters are found there, in order,
in runs of four or more: *The title is not on the first page*. Like the year, it reads the title
as it stands, but only the machine's (`Document.title`, which a catalogue import writes): a title
the user typed is not checked. Frontend: a Metadata-card row under *Title*, shown only when not
zero; the fix is the metadata editor. Five new tests.

On the 52 public papers it flags none of the 50 stored titles, 2,571 of 2,600 pairings of a page
with another paper's title, and one of the 28 manifest titles given as a catalogue would: GPipe's
v1 title, on a later version of the paper. On the owner's library it names one document, whose
extracted title came from past its first page; the titles typed there would pass.

**Why.** A wrong title is the first thing a reader of the Library sees, and the record said only
whether one was present. Extracted titles come from the first page, so the check mostly guards
imported titles and titles read too far in.

**Rejected.** Words in any order: a page that cites a paper carries most of its title's words
(0.8 and over for 12 of 2,600 pairings). The longest single run: one misread letter in a scan
halves it. Storing the outcome: four writers change `Document.title` after indexing. Checking
the user's own title: correcting a scan's misread title is what the editor is for, and the page
would disagree with every correction.

**Opens.** Boilerplate taken as a title (*Published in final edited form as:*) is on the first
page, so this cannot see it; a list of such lines would.

---

## 2026-12-02 (5) — a document's year checked against its newest references

**What.** The second cross-check. The references pass stores the two newest entry years
(`newest_years`, record version 5). The warning and summary issue `year_before_references` fire
when the second-newest is more than a year after the document's year: *Year 2021, but two of its
references are from 2024 or later*. Unlike every other warning it reads the document's year as
it stands (`as_dict` takes it; `current_record` and `latest_records` read the override), so a
correction in the metadata editor clears it with no re-run. The index run's row now reads its
record through `current_record` for the same reason. Frontend: a Metadata-card row under *Year*,
shown only when not zero; the fix is the metadata editor. Six new tests, including the real
references pass.

On the 52 public papers (scratch data home, the real pass), it names one: V03, stored 2021,
published 2026, three entries after 2022. Checked live: the row opens V03, its page offers *Edit
metadata*, and saving 2026 there cleared the warning on the page and in the API. Stored years too
early but invisible to it: U04, U06, V09 (2025 for 2026, one 2026 entry each) and U05 (2024,
newest entries 2024).

**Why.** KI-26's class: a wrong year read from the first page. The record said a year was present
or missing, never whether the document's own list contradicted it.

**Rejected.** One later entry: GPipe (2018) cites one 2019 work, U07 (2026) has a 2030 entry,
most likely a report title. No slack: U04, U06 and V09 would need only one 2026 entry each,
which is what citing work in press looks like. Storing the comparison in the record: it would
outlive the user's correction. Storing every entry year: a few hundred integers per record, five
records per document; two years answer the question.

**Opens.** A missing year could be bounded from below by the newest references (V01, V02, V11
have none): a hint, not a contradiction, so not a warning. Next cross-check: the title against
the first page's text.

---

## 2026-12-02 (4) — the body's citations checked against the reference list

**What.** The first cross-check, two readings of one text that must agree.
`citations.cited_up_to` reads the highest reference number the body cites in brackets. It reads
the text before the list (all of it when no list is found), outside table rows, and skips a
bracket right after a digit or another bracket (an interval, an exponent). It keeps the number
only when the cited numbers fill half of 1..N (`CITED_SHARE`). `ExtractionResult.numbered` says
most entries open with their number. Record version 4 stores both. The new warning and summary
issue `references_short_of_cited` fires when a numbered or empty list holds fewer entries than
the body cites, and stands in for *No reference list found*, *heading only* and *few* when it
fires. Frontend: the label, a summary row shown only when not zero, the wire types. Ten new tests.

On the 52 public papers through the real pass (scratch data home), two documents are named,
both real. U08 cites up to [47] and its list was never found (KI-101; hand count 47). U09 cites
up to [60] and 59 of its 60 entries were parsed. No false flag. Missed: V07 (74 of 76) and V12
(95 of 96), whose last entries the body never cites in brackets. Checked live: the summary row
opens exactly those two, and U08's page says *The text cites references up to [47], but none
were found* where it said *No reference list found*.

**Why.** The extraction record said what each pass found, never whether another reading of the
same text disagreed. KI-101 was found by counting by hand.

**Rejected.** The highest bracketed number alone, without the share: Aaronson's stray [100],
Kaplan's [95]. The share alone: U08's and U09's confidence intervals (`92 [86-98]`) and U10's
footnotes [38]-[40] beside an author-year list, hence the table-row skip, the digit lookbehinds
and the numbered-list condition. A page count from the file against the text's pages:
`page_count` is itself the text's. Figure captions against figures: the figure pass already
records a caption with no image (`caption_only`).

**Opens.** Author-year papers have no count to compare (about half the corpus). Superscript
citations are not read. Next cross-checks: the document's year against its newest references
(KI-26's wrong years), and the title against the first page's text. During the live check the
dev engine first started on the real library (the env file's backslashes were not read); it
made read-only requests and `library.db` was not modified (last written 2026-11-28).

---

## 2026-12-02 (3) — the table finder reads a page's drawings once

**What.** `ingest/table_rules.py`: a page's words and drawings are read from the PDF once and
shared (`_Page`, `_Ink`). Before, the gate, the boxes, the captions and each box's chart check read
them again. A page with fewer than two horizontal rules returns no boxes before its words are
grouped. `_is_chart` counts a chart's strokes with plain comparisons, written out from MuPDF's
point-in-rectangle rule (top and left edges in, single precision), instead of one PyMuPDF call
per stroke. Two tests pin that rule to PyMuPDF's own.
Over the 52 public papers (1,057 pages, dev venv, best of three), the same result on every page,
gated and ungated. The pass went from 18.4 s to 8.6 s in all: median 0.18 to 0.11 s a paper,
slowest 4.7 to 1.3 s (`relational_rnn_santoro_2018`).

**Why.** Entry (2) below: the papers full of plots were slow because the same drawings were read
once per candidate box, on pages that set no caption too.

**Rejected.** Reading rules before words on gated pages only: the shared read covers that page and
every other. Rounding each stroke's start to single precision: MuPDF's starts already are (0 of
325,564 coordinates differ on the three slowest papers), so only the box is rounded.

**Opens.** The finder's bytecode is in the PDF fingerprint, so every PDF is read again on the next
index. `6f75916` already changed it since the last release, so 0.9.0 pays that re-read once either
way. What remains on a plot-heavy page is `get_drawings` itself and the loop over its strokes.

---

## 2026-12-02 (2) — ADR-071's table splice on the installed build

**What.** Re-froze the engine from `6f75916` on torch 2.14.1+cpu (RELEASE.md §3; the dev venv
back on `cu130` after) and indexed the 52 public-corpus papers (1,057 pages) into a new data home,
`C:\Projects\pv-071-cost`, through the frozen engine's API. No installer was bundled; nothing is
a release artifact. 52 of 52 indexed, 0 errors, 1,958 s. The table splice: median 0.28 s a paper,
0.07-4.7 s, about 1.2 % of the run. `docs/performance.md` § Ingest and ADR-071 record it.

**Why.** ADR-071's open item: the splice's cost had only been measured in the dev venv, and the
installed one (0.16-0.56 s) was pdfplumber's, on three short papers.

**Rejected.** The three RG-012 papers again: too short to say anything about a long paper. The
115-page U10 is among the 52.

**Opens.** The slow papers are papers full of plots (4.7 s for `relational_rnn_santoro_2018`, 2
pages read): the continuation check builds every candidate box on pages that set no caption, and
`_is_chart` reads the page's drawings once per box. A cheaper order is possible (rules first, the
drawings once per page). Seen once: the engine's process ended with a segmentation fault when the
script stopped it after the run; not reproduced idle twice nor after indexing one more document.

---

## 2026-12-02 — a table caption set on several lines owns the table under it

**What.** `ingest/table_rules.py`: a table caption now carries every line it runs on. The next
line joins when it sits within `CAPTION_LEADING` (0.6 of a line's height) of the one before,
shares the caption's columns, is not itself a caption, and no rule is drawn between the two. A
table below is measured from the caption's last line above it; a table above, from its first
line, as before. Ties are made nearest-first across the page, not in reading order. Three
tests in `tests/unit/ingest/test_table_rules.py`.

**Why.** On the eval pages where a table caption owned no table, 11 of 19 had the table found:
the caption ran 3 to 6 lines above it, and the gap was measured from its first line
(public-corpus `eda/FINDINGS.md`). The record then reported those tables as missed. Public
corpus, before and after: lonely captions on the 19 eval pages 15 -> 5. The 5 left are known:
a caption set beside its table (NMT p7), two sentences at a line start (DPR p12, SBERT p7), a
table of prose and one of photographs. Over the 188 pages read in the 52 papers: 12 captions
newly tied (10 eval, 2 unseen, each checked on the page), none newly lonely, and the tables
found unchanged on every page.

**Rejected.** Extending a caption by line spacing alone: it ran into a table's own rows (U08
p9, 28 lines), and a sentence ending in *Table 1.* ran on through the next paragraph and took
the box of the real caption under the table (V01 p3). The rule stop and the nearest-first ties
are what fixed those two. The pymupdf block number as the caption's extent: blocks join a
caption to the text around it on some pages; not tried.

**Opens.** A caption beside its table (NMT p7) is still not tied. The module is in the PDF
fingerprint, so the next indexing re-reads every PDF's tables (already true for the other
unreleased ADR-071 changes).

---

## 2026-12-01 (3) — mypy no longer re-checks torch and transformers on every run

**What.** `pyproject.toml` `[tool.mypy]`: a new override sets `follow_imports = "skip"` for
`torch.*` and `transformers.*`. Their names reach our code as `Any`; our own modules stay strict.
`.claude/CONTEXT.md` rule 8 says so.

**Why.** The commit hook felt slow again. Timed per hook: mypy took ~28 s on every run, back to
back included, against ~5 s for bandit and ~2 s for detect-secrets. mypy's verbose log showed
all of our modules served from cache, while about 3,400 modules in the virtual environment were
re-checked each time: a 2,062-module import cycle in transformers and a 1,280-module one in
torch, both marked stale through four `torch.distributed.fsdp` modules that never come out fresh.
With the skip, warm runs take 1.6-3 s (the hook 3 s) and report no issues on the same 191
files. CI reads the same config, so its mypy step gets faster too.

**Rejected.** Finding and working around the exact trigger inside mypy 2.1: the skip removes
the cost whatever the cause. Excluding the packages from type information entirely: a skip
keeps the import resolving; our code uses torch in one place (`nn.Sigmoid()` passed as a keyword
in `pipeline.py`), so typing it as `Any` loses nothing we check.

**Opens.** A future module that leans on torch or transformers types gets `Any` from them; if
that matters there, a typed wrapper is the place for it. bandit still scans all of `src/` on a
docs-only commit (no `files:` filter), ~5 s.

## 2026-12-01 (2) — A table with no rule at its foot is read (ADR-071)

**What.** `ingest/table_rules.py`: when a table's last rule is not its foot, `_open_foot`
carries the box down over the rows below. The last two rules must hold at most three lines (the
heads, or a short group under a separator rule). The rows that join are the lines inside the
box's width at the table's own line spacing. They stop at a wider gap, a caption or the page's
end. Below a box of three rules or more, a row needs two cells or more, so a note under a closed
table is not taken in. Rows that run straight into running text with no gap leave the box as it
was: a passage set in columns is not a table. Four unit tests, one per condition; each fails with
its condition removed.

**Why.** New table truth for the 19 eval pages where a table caption owned no table
(`truth/eval_tables.py` in the public corpus, outside the repo; read after the finder ran, so
not blind). 27 tables. Four of the six missed had a rule above and one under the heads and
nothing at the foot (MPNN p6, p12, p8, p13); one more, U10 p113, is in the unseen set. Eval pages:
pieces 21 to 25 of 27, pages 15 to 17 of 19. Unseen papers: pages 77 to 78 of 80, pieces 127 to
128 of 130, still 0 tables on pages with none. Of the 1,057 pages in the 52 papers, 5 change,
all of them these tables. The rule was written on the MPNN pages, so only U10 p113 is held out.

**Rejected.** Extending only a box of exactly two rules: MPNN p8's Table 4 has a separator rule
and two more rows under it. Taking rows until running text whatever came before: DPR p13's table
of passages came out as a three-row fragment; with the no-gap test it is an honest miss.

**Opens.** Left on the eval pages: a table of prose (DPR p13), a table of photographs (Relation
Networks p14). Eleven captions set in three to six lines above their table still own nothing in
the extraction record, because ownership is measured from a caption's first line. The module is
hashed into the PDF fingerprint, so every PDF re-reads its tables on the next indexing.
