<!-- status: archived · updated: 2026-12-07 · class: append-only -->

# DEVLOG — archive 011 (2026-11-20 (3) → 2026-12-04 (6))

Rotated DEVLOG entries — moved here from `docs/DEVLOG.md` once it held more than 20, **verbatim** per cpc ADR-023 rule 13b and cpc ADR-053. Newest entry on top. Append-only; never edited.

## 2026-12-04 (6) — `pin-project-lite` 0.2.19: CI's Rust audit was red on a yanked crate

**What.** `apps/desktop/src-tauri/Cargo.lock`: `pin-project-lite` 0.2.17 → 0.2.19
(`cargo update -p pin-project-lite`, nothing else moved). `scripts.cargo_audit_gate` passes again.

**Why.** 0.2.17 was yanked from the registry; the gate fails on a yanked crate with no fixed
release named, so the Rust job went red on every push since 2026-12-03 while the other three jobs
passed. Nobody saw it, because the push is made from the terminal and nothing reports CI back.

**Rejected.** A reviewed ignore: the fix is a patch release, and an ignore for a yanked crate
would hide the next yank too.

**Opens.** CI's colour is read by nobody after a push; a red job can sit for days.

## 2026-12-04 (5) — a ruled group label stays in its table; a number under a number is a row

**What.** `ingest/table_rules.py`, two guards on (3) and (4). `_foot_holds_no_row` now also asks
that the space from the last held line down to the foot rule be wider than the median stretch
between the table's other rules: a one-cell group label alone between two close rules fills its
stretch and stays; a link with the page footer rule far below does not. `grid()` no longer folds a
line into the row above when a column holds a number under a number (`_number_under_number`): two
values set one above the other are two rows, however tight the pitch. Two tests, one per guard
(both fail on HEAD).

Measured as in (3) on the 52 public PDFs: the scored figures are unchanged (98 of 102 tables,
cells recall 0.925, precision 0.945, row count right 80 of 86); two eval-set pages improve, the
LLM-judge paper p29 and SPECTER2 p4, where merged rows split again.

**Why.** A read-only run of the finder over more PDFs than the 52 found both faults in (3) and
(4): a table lost whole behind a ruled label, and a head row folded into the first data row.

**Rejected.** The widest other stretch instead of the median: one tall stretch hides every short
foot. A rule drawn between the two lines as the fold guard: some journals rule between head lines,
and the 52 lost ten right rows to it.

**Opens.** A one-cell last row that sits as far from its foot as a link would still be dropped;
none seen.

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

## 2026-12-01 — One definition of a table caption

**What.** `ingest/regions.py` no longer keeps its own table-caption pattern: a page names a table
when `table_rules.page_names_a_table` says so, the test indexing already uses. The read-only
extraction report (`extraction_report.py`) now finds tables with `tables.find_tables`, exactly as
indexing does (caption gate and continuation pages), instead of searching only the page
classifier's candidate pages. A figure found on a page of kind *table* now keeps the kind
*figure* (`figures.detect_figure_regions`). Two tests: a page captioned in capitals or with a bar
is a table candidate, and a figure on a page holding a table is still a figure.

**Why.** An EDA pass over the 52 public papers' caption lines, outside the repo. 341 lines open
like a table label; 199 were read by hand. Neither pattern accepts any of the 52 sentences
read. The old pattern wants `Table`, an Arabic number, then `.` or `:`, so it accepts 63% of the
table captions; the finder's accepts 98%. The missing 2% is an artifact of how the collector
splits lines; the finder itself reads those captions. The old pattern named 27 of the 80
hand-truth table pages and the finder's test 72. So the extraction report searched only about a
third of the pages indexing reads. And 23 of 306 figures (7.5%) showed the kind *table* in the
Figures view, only because their page also held a table caption. After the change: the same 306
figures, none of kind *table*.

**Rejected.** Widening the old pattern instead: two definitions would drift again. Making the
figure label patterns (`figures._LABEL_RE`, `reading._CAPTION_LABEL`) strict: the first only
reads the number off a caption already chosen, the second keeps caption lines at a page edge;
neither can turn a sentence into a caption.

**Opens.** The finder pattern's lead rests on about 12 papers in six print styles; a seventh
style would be missed by both. The Marker scripts (`scripts/extract_tables_marker.py`,
`scripts/eval_marker_tables.py`) use the classifier's candidate pages and so get the wider set.
Stored figures keep their old kind until *Figure images* is re-run.

## 2026-11-30 (4) — A table carried onto the next page is read (ADR-071)

**What.** `ingest/table_rules.py`: a page that sets no table caption is now read when its first
table carries on one from the page before. Three conditions: the table opens the page, with at
most a running head and a *Continued* line above it (`CONTINUED_LINES_ABOVE`, each shorter than a
line of running text); and the page before draws two rules or more with the same left and right
edges. Header rules count there even when the table's foot runs off that page.
`find_on_page` takes `previous=`, which `tables.py` passes. Four unit tests, one per condition.

**Why.** The EDA's audit against the hand truth found 8 of the finder's 9 missed table pages were
continuations with no caption, so the caption gate never opened them. On the 24 unseen public
papers, pages with a table found go from 71 to 77 of 80 and pieces from 121 to 127 of 130. Pages
found with no table stay at 0. Across all 1,057 pages of the 52 public papers, the rule opens 6
pages, all of them continuations. The rule was written on those same pages, so this is a check on
the pages it was built from, not a held-out score. Cost: roughly 10-20 ms more per page, since a
page with no caption now has its rules read. Markdown conversion takes about 800 ms per page.

**Rejected.** Opening every page (no gate): it reads running heads and other ruled furniture for
no gain. Requiring the page before's table to end at the page foot: a public notation table rules
off its last group about 220 pt above the foot and carries on over the page.

**Opens.** Two of the three misses left: a new table with no caption under a section heading,
and a continuation whose foot rule is missing (the table runs off the page). Both need a
different signal. The module is hashed into the PDF fingerprint, so every PDF re-reads its tables
on the next indexing.

## 2026-11-30 (3) — An entry broken across a page stays one reference

**What.** `ingest/citations.py`: in a bulleted list, an indented bullet joins the entry before it
when that entry stops mid-sentence. "Mid-sentence" means it ends on a lowercase letter, a comma,
a colon, a semicolon, a dash or `&`. The markdown reader nests the rest of an entry broken by a
page that way. One unit test.

**Why.** The change before this one (2026-11-30 (2)) started accepting indented bullets as entry
starts. Run read-only over the owner's library, it cut two such continuations off as entries of
their own in one document. With the join, no document in that library parses fewer references
than before (2026-11-30 (2)), and the public measure is unchanged: 37 of 43 papers, 96.9%.

**Rejected.** Joining every indented bullet: some lists indent every entry.

**Opens.** A short biography printed after a reference list is still read as one more entry.

## 2026-11-30 (2) — Reference lists split by their own numbering

**What.** `ingest/citations.py` splits a reference section into entries more faithfully. In a
numbered list, a gap in the numbering (entry 3 followed by entry 6) is filled by finding entries 4
and 5, in order, inside entry 3's text, where the reader ran two columns together; after the last
line-start entry the numbering is followed for as long as it is found; a number the list never
prints is not invented. Indented and bold numbers (`   - [25]`, `**49.**`) open entries, and a
line the reader bulleted without a number joins the entry before it. In a bulleted list, a
paragraph after a break that opens like an author list (`Cho, Kyunghyun,`) starts an entry when the
text before it ends as an entry does. A paper with no references heading (a letters journal's
style) is read from its longest run `[1]`, `[2]`, `[3]`... at line starts. Nine unit tests, one per
rule, on made-up lists.

**Why.** The public-corpus EDA (52 public papers, outside the repo) found references the weakest
extraction pass. Measured against hand counts read from each PDF's text layer (exact for 28
numbered lists, an estimate within 2 for 15 author-year lists): 25 of 42 papers right and 89.5% of
references recovered before; 37 of 43 and 96.9% after. No paper got worse; the papers without a
hand count are unchanged except the headless one (0 to 95 of 96).

**Rejected.** A minimum entry length or a tuned gap size to decide a split: the list's own
numbering decides, so nothing is tuned to this corpus. Splitting every paragraph of a bulleted
list: a page break inside an entry would cut it in two.

**Opens.** Still short: one paper whose references page the markdown reader turned into a table
(the heading sits in a table cell: an extraction fault, not this module's); entries the markdown
lost (1-2 in three papers); a second reference list in an appendix is not read. eLife-style lists
have no hand count yet. Existing libraries get the new split on *Re-run references*.

## 2026-11-30 — Tables read between their rules, built for review (ADR-071)

**What.** `ingest/table_rules.py` finds a table as the stretch between horizontal rules; `tables.py`
splices each page's tables on that page after its caption, and reports tables left out as
uncertain and captions owning no table. Record version 3 adds `uncertain_pages`,
`captions_without_table` and the warning `tables_uncertain`. The finder matches the scratch
version 5 on all 920 pages it was measured on. On the 18 public papers, boxes on a real table: 14
for the old pass, 90 now; on the two unseen sets, body cells 254 of 254 and 120 of 137, fitted.

**Why.** The old pass needed ruled lines both ways, which papers mostly do not draw.

**Rejected.** pdfplumber's text strategy; running both passes; one-page PDF fixtures (fonts put
four over the 500 KB limit); a warning per caption owning no table (it shows the false ones left).

**Opens.** The ADR's points await acceptance. The eval sets before and after, the cost on the
installed build, and the owner's check of the truth are not done. Every PDF is re-read once.

---

## 2026-11-29 — More figures keep their caption and their image

**What.** 0.9.0 session 5, the fault "a figure with no caption". `regions.FIGURE_CAPTION_RE` takes
the styles journals print (a label alone on its line, a lettered number, a bar after the number, a
supplementary or extended-data prefix, a wide space before the title). `figures.join_under_captions`
(ADR-070) joins a captioned page's images and drawings into one figure per caption. On the 18 public
papers, before both changes to after: figures 133 to 129, without a caption 29 to 0, caption only 36
to 12. No table-candidate page moved over every PDF measured. Of the 89 crops the join changed, none
holds two figures or running text; at least 14 cut labels or an edge.

**Why.** A caption form the pattern missed, and one figure stored as several pieces, were the two
largest causes.

**Rejected.** Matching any line that opens with a figure label (a sentence would become a caption);
widening `figure_label` (a supplementary number would collide with the main one); a distance limit
between pieces (a constant tuned to the pages looked at); giving each caption the nearest piece on
either side (a caption took the next figure's image).

**Opens.** Labels drawn as text fall outside a crop. A page mixing captions under and over serves one
layout. A joined figure loses its stored description: the extraction record now counts the dropped
ones (`figures_descriptions_dropped`) on the indexing row, the document page and the summary, since
indexing runs the pass and shows no result line. Detection over the same PDFs took about a fifth
longer, one timing each way.

---

## 2026-11-28 (2) — Passages read as the page shows them; the reranker reads the header

**What.** 0.9.0 session 4, the four faults in passage text (ADR-068, `ingest/reading.py`): a
line-end hyphen the page draws is kept where the document spells the compound with one; a page
repeating the page before is read again from its text layer (KI-57); figure text and running
headers and footers leave the passages for a `.reading.json` sidecar beside the cache. The
extraction record counts them (`record_version` 2; a *Text* line on the document page). On the 18
public papers: picture-text blocks 92 to 0, running-line hits at page edges 78 to 0, joined
compounds 349 to 270 (an upper bound). ADR-069: the cross-encoder scores a passage with its
document's recorded running lines in front; passage text and both retrieval arms unchanged.

**Why.** Words in a passage that the page does not have there, or missing words it does. ADR-069
because the after eval of ADR-068 lost recall at the rerank only, on questions by author: the
header was often the only place a passage named who wrote it.

**Measured** (private eval set, 5 runs per arm, local answer model; per-case figures in the local
session-4 review). Retrieval is deterministic there. ADR-068 alone lowered recall@10 and rank; with
ADR-069 the by-name cases return, others move both ways, and recall ends a little above ADR-068
alone, below the start. **Not a measured win**; kept by the owner for questions by name.

**Rejected.** Putting the running lines back into the passages (undoes ADR-068's point). Prefixing
title and authors from metadata (unmeasured, inherits wrong metadata; later). Filtering which lines
the reranker reads (a filter chosen on a set this small would fit the set).

**Checked.** Preview over a fresh 115-PDF data home: the *Text* line, dark and light. Unit tests for
both ADRs; mypy, ruff, svelte-check, npm test.

**Opens.** Every PDF re-reads once on upgrade (CHANGELOG *Install*). Long header lines (a preprint
licence notice) take part of the reranker's window. Session 3's installed check still the owner's.

## 2026-11-28 — The installer on torch 2.14.1, and what indexing costs in it

**What.** Re-froze the sidecar on torch 2.14.1+cpu (about 9 min, 18,198 files, 2.5 GB) and rebuilt
the installer (`Provenote_0.8.0_x64-setup.exe`, 1,647,005,591 bytes, +3.9 MB on the shipped 0.8.0).
The frozen engine, on its own over a new data home: health in 8 s, three public papers indexed in
39 s, every record complete, 325 chunks embedded. The passes cost 0.2-0.7 s per paper there;
`docs/performance.md` § Ingest and the spec's *As built* record it.

**Why.** 0.9.0 session 3's last item: the cost on the installed build, after the torch upgrade
left the frozen build untested.

**Rejected.** Overwriting the shipped 0.8.0 installer unkept: the version still reads 0.8.0, so the
build writes over it; the shipped `.exe` and `.msi` are copied to `C:\Projects\provenote-0.8.0-shipped`
first (RELEASE.md §8 keeps the tagged artifact).

**Opens.** No cited answer was asked of the frozen engine (a paid call); the RG-012 gate at the
release asks three. This artifact is not a release one: 0.9.0 rebuilds from its release commit.

## 2026-11-27 (8) — torch 2.14.1, and setuptools with it

**What.** Both torch extras now ask for `torch>=2.14.1` (was `>=2.12`), and the lock moved torch
2.12.0 → 2.14.1 (`+cpu`, `+cu130` and the PyPI wheel), with setuptools 81.0.0 → 84.2.1, triton
3.8.0 and the CUDA 13 runtime packages. The two setuptools ignores in `pip-audit-ignore.toml` are
deleted: the gate reported them stale.

**Why.** CI's pip-audit failed on torch 2.12.0 (PYSEC-2025-194 / CVE-2025-3000, memory corruption
in `torch.jit.script`); the owner chose the upgrade over a reviewed ignore. 2.14.1, not 2.13.0:
torch 2.14 lifts its `setuptools<82` cap, which was the only reason the two setuptools advisories
were ignored. Not 2.15.0: there is no `cu130` wheel of it yet, and both extras should run one
version.

**Rejected.** A reviewed ignore for the jit advisory (drafted, not needed). 2.15.0 on CPU only.

**Opens.** The installer must be rebuilt on the new torch before 0.9.0 (the frozen build and its
size are untested on 2.14.1). Embedding numbers may shift slightly with a new torch; no eval was
re-run.

## 2026-11-27 (7) — What indexing found, in three places

**What.** The owner approved `docs/wireframes/extraction-record.md` as drawn, and its three screens
are built. The indexing window's finished row adds the record's line after the passage count and
its first warning, tinted with an icon (`FileOutcome.warning`, `RunSink.found`). The document page
has a *What indexing found* block under the header: warnings with their fix (*Re-run…* with the part
ticked, or *Edit metadata*), then a line per pass; *Not looked for yet* and a stale record each say
so. The Library summary splits references, figures and tables by state, each count opening its
documents (six new issues). Vite's proxy target can now come from `DOC_API_TARGET`.

**Why.** 0.9.0 session 3: the record is only worth writing if a person sees it where they look.

**Rejected.** All warnings on the queue row (the drawing chose one). *Edit details* (the control is
*Edit metadata* everywhere else).

**Opens.** The installed-build cost for `docs/performance.md`, and the security step.

## 2026-11-27 (6) — Indexing reads figures, references and tables, and records what it found

**What.** PDFs get their tables spliced at extraction (`cache.load_or_extract`), before chunking, so
the table rows reach the passages; the PDF fingerprint now covers `tables.py`, `regions.py` and
pdfplumber. After the loop, `_read_whole_documents` runs *Re-run…*'s own figure and reference
functions on what the run produced, and `ingest/record.py` writes an `ExtractionRecord` per
document: a state per pass, the counts, the parser's notes, and seven warnings defined once.
`reingest.rerun` writes one too. `GET /api/library/documents/{id}/extraction-record` serves the
newest. Spec `docs/specs/ingestion-record.md`; wireframe `docs/wireframes/extraction-record.md`.

**Why.** 0.9.0 session 3: 19 of the 27 documents with no references had simply never been parsed.

**Rejected.** Splicing tables after chunking (the chunks would lag the cache by a run). A row that
says `not_run` for a pass the run skipped (every reader would have to look back; each row carries
the pass forward instead).

**Opens.** Every PDF reads as changed on the upgrade. The screens wait for the owner's markup. The
first real run raised in the figures count (expired rows), now guarded by a test.

## 2026-11-27 (5) — The Library summary waits for the engine

**What.** `screens/library/Summary.svelte` counts only once `shell.status` is `ready`, and again
each time it turns ready. Until then it reads *Counting once the engine has started…* and
*Count again* is disabled. Driven in the Vite preview: with the status set to `connecting`, no
request went out; with `ready`, one went out and the counts showed.

**Why.** The owner's walk (2026-11-27): a summary open at launch asked before the engine answered,
failed once and then waited for *Count again*.

**Rejected.** A retry loop in the component: the readiness gate already knows when the engine is
up, and every other list waits on it.

**Opens.** No `node:test`: the change is one condition in a component, so the preview is the check.
**Correction to (4):** references are not minor. 27 documents have none stored: 19 because the pass
never ran on them, 8 because the parser misses the list (the review's fault 10, corrected).

## 2026-11-27 (4) — A read-only extraction report, and what it found

**What.** `src/doc_assistant/ingest/extraction_report.py` runs the fast track's passes on one
document without writing anything (a fresh cache is read, a stale one extracted in memory) and
flags faults derived from the document itself: running headers and footers, a page repeating the
one before (KI-57), a title that is a running line (KI-54), an author line read as prose (KI-89),
line-end hyphen splits, pages naming a table none is extracted from, two-column pages. It times
each pass. `scripts/extraction_report.py` runs it over the library (opened read-only) and any
folder, writing JSON lines and a per-set summary. 8 tests in `tests/unit/test_extraction_report.py`
pin each flag and its near miss. The ranked list is local-only (it names the owner's documents).

**Why.** 0.9.0 session 2: diagnose before fixing, so sessions 4–5 fix the faults that are most
common and the spike is judged on the ones the fast track cannot fix.

**Rejected.** Reading the stored chunks: they hold text from a stale extractor, so the counts would
not say what a re-read gives. A fixed header list or page-count threshold: the flags are shares of
the document's own pages (robustness contract).

**Opens.** The leaders are chart text spliced into passages, figures without a caption and tables
drawn as text; references are minor. The KI-54 flag fires on correct titles printed as the running
header, so it needs the first-page heading left out. The report is the seam for session 3's record.

## 2026-11-27 (3) — S-15: CI installs a named uv, and its token reads only

**What.** `.github/workflows/ci.yml` gains a top-level `permissions: contents: read`, and
`setup-uv` installs `version: "0.11.14"` (the dev machine's) instead of `"latest"`. Two tests in
`tests/unit/test_ci_actions_pinned.py` fail on a `setup-uv` step without an exact version and on a
workflow without read-only permissions; both fail on the previous file. `docs/security.md` closes
S17 (open findings 5 → 4), ROADMAP row 60 names the periodic full check as next.

**Why.** The plan's one security step per session; S-15 was the placed step left after S-16.

**Rejected.** Per-job `permissions:`: no job writes anything, so one top-level line says it once.
A version range for uv: a range is still a new uv on the day.

**Opens.** The first CI run on this file is the proof that the GHA build cache still writes under
`contents: read` (it uses the runtime token, not `GITHUB_TOKEN`; not seen yet). Raising uv is a
hand edit, since Dependabot bumps the action, not its `version:` input.

## 2026-11-27 (2) — The walk's four small fixes: a failed check, Ollama's state, every cited passage, dark highlights

**What.** Session 1 of `PLAN_2026-11-27_release-0.9.0-ingestion.md`, desktop only:
- **KI-100.** A *Check now* that never reaches the engine shows `unreachableStatus()`
  (`lib/settings/updates.ts`), *Couldn't check for updates*, not the last green verdict.
- **Ollama's state (walk items 11, 12).** `engineDown()` (`lib/settings/setup.ts`) reads the last
  probe; the status bar says *Ollama is not answering*, with *Check now*. A window focus probes
  again, at most once per 30 s (`recheckDue`); Settings' card follows `shell.setup`.
- **Every cited passage (item 25).** `passagesFor()` (`lib/chat/claims.ts`) resolves all of a
  claim's sources in its order; the panel stacks one card each under *Sources [1] [6]*.
- **Dark highlights (item 6).** A new `--mark-bg` token: the weak claim and the passage mark use it,
  `--warn-bg` stays the notes' fill. Dark `#54421a`: 1.83:1 off `--bg` (was 1.20), text 7.7:1;
  light unchanged. `src/theme-contrast.test.ts` pins both ratios from `app.css` (`lib/core/contrast.ts`).

**Why.** The owner's 0.8.0 walk; the plan's session 1. Each has a test that fails without it
(471 desktop tests, 7 new); svelte-check clean.

**Driven** in the Vite preview over the dev engine (not `tauri dev`: its frozen sidecar is stale),
the page's `fetch` faking the failures; all four seen, both themes. **Not driven:** the passage mark
in its surrounding text (only a live answer's source has a chunk key).

**Measured.** One probe takes 2.6 s here (three runs: 2,623, 2,649, 2,635 ms), waiting on the
compatible servers nobody runs; so no timer, as the plan said: focus and the button only.

**Rejected.** Changing `--warn-bg`: twenty notes use it, where faint is right. A 3:1 bar for the
dark fill: text on it would fall under 4.5:1.

**Opens.** The lilac *cited* fill is 1.24:1 in dark too; the walk did not name it. Walk item 11's model panel (Scribe's
Settings first) stays for the Settings pass.

## 2026-11-27 — 0.8.0 published; the front docs say so

**What.** The README's *Status*, `docs/OVERVIEW.md` §5 and the ROADMAP's *Where the product
stands* and *Releases* move to v0.8.0, published 2026-11-27 (tag on `979ce4b`, installer built
2026-11-26 12:31 from `ed3316b`, its SHA-256 on the release page). Their *Next* lines carry the
user's order from the release walk: extraction first (an in-depth mode, and an assisted one where
the user corrects what extraction got wrong), then the shape of answers, then concept curation.

**Why.** RELEASE.md's after-release steps; OVERVIEW §5 still named 0.7.1 as the latest release.
The README counts the tag's suites: 3,741 Python tests collected, 459 desktop tests passing.

**Rejected.** Listing the walk's 29 design points in the ROADMAP: they are planned locally
(`docs/plans/PLAN_2026-11-24_release-0.8.0.md`), and the PR table gains rows when the next
release is planned.

**Opens.** Planning the next release from that order.

## 2026-11-26 (5) — The 0.8.0 walk closes: four known limits, the release day, a secret ignored

**What.** `CHANGELOG.md` § 0.8.0 is dated 2026-11-26, the tag's day, and gains four *Known limits*
from the owner's walk on the 12:31 build: *Check now* keeps its last *up to date* beside its error
when the window cannot reach the engine (KI-100); Ollama's state in Settings is the last check, not
a live one; a claim citing several passages opens only the first; the amber of a weak claim is hard
to see in the dark theme. Separately, `.gitignore` names `data/credentials.json`.

**Why.** The walk found no blocker; what a user would meet goes under *Known limits* (RELEASE.md
§5b). KI-100 was reproduced in Windows Sandbox with networking off: with the engine reachable the
check says it could not check and records it, as ADR-044 requires; only a window cut from its own
engine keeps the old verdict. `credentials.json` holds the API keys the app saves
(`credentials.py`); `.gitignore` lists `data/` files by name and this one was never added, so a
`git add .` would have staged it. It was never committed.

**Rejected.** Fixing KI-100 before the tag: a window change re-freezes the backend and repeats the
sandbox runs (RELEASE.md §4), for a case a real offline user does not meet. Ignoring all of
`data/`: the tracked files under it (the vendored data) would have to be re-listed as exceptions.

**Opens.** The 29 design points of the walk, in `docs/plans/PLAN_2026-11-24_release-0.8.0.md`,
ordered by the owner for after the release: ingestion first.

## 2026-11-26 (4) — RG-012 repairs the sandbox's WebView2 registry

**What.** `scripts/rg012/rg012-run.ps1` points the sandbox's WebView2 registry entry (`pv`, and
ClientState's `pv` and `EBWebView`) at the one version folder on disk when the registered one is
missing, before it installs, and logs `webview2: …`. The repair is `walk080-logon.ps1`'s, in use
by the walk sandboxes since 2026-10-29. A test pins it ahead of the install and the launch;
`desktop-packaging.md` §5 gains trap 7.

**Why.** The first RG-012 run on the 12:31 0.8.0 installer (session 3 redone for KI-99) installed
in 77 s, then waited 600 s for a health that never came: the sandbox registry named WebView2
157.0.4341.60, the shared files are 158.0.4370.33 since the host updated, so no window and no
engine. Archived as `out-2026-11-26-v0.8.0-FAIL-webview2-registry`. A sandbox artefact: a real
machine updates the registry and the files together.

**Rejected.** A logon step in the `.wsb` before the harness: two scripts to keep in step, and the
gate is meant to run the one tracked file. Waiting for the sandbox image to catch up: it follows
the host's servicing, not WebView2's own updates.

**Opens.** Nothing; the installer is unchanged, so no rebuild.

## 2026-11-26 (3) — cpc re-vendored, 1.22.1 to 1.26.1

**What.** 2026-11-26 — re-vendored cpc 1.22.1 -> 1.26.1 (tools/conventions/cpc/, 83 modules), from a
worktree of the `v1.26.1` tag, on Lucas's "update Provenote"; nothing laid. `cpc-verdict-diff --base
v1.22.1 --head v1.26.1` named one new warning: ADR-064's `Enforced by` names `src/layout.test.ts`,
which is at `apps/desktop/src/layout.test.ts`; an amendment gives the path. The cpc gates and
`init_check --strict` pass. CONTEXT.md and the `conventions.toml` header name 1.26.1.

**Why.** cpc 1.26.1 carries T-100, reported from here: the security template now has the shape
`docs/security.md` took on 2026-11-23, so nothing changes in that file. And sprint-close stops and
asks for `/house-skills:sprint-review` and `/house-skills:deep-review`, which the agent cannot start.

**Rejected.** `cpc-rotate --split` on the five archives over `archive_max_tokens` (a NOTE each,
nothing required), and the ADR-101 NOTEs on the plan's lettered headings: both left as they are.

**Opens.** The 8 deny rules `--add deny-rules` would add, and `## Resolved index`, the
`docs/KNOWN_ISSUES.md` heading `cpc-drift` says a cpc tool reads: each on Lucas's yes.

## 2026-11-26 (2) — virtualenv 21.15.13 for an advisory

**What.** `uv lock --upgrade-package virtualenv`: 21.14.12 → 21.15.13, nothing else re-resolved.
The 21.14.5 entry beside it serves Python below 3.11 only and is never installed here.

**Why.** `scripts.pip_audit_gate` failed on PYSEC-2026-4402 (fixed in 21.14.13), published since
the last run; CI runs the same gate, so the next push would have gone red. Dev only: virtualenv
comes in through pre-commit (`--extra dev`) and is not in the installer.

**Rejected.** Reviewing it into `pip-audit-ignore.toml`: a fix exists, and the bump is one package.
Pinning 21.14.13: uv took the newest release; the hooks ran on it.

**Opens.** Nothing.

## 2026-11-26 — The window's saved lists are tied to the app version (KI-99)

**What.** `apps/desktop/src/lib/core/lastSession.ts` stamps each saved list (documents, folders,
chats, graph) with the app version and reads back only a copy from the same version. Vite sets
`__APP_VERSION__` from `package.json` (`vite.config.ts`, declared in `vite-env.d.ts`); `npm test`
sees `dev`. Two tests in `lastSession.test.ts`: another version is ignored both ways, and a copy
shaped like 0.7.3's chat list (format 1, no stamp, rows without `labels`) is not drawn.

**Why.** The owner's walk on the 18:40 0.8.0 build: installed over 0.7.3 on the real machine, the
window stayed blank on every launch while the engine was healthy. Read through a WebView2 debug
port: `TypeError … reading 'folders'` in the chat list's label line (`lib/chat/setup.ts`
`labelLine`). 0.8.0 drew 0.7.3's saved chat list before the engine answered; its rows lack the
fields A7b/A8a added, the first row threw at mount, and the fresh fetch that would replace the copy
never ran. The format number had stayed 1 since the copies landed, and nothing asks anyone to bump
it when a list's shape changes. Every sandbox run started from a fresh window profile, so none
saw it. A blocker: a data loss or a lie blocks the tag, and this left the app unusable.

**Rejected.** Bumping `SNAPSHOT_VERSION` to 2: fixes this release, leaves the next one to the same
memory. Guarding `labelLine` against a missing field: fixes one reader of four lists. A per-type
hash pinned in a test: catches the change but makes every type edit a ritual. The cost of the
chosen fix: the first launch after an upgrade shows the start screen until the engine answers, as
before 0.7.x kept copies.

**Opens.** Any error at mount still blanks the whole window (no boundary at the root); KI-99 keeps
that half open. The fix goes back through sessions 2 to 3 of the 0.8.0 plan: a new build, RG-012,
and an upgrade from 0.7.3 whose window has saved lists; then the owner's walk again from step 1.

## 2026-11-24 (2) — The 0.8.0 chat baseline, reproduced from a fresh clone (H6)

**What changed.** `tests/eval/baselines/release_0.8.0_chat_2026-11-24.md`: five families, two
local models, three trials, on `7d29dd6`, paired against 391ea0e. `TESTING.md` gains § Running the
chat families, the commands the clone ran; `evals/README.md` § The chat benchmark (0.8.0); the
README's results and `OVERVIEW.md` §4 from it; `RELEASE.md` §3 gains the chat baseline and the
stage benchmark, with this machine's reference in `stage_profile_public_2026-11-24.md`. KI-96 filed.

**Why.** H6: a stranger rebuilds the public numbers, and every README number has a baseline file.

**Measured.** $0, 62 min clone to last run; index digest `614c1241…`, 391ea0e's. Records 3 to 8 of
8 by rule on both models; citation coverage there falls to 0 by design. Llama's absent
`contains_all` −0.267 [−0.467, −0.067] on n=5 is a one-word check matched by guessing answers
before; `no_invention` 6 to 8 held. Nothing else moved beyond its interval.

**Rejected.** Running the walkthrough's models through the LLM judge (H5: none passed); copying the
dev checkout's data homes (not a stranger's run).

**What it opens.** KI-96. The README's August Haiku numbers stay, labelled as the older single-turn
run; no billed model ran on the chat families.

## 2026-11-24 — The app's wording, first pass for AI-writing tells (T-014)

**What changed.** 63 strings in 33 files reworded: em-dash asides in hints, empty states, tooltips
and confirmations became plain sentences, colons or semicolons; the chat's provenance lines lost
their emoji section markers (🔍 🔎 🧪 📊 🖥 📡 🧑 📄), keeping ⚠ where it marks a warning; a few
phrases lost jargon ("Zero-LLM … (bge embedding)", "Low graph degree"). Five tests that pinned the
old text follow.

**Why.** The owner still found AI-written tells in the app (T-014), to fix before 0.8.0's tag.

**Measured.** $0. A read-only sweep of `apps/desktop/src` (attributes, text nodes, script strings),
`apps/api` and the engine modules whose sentences reach the window found 193 hits; most were
comments or markup. After: none in visible text but the kept ⚠. Touched tests 215 passed; npm test
457; svelte-check clean.

**Rejected.** Dropping ⚠ too (it carries meaning, not decoration); rewording command-line-only
messages (`--doc`'s prefix error).

**What it opens.** The sweep reads one line at a time, so text split across template lines and
engine sentences outside the listed modules were read by eye only in part. `.claude/NORTH_STAR.md`
is still the unfilled template, so there is no written register to check against. Raw exception
text still reaches the chat in four messages (`Edit failed: {e}` and three like it).

## 2026-11-23 (10) — The Rust tree is audited in CI, and Tauri is 2.12 (S-16)

**What changed.** `scripts/cargo_audit_gate.py` runs `cargo audit --json` over
`apps/desktop/src-tauri/Cargo.lock` and fails on any vulnerability or warning (unmaintained,
unsound, yanked) not reviewed in the new `cargo-audit-ignore.toml`. It reuses the pip-audit gate's
ignore parser and fields, and fails closed with no report or a broken list. A new CI job,
`rust-audit`, builds `cargo-audit` 0.22.2 with `--locked` and runs it; `just audit-rust` does the
same locally. CI's sync adds `--extra packaging`, so `pip_audit_gate` sees PyInstaller and its
hooks. Tauri 2.11.3 → 2.12.7 with its plugins and `@tauri-apps/cli` 2.12.6; `plist`, `cookie`,
`url`, `tokio`, `anyhow` updated. `rust-version` 1.90 (Tauri's MSRV). `nsis/installer.nsi`
re-taken from the CLI 2.12.6 source with the one KI-73 line.

**Why.** S16: ~450 crates and the packaging extra went into every installer with nothing auditing
them. The update cleared both `quick-xml` advisories and two found today (RUSTSEC-2026-0594 in
`cookie`, -0592 in `url`), and the `anyhow` and `tokio` warnings. 2.12.0 also fixes
GHSA-w28w-mhc8-qvjv (channel IPC payloads readable across webviews). The template's header asks
for a re-take on every CLI upgrade: 2.12.3 and 2.12.5 changed downgrade blocking and a language
string in Tauri's own copy, and the old copy would have kept the 2.11.4 behaviour.

**Measured.** $0. Gate: 453 crates, 3 reviewed warnings (`chrono` unmaintained, in the lock only
as an unused optional dependency; `glib` unsound and `proc-macro-error` unmaintained, both in the
Linux GTK stack, absent from `--target x86_64-pc-windows-msvc`), 0 unreviewed. The packaging set,
Windows-only parts included, has no known pip-audit advisory. `tauri dev` builds with no warning;
the dev window polled the scratch API at `C:\Projects\pv-a8pp-cpu`. 13 new gate tests.

**Rejected.** `.cargo/audit.toml`'s own ignore list (no field for why or what reverses it, and it
lets warnings pass); a third-party install action (one more thing to trust and pin); a full
`cargo update` (229 crates, past what the release notes were read for).

**What it opens.** The installed build of this tree, driven at A9 with A8 and A8″ (the owner,
2026-11-23). `pefile` and `pywin32-ctypes` are not installed on the Linux runner, so CI's pip
audit does not see them. In dev mode the shell starts the stale frozen sidecar in `binaries/`
against the real `data/`; with the dev API already on 8001 it exits at the bind.

## 2026-11-23 (9) — The commit hook type-checks `apps/` as CI does

**What changed.** The mypy hook runs `mypy src apps` and triggers on a staged `src/` or `apps/`
file (`.pre-commit-config.yaml`); `just typecheck` runs the same. AGENTS.md, the backend's
CLAUDE.md, `docs/RELEASE.md` and CONTEXT §8 name the new command.

**Why.** CI has run `mypy src/ apps/` since 2026-09-10; the hook checked `src` only, so (8)'s error
first showed on main.

**Measured.** $0. Warm runs: `mypy src apps` and `mypy src`, in either order, both clean on the
same cache. The old `.mypy_cache` gave a false `doc_assistant.mcp_server` error on every warm
`src apps` run, which no source change explained; it was moved aside and rebuilt (46 s cold).

**Rejected.** A separate hook for `apps/` (two runs, two caches to keep warm).

**What it opens.** Nothing.

## 2026-11-23 (8) — CI's type check on `apps/` fixed after A8″a

**What changed.** `GET /api/ingest/files` keeps a removed item out of its rows by a check the type
checker can read (`apps/api/routers/sources.py`). `run.page()` never lists one, so nothing changes
at run time; but its rows carry the full state type, `removed` included, which the payload's state
type leaves out.

**Why.** A8″a's push failed CI: CI runs `mypy src/ apps/`, while the commit hook and
`just typecheck` run `mypy src`, so the error never showed before the push.

**Measured.** $0. `mypy src/ apps/` clean on a cold cache (a warm cache built from `mypy src`
alone reported a false `mcp_server` error); the ingest route tests and the GET floor test, 63 passed.

**Rejected.** Adding `removed` to the payload's state type: the API never sends it, and the
window's `IngestFileState` would drift from it.

**What it opens.** The hook and `just typecheck` still check only `src`: the same gap can let
another `apps/` type error through to CI.

## 2026-11-23 (7) — Every ingestion is one list in the engine (A8″a, T-007, T-010, T-011)

**What changed.** An add, a selection, the library folder and a document's re-run are rows of one
list (`ingest/queue.py`, `ingest/run.py`): nothing is refused because something else runs, what
arrives joins the end, and one thread runs it in order (files in batches through `ingest.main`, a
re-run one document at a time). The reload happens once, when the list is empty. A waiting row
can be removed (`DELETE /api/ingest/items/{id}`), even inside the running batch. The window: *Add to
queue* and *Remove* on the indexing screen, the engine-start chip, the re-run dialog that says what
it waits behind, and the chat line's *Indexing: answers take longer*.

**Why.** T-007, T-010, T-011 (the owner, 2026-11-19); spec `docs/specs/ingestion-queue.md`,
revised the same day to one list of items rather than a line of jobs. The trace (spec § Today):
nothing locked; three job routes refused each other, and retrieval ran 3 to 15 times slower on the
CPU build during an ingest.

**Measured.** $0. Queue tests 7 (one for the removal bug), run tests 12, the route tests moved to
the new contract (156 in the affected files); window 457, `svelte-check` 0. Driven over a scratch
home on the CPU build: one list counted whole, added papers waiting at its end, a removal skipped,
a re-run waiting behind three others, the chat line's note.

**Rejected.** A line of jobs (the owner: one list); a queue stored in `library.db` (decision 1);
one `ingest.main` call per file (each call scans both stores for the dedup set).

**What it opens.** *Add to queue* and the engine-start chip are not driven: they need the desktop
shell, so A9's installed-build walkthrough covers them.

## 2026-11-23 (6) — No GET route writes or calls out (A8″b, S-17)

**What changed.** The four GETs with a side effect lost it, each to a POST the window calls:
`POST /api/sources/scan` (the walk that registers new files; `GET /api/sources` now lists the
registry read-only, `registry.stored_sources`), `GET /api/ingest/plan` counts the stored rows
(`plan_library(scan=False)`) after the window's scan, `POST /api/updates/auto` (the opted-in daily
check; `GET /api/updates` answers from the last one), `POST /api/setup/probe` (the model-server
probe; `GET /api/setup` never probes). The floor test's `KNOWN` list is empty.

**Why.** `docs/security.md` S15 and S-17 (T2: a page can make the engine run a GET); spec
`docs/specs/ingestion-queue.md` decision 9.

**Measured.** $0. The floor test (every GET route, 49) passes with nothing listed; route tests moved
to the POSTs, plus a test each that a GET never checks for updates and never probes. Window 456.

**Rejected.** Keeping the walk in the GET behind a header: a page cannot send one, but any other
caller still triggers writes on a read.

**What it opens.** Nothing reachable from a web page is open in `docs/security.md`. S-16 is next.

## 2026-11-23 (5) — The letter-spacing block at the foot of the page, folded once ruled (A8″b, T-009)

**What changed.** The block moved below References on the document page, with a fold in its
heading: open while the document has spacing to judge and no rule, or a change waiting for a re-run;
closed once ruled (`lib/library/spacing.ts` `spacingOpenByDefault`, tested). A test drives a *Keep
every run spaced* rule on a real PDF through a per-part text re-run, a folder index, a rebuild and
an extraction from scratch.

**Why.** T-009 (the owner, 2026-11-19); spec `docs/specs/ingestion-queue.md` decision 10.

**Measured.** $0. Window 456 (one new), `svelte-check` 0; the re-ingest test passes in about 10 s.
Driven in the dev window over a scratch home (a letter-spaced PDF): last on the page, open with no
rule, open while the change waited, folded by hand with the count shown, closed once the re-run
applied it; dark, light and 375 px, no console error. Not yet in the installed build.

**Rejected.** Remembering open or closed per document: the default already follows the rule.

**What it opens.** Nothing further for T-009 once it is driven in the installed build (A9).

## 2026-11-23 (4) — `docs/security.md` rewritten around the questions a reader brings

**What changed.** The file keeps its section numbers, so every citation of §1 to §7 still holds, but
each section now answers one question. §0 is a status (open findings by reach, the current step,
what is due). §2 states each control in the present tense with its test, grouped by boundary,
instead of a log by release. §3 and §4 hold open findings and steps only, in short cells; a closed
finding is one line in §8 naming its step and DEVLOG date, and what it left accepted moves to §7.
`withGlobalTauri` is recorded as not done on purpose (the owner, 2026-11-23). The gap in `scripts/`
gating, stated in §2 since 2026-11-02 with no step, is now finding S25. The cpc proposal that was §8
goes to the cpc ticket.

**Why.** The owner, 2026-11-23: the file was practically unreadable. T-004 had named the cause.

**Measured.** 43,501 → 23,198 characters, 6,933 → 3,740 words; table rows median 537 → 112
characters, longest 1,316 → 314. Every file, test and function the file names exists.

**Rejected.** Splitting the file: at this length one file reads in one sitting, and a split would
put the open findings and the plan in different places again.

**What it opens.** The cpc template update, once the owner approves this shape.

## 2026-11-23 (3) — Security controls say when they fire, and GETs are held to no side effects (A8′, S-11)

**What changed.** Four structlog events, each with its control's name and never the content:
`security_host_refused` (a subclass of the host guard, `apps/api/host_guard.py`),
`security_path_refused` (`stored_paths.confine`, replacing `stored_path_outside_library`),
`security_cap_hit` (the three ingest caps in `extractors.ingest_refusal` and the add cap),
`security_markup_sanitised` (the prompt fence's defusal). A floor test walks every GET route over a
library where a write or a call-out would show (SQL writes, files under the data home, outbound
connections refused) and holds the known writers in a list that can only shrink.

**Why.** `docs/security.md` S-11 (findings S12, S15), in A8′.

**Measured.** $0, no model. `test_security_events.py` 5; the floor test 49 routes. It found a
fourth GET with a side effect that S15 had not named: `GET /api/ingest/plan` commits registry rows.

**Rejected.** A window-to-engine log route for DOMPurify's removals: a new write route for a log
line. Fixing the four GETs here: they need the window's clients changed too (S-17).

**What it opens.** S-17, the four GETs. §6's periodic check can now read its events.

## 2026-11-23 (2) — The small security ones: export file, Explorer, pinned models (A8′, S-10)

**What changed.** The history export writes a `mkstemp` file and removes it once sent, so a fixed
name in the shared temp folder can be neither planted nor left behind. *Reveal in folder* runs
`%WINDIR%\explorer.exe` by full path. The embedders and the reranker load a pinned commit
(`EmbeddingModelConfig.revision`, `RERANKER_REVISION`), the commits this machine's cache already
held, and the release build stages those same snapshots. `docs/setup.md` § Reporting a problem.

**Why.** `docs/security.md` S-10 (finding S11), in A8′.

**Measured.** $0. Tests: the export (a planted file untouched, nothing left), Explorer's path,
each model pinned to a 40-character commit and loaded at it, and the spec staging the same pairs.
The installed build was not built or run: the pinned snapshot is the one the bundle already holds.

**Rejected.** `withGlobalTauri: false` here: Tauri 2 injects its internal IPC object either way,
so it narrows little, and it adds two npm packages and reverses W0's choice. Left to the owner.

**What it opens.** The A9 walkthrough loads models offline from the pinned snapshot (RG-012).

## 2026-11-23 (1) — The MCP path and A6's lookups read against T6: six fixes, two logged (A8′)

**What changed.** An end-to-end test over a real ingest and a real retrieval pipeline (fake
embedder, word-overlap reranker) runs the plan's five evidence cases. Two failed and are fixed. A
text re-run left the superseded passages in the running engine's keyword index until a relaunch:
the run now reports the hashes it replaced, and the engine forgets them and reloads, as after an
ingest (S18). The parent-child dedup keyed on the file name, so two documents named the same
merged (S20): it keys on the text's hash. Read in the code and fixed: passage ids carry the
text's version, `{key}@{hash}`, and `get_passage` finds nothing for an older one (S19); a chunk's
stored cache path is read only inside the library's cache folder (S21); MCP arguments are checked
against each tool's schema and a failing tool answers `isError` with no message (S22); captions,
reference lines and cited excerpts carry the text check (S23, additive fields, version 1 kept).
List orders get a tie-break. An answer record's references survive a per-part and a full
re-ingest: the id is kept (ADR-047), the excerpt is its own copy, the page is re-placed or said
to be unknown.

**Why.** The plan's A8′ line; `docs/security.md` T6.

**Measured.** $0, no model. `test_read_surface_evidence.py` 6 (cases 1 and 2 red before the fixes),
MCP wire tests +11, read-surface +1, chunk context +1.

**Rejected.** Refusing unversioned passage ids: the chat's own keys and a definition's
`passage_id` use them. A tie-break in the keyword index's SQL: a repeat call is stable (case 5).

**What it opens.** S23's titles and authors and S24 (record answers' Markdown), both low, with B2.

## 2026-11-20 (4) — Claims coloured in the answer, and what a turn looked up and carried (A8b)

**What changed.** An answer's sentences are coloured by their retrieval marker (G4): lilac for a
claim citing a well-ranked passage, amber with "Cites a passage that ranked low for this question",
plain for an uncited one; matched to the shown text in order, a claim not found left plain;
clicking one opens its first cited passage, drawn darker while open. A records answer shows *What
it looked up* (lookup, arguments, rows, its first five rows opening their document, folder or
concept). The fold under an answer is now *How this answer was made* and holds *What the answer
carried* (earlier messages, carried exchanges, passages, the window and its source, mode and prompt
version). A reopened chat shows its claims, the decisions recorded on them and the reviewer's
recorded verdict. New `turn_details.py`; `TurnResult` and the replayed turn gain `claims`,
`records`, `context`, `chat_mode`, `prompt_version` (and `review`). Nothing new is stored.

**Why.** ROADMAP 103 (session A8b), rows 42 and 44; `docs/specs/chat-interface-pass.md`.

**Measured.** Tests and a driven check, $0, no eval run. `test_turn_details.py` 8, the
turn-parity, A8a setup and API chat tests unchanged and passing; desktop 455, `svelte-check` 0 errors. Driven over the scratch data home
with a seeded chat and a mocked live turn: `[s1]`, `[s7]`, `[s8]`, `[s10]`, both themes.

**Rejected.** Marking a sentence inside the cited passage (no character offsets); colouring by the
reviewer (G4); a second store for the records card's rows.

**What it opens.** Nothing left of row 103. Not foreseen, in the spec's As built: the fold renamed
from *Provenance & usage*, and a claim's highlight split by its citation buttons.

## 2026-11-20 (3) — A chat's mode and folders set when it starts, and Continue in a new chat (A8a)

**What changed.** A chat's mode and folders are chosen on the start screen *New chat* opens (mode
chips, *Search in* with the folder tickboxes, *All documents* set apart, the union count, sample
questions per mode, *Make this my default*) and stored on the chat by its first turn
(`conversation_meta.scope_json`, `continued_from`, `carried_exchanges`, additive); later turns
ignore the request's scope except a one-off `/folder <name>: <question>`. New module
`chat_setup.py`. The chat line at the top of a chat names the mode and folders with their count,
with *Continue in a new chat…*, whose dialog carries the old chat's exchanges, read from its
records, into the new chat's memory, fitted by A5; each record keeps `context_json.carried`.
*Continue this chat* on a reopened chat carries its own exchanges (open question 1). `/mode`
follows G2. *New chat defaults* (⚙ beside *New chat*) live in `settings.json` → `new_chat`. The
composer is the text box and *Send*. The rail's sort menu gains *Group* and *Only chats that
cited*; rows' date lines carry their labels. ADR-025's addendum amends S9.

**Why.** ROADMAP 103, session A8a; `docs/specs/chat-interface-pass.md` (accepted 2026-11-20) and
the approved wireframe (`docs/wireframes/chat.md`): the composer's pickers got in the way.

**Measured.** Tests and a driven check, $0, no eval run. Full suite: 3,626 passed, 3 skipped (one A7b-era test of S9's
unstored scope rewritten to the amendment).
`tests/integration/test_chat_setup.py` 28; the turn-parity test unchanged. Desktop: 444 tests,
`svelte-check` 0 errors, `vite build` clean. Driven over a scratch data home of 30 invented
documents in four folders, `/api/chat` mocked in the page: each of `[s2]`–`[s6]` and `[s9]`, both
themes, 375 px (the spec's As built lists what was not foreseen).

**Rejected.** Keeping a picker in the composer (the user circled it); summarising carried
exchanges (G3: never); dropping every gone default folder to an empty choice, which reads as the
whole library; a second label or grouping derivation in the window.

**What it opens.** A8b (claims in the answer, the records card, the carried card, a reopened
chat's claims). Not foreseen by the spec, in its As built: A5's history cap means a turn holds at
most the newest three carried exchanges, and only the rewrite call holds them.
