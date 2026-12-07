<!-- status: active · updated: 2026-12-07 · class: append-only -->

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
> **2026-11-20 (3) → 2026-12-03 (2)** in [`docs/archive/DEVLOG-archive-011.md`](archive/DEVLOG-archive-011.md)
> (rotated 2026-11-27: 12 entries, 2026-11-30: 12 more, and 2026-12-04: 11 more) ·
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

## 2026-12-07 (4) — A long table is cut into row groups (ADR-072)

**What.**
- `ingest/chunking.py`: `_table_row_groups` cuts a framed table over `PARENT_CHUNK_SIZE` into
  groups of whole rows, each repeating the caption, the frame's opening lines and the header
  row. A row longer than a passage is a group of its own. Each group carries its span in the
  cache, and a piece inside it is looked up there or gets no offset.
- `extractors._is_docx_grid`: a text-format table of three or more columns is framed whatever
  its cells hold (`WIDE_TABLE_MIN_COLS`); two-column long-celled tables stay text.
- Tests: `tests/unit/test_chunk_table_groups.py`; the DOCX long-table test asserts groups.

**Measured.** Table passages over 2,000 characters on the public set: PDF 26 → 0, DOCX
15 → 11 (rows over a passage, up to 3,335), ODT 2 → 0, HTML 4 → 0. Reader grids: DOCX
0.87 → 0.89, U10's HTML symbol table 0.67 → 1.00; nothing else moved. Table in ADR-072
*As built*. Retrieval is not yet measured.

**Why.** A framed table was one passage whatever its length: one row of V10's Table 1 cost the
answer prompt 9,711 characters. The owner judged wide tables worth their own change and took
all six ADR-072 points as recommended.

**Rejected.** Labelled cells for long rows (a second form of a table); a larger passage for
tables (a locked setting).

**Opens.** The retrieval measure before ADR-072 is accepted as built; the header on each
embedded piece (point 5), a retrieval experiment of its own.

## 2026-12-07 (3) — `filelock` 4.3.3, `serde_json` 1.0.157: both audits red on new advisories

**What.** `uv.lock`: `filelock` 4.2.4 → 4.3.3 (`uv lock --upgrade-package filelock`); the
4.1.0 branch, for Python < 3.11 only, is unchanged. `apps/desktop/src-tauri/Cargo.lock`:
`serde_json` 1.0.150 → 1.0.157 (`cargo update -p serde_json`, nothing else moved).
**Found by:** the pre-commit audit run for the ODT change: 30 `filelock` advisories (29 fixed in
4.3.0, one in 4.2.12) and RUSTSEC-2026-0649/-0650 (`RawValue` validation skip, stack overflow).

**Why.** CI runs both gates as blocking, so every push went red, whatever it touched. Nothing
here imports `filelock` (huggingface_hub, torch and virtualenv do); the advisories need another
local account writing to a shared lock directory. Checked: both gates pass (pip-audit on a
`uv export` of CI's three extras: 0 unreviewed; 4.2.4 flagged, 4.3.3 clean on the same command);
on 4.3.3 via a `--target` overlay, a lock-contention probe (8 threads + 4 processes, 600/600)
and the embedding, retrieval and reranker tests (44 passed). Not compiled: the Rust tree.

**Rejected.** Reviewed ignores: a fixed release resolves for both packages.

**Opens.** Nothing new.

## 2026-12-07 (2) — DOCX, HTML and EPUB keep their structure

**What.** `extractors.py`, each change answering a miss the truth notes show:
- HTML: `_html_main` reads the one `main` (or outermost `article`) holding over half the words,
  plus the title block and notes outside it; ARIA landmarks, `hidden` parts and non-note asides
  are dropped; a heading stays on one line.
- HTML, EPUB and ODT tables become framed grids like DOCX (`TEXT_TABLE_MARKER`, was
  `DOCX_TABLE_MARKER`); a LaTeXML equation layout is not a table. `ingest/record.py` counts
  them (`TEXT_TABLE_FORMATS`).
- MathML is written once, as its TeX. EPUB reads in spine order, numbers tables across
  documents and adds its title only when no heading says it.
- DOCX: notes as `[^n]`, tracked insertions in and deletions out, text boxes once, content
  controls read, the contents page not; Title and outline levels are headings.
- A heading-styled paragraph over 50 words or starting *Table N* stays text
  (`STYLED_HEADING_MAX_WORDS`, structural: true headings top out at 35 words of 2,709). With no
  styled heading at all, one-line bold paragraphs of at most 14 words become headings.

**Measured.** 26 public files, HEAD → working tree: HTML furniture 0.46 → 0.10, grids 0 → 0.92;
EPUB headings 0.73 → 1.00; DOCX furniture 0.23 → 0.04, headings 0.58 → 0.78, notes 0.20 → 1.00.
Body text unchanged. Full table: `evals/README.md`. PDF's fingerprint is unchanged.

**Why.** Cleaning per format (plan 2026-12-05), session 2.

**Rejected.** Dropping Gutenberg's licence pages (a rule for a source, not a format); bold
lines as headings in styled documents (there they are emphasis); lifting the 500-character
cell limit the PDF finder shares.

**Opens.** EPUB furniture stays 0.80; GffTchad's italic headings (24%, 4 false); the quick
subset has no DOCX contents page.

## 2026-12-07 — The ODT reader reads the whole document (KI-103); the text formats get a scorer

**What.**
- `extract_odt` is rewritten as `_OdtReader`: document order over `office:text`, whole inline
  text (spans, links, spaces, tabs, line breaks), headings by outline level or style, lists,
  framed grid tables, notes as `[^n]`, text boxes. Tracked deletions, comments and the table
  of contents are skipped. Tests: `tests/unit/test_extractors_structure.py`.
- `local/public-corpus/eda/formats_measure.py` (local, like the other EDA scripts) scores every
  reader on the 32-file public format set against the truth notes: body sentences, furniture,
  headings found and their precision and order, grids, table text, notes, references, encoding.
  `--quick` runs a 14-file subset; `--compare` prints the deltas against a saved run.

**Measured.** ODT, 6 public files: body sentences 0.28 → 0.98, headings 0 → 0.89 (precision
0.97), notes 0.05 → 1.00, grids 0 → 0.70. Furniture reads 0.01 → 0.34, one artifact: a
repeated hashtag that is also body text.

**Why.** KI-103: a styled run of text was silently dropped, mid-sentence. The scorer is the
before-and-after the plan asked for, and a check any later reader change can re-run.

**Rejected.**
- `odf.teletype.extractText` on each paragraph: whole text, but no notes, boxes or tables, and
  it reads deleted text.
- Scoring with a greedy order walk: one moved heading scored a document 0.01; the scorer uses
  the longest common subsequence.

**Opens.** The 10 files of the format set not yet given truth notes.

## 2026-12-05 (2) — Two warnings stop naming what is not there

**What.**
- `ingest/extraction_report.py` `table_mentions`: a page *names a table* when a line of it
  passes the table finder's caption test (`table_rules.TABLE_CAPTION_PATTERN`), after taking off
  markdown's emphasis and heading marks. The record's own pattern, any line starting *Table N*,
  is gone.
- `ingest/regions.py` `image_area_on_page`: the page classifier counts only image area on the
  page. An inverted box counts nothing, and a box running off the page counts its overlap.
- `ingest/figures.py` `detect_figure_regions` keeps no region that has neither a box nor a
  caption.
- Tests for each; the record spec's `tables_missed` row and `docs/figures-and-tables.md` say
  the new rules.

**Measured.** A second fresh index of the 52 public papers (`C:/Projects/pv-warn2`, working
tree on `bfa34b6`), scored with `warnings_measure.py`. The evals section has both runs.
- `tables_missed`: right on 2 of 2 pages, was 2 of 8. Its two misses are unchanged and out of a
  caption check's reach.
- `figures_uncaptioned`: 0 raised, was 3 wrong of 3.
- On the 52 cached texts the new mention rule drops exactly the six false pages and adds 33 that
  hold a table: eLife's *Appendix 1—table N* and the upper-case *TABLE 1* were missed before.
- Four empty figure rows dropped: the three Frontiers first pages and a table of photographs in
  relation_networks.
- Nothing else moved. All 52 cached texts are identical between the runs, every other figure
  row and table count is the same, and so are the other warnings.

**Why.** The first measure (entry below) found both warnings wrong more often than right, each
for one cause. The owner chose fixing the causes over rewording them as hints.

**Rejected.**
- Excluding *Table N* followed by a verb with a word list: the finder already has a caption
  definition (one since `754014f`), and two definitions drift.
- Only the empty-row guard in the figure pass: the classifier would still read an off-page
  image as a page of photo, and a photo page is never a table candidate.
- Only clipping the box to the page: an inverted box clipped still covered 13% of page 1.

**Opens.**
- `regions` is in the table fingerprint, so every PDF re-reads its tables at the next indexing.
  0.9.0 already does that, since the 2026-12-04 `table_rules` fixes.
- The roman-numeral caption needs punctuation after the number (*Table IV.*), as in the finder,
  so *Table IV Means* no longer counts. One unit test changed for that.

## 2026-12-05 — The extraction warnings, scored against the public set's truth

**What.** `evals/README.md` gains *Extraction warnings, checked against truth*: for each warning
the extraction record raises, how often it was raised, right, wrong, the faults it missed, and its
false alarms, on the 52 public papers (one fresh index at `fb8d4cf`, data home
`C:/Projects/pv-warn`). The scorer is `public-corpus/eda/warnings_measure.py`, outside the repo
like the `ext_*` scripts. It reads every warning through `ingest.record.as_dict`, so it scores
what the app shows. Two pieces of truth were added by eye on 2026-12-05: the five eval-set pages
`tables_missed` named (`truth/eval_tables.py` `WARNED_PAGES`, all without a table), and two
printed titles (gpipe's pinned version was retitled; OpenAlex adds "(HyDE)").

Result:
- `tables_missed` is right on 2 of 8 pages. All six wrong pages open a line of running text with
  *Table N shows…*, which `_TABLE_MENTION` takes for a caption.
- `figures_uncaptioned` is wrong on 3 of 3, all one empty `caption_only` row on page 1 of three
  Frontiers papers.
- `year_before_references` is right on 1 of 1. It missed 4 of the 5 years that are too early;
  all four are within its one-year slack.
- The reference and title warnings never fired. They had 0 false alarms on 48 and on 50
  documents with no fault, and nearly nothing to find: 2 lists short by 1 and 2, no wrong title.

**Why.** First item of the 0.9.0 plan's reliability stack. A warning nobody has measured is a
guess shown as a fact. The plan's rule: a warning that is wrong more often than right gets its
cause fixed, or it is reworded as a hint.

**Rejected.**
- Scoring the records already in `pv-071-cost`: they predate the 2026-12-04 table fixes.
- Counting a later stored year as a fault the year warning missed: it can only see a year that
  is too early, and on the arXiv papers a later year is the venue's.
- Calling a blank title a miss of the title warnings: blanks are `metadata_missing`'s.

**Opens.**
- The owner's choice for the two failing warnings: fix the cause or reword. The fixes are a
  caption-shaped `_TABLE_MENTION` (`ingest/extraction_report.py:50`) and no row for a figure
  page that found neither a region nor a caption (`ingest/figures.py:183`). Either way, re-run
  the scorer afterwards.
- The lonely-caption fact (`captions_without_table`, not a warning, not shown anywhere) is right
  on 2 of 18. Seven of the wrong ones are eLife's *Continued on next page* lines.

## 2026-12-04 (9) — CI runs the suite on every runner core; the suite's cost is on record

**What.** `.github/workflows/ci.yml`: the pytest step gains `-n auto` (one process per runner
core, coverage combined across them). `docs/performance.md` §1 gets *The test suite*: before and
after times, where the time went, and what a performance review re-measures; §2 a ledger row for
(7) and (8); §7 the commands.

CI's command run here on 4 processes: 3,959 passed, 3 skipped, coverage 94.39% (CI's last serial
run: 94.36%), 3 min 27 s. CI's own time is the first run after the push; serial it was 6 min 35 s
and 8 min 56 s on two runs.

**Why.** The owner: test benchmarks belong in performance reviews, beside the app's own costs.
CI's runner has 4 cores and 16 GB; four processes of up to ~2 GB fit.

**Rejected.** A fixed `-n 4`: `auto` follows the runner if it changes. A separate file for the
suite's cost: `docs/performance.md` is the one home for what things cost.

**Opens.** Read CI's time on the next push and fill the §1 row.

## 2026-12-04 (8) — `just test-parallel`: the suite on several processes

**What.** `pytest-xdist` 3.8 joins the `dev` extra (lock: it and `execnet`, nothing else moved).
`just test-parallel` runs `tests/unit tests/integration` on `DOC_TEST_WORKERS` processes, 6 by
default; `just test` stays serial. One test made robust: the preset-key test in
`test_api_setup.py` asserts what the setup state reads after a 2 s probe, and under ten processes
the probe of its in-process fake server came late; it now gives the probe 30 s. Forcing the probe
timeout near zero gave the same failure, so it was load, not the tests sharing state.

Measured here, same counts as serial (3,959 passed, 3 skipped): 6 processes 2 min 40 s and
4 min 11 s on two runs (other work on the machine), 10 processes 2 min 22 s with free memory down
to 4.5 GB; serial 7 min 09 s.

**Why.** Each test process already has its own data home (`tests/conftest.py`), so the suite was
ready to split; after (7) the schema no longer dominates, and the rest divides by process.

**Rejected.** `-n auto`: 28 processes here at up to ~2 GB each. Making `just test` parallel: the
serial run stays the one CI's command matches.

**Opens.** CI on `-n auto` (four cores there); affected-only runs and a `slow` mark.

## 2026-12-04 (7) — the suite copies its database schema instead of building it 1,400 times

**What.** `tests/conftest.py` `_create_all_from_template`: when `Base.metadata.create_all` runs on
an empty SQLite file, the suite copies in a schema built once per process (SQLite's backup API)
instead of building it from nothing. Another metadata, a subset of tables, an in-memory database
or one already holding tables (the migration tests) gets the real call;
`DOC_TESTS_REAL_CREATE_ALL=1` turns the copy off. `tests/unit/test_suite_schema_template.py`
compares the copy with a real build, row by row of `sqlite_master`, and checks that an older
schema keeps its rows.

Measured on this machine, same counts before and after (3,957 passed + the 2 new, 3 skipped):
serial 16 min 56 s → 7 min 09 s; on six `pytest-xdist` workers 7 min 05 s → 2 min 40 s. A probe
around `create_all` counted 1,410 real builds a run (36 tables, ~0.53 s each, ~2,000 s across the
six workers); 238 remain, 14 s in all.

**Why.** Three quarters of the suite's time was this one fixture step, repeated by 31 copies of a
`temp_db` fixture and by the app's own `init_db()` on each test client.

**Rejected.** One shared fixture replacing the 31 copies: 95 call sites in 87 files, and
`init_db()` inside the app would still build from nothing. An in-memory database: the tests and
the app open the file by path.

**Opens.** `pytest-xdist` as a dev dependency and a parallel recipe; then affected-only runs
(`pytest-testmon`) and a `slow` mark for the dozen ingest tests of 10–32 s.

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
