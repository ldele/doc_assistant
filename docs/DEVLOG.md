<!-- status: active · updated: 2026-12-02 · class: append-only -->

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
