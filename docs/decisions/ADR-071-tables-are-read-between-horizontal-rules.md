<!-- status: active · updated: 2026-12-27 (amended: more captions, some tables with none); 2026-12-02 (the cost on the installed build); 2026-11-30 (accepted as built, all eight points); 2026-11-30 (public eval before and after); 2026-11-30 (built for review); 2026-11-29 (second unseen set: version 4, two bars met); 2026-11-29 (the owner's six ideas weighed); 2026-11-29 (unseen run: bars missed); 2026-11-29 (proposed) · class: append-only -->

# ADR-071 — A table is read as the stretch between its horizontal rules

- **Status:** **accepted as built** (owner, 2026-11-30, each point chosen as recommended): 1
  replace the pass, 2 read pages that set a table caption, 3 splice each table on its page after
  its caption, 4 build with the fixes (owner, 2026-11-29: "Build with fixes"), 5 ship in 0.9.0, 6
  keep pdfplumber for the two scripts, 7 leave an uncertain table out and say so, 8 a caption
  owning no table in the record's detail only (the departure *As built* describes). Proposed
  2026-11-29 by Claude Code; built 2026-11-30 (`08d2556`), measured on the public eval the same
  day (`420ecf5`); the private eval set run before and after on 2026-11-30, with retrieval
  unchanged and answers within run-to-run noise. Still open after acceptance: a re-read of a
  real library, and the owner's check of the truth files. The cost on the installed build was
  measured 2026-12-02 (*Cost on the installed build*, below).
- **Date:** 2026-11-29
- **Deciders:** owner + Claude Code
- **Builds on:** Feature 4a (`ingest/tables.py`, the one allowed splice into the cache, ADR-043),
  `docs/specs/ingestion-record.md` (indexing runs the splice), ADR-048 (per-part re-runs).
- **In one sentence:** the table pass needs ruled lines both ways, which academic tables mostly do
  not have, so replace it with a finder that reads a table as the stretch between horizontal rules.

**To decide** (each with a recommendation):

1. **Replace the pass.** *Recommended:* yes, on condition of point 4. The new finder sits behind
   the same two calls, `extract_tables` and `splice_tables`; there is one pass, not two.
2. **Which pages are read.** *Recommended:* any page where a line starts *Table N*, punctuation
   optional. `regions.table_candidate_pages` (caption with `.` or `:`, and a veto for chart pages)
   stops deciding this; the finder rejects charts itself. Measured below.
3. **Where a table's text goes.** *Recommended:* into its own page, after its caption, in per-table
   block markers the chunker already keeps whole (`<!-- table:rules:page=N:begin -->`, what
   `tables_marker.splice_tables_inline` does), and **without** removing the extractor's own text of
   the table. Not prototyped and not measured. The alternative is today's: one block after the last
   page.
4. **Build it?** *Recommended:* yes, version 4 plus the three fixes the second unseen set points
   to (a box inside another box is dropped; the prose check spares a table whose long cells sit in
   its columns; a caption must not read as a sentence), each judged against the 42 papers used so
   far as fixtures (idea 5), not a third unseen round. On the second set it boxed 42 of 44 table
   pieces and placed 115 of 137 cells (84 %, bar 85 %); the one box of running text it kept, and
   the four tables it doubled, are what the fixes and the checks target. The alternatives: a third
   unseen round before building (the honest way to get an untouched number again), or drop it.
   *(Earlier, after version 3: a second round, which you chose.)*
5. **When.** *Recommended:* inside 0.9.0, before session 6. 0.9.0 already re-reads every PDF once
   (version 0.8.0 is the latest), so the change costs no second re-read there.
6. **pdfplumber.** *Recommended:* keep the dependency in this change (`scripts/debug_tables.py`,
   `scripts/eval_marker_tables.py` use it) and drop it later on its own.
7. **Every table is checked, and a failed one is said, not spliced.** *Recommended:* yes, in the
   build, with the two strong checks of *Your six ideas* (point 2 there). A failed table stays out
   of the passages and the record says *table found, columns uncertain*.
8. **A table belongs to its caption.** *Recommended:* yes: a caption owns the nearest box beside it,
   and a caption owning none is a warning naming it. Kept together with the *Table N* page gate
   (point 2 above) until a measurement says one of them can go.

## What it does to real pages (public papers of the demo corpus, read 2026-11-29)

**A chart is taken and the table is missed.** `deep_speech2_amodei_2015` page 7 prints a training
curve above *Table 2*. Today the pass splices the chart's legend and does not see the table:

```
|  |  |  |
| --- | --- | --- |
|  | 5-1BN 5-1NoBN |  |
| 9-7BN 9-7NoBN | 9-7BN 9-7NoBN |  |
|  |  |  |
```

The finder splices the table and nothing from the chart:

```
|  |  | Train |  | Dev |
| --- | --- | --- | --- | --- |
|  | Baseline | BatchNorm | Baseline | BatchNorm |
| Not Sorted | 10.71 | 8.04 | 11.96 | 9.78 |
| Sorted | 8.76 | 7.68 | 10.83 | 9.52 |
```

`Train` and `Dev` each span two columns on the page and land in one of them: merged cells are not
handled.

**Words keep their spaces.** `order_matters_vinyals_2015` page 9: the pass finds the table today
and writes its header as *Ordersconsidered*; the finder reads PyMuPDF's words and writes *Orders
considered*.

## Context

`extract_tables()` runs pdfplumber with its default strategy, which needs vertical and horizontal
ruled lines. Most tables in the papers measured are ruled across only. Since 0.9.0 session 3
indexing runs this pass on every PDF, and the extraction record warns about each page that names a
table none was extracted from. A spike on 2026-11-29 (local report
`docs/reviews/REVIEW_2026-11-29_model-pass-spike.md`) tried a geometry rule; its second version
placed 191 of 207 cells on 14 pages it had not been run on, against 70 for the current pass, and
left three faults unfixed.

**The rule.** Horizontal strokes of the same width with no caption between them bound one table.
A stretch holding curves, slanted strokes or a picture is a chart. Lines just above the top rule
that look like column heads are taken in. A line is cut into cells at wide gaps, at drawn
verticals and between two neighbouring numbers; cells are then put in columns.

## Measurements (2026-11-29, the 18 public demo papers, 360 pages)

**All of these are fitted numbers.** Every page has now been looked at while the rule was being
changed. The truth (table counts, cell grids, which box is a real table) was written by the agent,
from page renders; **you have not checked it**.

**The three faults, each fix switched on alone** (14 pages, 9 hand grids, 21 tables):

| | pages with the exact count | body cells in the right column | false table on 10 control pages |
|---|---|---|---|
| second version | 12 of 14 | 191 of 207 | 1 |
| a slanted stroke counts however short | 13 | 191 | 1 |
| a table has two columns at least | 13 | 191 | 0 |
| a list such as *(1, 2, 3)* is one cell | 12 | 201 | 1 |
| a caption wider than the rules is still seen | 13 | 197 | 1 |
| **all four (third version)** | **14** | **207** | **0** |

The legend on `deep_speech2` page 7 had two causes: its plot lines are thousands of strokes under
1 pt long, which the chart test did not count, and a one-column grid was accepted.

**Third version against today's pass:**

| | current pass | third version |
|---|---|---|
| body cells, 9 second-round grids (207) | 70 | 207 |
| body cells, 5 development grids (87) | 0 | 84 |
| header rows exact (12 + 6) | 3 + 0 | 11 + 6 |
| boxes on a real table, all 360 pages | 14 | 90 |
| boxes on a chart, diagram or framed text | 11 | 0 |
| tables extracted, as the record would count them | 25 | 90 |
| pages naming a table with none extracted (70 name one) | 56 | 7 |
| time over the 18 papers, development machine | 10–26 s | 2.3 s |
| text added to the cache | 7,692 characters (0.7 %) | 50,597 (4.6 %) |

Of today's 14 boxes on a real table, 11 cover only some of its columns or rows (for example two
columns of four on `identity_mappings_he_2016` page 8).

The record rows apply the record's own rule to the PDF's text layer, not to a written cache.

**Which pages are read** (point 2). All 104 boxes the finder draws on all pages were looked at:

| pages read | pages | real-table boxes (of 90) | other boxes |
|---|---|---|---|
| every page | 360 | 90 | 14 |
| today's routing | 55 | 77 | 0 |
| caption with `.` or `:`, no chart veto | 62 | 84 | 0 |
| **a line starting *Table N*** | **70** | **90** | **0** |

The last gate was chosen **after** seeing these boxes, so its 90 and 0 are the least trustworthy
numbers here. The 14 other boxes it removes are seven framed text boxes in one tutorial, three
diagram boxes, two arrays drawn in a figure, a bar chart and a legend.

## Still wrong in the third version

Found by reading every page, and left unfixed:

- `dilated_conv_yu_2015` page 12: the page's header rule pairs with the table's bottom rule, and
  **half a page of running text goes into the table**. The worst fault left; the build needs a
  guard and a test for it. On page 8 of that paper and page 14 of `nmt_attention_bahdanau_2014`
  the box also starts at the page's header rule, with no prose in between.
- `mpnn_gilmer_2017`: pages 6, 8, 12 and 13 each have a table nothing is boxed for.
- Rows cut off below the last rule taken: `mpnn_gilmer_2017` (one table keeps two rows; several
  lose *Average*), the last row of a table on `nmt_attention_bahdanau_2014` page 7, the second
  half of a table on `vlae_chen_2016` page 9.
- Rotated column heads above the rules are left out (several pages of `dilated_conv_yu_2015`).
- `identity_mappings_he_2016` page 12: one table set in two halves becomes two.
- A table made of pictures is rejected as a chart (`relation_networks_santoro_2017` page 14).
- Not covered at all: merged cells, tables with no horizontal rules, scans, documents other than
  machine-learning papers.

## Options

1. **The finder between rules (chosen).** Geometry the page already gives, no model, no new
   dependency, faster than today's pass. It reads only ruled tables.
2. **pdfplumber's `text` strategy.** On the spike's held-out pages it found something on 8 of 21
   pages with a table, and the exact count on 7 of 24; the first version of this finder, 20 of 21
   and 19 of 24.
3. **Both passes, merged.** On these papers every page where today's pass finds something also has
   a box from the finder, and 11 of today's 25 are not tables. A merge rule would have nothing to
   be tested on.
4. **Leave tables to the layout-aware extractor (session 6).** It may read more (merged cells,
   unruled tables), but it is not proved to run here, and it would be a second track a person
   chooses per document. Indexing would keep its 14 boxes on tables where the finder has 90.
5. **A local vision model.** Copies values well, but needs a model the app does not ship and reads
   differently on each one (the spike's verdict: later).

## Compared with 0.9.0 session 6

They are not rivals. Session 6 is a spike on a slower, per-document track; this changes what every
PDF gets at indexing.

| | this finder | session 6's extractor |
|---|---|---|
| reads | every PDF, at indexing | documents a person picks |
| proved to run in the installed build | uses PyMuPDF, already shipped | the question of the spike |
| ruled tables | yes | expected |
| merged cells, unruled tables, columns, reading order | no | what it is for |

The extraction review ranked *a table drawn as text* as an in-depth fault. This moves the ruled
part of it to the fast track. **If accepted, session 6 judges its candidate on what is left** (the
list above and the remaining warned pages), so its kill criterion should be written after this
lands.

## Consequences

**The cost.**

- **Passage text changes, so every PDF is read again.** The PDF fingerprint covers the table pass
  (spec rule 4), so every PDF reads as *changed*: extraction (14.7 s mean per document,
  `docs/performance.md`) plus re-chunking and re-embedding. At 10,000 documents extraction alone is
  about 41 hours. Inside 0.9.0 this is the re-read already announced; released later it is a second
  one, and the CHANGELOG's *Install* note must say so.
- **More text in the passages, and some of it twice**: the extractor's flattened table stays, and
  the markdown table is added (4.6 % more characters here). This can move retrieval. No locked
  setting changes, but the public and private eval sets are run before and after, as ADR-068 did,
  and a fall is reported before anything merges.
- **Paid figure descriptions** are not touched. A document keeps its identity across the re-read
  (ADR-047), so what is keyed to it stays.
- **A wrong cell is worse than missing structure**: a value under the wrong column reads as fact.
  The numbers above bound it on simple tables only.

**Effect on `docs/specs/ingestion-record.md`** (to edit when it is built, not now):

- *Hard constraint 1* holds: indexing, `scripts/extract_tables.py` and the splice share one pass.
- *Hard constraint 4*: the fingerprint drops pdfplumber's version for the finder's dependency
  (PyMuPDF). Found while reading it: `cache._table_fingerprint` hashes functions and plain
  constants, **not compiled patterns**, so a changed caption regex alone would not mark PDFs
  *changed*. The new module keeps its patterns as strings, with a guard test.
- *The record's shape* changes only with points 7 and 8: the `tables` section gains the pages of
  tables found but left out as uncertain, and the captions owning no table (caption and page, more
  precise than today's page list); `record_version` 3, and a warning `tables_uncertain` beside
  `tables_missed`. Without them it stays 2, and only the counts move.
- The marker `table-extracted-by: pdfplumber` names the wrong tool; `record.py` reads it, so both
  change together.
- *As built*, "A table block sits after the last page": ends if point 3 is accepted. Today's block
  is also **not** kept whole by the chunker (its marker does not match `TABLE_BLOCK_RE`, checked),
  so its passages carry the last page's number and can split mid-table.
- *Measured cost* of the splice (0.16–0.56 s per paper installed) is measured again on the
  installed build.

## Before it is built (point 4)

All 18 public papers are used, so the finder needs documents it was never adjusted on.

- **Documents:** 12 open-access papers under CC BY, from fields other than machine learning, three
  each from PLOS ONE, eLife, a BioMed Central journal and arXiv outside computer science. Taken by
  a rule fixed before looking (the first research articles of a stated date with at least one
  table), into a scratch folder, never into a library. Their names, addresses and sizes are
  listed before the download.
- **Frozen first:** the third version with the *Table N* gate, `frozen3.py`, sha1 `2c3a7b3701`.
- **Truth before the run:** the number of tables on every page naming one, and up to two full cell
  grids per paper, from renders.
- **Bars, proposed:** at least 85 % of tables boxed; at least 85 % of body cells in the right
  column; at most one box that is not a table per four papers; no box holding running text; and
  better than the current pass on each. A miss means fix and take new documents, or drop.

## Measured on unseen papers (2026-11-29)

**The run.** The owner allowed the download. The 12 papers (36 MB, all CC BY, published 2026-09-29
to 10-03): PLOS ONE `pone.0359542`, `.0359565`, `.0357768`; eLife 109426, 105146, 108588; BMC
Public Health `s12889-026-29675-1`, `-29630-0`, `-29728-5`; arXiv 2609.38503, 2609.40156,
2610.00322. BMC had nothing on 10-01, so the rule took the next days. The truth was written and
frozen (sha1 `47edd4e090`) before either pass ran: **86 table pieces** (a table continued over a
page counts on each page; 40 are in one eLife appendix) and 9 cell grids, 254 body cells (three
papers have no table under the grid rule). Truth by the agent, not checked by you. Then one run.

| bar | today's pass | finder | met |
|---|---|---|---|
| table pieces boxed, of 86 (85 %) | 2 | 34 (40 %); 34 of 46 without the eLife appendix | no |
| body cells in the right column, of 254 (85 %) | 0 | 168 (66 %) | no |
| boxes not on a table (at most 3) | 0 | 0 | yes |
| boxes holding running text (none) | 0 | 2 | no |
| better than today's pass on each | | | yes |

Of the 34, 18 sit cleanly in a box of their own. The rest: 12 share a box with the next table (6
boxes), 2 take in the paragraph below, 2 are partial. Time over the 12 papers (390 pages): 3.3 s
for the finder, 4.3 s for today's pass.

**Why, in order of size** (each seen on the pages, none fixed):

1. **Captions the page gate does not know** (49 pieces): eLife's *Appendix 1—table N* and *Key
   resources table*, and a 7-page notation table with no caption. Run on every page, the finder
   draws 19 boxes on the appendix's 40 pieces.
2. **Captions without `.` or `:`**: BMC writes *Table 2 Sociodemographic…*. The finder's caption
   test needs the punctuation, so it does not see the caption between two tables and joins them
   (6 boxes, 12 pieces).
3. **A box reaching the page's header or footer rule**: on two PLOS papers the last table's rule
   pairs with the footer rule, and the paragraph between enters the table, as on
   `dilated_conv_yu_2015` page 12.
4. **Cells set on two lines** become two rows: values with their interval below (BMC), long text
   cells (arXiv), wrapped labels. Of the 86 cells lost, 44 are in the eLife table the gate never
   read; most of the rest are cells like these.

Three BMC tables on one page are missed for a reason not traced. Also seen: three eLife funding tables and one arXiv table on pages that never say *table*, found
only by the finder run on every page, and outside the truth.

**Reading.** The rule holds up where tables look like the ones it was built on (arXiv: all 9
captioned pieces boxed cleanly, 29 of 41 cells); it breaks on house styles it never met. The four causes are
general, not one paper's quirks, so a second round is worth it, but its numbers need new papers
again.

## Second round: version 4 (2026-11-29, fitted)

You chose the second round. Version 4 adds, each behind a switch: captions read without `.` or
`:` and with an *Appendix N—* prefix or as *Key resources table* (a caption must be followed by
punctuation or a space and text, so a cell like *Fig. 4(a)* is not one); a page is read when one of
its lines starts with such a caption; two rules are not joined across a line of running text (one
cell of eight words or more over 60 % of the width); a line folds into the row above when it sits
in the tighter of two clearly different line gaps and fills fewer columns than that row; and
points 7 and 8 (the two strong checks, the caption tie). Measured on the 30 papers already used, so
**every number here is fitted**:

| | version 3 | version 4 |
|---|---|---|
| body cells, 14 demo grids (294) | 291 | 291 |
| body cells, 9 grids of the first unseen papers (254) | 168 | 234 |
| first unseen papers: table pieces with a box, of 86 | 34 (by eye) | at most 77 (upper bound; changed pages read by eye) |
| boxes holding running text / joining two tables | 2 / 6 | 0 / 0 |
| boxes not on a table, all 30 papers | 0 gated, 14 ungated | 0 |
| tables set aside as uncertain | – | 4 demo, 1 first-unseen |
| captions owning no box | – | 30 demo, 15 first-unseen (was 47) |

The 39 changed pages were all read. What got worse: a BMC table is cut after its header because a
long row label reads as running text, and one demo table whose cells are sentences
(`nmt_attention_bahdanau_2014` page 15) is split and set aside as uncertain, which the record would
say. Still not read: continuation pages that carry no caption, and the uncaptioned notation table.
Version 4 is frozen (sha1 `a45eccb018`) for a second unseen set: 12 new CC BY papers from
Scientific Reports, Frontiers in Psychology, Nature Communications and arXiv astrophysics, chosen
by the same rule (MDPI and PeerJ, the first choices, refuse scripted downloads).

## Second unseen set (2026-11-29, version 4, one run)

**The run.** You allowed the download. 12 CC BY papers (33 MB, 170 pages): Scientific Reports
`s41598-026-75061-7`, `-76813-1`, `-72569-w`; Frontiers in Psychology `fpsyg.2026.2008072`,
`.1890841`, `.1910559`; Nature Communications `s41467-026-78281-7`, `-77835-z`, `-78393-0`; arXiv
2610.39629, 2610.40685, 2610.40766. Truth written and frozen first (sha1 `fa6b2af2bc`): **44 table
pieces**, 19 of them in one Frontiers paper, and 6 cell grids (137 body cells; left out, with
reasons in the truth file: 4 papers with no table of 12 rows or fewer, one table of subscripted
formulas, one sideways table). Version 4 frozen (sha1 `a45eccb018`). Then one run; every box
read by eye.

| bar | today's pass | version 4 | met |
|---|---|---|---|
| table pieces boxed, of 44 (85 %) | 12 | 42 (95 %); 37 kept in the passages, 5 set aside as uncertain | yes; 84 % if only kept ones count |
| body cells in the right column, of 137 (85 %) | 8 | 115 (84 %) | no, by one cell's share |
| boxes not on a table (at most 3) | 0 | 1 | yes |
| boxes holding running text (none) | 0 | 1 (the same box) | no |
| better than today's pass on each | | | yes |

Of the 42, 29 sit cleanly in a box of their own; 4 are doubled by a second box nested inside; 4
two-panel tables come out as two boxes each (each panel whole); 5 are set aside as uncertain.
Version 3, run beside it, places the same 115 cells but draws fewer boxes on the Frontiers papers
(17 against 31 kept on pages with a table; not read by eye). Time: 1.8 s for version 4 over the 12 papers, 3.8 s for today's
pass.

**Per kind of table** (idea 1):

| kind (papers) | pieces | boxed | clean | cells |
|---|---|---|---|---|
| gridded (Scientific Reports) | 10 | 10 | 8 (2 doubled) | 47 / 47 |
| a rule under every row (Frontiers, Nature Communications) | 29 | 29 | 20 (2 doubled, 4 split, 3 uncertain) | 32 / 45 |
| ruled across only (arXiv) | 4 | 3 | 1 (2 uncertain) | 36 / 45 |
| sideways (Nature Communications) | 1 | 0 | – | – |

**What went wrong, seen on the pages:**

1. **A box nested in a box** (4 tables): rules under a spanning header form a second group inside
   the table, so its rows enter the passages twice. Fix: drop a box inside a kept box.
2. **The prose check sets aside real tables** whose cells are sentences (5: a model-settings table,
   a sensitivity table, two dense astronomy tables). Said in the record, never silently wrong, but
   lost from the passages. Fix: a long cell counts as prose only when it spans the box's columns.
3. **Two columns of running text boxed as a table** (Nature Communications, page 5): the prose
   guard looks for one wide cell, and two columns split into two. The one box that breaks a bar.
4. **Sentences read as captions**: *Table 13 reports…* starts a line, so 6 captions "owning no
   table" are false warnings. Fix: a caption is followed by a full stop, colon or a label, not by a
   verb; or a caption line must be set apart from running text.
5. **Missed**: the sideways table (expected, untested kind) and a REVTeX table ruled only at top
   and bottom (`2610.40766` page 4), not traced.
6. **Cells lost**: wrapped text cells in a rule-under-every-row table, where the row gap is wide.

**Reading.** On house styles it was not built from, version 4 finds nearly every table and keeps
its errors mostly visible (5 set aside, said). It still doubles some tables silently and kept one
box of running text, both of which the build must fix. This was the first fair test of points 7
and 8: the checks caught no bad box here (the one bad box passed them) and set aside 5 good tables,
so as written they cost more than they save on this set; the fix in cause 2 is what makes them
pay.

## Your six ideas (2026-11-29), weighed

Passed on by the spike session at your request. Points 2 and 3 were measured the same day, in
scratch code, on boxes already classified by eye; **the checks were written after seeing those
faults, so these counts are fitted.**

**1. Measure per kind of table.** *Recommended:* yes; the next round reports every count per kind.
What the 30 papers (18 demo, 12 unseen) hold:

| kind | covered by | how it went |
|---|---|---|
| ruled across only (booktabs style) | most demo papers; the 3 arXiv papers | good |
| a rule under every row | PLOS, BMC, the eLife appendix | found, but joined or overrunning (causes 2, 3) |
| fully gridded | a few in each set | found; today's pass also finds these |
| split over two or more pages | eLife appendix, *Key resources*, the arXiv notation table | each page alone; never joined |
| cells set on two lines | BMC, arXiv | cells lost (cause 4) |
| made of pictures | one demo table | rejected as a chart |
| **no lines at all** | none seen | **untested; the rule cannot find them** |
| **sideways pages, scans, financial reports, books, slides** | none | **untested** |

**2. Check every table, deterministically.** *Recommended:* yes, as point 7, with two checks now:
**a prose-sized cell** (over 80 characters) and **a caption line inside the box** (two tables
joined). On the 29 gated boxes of the unseen papers they flag all 8 bad boxes (2 with a paragraph,
6 joined) and 1 of 18 clean ones (a long table note); on the demo papers, 2 of 90 real boxes and 6
of the 14 others. Not caught: 2 partial boxes and 1 duplicate. Two weaker checks, **a numeric
column holding text** and **ragged rows**, flag 10 more of the 18 clean boxes (section rows, and
cells on two lines, which are real damage), so they go into the record's detail, not into a
warning, until measured on their own. *Every word in exactly one cell* holds by construction for
this finder; it becomes a real check once a second finder exists (idea 4). *As many tables as
captions* is today's `tables_missed`, made precise by idea 3.

**3. Tie each table to its caption.** *Recommended:* yes, as point 8. A caption (*Table N*,
*Appendix N—table N*, *Key resources table*, punctuation optional) owns the nearest box sharing its
columns within three lines. Measured as the only gate: demo, 77 of 90 real boxes kept (13 lost:
captions set beside the table or above rotated heads) and 0 of 14 others; unseen, 42 boxes kept
(the page gate kept 29: the appendix is read now) and 0 of 3 non-tables. Since both the tie and the
page gate kept no non-table on either set, keeping a box either one accepts keeps 90 of 90 on the
demo papers and at least 42 on the unseen ones. Captions owning no box: 30 demo, 47 unseen, each a
warning that can name the table.

**4. More than one finder, keep the one that passes.** *Recommended:* not in this change. Today's
pass found nothing here the rule missed (on every page where it boxed a real table, the rule boxed
that table too; 2 of 86 unseen pieces), so it would add time for no table seen. Revisit with a set of
tables without lines, where a column-alignment finder is the candidate, and only once the checks
of idea 2 exist to choose between finders.

**5. Hand truth as permanent fixtures.** *Recommended:* yes, in the build: the 23 cell grids (14
demo, 9 unseen) with one-page PDF extracts, measured by a test that fails on a drop, as locked
settings are. The unseen papers are CC BY, so extracts can ship with their attribution; each demo
paper's licence is checked before its page is committed (the repository is public).

**6. Scans and irregular tables go to session 6.** *Recommended:* yes. Session 6 is judged on the
same truth, the untested kinds of idea 1 first. A local model only for tables that fail the checks, as a
separate layer a person inspects (ADR-043), after session 6 (ROADMAP row 25).

## As built (2026-11-30, uncommitted, for your review)

**What is in the code.** `ingest/table_rules.py` is the finder (version 5 below), pure geometry
over a PyMuPDF page; every threshold is a named, structural constant and every pattern a string,
so the PDF fingerprint sees a change (`cache._table_fingerprint` now hashes `table_rules` and
PyMuPDF's version instead of pdfplumber's). `ingest/tables.py` keeps its calls (`extract_tables`,
`extract_tables_from_pages`, `splice_tables`) and adds `find_tables`, which also returns the pages
read, the tables left out as uncertain and the captions owning no table. Each page's tables are
spliced on that page after its caption, in a `<!-- table:rules:page=N:begin -->` block the chunker
keeps whole (point 3); a cache's older end-of-document block is stripped. Indexing
(`cache._splice_tables`) writes these into the table record (`.tables.json` version 2).
`regions.table_candidate_pages` no longer chooses table pages (point 2). pdfplumber stays a
dependency for two scripts (point 6).

**Version 5: the three fixes and two more**, measured against version 4 on the 42 papers used so
far (fitted numbers, all pages read by eye where anything changed):

| | version 4 | version 5 |
|---|---|---|
| body cells, first unseen set (254) | 234 | 254 |
| body cells, second unseen set (137) | 115 | 120 |
| body cells, demo grids (294) / false tables on 10 control pages | 291 / 0 | 291 / 0 |
| tables set aside as uncertain (demo, first, second set) | 3, 1, 5 | 0, 0, 1 |
| captions owning no table (demo, first, second set) | 30, 15, 7 | 13, 10, 4 |
| boxes of running text kept | 1 | 0 |

The three you approved: a box inside another box is dropped (the four doubled tables); a long
cell is running text only when it is alone on its row (the five tables of sentences come back);
*Table 13 reports…* is not a caption (after the number: punctuation, or a capital or a bracket).
Two found while testing them: two or three columns of running text between rules stop a table
(the Nature Communications page), and Roman table numbers before punctuation (*TABLE I.*) are
captions, which is why the REVTeX table was missed; it is now found (5 of 9 cells). **Worse in one
place:** `nmt_attention_bahdanau_2014` page 15, a table whose cells are sentences, is now three
partial boxes kept instead of being set aside.

**The record** (`record_version` 3): the `tables` section gains `uncertain_pages` and
`captions_without_table`; a page whose table was set aside is no longer also counted as missed; a
new warning `tables_uncertain` (*Page N has a table whose columns are uncertain, left out of the
passages*) reaches the document page, the Library summary (a row shown only when not zero) and
the indexing list. **Departs from point 8:** a caption owning no table is kept in the record's
detail, and `tables_missed` still names pages, not captions; a warning by caption would show the
false ones the sentence fix left (13 on the demo papers).

**Fixtures (idea 5).** Fifteen pages from the two unseen sets (CC BY, credited in
`tests/fixtures/tables/README.md`) are kept as what the finder reads (words, strokes, image boxes;
17–338 KB each, no PDF), with their cell truth and the cells placed at the build (374 of 391);
`tests/unit/ingest/test_table_fixtures.py` fails on a drop. The finder's rules have their own tests
on drawn pages (`test_table_rules.py`). A one-page PDF extract was tried first: the embedded fonts
made four pages over the repository's 500 KB limit.

**Not done, and owed before this is accepted:** the splice's cost on the installed build; a
re-read of a real library to see the record's counts; your check of the truth files. (The private
eval set before and after was run on 2026-11-30: retrieval unchanged, answers within noise.)

### The public eval before and after (2026-11-30)

Two new data homes of the 28 public papers, one indexed with the code at `f27051e` (before),
one at `08d2556` (after); the app's chat path, the eval panel's two local models (`llama3.1:8b`,
`qwen2.5:7b`), three trials each, $0. Three families: the public single questions (18 scored), the
conversations (8), and **9 table questions** written for this before either run (8 new, from
tables in 6 of the papers, plus the repository's one table case). Mean over the trials, trial-mean
standard deviation in brackets:

| family | score | llama3.1:8b before → after | qwen2.5:7b before → after |
|---|---|---|---|
| tables (9) | `contains_all` | 0.611 (0.056) → **0.731** (0.080) | 0.509 (0.080) → **0.611** (0.056) |
| | `rank_mrr` | 0.944 → **1.000** | 0.944 → **1.000** |
| public (18) | `contains_all` | 0.821 (0.032) → 0.836 (0.079) | 0.934 (0.024) → 0.921 (0.016) |
| | `rank_mrr` / `recall@10` | 0.958 / 1.000, unchanged | 0.958 / 1.000, unchanged |
| conversation (8) | `contains_all` | 0.868 (0.156) → 0.833 (0.072) | 0.806 (0.024) → 0.833 (0.042) |
| | `recall@10` | 1.000 → 1.000 | 0.875 → 0.958 |

**Reading.** Table questions are answered more often with both models, and the right paper ranks
first on all 9 (one, the dropout paper's translation table, ranked second before). By question,
over both models: RNNsearch-50's BLEU went from 0.17 to 1.00, the COCO mAP from 0.75 to 0.92 and
the pre-activation errors from 0.92 to 1.00; Deep Speech 2's BatchNorm WER fell from 0.75 to 0.67;
two questions score 0 on both sides (the models do not give the RMC and dropout-paper values even
with the table retrieved). The public and conversation families move within their trial noise,
with retrieval unchanged or slightly better, so **no regression is seen**. Bounds: 9 table
questions on 6 papers, written by the agent from tables on pages the finder was developed on, so
the table gain is optimistic; three trials; two small local models; one machine. Indicative, not
a verdict. The runs are in a scratch DuckDB outside the repository (`C:\Projects\eval-071-runs.duckdb`).

### Cost on the installed build (2026-12-02)

The engine frozen from `6f75916` indexed the 52 public-corpus papers (1,057 pages) into a new data
home: 52 of 52, 0 errors, 1,958 s. The splice took a median 0.28 s a paper (0.07-4.7 s, 23.6 s in
all), about 1.2 % of the run, against 0.16-0.56 s for pdfplumber's splice on three short papers
(2026-11-28). The slowest papers are full of plots: the continuation check builds every candidate
box on pages that set no caption, and `_is_chart` reads the page's drawings once per box. Detail
in `docs/performance.md` § Ingest.

The same day the finder was changed to read each page's words and drawings once: on the same 52
papers in the dev venv the pass went from 18.4 s to 8.6 s in all (slowest paper 4.7 s to 1.3 s),
with the same result on every page. DEVLOG 2026-12-02 (3).

### Amended 2026-12-27: more captions, and some tables with none

Point 2 said only a page that sets a table caption is read. Three cases it missed, chosen by the owner
(ROADMAP row 27), are read since:

- ***TABLE I* alone on its line**, its title below (IEEE), and ***Supplementary Table 6***, *Extended Data
  Table 1*. In capitals only: a sentence can end a line on *Table I*.
- **A table with no caption**, when the page itself is clear about it: heads between the first two rules,
  every column headed and none by a number, most rows filling two cells or more, no more rules than one a
  row (`table_rules._needs_no_caption`). Run without this test, the finder also boxed code listings,
  algorithm boxes, plots' grids and prompt boxes on such pages.
- **A cell's next lines under its own head** no longer end a table that has no foot rule.

On the 52 public papers: 293 tables before, 299 after, none lost and none changed. Five of the six have no
caption: three funding tables of eLife papers, a page of a long notation table, a small table in an
appendix. The scorer counts four as *false* and three as *stray*, because the truth and the XML leave such
tables out; looked at one by one, they are tables. Pieces found went from 128 to 129 of 130; the 15 grids
(387 of 391) and the XML cells (0.95) did not move.

## Confidence

**Low to moderate.** The gap to today's pass is large and has now held twice on documents the rule
was not written from (second version, 191 of 207 cells against 70; third version on the 12 unseen
papers, 34 pieces and 168 cells against 2 and 0; version 4 on 12 more, 42 of 44 pieces and 115 of
137 cells against 12 and 8). Version 4 meets two of the four bars and misses two narrowly, on one
family of documents (journal articles), with truth written by the agent and not checked by you.

**Reproducing:** scratch scripts, hand truth and the box listing are outside the repository, in
`%APPDATA%\Claude\side-session-notes\local_c04e5662-…\table-finder-v3\`.
