<!-- status: active · updated: 2026-12-27 (more captions, tables with none); 2026-12-10 (a table is no longer cut at its header rule: U09 and U08 re-measured); 2026-12-07 (created: the table finder measured at 5ef6ae4 with the scorers and truth moved into the repository) · class: living -->

# PDF tables

Does indexing find a PDF's tables, and does it put each cell in its column? Measured on 24
open-access papers whose tables were counted by hand before any table finder ran on them, and
on the 18 of them whose publishers' XML gives every cell.

## How it is read

The table finder (`ingest/table_rules.py`, ADR-071) is geometry over the PDF page, with no model:

- **Which pages.** Indexing reads a page when it sets a table caption (*Table 3*, *TABLE IV.*,
  *Supplementary Table 6*, *TABLE I* alone on its line), or when its first table carries on one from
  the page before. A sentence such as *Table 3 shows…* is not a caption. On any other page only a table
  whose heads fill every column, between its first two rules, is kept.
- **What a table is.** The stretch between horizontal rules of one width with no caption between
  them. A stretch holding curves, slanted strokes or a picture is a chart. Lines just above the
  top rule that look like column heads are taken in. A table with no rule at its foot is read
  too, and two or three columns of running text between rules stop a table.
- **Cells.** A line is cut into cells at wide gaps, at drawn verticals and between two
  neighbouring numbers; a cell set on two lines stays one cell; cells are then put in columns.
- **Checks.** A table with running text inside it, or a lone sentence-sized cell, is set aside
  as *uncertain*: it stays out of the passages and the extraction record warns about its page.
  A caption that owns no table is kept in the record's detail.
- **Where it goes.** Each kept table becomes a markdown grid spliced into the cached markdown on
  its own page, after its caption (`ingest/tables.py`). The PDF's own text of the table stays
  where it was (ADR-043). A long table is cut into row groups, each carrying the caption and the
  header row (ADR-072; measured in [passages.md](passages.md)).

Not handled: tables with no horizontal rules at all, tables printed sideways, merged cells (a cell
spanning two columns lands in one), scanned pages.

## How it is measured

**The set.** The 24 *unseen* papers of the PDF set ([manifest](corpus/pdf-unseen.yaml)), all
CC BY, chosen by a fixed rule: per source, recent research articles in ID order, the first three
whose full text holds a table. The first 12 come from PLOS ONE, eLife, BMC Public Health and
arXiv; the second 12 from Scientific Reports, Frontiers in Psychology, Nature Communications and
arXiv. Each set was picked and truthed before the finder ran on it.

**Three measures, each against its own truth:**

| Measure | Truth | What counts |
|---|---|---|
| Pieces | [`truth/pdf-tables/unseen.yaml`](truth/pdf-tables/unseen.yaml): table pieces per page, 130 in all, written from page renders before any finder ran | A piece is one table on one page. *Boxed*: pieces on a truth page that the finder found, kept or set aside, at most the truth's count on that page. *Kept*: the same, counting only tables that reach the passages. *Extra*: boxes beyond the count. *False*: kept tables on a page the truth says holds none (the truth read every page that mentions "table"). |
| Cells in the right column | [`tests/fixtures/tables/grids.json`](../../tests/fixtures/tables/grids.json): one small table per paper, 15 papers, 391 body cells, written by hand | Each truth body row takes the found row that places most of its cells at their own column index; the found table on that page that places most is scored. The same definition as the finder's unit test, which replays these 15 pages from a recording; here the whole PDF is read as indexing reads it. |
| Cells against the XML | The publishers' JATS XML of the 18 journal papers (`fetch jats`), 102 tables | Each kept table goes to the XML table it shares most cells with, so a table split over pages is scored as one. An XML table is *found* when its tables hold at least half its cells. Cell recall and precision over all XML tables; *shape* (rows by columns) for tables found in one piece. |

Cells compare after a normal form: Unicode NFKC, the dash family made one dash, spaces and
commas removed. Each scorer is in [`measure/pdf_tables.py`](measure/pdf_tables.py); the XML
reading is in [`measure/jats.py`](measure/jats.py).

**Apart:** [`truth/pdf-tables/eval-pages.yaml`](truth/pdf-tables/eval-pages.yaml) counts the
pieces on 27 pages of 15 arXiv papers of the eval collections. Those pages were chosen from the
finder's own output (captions that owned no table; pages where the record warned of a missed
table) and read after it ran, so it is **not blind** and checks those pages only.

## Results

**At 2026-12-10**, after the header-rule fix (below), one run (the finder is deterministic), 39
papers in about 10 seconds:

| Set (papers) | Pieces | Boxed | Kept | Set aside | Extra boxes | False tables | Captions owning no table |
|---|---|---|---|---|---|---|---|
| First unseen set (12) | 86 | 85 | 85 | 0 | 3 | 0 | 7 |
| Second unseen set (12) | 44 | 43 | 43 | 0 | 4 | 0 | 3 |
| Eval pages, not blind (15) | 27 | 25 | 25 | 0 | 3 | – | 5 |

| Cells | Right column | Of |
|---|---|---|
| First unseen set (9 grids) | 254 | 254 |
| Second unseen set (6 grids) | 133 | 137 |
| All 15 grids (the unit test's floor is 374) | 387 | 391 |

**Against the XML** (18 papers): 99 of 102 tables found; cell recall 0.95 (5,472 of 5,751),
precision 0.95; shape equal on 79 of 85 tables found in one piece; no kept table shares no cell
with an XML table.

**More captions, and tables with none, 2026-12-27** (against `0cde9f8`'s run, identical papers).
Pieces 128 to 129 of 130 (U10 p. 108, a page of a long notation table). No table read before was lost
or changed; the 15 grids and the XML cells are the same. *False* went from 0 to 4 and *stray* from 0 to
3: the funding tables of U04, U05 and U06 and a small table of U12. All four are tables, seen on the
page; the truth, written from the pages that say *table*, does not count them, and is left as it was.
The table above is the run of 2026-12-10.

**The header-rule fix, 2026-12-10** (against `5ef6ae4`'s run, identical papers). Two changes:
a single wide line among a table's rows, with rows as its neighbours, is the table's own label and
no longer ends the table at its header rule; and rows of figures lined up with the heads, with no
foot rule, end at the note set straight under them instead of being dropped. Only two papers
moved: U09 from 221 to 305 of its 307 XML cells (its Table 1 whole), U08 from 518 to 588 of 638
(the main parts of its Tables 7 and 9, which now come in two pieces each: 2 extra boxes). XML
cell recall 0.92 to 0.95; boxed pieces, the 15 grids (387 of 391) and the quick subset unchanged;
lonely captions 12 to 10.

By table style, second set (12 papers):

| Style (papers) | Pieces boxed | Cells in the right column |
|---|---|---|
| gridded (3) | 10 of 10 | 47 of 47 (2 grids) |
| a rule under every row (5) | 29 of 29, 4 extra | 45 of 45 (2 grids) |
| ruled across only (3) | 4 of 4 | 41 of 45 (2 grids) |
| printed sideways (1) | 0 of 1 | no grid |

**How it got here.** The blind numbers are the first runs, before anything was fitted to these
papers (ADR-071): the third version boxed 34 of the first set's 86 pieces and placed 168 of 254
cells; the fourth boxed 42 of the second set's 44 pieces and placed 115 of 137 cells. Version 5
(built 2026-11-30) and the fixes of 2026-12-01 to 12-04 (continued tables, tables with no foot
rule, a cell on two lines, a table's own foot rule, stacked values) and of 2026-12-10 (the header
rule) were made after reading these papers, so **today's numbers on them are fitted**, not blind.

**The quick subset** (`--quick`, 8 papers, about 9 seconds): 68 of 69 pieces, 8 of 8 on the
eval pages, 163 of 163 cells, 60 of 61 XML tables, cell recall 0.96.

## Limitations

**Of the finder**, by what the scores show:

- **A table in two pieces on one page.** U08's Tables 7 and 9 are each a table and a sub-table
  of detailed results, one table in the XML: the finder boxes both, as two tables. U08's Table 5
  still loses most of its cells across a page (0.40).
- **Missed pieces:** the table printed sideways (V08); a long table's middle page (U10 p. 108,
  read since 2026-12-27); on the eval pages, a table of example passages (DPR p. 13) and a table of image questions
  (relation networks p. 14), both with sentence-sized cells.
- **Too many boxes** (7 extra): V05 pp. 8 and 9 hold two table pieces each and get four boxes
  each; U07 p. 10 gets one box too many; U08 pp. 9 and 10 (above).
- **Captions owning no table** (10): 7 are eLife's *Continued on next page* lines, whose table
  piece is boxed, so record noise; the others sit on pages whose table was cut short or missed.
- **Merged cells** land in one column; **unruled tables** and **scans** are not read at all, and
  the set holds too few of them to measure.

**Of the measure:**

- **The truth was written by the agent that built the finder** and no person has checked it.
- **No longer blind** on these papers (see *How it got here*). A blind number needs a new set,
  truthed and frozen before the finder runs on it.
- **Pieces count boxes, not their completeness;** cells are checked on one small table per paper
  and, through the XML, on the 18 journal papers only. The 6 arXiv unseen papers have pieces and
  grids but no XML.
- **The XML is not the page:** table notes and an eLife key-resources table's links are cells in
  the XML and not in the PDF grid, which keeps recall below 1 even for a perfect read.
- **The 28 arXiv eval papers** have truth on 27 chosen pages only.

## What could improve

- **Join two boxes under one caption** on one page when their columns line up (V05, U07, U08).
- **A long table whose cells wrap** on every line can leave no gap common to its rows, and is
  read as one column and dropped (seen outside this set, 2026-12-10).
- **Sideways tables:** read a page whose words run vertically as rotated.
- **Unruled tables:** columns of aligned numbers under a caption, with no rule; the set needs
  examples first.

## Next steps

1. ~~The header-rule fix~~ (done 2026-12-10, above).
2. A third unseen set, truthed and frozen before the finder runs, for a blind number again,
   picked by the same rule from new sources.
3. A person checks a sample of the truth (a few pages per publisher) and records what changed.
4. Join and rotate (the two items above), one change at a time, each with a before and after.

## Re-run

```bash
uv run python -m evals.ingestion.measure fetch pdf        # the 52 PDFs, hash-checked
uv run python -m evals.ingestion.measure fetch jats       # the 18 publishers' XML files
uv run python -m evals.ingestion.measure pdf-tables --quick        # 8 papers, about 9 seconds
uv run python -m evals.ingestion.measure pdf-tables <label>        # all 39, about 30 seconds
uv run python -m evals.ingestion.measure pdf-tables <label> --compare <earlier label>
```

Nine of the unseen papers come from Springer Nature, whose site answers a script with a bot check:
save them by hand from the URL in the manifest into `<corpus>/pdf/unseen1/` or `unseen2/`, then
`fetch pdf --verify-only` checks their hashes. `--table-rules FILE` finds with another copy of
`table_rules.py` (a `git show HEAD:` copy, for a before and after on identical papers);
`--only KEY ...` scores some papers. Results go to `<corpus>/outputs/pdf-tables-<label>.json`.
