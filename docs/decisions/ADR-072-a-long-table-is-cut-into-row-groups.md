<!-- status: active · updated: 2026-12-07 (point 5 amended to "in this change" after the retrieval measure); 2026-12-07 (built, uncommitted; retrieval not yet measured); 2026-12-07 (accepted as recommended, all six points); 2026-12-07 (proposed) · class: append-only -->

# ADR-072 — A table longer than a passage is cut into row groups, each with its caption and header

- **Status:** **accepted** (owner, 2026-12-07, all six points as recommended). Proposed the same
  day by Claude Code; the numbers below come from a prototype run on the public set's stored text.
  Built the same day (*As built*, uncommitted); the retrieval measure is still to run.
  **Amended** the same day (owner): the measure showed row groups alone lose row-level
  retrieval, so point 5 is reversed to *in this change* (*Amendment*, below).
- **Date:** 2026-12-07
- **Deciders:** owner + Claude Code
- **Builds on:** the chunker's table rule (`ingest/chunking._table_aware_parents`, DEVLOG
  2026-06-06: a framed table is one passage, bound to its caption), ADR-071 (PDF tables framed on
  their page), the text readers' framed tables (DEVLOG 2026-12-07 (2)), the owner's call of
  2026-12-07: wide tables with paragraph cells get a change of their own.
- **In one sentence:** a framed table is kept as one passage whatever its length, so 40 tables of
  the public set already run past the 2,000-character passage and one reaches 9,700; cut each into
  groups of whole rows that fit a passage, repeating the caption and the header row in every group.

**To decide** (each with a recommendation):

1. **Cut a table longer than a passage into row groups.** *Recommended:* yes. Each group carries
   the caption, the frame markers, the header row and its separator, then as many whole rows as
   fit `PARENT_CHUNK_SIZE`. The size itself is a locked setting and does not change; the rule only
   stops a table from ignoring it. A table that fits stays exactly as today.
2. **A single row longer than a passage.** *Recommended:* the row is the smallest piece and is
   kept whole, so that group runs over the size. On the public set no row of a framed table does
   today; with point 3, FAIR's rows would (2,000 to 3,600 characters, against 21,500 for the whole
   table). The alternative is to write such a row as labelled cells (*Column: text*) and cut it as
   prose: bounded, but a second way of writing a table, so not yet.
3. **The text readers' 500-character cell rule.** *Recommended:* once point 1 is built, a DOCX,
   ODT, HTML or EPUB table of **three or more columns** is framed whatever its cell lengths; a
   two-column table with a long cell stays text (label then paragraph reads as well as a grid,
   13 of the 19 DOCX cases). The PDF finder's `MAX_CELL_CHARS` is a different thing, a check that
   a box is not running prose, and stays.
4. **Where the source viewer points.** *Recommended:* each group's span in the cached text runs
   from its first row to its last row, computed while cutting. A group repeats the header, so its
   text is not a substring of the cache and `locate_span` cannot find it.
5. **The small passages inside a group.** *Recommended:* not in this change. The 400-character
   pieces that are embedded hold rows without the header, today and after; giving each the header
   changes what is embedded, which is a retrieval experiment of its own.
   **Amended 2026-12-07:** in this change, after the measure; see *Amendment*.
6. **When.** *Recommended:* in 0.9.0. The chunker is not in the extraction fingerprint, so a
   change to it reaches a document only when that document is read again; 0.9.0 already re-reads
   every PDF, DOCX, ODT, HTML and EPUB once.

## What it does to a real table (V10, a public arXiv paper, `pv-071-cost` cache)

V10's *Table 1* lists 57 galaxies over a page. Today the caption and the whole grid are **one
passage of 9,711 characters**, cut into 30 embedded pieces. A piece in the middle reads:

```
| LEDA 1829531 13.4248 28.2166 LEDA 1564718 150.9724 18.6114 | 0.076 −20.52 ± 0.007 …
```

When a question matches that piece, the answer prompt receives all 9,711 characters, about five
passages' worth, for one row.

Cut at 2,000 characters, the same table is **8 passages of 1,817 to 1,978 characters**. The third
begins:

```
**Table 1.** Coordinates, redshifts, and photometric and environmental properties of the cores. …
<!-- table:rules:page=6:begin -->
<!-- table-extracted-by: rules page=6 table=1 -->
| Name RA Dec. | 𝑧 𝑀𝑔,core 𝑀𝑟,core 𝑀𝑧,core log 𝑀★,core 𝑅e,core | 𝑅90,core | log 𝜇★,core … |
| --- | --- | --- | --- |
| LEDA 4547778 174.3069 23.2894 | 0.049 −18.44 ± 0.009 …
```

The question now gets the caption, the column names and the rows near the match. (The merged
columns are ADR-071's reading of this page, not this change.)

## Measured (prototype, 2026-12-07)

On the 53 public papers' cached text and the 32 files of the format set, 317 framed tables:

| | Tables | Over 2,000 | Over 4,000 | Longest |
|---|---|---|---|---|
| PDF (53 papers) | 185 | 26 | 2 | 9,156 |
| DOCX (12) | 80 | 9 | 2 | 6,442 |
| ODT (6) | 22 | 2 | 0 | 2,786 |
| HTML (8) | 8 | 3 | 2 | 7,069 |
| EPUB (6) | 22 | 0 | 0 | 1,645 |

Cut into row groups, the 40 long tables become 95 passages, at most 6 per table, median 1,817
characters, none over 2,000. With point 3, FAIR's three 10-by-5 tables (15,500 to 21,500
characters) would add about 30 passages, the six rows over 2,000 characters running over (point 2).

## Context

The rule that keeps a table whole (DEVLOG 2026-06-06) fixed a real fault: a grid cut across
passages lost its header, and the caption, which is what a question matches, sat in another
passage from the numbers. It assumed tables are short. Since ADR-071 and the text readers' tables,
the app frames far more tables, and some are long: results tables over a page, data-management
profiles with a paragraph per cell. The owner judged on 2026-12-07 that the wide ones deserve a
change of their own rather than staying text.

## Considered

- **Leave tables whole** (today). A long table costs the answer prompt several passages for one
  row, and the reranker scores a 400-character piece of it with no column names. It also keeps the
  text readers' cell rule, so a wide table of paragraphs stays text and its cells lose their column.
- **Cut long tables as prose.** The fault the 2026-06-06 rule fixed comes back: groups after the
  first have no header and no caption.
- **Labelled cells for every long table** (*Column: text* per cell). Bounded and readable, but a
  second form of the same table, and for a numeric grid much longer than the grid. Kept as the
  fallback point 2 may need.
- **A larger passage for tables.** A locked setting, and it only moves the edge.

## Consequences

- Answers to a question about one row of a long table get that row's group, with its caption and
  header, instead of the whole table.
- The record's table counts do not change: they count tables in the cached text, not passages.
- The cached text does not change; only how it is cut. ADR-043 holds.
- **To measure before accepting as built:** the public eval and `cases.tables.yaml`, plus new
  cases asking for a value in a long table's later rows (V10, U10, NPOS), before and after, with
  `--repeat`. Retrieval elsewhere should not move, since no other passage changes.
- Opens: a chunker change does not reach a library until its documents are read again (point 6).
  If the chunker changes outside a release that re-reads everything, it needs its own place in
  the fingerprint.

## As built (2026-12-07, uncommitted)

- `ingest/chunking._table_row_groups` cuts a framed block over `PARENT_CHUNK_SIZE` that has a
  header row above a separator; a block with none stays whole. `_table_aware_parents` returns
  each parent with its span when the cut knows it, and a piece inside a group is looked up in the
  cache within the group's span, or gets no offset (points 1, 2, 4).
- `extractors._is_docx_grid` frames a table of `WIDE_TABLE_MIN_COLS` (3) or more filled columns
  whatever its cells hold; DOCX, ODT, HTML and EPUB share it (point 3).
- Tests: `tests/unit/test_chunk_table_groups.py`; the DOCX long-table test now asserts groups.

**Measured on the public set** (53 papers' cached text, the 32-file format set re-read):

| | Table passages over 2,000, before | After | Longest after |
|---|---|---|---|
| PDF | 26 | 0 | 1,998 |
| DOCX | 15 | 11 (rows over a passage, point 2) | 3,335 |
| ODT | 2 | 0 | 1,972 |
| HTML | 4 | 0 | 1,996 |
| EPUB | 0 | 0 | 1,645 |

Uncut, the longest table passage would be 28,209 characters (a FAIR table, newly framed). The
readers' scores moved only on grids: DOCX 0.87 → 0.89 (FAIR 0.68 → 0.76, NPOS 0.66 → 0.76) and
U10's HTML symbol table 0.67 → 1.00; body text, headings and notes unchanged.

**Not yet run:** the retrieval measure *Consequences* names (the public eval, `cases.tables.yaml`
and cases on a long table's later rows, before and after). Until then this is built, not
accepted as built.

## Amendment — point 5 is in this change (2026-12-07, owner)

**The measure.** Retrieval only (hybrid search and rerank, no answer model, so one run is exact),
on three data homes indexed from the same 52 public PDFs and the NPOS and FAIR DOCX: *before*
(whole tables, `a5a1152`), *row groups* (`2efd80c`), and *row groups with point 5*. The PDFs'
cached text is identical in all three; the two DOCX differ only *before*, where point 3 had not
yet framed their wide tables. The last two homes hold identical text: only the cutting differs. Cases: the 18 public cases and
`cases.tables.yaml`, plus 9 written for this ADR asking for a value in a long table's later rows
(V09 ×2, U08, V10, U10, NPOS, FAIR ×3; the FAIR three need the profile named in the header).
"Value reaches the prompt" means every expected string is in the passages the answer would get.

| | Long-table cases: value in the prompt | at rank 1 | Longest passage | Public and table cases (19) |
|---|---|---|---|---|
| Before (whole tables) | 5 of 9 | 0 | 9,711 | 17 values, 11 at rank 1 |
| Row groups (`2efd80c`) | **1 of 9** | 0 | 1,995 | 17, 11 at rank 1 |
| Row groups with point 5 | **7 of 9** | 4 | 2,849 | 17, 12 at rank 1 |

Row groups alone lost four values that the whole tables had found: a 400-character piece of
rows, with no caption and no column names, no longer matched a question naming the table. With
the caption and header in front of each piece, those four come back at rank 1 (they were at
ranks 2 to 8), and two FAIR cases that no version had found come back (ranks 2 and 6). U10's
notation table and NPOS's glossary miss in every version: they are about how those tables are
read, not how they are cut. Public cases: same values and sources; the DPR table case moves from
rank 2 to 1.

**What point 5 does, as built.** Each embedded piece that lies inside a passage's framed table
carries, in front, the paragraph right before the frame (the caption, at most 300 characters)
and the header row, unless the piece already holds the header. By position, not by look: a
piece cut from inside a paragraph-sized cell holds no cell border and still gets it (a first
version gated on a cell border at line start lost FAIR research, rank 6 → miss). Prose pieces
beside a table get nothing. The prefix changes only what is embedded, keyword-indexed and
reranked: the answer reads the parent, offsets are taken on the piece's own text, and the
cached text is untouched (ADR-043). `ingest/chunking._table_piece_context`, `_table_region`.

**Answer level** (Ollama `llama3.1:8b`, `--repeat 3`, *before* against *row groups with point
5*, same cases; paired bootstrap over cases, 95%). Indicative: 9 cases, a small local model, and a
substring scorer that also credits an answer quoting the value while saying it is not there.

| | Expected values in the answer | Citation coverage |
|---|---|---|
| Long-table cases (9) | 0.33 → 0.43 (+0.09, [−0.09, +0.26]) | 0.61 → 0.86 (+0.26, [−0.01, +0.51]) |
| Public and table cases (19) | 0.86 → 0.85 (−0.01, [−0.05, +0.02]) | 0.88 → 0.91 (+0.03, [−0.01, +0.06]) |

Both long-table intervals touch zero, so the answer-level gain is not shown at n = 9; nothing
on the public cases moved. The retrieval table above is the evidence for the amendment.
