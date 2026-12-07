<!-- status: active · updated: 2026-12-07 (created: the section moved verbatim from evals/README.md; the seven-section report to complete) · class: living -->

# Metadata and warnings

Does the extraction record's metadata hold, and when a warning speaks, is there a fault?

> **This report is being rebuilt to the seven-section form** (the scorer and its truth are still in the local EDA folder). Until then its measured
> result is below as first written, and the other sections are empty.

## How it is read

To write.

## How it is measured

See *Results*.

## Results

When indexing reads a document it writes an *extraction record*, and the record raises warnings
(`ingest/record.py` `WARNINGS`): the reference list looks short, the year contradicts the
references, a page names a table that was not extracted, and so on. The document page, the queue
and the Library summary all show them. This section asks of each warning: when it speaks, is there
a fault, and when there is a fault, does it speak?

**The set.** The 52 public papers: the 28 arXiv papers of the eval and demo collections, and 24
recent open-access papers (18 journal, 6 arXiv) whose table truth was written before any table
finder ran on them. **The truth.** Reference lists counted by hand (exact for numbered lists, ±2
for author-year ones); titles and years from OpenAlex and the corpus manifest, with a printed title
taking precedence where the paper was retitled; table pieces counted per page; figures from the
publishers' XML (18 journal papers only). **The runs.** A fresh index at `fb8d4cf`, then a second
fresh index with the two fixes below, each scored once (2026-12-05). Intervals are Wilson 95% on
the counts. The unit is the document, except for tables (the page).

| Warning | Raised | Right | Wrong | Faults it missed | False alarms on documents with no fault |
|---|--:|--:|--:|---|---|
| Reference list short (any of the four) | 0 | – | – | 2 of 2 (lists short by 1 and by 2) | 0/48 (0–7%) |
| `year_before_references` | 1 | 1 | 0 | 4 of 5 | 0/47 (0–8%) |
| Title (`title_is_boilerplate` or `title_not_on_first_page`) | 0 | – | – | none to find | 0/50 (0–7%) |
| `tables_missed` (pages), at `fb8d4cf` | 8 | 2 | **6** | 2 of 4 | precision 2/8 (7–59%) |
| `tables_missed` (pages), fixed | 2 | 2 | 0 | 2 of 4 | precision 2/2 (34–100%) |
| `figures_uncaptioned`, at `fb8d4cf` | 3 | 0 | **3** | none to find | 3/18 (6–39%) |
| `figures_uncaptioned`, fixed | 0 | – | – | none to find | 0/18 (0–18%) |

The other rows are the same in both runs.

**Two warnings were wrong more often than right, each for one cause. Both are fixed.**

- `tables_missed` named 8 pages, and 6 of them hold no table. Each has a line of running text that
  opens with *Table N shows / compares / summarizes*. The record's own pattern took any line
  starting *Table N* for a caption. Five of the six are eval-set pages, judged from renders
  **after** the warning fired; the unseen papers' truth was written blind. **Fix:** a page names a
  table when a line of it passes the table finder's own caption test
  (`table_rules.TABLE_CAPTION_PATTERN`): punctuation after the number, or a space and a capital.
  On the 52 cached texts that drops exactly those six pages. It adds 33 pages that do hold a
  table (one more page has no truth yet), because eLife's *Appendix 1—table N* and an upper-case
  *TABLE 1* now count. Neither page it still misses can be named by a caption check: a notation
  table with no caption (U10, p. 108), and a page the text reader turned into one table, dropping
  its caption (V08, p. 14).
- `figures_uncaptioned`: all three were one empty row, on the first page of three Frontiers
  papers. An image block there has an inverted box that runs off the page. The page classifier
  summed its area unclipped, read the page as 3.2 pages of image and classed it a photo page. The
  figure pass then found no region and no caption, and stored a `caption_only` row holding
  neither. The document page also showed it as *1 found by their caption only*. **Fix:** the
  classifier counts only image area on the page (`regions.image_area_on_page`), and the figure
  pass keeps no row that has neither a region nor a caption. The second fix also dropped a
  fourth empty row, a table of photographs in relation_networks (no publisher XML, so not in the
  table above). No other figure row and no extracted text changed (52 of 52 cached texts
  identical).

**The quiet warnings are untested here, not proven.** The public set gives them almost nothing to
find. The reference lists are complete to within 2 entries on 48 of 50 papers, and no stored title
is wrong; one is cut short and one carries page text (*( RESEARCH Open Access …*), and neither
title warning claims to catch those. What this run does show is that they raise no false alarm.
The faults they exist for are on other documents. Dismissing a warning (*this is right*) is planned
as a correction, and the dismissals will count the false alarms there.

**`year_before_references`** was right the one time it spoke (V03: 2021 stored for a 2026 paper).
Of the four it missed, three store the year before publication (2025 for a 2026 paper) and U05
stores 2024 for 2026; in all four the second-newest reference is within the deliberate one-year
slack, so the warning cannot fire. A later stored year (4 arXiv papers, the venue's year) is never
a fault it claims and is not counted.

**Not scored**, with how often each was raised on the 52: `metadata_missing` (25) reads the store's
own blanks; `text_empty_pages` (1) has no page-level truth; `references_fewer_than_before`,
`figures_descriptions_dropped` and `stale` (0 each) need an earlier run of the same library.

**Reproduce.** The scorer and the truth live in the public-corpus working folder beside the
earlier `ext_*` scripts (outside this repository). Index the 52 papers into a new data home, then:

```bash
PYTHONPATH=src uv run --no-sync python <public-corpus>/eda/warnings_measure.py <data home> <label>
```

It reads the home read-only, takes each warning from the app's own `ingest.record.as_dict`, and
writes every hit, false alarm and miss by paper and page to `eda/outputs/warnings-<label>.json`.
Re-run it when a warning or an extraction pass changes.

## Limitations

To write.

## What could improve

To write.

## Next steps

To write.

## Re-run

See *Results*; a runnable command comes when the scorer moves into `measure/`.
