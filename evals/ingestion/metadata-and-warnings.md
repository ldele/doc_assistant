<!-- status: active · updated: 2026-12-07 (rebuilt in seven sections; the scorer and truth moved into the repository, re-run at ac1715f on a fresh scratch home); 2026-12-07 (created: the section moved verbatim from evals/README.md) · class: living -->

# Metadata and warnings

Does indexing store the right title and year for a paper, and when the extraction record raises
a warning, is there a fault? Measured on the 52 public papers of the PDF set.

## How it is read

- **Metadata** (`metadata_extractor.py`). Title, authors, year and DOI are read from the first
  3,000 characters of the cached markdown, with no model. The year prefers a *published* or
  *copyright* date over a *received* or *accepted* one. A value the owner types wins over what
  was read and is never overwritten.
- **The extraction record** (`ingest/record.py`). Indexing writes one record per document: what
  the text, metadata, references, figures and tables passes found. Each warning is a predicate
  over the record (`WARNINGS`), and the document page, the indexing list and the Library summary
  show the same text:

| Warning | Says |
|---|---|
| `references_short_of_cited`, `references_none`, `references_heading_only`, `references_few` | the reference list looks short or absent (the text cites numbers beyond it, no list, a heading with no entries, fewer than five) |
| `year_before_references` | the stored year is earlier than the paper's own newest references allow (one year of slack) |
| `title_is_boilerplate`, `title_not_on_first_page` | the stored title is page furniture, or does not appear on the first page |
| `tables_missed` | a page sets a table caption and no table was read from it |
| `tables_uncertain` | a table was found but set aside, its columns uncertain |
| `figures_uncaptioned` | a figure was stored with no caption |
| `metadata_missing` | no title, authors or year |
| `text_empty_pages`, `references_fewer_than_before`, `figures_descriptions_dropped`, `stale` | pages with no text; a re-run that stored fewer references or dropped descriptions; a record older than its file |

## How it is measured

**The set.** The 52 PDFs, indexed by the app itself into a new scratch data home (`index-home`).

**The truth**, each item from a source the app does not read:

- **References:** [`truth/references/counts.yaml`](truth/references/counts.yaml), 50 papers (see
  [references.md](references.md)). A list is *short* when its entries fall below the count by more
  than the tolerance (0 exact, 2 estimate).
- **Titles and years:** [`truth/metadata/titles-years.yaml`](truth/metadata/titles-years.yaml),
  OpenAlex's record of each paper, and for the 28 arXiv papers the eval manifest's title and year
  too (the manifest's title wins; both years count as right). Two printed titles take precedence
  where the paper was retitled.
- **Tables:** the hand counts of [pdf-tables.md](pdf-tables.md), complete per page on the 24
  unseen papers, chosen pages only on the eval papers.
- **Figures:** the publishers' XML of the 18 journal papers.

**The scores** (`measure/metadata_warnings.py`). Every warning is read through the app's own
`ingest.record.as_dict`, so what is scored is what the app shows. For each warning: how often it
was raised, *right* (a fault is there), *wrong*, the faults it *missed*, and the *false alarm*
rate on documents with no fault. The unit is the document, except for tables (the page). Each
title is sorted as *right* (letters agree to 0.9), *padded* (the true title with page text around
it), *cut* (a start of it), *wrong* or *blank*. The title warnings claim to catch *wrong* only.
`year_before_references` can see only a year *earlier* than the truth; a later one is listed apart.
Intervals are Wilson 95% on the counts.

## Results

**At `ac1715f`, 2026-12-07**, one fresh index of the 52 PDFs (about 14 minutes), one run.

**Metadata**:

| Field | Right | Not right |
|---|---|---|
| Title | 48 of 52 | 1 padded (U08: *( RESEARCH Open Access …* before it), 1 cut (U09), 2 blank (U07, mdl_tutorial) |
| Year | 40 of 52 | 5 earlier than the truth, 4 later (arXiv papers given their venue's year), 3 blank (V01, V02, V11) |
| Authors | not truthed | stored for 30 of 52; none on 22, 15 of them arXiv eval papers |

**Warnings**:

| Warning | Raised | Right | Wrong | Faults it missed | False alarms on documents with no fault |
|---|--:|--:|--:|---|---|
| Reference list short (any of the four) | 0 | – | – | 2 of 2 (V04 short by 1, V07 by 2) | 0/48 (0–7%) |
| `year_before_references` | 1 | 1 | 0 | 4 of 5 | 0/47 (0–8%) |
| Title (either) | 0 | – | – | none to find | 0/50 (0–7%) |
| `tables_missed` (pages) | 2 | 2 | 0 | 2 of 4 | – (precision 2/2, 34–100%) |
| `tables_uncertain` (pages) | 0 | – | – | – | – |
| `figures_uncaptioned` | 0 | – | – | none to find | 0/18 (0–18%) |

Not scored, with how often each was raised: `metadata_missing` 25 (it reads the store's own
blanks: 22 without authors, 3 without a year, 2 without a title), `text_empty_pages` 1;
`references_fewer_than_before`, `figures_descriptions_dropped` and `stale` 0 (they need an earlier
run of the same library). Two facts the record keeps without warning are scored too: captions that
own no table (19, of which 2 sit on a page whose table was missed; 7 are eLife's *Continued on
next page* lines), and the one caption-only figure (right: the XML has that figure).

**How it got here.** The first measure (2026-12-05, a fresh index at `fb8d4cf`) found two
warnings wrong more often than right, each for one cause:

- `tables_missed` named 8 pages and 6 held no table: each had running text opening with
  *Table N shows / compares / summarizes*, which the record's own pattern took for a caption.
  **Fix:** a page names a table when a line passes the table finder's own caption test
  (`table_rules.TABLE_CAPTION_PATTERN`). That dropped exactly those six pages and added 33 that do
  hold a table (eLife's *Appendix 1—table N*, an upper-case *TABLE 1*).
- `figures_uncaptioned` was wrong on 3 of 3: one empty row on the first page of three Frontiers
  papers, where an image block's inverted box running off the page made the classifier read 3.2
  pages of image. **Fix:** only image area on the page counts (`regions.image_area_on_page`), and
  the figure pass keeps no row with neither a region nor a caption.

A second fresh index with both fixes (2026-12-05) gave the table above; this run, from the
repository's scorer and truth on a third fresh index, reproduces it row for row.

## Limitations

**Of the warnings**, by what the scores show:

- **The quiet warnings are untested here, not proven.** The set gives the reference and title
  warnings almost nothing to find: the lists are complete within tolerance on 48 of 50 papers,
  and no stored title is *wrong*. They raise no false alarm here; the faults they exist for are on
  other documents.
- **`year_before_references` misses years one year early** (4 of 5: 2025 stored for a 2026
  paper; U05 stores 2024): the second-newest reference falls within its deliberate one-year
  slack. It caught the one far-off year (V03: 2021 for a 2026 paper).
- **`tables_missed` cannot see a table with no caption** (U10 p. 108, a notation table) nor one
  whose caption the text reader lost (V08 p. 14).
- **A padded or cut title has no warning**: U08's title starts with the journal's banner, U09's
  stops halfway, and neither title warning claims those.
- **Authors are missing on 22 of 52 papers** and only `metadata_missing` says so.

**Of the measure:**

- **No truth for authors or DOIs**, so the metadata score covers titles and years only.
- **Small faults, small counts.** With 2 to 5 faults per warning, recall intervals are wide
  (0–66% for the reference warnings); the false-alarm rates are the firmer result.
- **Fitted.** The two fixes above were made on this set, so the warnings' precision here is no
  longer blind.
- **An index costs about 14 minutes**, so this measure runs per change that touches indexing,
  not per edit.

## What could improve

- **Author truth from OpenAlex** (its authorships are in the same records the titles come from),
  and a rule for authors on arXiv papers, where most of the 22 blanks are.
- **Padded and cut titles**: a check that the stored title does not start with page furniture
  (a banner, an *Open Access* line) and does not end mid-phrase.
- **Years one year early**: compare against the publication line's date when both a *published*
  and an earlier date are printed, rather than widening the slack.

## Next steps

1. Author truth (first author and count) from OpenAlex for the 52 papers; score what is stored.
2. Look at the 22 papers without authors and fix the commonest cause.
3. Padded and cut titles: decide whether a warning or a fix, measured here.
4. Score the quiet warnings on documents that have their faults: dismissals of a warning
   (*this is right*, planned) will count the false alarms in real libraries.

## Re-run

```bash
uv run python -m evals.ingestion.measure fetch pdf                                  # the 52 PDFs
uv run python -m evals.ingestion.measure fetch jats                                 # the 18 XML files
uv run python -m evals.ingestion.measure index-home local/homes/eval-<commit>       # about 15 minutes
uv run python -m evals.ingestion.measure metadata-and-warnings local/homes/eval-<commit> <label>
```

The measure reads the home read-only and writes every hit, false alarm and miss by paper and page
to `<corpus>/outputs/metadata-and-warnings-<label>.json`. Re-run it when a warning, the metadata
reader or an extraction pass changes. `index-home --quick` indexes 12 papers in about 4 minutes,
one per failure kind above; on it every row of the warnings table has its case (both short lists,
a page `tables_missed` names and two it cannot, a year too early, the caption-only figure).
