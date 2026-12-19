<!-- status: active · updated: 2026-12-19 (the document's own statements read and checked against; hyphenated names scored); 2026-12-17 (DOIs scored against OpenAlex; U01's cut DOI rejoined); 2026-12-08 (authors read from the block under the title, author truth from OpenAlex; re-run on a fresh home); 2026-12-07 (rebuilt in seven sections; the scorer and truth moved into the repository, re-run at ac1715f on a fresh scratch home); 2026-12-07 (created: the section moved verbatim from evals/README.md) · class: living -->

# Metadata and warnings

Does indexing store the right title and year for a paper, and when the extraction record raises
a warning, is there a fault? Measured on the 52 public papers of the PDF set.

## How it is read

- **Metadata** (`metadata_extractor.py`). Title, authors, year and DOI are read from the first
  3,000 characters of the cached markdown, with no model. The authors are every name in the block
  between the title and the abstract (bold rows, one author per line beside an affiliation and an
  e-mail, names before their university, a date stamp before them), else the first line near the
  title that reads as a name list. The year prefers a *published* or *copyright* date over a
  *received* or *accepted* one; when the head states none, a copyright line or a full publication
  date anywhere in the text comes before a loose number from the head. Since 2026-12-19 the reader
  also takes what a document states about itself outside its title block (`self_statements.py`): the
  DOI at the foot of the first page or on half the pages, the version-of-record date, and the names
  in the publisher's citation line. A value the owner types wins over what was read and is never
  overwritten.
- **The extraction record** (`ingest/record.py`). Indexing writes one record per document: what
  the text, metadata, references, figures and tables passes found. Each warning is a predicate
  over the record (`WARNINGS`), and the document page, the indexing list and the Library summary
  show the same text:

| Warning | Says |
|---|---|
| `references_short_of_cited`, `references_none`, `references_heading_only`, `references_few` | the reference list looks short or absent (the text cites numbers beyond it, no list, a heading with no entries, fewer than five) |
| `year_before_references` | the stored year is earlier than the paper's own newest references allow (one year of slack) |
| `year_disagrees`, `authors_disagree`, `doi_disagrees` | the stored year, authors or DOI differ from what the document states about itself |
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
- **Authors:** [`truth/metadata/authors.yaml`](truth/metadata/authors.yaml), the first author and
  the number of authors in the same OpenAlex records. A stored author list is *right* when its
  first name holds the first author's family name (the one the PDF prints, where it differs:
  colbert's *Khatab*), *elsewhere* when a later name does, *wrong* when none does.
- **Titles and years:** [`truth/metadata/titles-years.yaml`](truth/metadata/titles-years.yaml),
  OpenAlex's record of each paper, and for the 28 arXiv papers the eval manifest's title and year
  too (the manifest's title wins; both years count as right). Two printed titles take precedence
  where the paper was retitled.
- **DOIs:** [`truth/metadata/dois.yaml`](truth/metadata/dois.yaml), each paper's DOI in the same
  OpenAlex records, and the one the PDF prints where it is another version of the paper (colbert:
  the SIGIR DOI, where OpenAlex records the arXiv preprint; the three eLife papers: the paper's DOI,
  where OpenAlex records one version's). A stored DOI is *right*, *cut* (a
  start of it), *wrong*, or *blank*; most papers print none in the head, so blank is no fault.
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

**Planted values.** Few stored values are wrong, so the three self-statement warnings are also run
on values put in by hand: the true value, which must raise nothing, and a wrong one (the year
before, the previous paper's first author, a made-up DOI). How many papers state the field at all
bounds what each can ever catch.

## Results

**With the document's own statements read (2026-12-19)**, one fresh index of the 52 PDFs, against
the `4c02272` index below scored again with the same truth and scorer. One run each.

| Field | Right before | Right now | Not right now |
|---|---|---|---|
| Authors (first author) | 50 of 52 | **51 of 52** | 1 blank: mdl_tutorial (no title read, so no block) |
| Year | 44 of 52 | **48 of 52** | 4 later (arXiv papers given their venue's year) |
| DOI | 13 of 52 | **20 of 52** | 32 blank, none wrong or cut |

Titles are unchanged. Gained: the DOIs of U02, U04, U05, U06, V01, V02 and V03 from the foot of
their first page, the years of U04, U05 and U06 from their version-of-record date, V11's year from
its file name's arXiv number, and V06's authors from its citation block.

| Warning | Raised | False alarms | Papers that state the field | Wrong value planted: named | True value: named |
|---|--:|---|--:|--:|--:|
| `year_disagrees` | 0 | 0/48 (0–7%) | 18 of 52 | 18 of 18 | 0 |
| `authors_disagree` | 0 | 0/52 (0–7%) | 11 of 52 | 11 of 11 | 0 |
| `doi_disagrees` | 0 | 0/52 (0–7%) | 9 of 52 | 9 of 9 | 0 |

They raise nothing on this index because the reader now uses the same statements. Over the values
the `4c02272` index stored, `year_disagrees` names U04, U05 and U06, all three real. It misses the
four arXiv papers with their venue's year: the paper prints that year itself. On a larger private
library, read-only, every value the three named was wrong.

The scorer had one fault, fixed the same day: a hyphenated family name in the truth could match no
stored name (V06's). It changes no earlier row, V06's authors having been blank until now.

**At `4c02272` with the rejoined DOI (2026-12-17)**, one fresh index of the 52 PDFs against the
`01a802b` index below, scored with the DOI truth added. One run each.

| Field | Right before | Right now | Not right now |
|---|---|---|---|
| DOI | 12 of 52 (1 cut: U01) | **13 of 52** | 39 blank: no DOI in the first 3,000 characters |

U01's head wraps its DOI after a dot (`journal.` / `pone.0359542`); the reader now joins the two
halves when the document prints the whole DOI elsewhere, here each page's footer. Titles, authors,
years and every warning are unchanged, but for 2 fewer `captions_without_table` false alarms (U08
pp. 9 and 10) from the table work between the two commits.

**At `01a802b` with the author block reader (2026-12-08)**, one fresh index of the 52 PDFs, against
the 2026-12-07 index at `ac1715f` scored with the same truth. One run each.

**Metadata**:

| Field | Right before | Right now | Not right now |
|---|---|---|---|
| Title | 48 of 52 | 48 of 52 | unchanged: 1 padded (U08), 1 cut (U09), 2 blank (U07, mdl_tutorial) |
| Authors (first author) | 26 of 52 | **50 of 52** | 2 blank: V06 (Frontiers prints the names only in its citation block), mdl_tutorial (no title read, so no block) |
| Year | 40 of 52 | **44 of 52** | 3 a year early (U04, U05, U06), 4 later (arXiv papers given their venue's year), 1 blank (V11) |

Before, 4 author lists were wrong (a date line, an affiliation, a citation line, the third row of
names) and 22 blank. The four years gained were blank or early: V01 and V02 print *© The Author(s)
2026* past the head; V03 and V09 had a loose or submission year in the head.

**Warnings**:

| Warning | Raised | Right | Wrong | Faults it missed | False alarms on documents with no fault |
|---|--:|--:|--:|---|---|
| Reference list short (any of the four) | 0 | – | – | 2 of 2 (V04 short by 1, V07 by 2) | 0/48 (0–7%) |
| `year_before_references` | 0 | – | – | 3 of 3 | 0/49 (0–7%) |
| Title (either) | 0 | – | – | none to find | 0/50 (0–7%) |
| `tables_missed` (pages) | 2 | 2 | 0 | 2 of 4 | – (precision 2/2, 34–100%) |
| `tables_uncertain` (pages) | 0 | – | – | – | – |
| `figures_uncaptioned` | 0 | – | – | none to find | 0/18 (0–18%) |

`year_before_references` lost its one hit (V03, 2021 for a 2026 paper) because that year is now
right. Not scored, with how often each was raised: `metadata_missing` 4 (was 25: 22 without
authors, 3 without a year, 2 without a title; now 2, 1 and 2), `text_empty_pages` 1;
`references_fewer_than_before`, `figures_descriptions_dropped` and `stale` 0. Two facts the record
keeps without warning are scored too: captions that own no table (19, of which 2 sit on a page
whose table was missed; 7 are eLife's *Continued on next page* lines), and the one caption-only
figure (right: the XML has that figure).

**What the author numbers do not show.** The score checks the first author. Behind it: rows set
with spaces and no separator stay one entry (*Kaiming He Xiangyu Zhang Shaoqing Ren Jian Sun*);
on a line with no separator before an *X University of Y*, the X stays with the name. Off this
set, on the 32 files of the text-formats set, 8 author values changed: 6 for the better, one junk
value for another (V04's HTML, whose title is its article-type label), and one draft report gains
a label set like a name (*Country Scan*).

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

A second fresh index with both fixes (2026-12-05) gave the warnings table of 2026-12-07; that run,
from the repository's scorer and truth on a third fresh index, reproduced it row for row. The
2026-12-08 run differs from it only where a year or the authors changed.

## Limitations

**Of the warnings**, by what the scores show:

- **The quiet warnings are untested here, not proven.** The set gives the reference and title
  warnings almost nothing to find: the lists are complete within tolerance on 48 of 50 papers,
  and no stored title is *wrong*. They raise no false alarm here; the faults they exist for are on
  other documents.
- **`year_before_references` misses years one year early** (3 of 3 now, 4 of 5 before: 2025
  stored for a 2026 paper; U05 stores 2024): the second-newest reference falls within its
  deliberate one-year slack. It caught the one far-off year (V03: 2021 for a 2026 paper), which
  the stated-year tier has since made right.
- **`tables_missed` cannot see a table with no caption** (U10 p. 108, a notation table) nor one
  whose caption the text reader lost (V08 p. 14).
- **The self-statement warnings are silent on most papers**: 18, 11 and 9 of 52 state their year,
  first author and DOI in a place they read. Both the rules and the planted test were written on
  this set; a planted value is also easier than a real fault, which can be close to the truth.
- **A padded or cut title has no warning**: U08's title starts with the journal's banner, U09's
  stops halfway, and neither title warning claims those.

**Of the measure:**

- **No file-name check.** The plan asked for one against an *author_year* file name; the 52 files
  are named from the truth, so it could not be scored here and was left out.
- **Authors are scored by the first author only.** DOIs are scored only where one was read: a
  DOI printed past the head is blank here and not counted as missed.
- **Fitted, for authors too.** The author block reader was written on this set and on the text of
  a larger library; its 50 of 52 here is not blind.
- **Small faults, small counts.** With 2 to 5 faults per warning, recall intervals are wide
  (0–66% for the reference warnings); the false-alarm rates are the firmer result.
- **Fitted.** The two fixes above were made on this set, so the warnings' precision here is no
  longer blind.
- **An index costs about 14 minutes**, so this measure runs per change that touches indexing,
  not per edit.

## What could improve

- **Padded and cut titles**: a check that the stored title does not start with page furniture
  (a banner, an *Open Access* line) and does not end mid-phrase.
- **More papers that state their DOI**: 32 are blank, and most print none at all (arXiv).

## Next steps

1. Score every author, not the first: the count is in the truth already.
2. Padded and cut titles: decide whether a warning or a fix, measured here.
3. Score the quiet warnings on documents that have their faults: dismissals of a warning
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
