<!-- status: active · updated: 2026-12-29 (lists marked by a person); 2026-12-29 (lists cut short or run together); 2026-12-24 (the fields, checked once); 2026-12-07 (created: the reference parser measured at ac1715f with the scorer and truth moved into the repository) · class: living -->

# References

Does indexing find a paper's reference list and cut it into the right number of entries?
Measured on 50 public papers whose lists were counted by hand from the PDF, never from the parser.

## How it is read

The reference parser (`ingest/citations.py`) works on the markdown indexing caches, with no model:

- **Where the list is.** A heading such as *References*, *Bibliography* or *Literature cited*
  opens the list; it ends at the next heading or at a heading such as *Acknowledgements*,
  *Appendix* or *Funding*. A paper that prints no heading over its list is read too when it has
  a run of at least three entries counting up from `[1]`, each at a line start. A heading set as a
  table cell is unrolled first. Running heads and footers go before the list is read (ADR-068).
- **Where an entry starts.** A numbered list splits at its numbers; where entry 7 is followed by
  entry 9, entry 8 is looked for inside 7's text (two columns run together), never invented. An author-year list splits where a line opens like an
  author list and the text before it ends as an entry does (a stop, a number, a DOI or a link);
  a bold first author or a surname run into the line before also opens an entry. Entries just
  outside the list's bounds are kept when at least three run on in the list's own order.
- **What is stored.** Each entry is parsed for authors, year, title and DOI, matched against the
  library's documents, and stored as a citation row. The extraction record keeps the count, the
  newest years cited and whether the text cites numbers beyond the list (`[52]` with 40 entries).
  Matching them is not measured here; the fields were checked once, below.

## How it is measured

**The set.** 50 of the 52 PDFs of the PDF set (28 arXiv papers of the eval collections, 22 of
the 24 unseen papers). U11 and U12 are left out: their layout does not separate entries, so they
could not be counted by hand.

**The truth** ([`truth/references/counts.yaml`](truth/references/counts.yaml)), two kinds:

- **exact** (35 papers): a numbered list, whose count is the last number counting up from 1,
  checked against the list's last lines; and the six papers whose publisher deposited the list
  with Crossref, every entry of which was found in the PDF text by title or by author and year.
- **estimate** (15 papers): an author-year list, entry starts counted from the layout (an entry's
  first line at the column's edge, its continuation indented), page by page, by eye. Scored with
  a tolerance of 2.

**The scores** (`measure/references.py`), on the markdown of a scratch home that the app itself
indexed (`index-home`):

| Score | What counts |
|---|---|
| within tolerance | papers whose parsed count is the truth's exactly (exact) or within 2 (estimate) |
| recovered | the sum over papers of the smaller of parsed and truth, out of the truth's total: a list read too long cannot make up for one read too short |
| short, over | entries below or above the truth beyond the tolerance |

## Results

**At `ac1715f`, 2026-12-07**, one fresh index of the 52 PDFs, one run (the parser is
deterministic):

| Lists (papers) | Within tolerance | Entries recovered |
|---|---|---|
| exact (35) | 33 | 1,979 of 1,982 |
| estimate (15) | 15 | 632 of 634 |
| all (50) | **48** | **2,611 of 2,616** (0.998) |

No list is read too long. The two outside tolerance: V04 (31 of 32) and V07 (74 of 76). Within
tolerance but not exact: U10 (38 of an estimated 37), reranking (21 of 22), specter2 (56 of 57).
A list is found on all 52 papers, U11 and U12 included (91 and 12 entries, no truth).

**How it got here** (DEVLOG, 2026-11-30 to 12-03): 25 of 42 papers within tolerance and 89.5% of
entries recovered before lists were split by their own numbering, 37 of 43 and 96.9% after; then
entries broken across a page, lists set in a table or split by another column, entries past
their heading, bold first authors, entries ending on a number or a DOI, entries run onto one
line. Checking the
truth against Crossref then found the eLife lists far short (90, 55 and 41 read of 135, 101 and
58) and one hand count wrong (mpnn, 44 corrected to 37). The same 48 and 2,611 were published on
2026-12-03; this run reproduces them from the repository.

**The quick home** (`index-home --quick`, 12 papers, about 4 minutes to index): 10 of 12 within
tolerance, 683 of 686 entries. It holds both lists outside tolerance (V04, V07), author-year
lists (mpnn among them) and V12's list with no heading.

**2026-12-29**, five rules for lists cut short or run together (a page number read as an entry's
number, a heading or a logo inside the list, *Reference List*, entries ending on `]`). On the text of
`24de2a3` this set does not move: 48 of 50 and 2,612 of 2,616 before and after, all 52 lists
identical entry by entry. The set could not show the faults, so it says only that nothing got worse.
They were found on papers outside it, and fixed on the papers they were found on: no blind test.

## Lists marked by a person

**2026-12-29** (ADR-077). A person can press the first and the last entry of a list, and the app reads
what is printed between them from the page, not from the stored text. `measure/marked_lists.py` scores
that reader on the same 50 papers and truth. The two places come from the list the parser found, since
nobody pressed 50 papers; the count then comes from the page alone.

| Reader | Within tolerance | Entries recovered |
|---|---|---|
| the parser, stored text | 48 of 50 | 2,612 of 2,616 |
| between two marks, the page | **50 of 50** | **2,615 of 2,616** |

**Stopped early:** the same list marked from its first entry to one a quarter, half and three quarters
down. 144 of 146 readings are, entry for entry, the beginning of the whole one (4 of the 150 places could
not be told from another entry's). Of the other two, one differs by a hyphen at a line's end
(bge_cpack); the other is the measure's: rag_lewis prints the same paper twice in a row, and the first of
the two was pressed. The first version of the reader had 8 of 150; whole
lists alone had hidden it.

**What it does not say.** The reader was written on this set. The places are exact, where a person's
press is not; the unit tests cover a press on an entry's second line. The number of columns is the one
the app proposes. It does not say the page is the better reading for every paper, only for a marked one.

## Limitations

**Of the parser**, by what the scores show:

- **An entry lost here and there** (V04, V07, and three author-year lists by one): two entries
  run together where the split rule saw no entry end, or an entry split off its list.
- **Lists the layout does not separate** (U11, U12) cannot be checked, and the parser's count on
  them is unverified.
- **Only the count.** Whether each entry's authors, year, title and DOI are parsed right, and
  whether an entry is matched to the right library document, is not measured.

**Of the measure:**

- **Fitted.** Every list here was read while the parser's rules were written and fixed
  (2026-11-30 to 12-03); no paper of the set is blind to it any more.
- **Counts, not entries.** A list with one entry split in two and two entries joined scores as
  right. Only the six Crossref lists give entry-level truth, and only their count is used.
- **Estimates by eye** carry their own error (±2), so a parser off by one on an author-year list
  cannot be told from the truth's own slack.
- **Clean publisher lists.** Journal and arXiv papers; books, theses, reports and scanned papers,
  whose lists are messier, are not in the set.

## What could improve

- **Entry-level truth**: the Crossref lists (6 papers, 406 entries) could score each entry's
  first author and year, not only the count, and so would a hand list of first authors for a few
  numbered lists.
- **Field parsing and matching**: a sample of entries with their true authors, year and DOI, to
  score what the citation rows store and how often an entry is matched to the right document.
- **A blind set** of new papers, counted before the parser runs on them.

## Next steps

1. Score each entry's first author and year against the six Crossref lists (truth exists; a
   scorer only).
2. Look at V04's and V07's lost entries and fix the cause if it is a rule, not a one-off.
3. Add a few documents of other kinds (a book chapter, a thesis, a report) with counted lists.
4. A blind set with the next unseen papers.

## Re-run

```bash
uv run python -m evals.ingestion.measure fetch pdf                                  # the 52 PDFs
uv run python -m evals.ingestion.measure index-home local/homes/eval-<commit>       # about 15 minutes
uv run python -m evals.ingestion.measure references local/homes/eval-<commit> <label>
uv run python -m evals.ingestion.measure references local/homes/eval-<commit> <label> --compare <earlier label>
uv run python -m evals.ingestion.measure marked-lists local/homes/eval-<commit> <label>   # under a minute
```

`index-home` builds a new scratch data home with the app's own indexer (never the repository's
`data/`, always an ASCII path; any model call goes to a local Ollama). The parser runs on the
home's cached markdown in under a second, so `--citations FILE` (a `git show HEAD:` copy of
`citations.py`) gives a before and after on identical text without indexing again.
`index-home --quick` indexes 12 papers in about 4 minutes. Results go to `<corpus>/outputs/references-<label>.json`.

## The fields, checked once

**2026-12-24**, when the reader of one entry was written again (`ingest/reference_entry.py`): 1,001
entries of 18 papers, each lined up with the list its publisher deposited with Crossref. The papers
are not among the 28 the reader was written on, but general faults seen there were then repaired, so
this is not a fully unseen test. It was a one-off check, and its scorer is not kept.

| Field | Entries with a truth | Right before | Right after |
|---|---|---|---|
| title | 605 | 410 | 586 |
| year | 997 | 982 | 989 |
| first author | 1,001 | 993 | 993 |
| DOI | 918 | 465 | 493 |
| where published | 949 | not read | 930 |

Most entries print no DOI, though the publisher deposited one: that is most of the DOI gap. Nineteen
were read wrong, mostly a hyphen the text layer lost at a line's end.
