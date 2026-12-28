<!-- status: active · updated: 2026-12-27 (two-column pages); 2026-12-08 (re-measured after ADR-068's amendment: hyphens from the document's own words); 2026-12-07 (created: the PDF text and reading-order measure against the publishers' XML, at 73a9e41) · class: living -->

# PDF text and reading order

Is a paper's body text all in what indexing stores, in the order the paper is read, with nothing
added? Measured on the 18 journal papers of the PDF set against their publishers' XML.

## How it is read

The PDF reader (`extractors.py`, then `ingest/reading.py`) turns each page into markdown, with
no model:

- **Text and order.** Each page is read by pymupdf4llm, which finds a page's text blocks; the app puts
  them in order, column by column (`column_order.py`, since 2026-12-27), and the library writes headings, bold and italics as markdown. A page the
  markdown loses is read again from the PDF's text layer.
- **Running lines** (ADR-068 point 3). A line at a page's top or bottom that recurs on enough
  pages is taken out and listed in the reading record. Page 1 keeps it, so a title stays where it
  is first printed.
- **Hyphens at line ends** (ADR-068 point 1 and its amendment of 2026-12-08). The reader joins
  every word broken at a line end; the hyphen is put back where the document itself writes the
  same compound with a hyphen inside a line, or where both halves are words of the document and
  it never writes the word closed. A break with no such evidence stays joined.
- **Figure text** (axis ticks, legends) leaves the passage for the record (ADR-068 point 2);
  tables and figures are framed apart (see [pdf-tables.md](pdf-tables.md),
  [pdf-figures.md](pdf-figures.md)); page markers keep each passage's page.

## How it is measured

**The set.** The 18 journal papers of the PDF set (three each from PLOS ONE, eLife, BMC,
Scientific Reports, Frontiers and Nature Communications), indexed by the app itself into a new
scratch data home (`index-home`).

**The truth.** Each paper's XML (JATS) from Europe PMC (`fetch jats`): the publisher's own record
of the abstract and body, paragraph by paragraph, in reading order. It was written for the
journal, not for this measure, so it is blind to the reader. Back matter (funding, declarations,
data availability, footnotes), which this XML keeps inside the body in an order of its own, is
left out of recall and order. Formulas, figures and tables are left out of both sides.

**The scores** (`measure/pdf_text.py`). Both sides become lower-case words (letters and digits
apart, so a hyphen, a ligature or a line break does not count; two words run together does). A
paragraph is cut into overlapping runs of 6 words.

| Score | What counts |
|---|---|
| body recall | the share of the abstract's and body's 6-word runs found in the stored text |
| out of place | paragraphs (each found by at least half its runs) outside the longest sequence that keeps the XML's order |
| added words | stored words between the body's first and last paragraph that belong to no run of the XML at all (body, captions, tables, references, front and back matter) |
| inside a paragraph | added words that sit between two found runs of one paragraph: they split a sentence |

Added words are sorted by rule: *garbled* (a character six times running), *repeated* (the same
words on three pages or more, digits aside: a running line left in), *joined* (one word that is
two words of the XML run together), *numbers* (a run mostly of digits: a table the finder did not
frame) and *other*.

## Results

**At `73a9e41`, 2026-12-07**, the stored text of one fresh index (the home of
[passages.md](passages.md)), one run, about a second:

| Score | Result |
|---|---|
| Body recall | **0.979** (111,909 of 114,332 runs); per paper 0.954 (U06) to 0.994 (U01) |
| Out of place | **7 of 1,006** paragraphs placed (1,009 scored) |
| Added words | **3,980 of 152,782** words of the body's span (2.6%); 665 inside a paragraph |

| Added words by kind | Words | What they are, from the examples |
|---|--:|---|
| repeated | 557 | page numbers, *Scientific Reports* footers, PLOS ONE's figure DOI lines |
| joined | 116 | a hyphen dropped at a line end (*decisionmaking*, *longterm*, *lowfat*) or a space dropped (*emotionand*) |
| garbled | 49 | a math font the text layer cannot map (*pppppppp*, *nnnnnnnn*, V02) |
| numbers | 599 | grids of numbers from tables the finder did not frame (459 in U08 p. 8) |
| other | 2,659 | formulas written out, tables of words the finder did not frame (V07), first-page matter (authors, e-mail, dates), and text the PDF prints that the XML lacks (eLife's *The online version of this article includes…*) |

Most added text is per paper: U08 (6.5%, its unframed table), V07 (5.9%, unframed tables and
equations) and U06 (5.4%, formulas). Of the 7 paragraphs out of place, one in U07 was traced to
the reader (page 5: a paragraph's tail stored after the next paragraph); U08's is the abstract
repeating a sentence of the body word for word, a fault of the measure; the other five (two more
in U07, two in V07, one in V01) are not traced yet.

**The quick home** (`index-home --quick`, at `ac1715f`, the same reader): its 6 journal papers
(U05, U09, V03, V04, V07, V08) score recall 0.979, 2 out of place (V07), 2.6% added. It has no
garbled text (V02 is not in it).

**After ADR-068's amendment, 2026-12-08**, a fresh index of the same set with hyphens also kept
from the document's own words (and two matching faults fixed: ligatures in the text layer, a soft
hyphen after the drawn one):

| Score | `73a9e41` | After |
|---|---|---|
| Body recall | 0.979 | **0.983** (112,417 of 114,332 runs) |
| Out of place | 7 | 7 |
| Added words | 3,980 (665 inside a paragraph) | **3,894** (626) |
| of which *joined* | 116 | **47** |

No paper is lower on recall or order. The 47 left are compounds whose halves never stand alone in
the paper, mostly names (*mannwhitney*, *friedrichalexander*) and words used only in that compound
(*inperson*, *timeconsuming*), and words run together by a dropped space (*accordingto*,
*thatother*). The change is fitted on this measure, so these 18 papers are no longer blind to it;
the arXiv papers, with no truth here, carry its known slip (*frame-work*, ADR-068's amendment).

**Two-column pages, 2026-12-27.** This measure places paragraphs, so it hardly sees a page read top
left, top right, bottom left, bottom right. Another one does, on all 52 papers and with no truth
needed: on each page with body text in two columns, is every line of the left column stored before the
lines of the right one beside it?

| 188 two-column pages of 21 papers | Before | After |
|---|--:|--:|
| Pages with a tenth or more of their lines out of order | 15 | **2** |
| Lines out of order, of about 13,900 placed | 238 | **69** |

No page is worse. The two left (`sbert` p. 6, V12 p. 5) hold boxes no straight line parts. The letters
are the same on every page but ten of ColBERT's, where joined letters are now read in full (*Qery*, *Tis*,
*atention*). The rule was written while looking at these pages, so the figure is not a blind one. On the
18 journal papers recall stays at 0.983, and 2 paragraphs are out of place where 7 were with `main`'s
reader the same day. Added words inside a paragraph went from 626 to 767: a journal's sidebar, read after
the title and before the page's last heading, falls inside the abstract on some first pages.

This order measure assumes one run of columns a page. It scored as better a Frontiers page whose reference
list starts in two new columns, although the list was then cut in two (52 entries read as 3). Read it with
[references](references.md) and [metadata](metadata-and-warnings.md), which are unchanged or better: 2,612
of 2,616 entries, where 2,611 were.

## Limitations

**Of the reader**, by what the scores show:

- **Tables the finder does not frame come out as running text** (U08's numbers, V07's tables of
  words): the largest share of added words, and a fault of the table finder that the text bears
  (`tables_missed` sees U08's page, see [metadata-and-warnings.md](metadata-and-warnings.md)).
- **Hyphens dropped at line ends**: 47 joined words left of 116 since ADR-068's amendment:
  a compound whose halves never stand alone in the paper (a name, *Mann-Whitney*) has no evidence,
  so it stays joined. On TeX-set papers the amendment's rule hyphenates some closed words split
  at a part-word boundary (*frame-work*); nothing labels those yet.
- **Formulas** are stored as their text layer, glyph by glyph, which reads as noise.
- **Page-1 matter** (PLOS ONE's side column, BMC's banner, e-mail addresses, the running footer
  page 1 keeps by rule) is stored inside the abstract's span.

**Of the measure:**

- **Journal papers only.** The 34 arXiv papers of the set, single- and two-column, have no XML
  and so no truth here: the category's commonest layout in a researcher's library is unmeasured.
- **Added is not all fault.** Text the PDF prints and the XML lacks (online notes, a keyword line,
  figure DOI lines) counts as added, and XML text the PDF does not print (Nature's *Subject terms*
  line) counts as missed; the kinds are sorted by rule, and *other* mixes faults and such text.
- **Order is coarse.** A paragraph is placed by the middle of its found runs, so a paragraph cut
  in two and stored apart counts once at most, and a sentence repeated elsewhere can misplace one
  (U08).
- **Run length moves recall by about 0.01**: 0.987 at 4 words, 0.979 at 6, 0.971 at 8.
- **Fitted once.** ADR-068's amendment (2026-12-08) was measured here; the score is no longer
  blind to hyphens on these 18 papers.

## What could improve

- **Hyphens at line ends**: a label for TeX-set papers (their LaTeX sources), to count the
  amendment's wrong hyphens; then, if they matter, the library-wide veto the amendment names.
- **Truth for the arXiv papers**: their LaTeX sources are on arXiv and give paragraphs in order,
  the same way the XML does for journals.
- **Order by pieces, not paragraphs**: place each run, not each paragraph, to count a paragraph
  split across a column or a page.
- **Trace the five untraced out-of-place paragraphs** on the page images.

## Next steps

1. ~~Look at the joined words and fix the hyphen rule~~: done 2026-12-08 (ADR-068 amendment),
   116 → 47.
2. Trace the out-of-place paragraphs (U07, V01, V07) on the PDF pages.
3. Paragraph truth for the arXiv papers from their LaTeX source, starting with the quick subset's
   two-column papers.
4. Score running lines directly: the record's removed lines against the repeated lines the XML
   lacks.

## Re-run

```bash
uv run python -m evals.ingestion.measure fetch pdf                                  # the 52 PDFs
uv run python -m evals.ingestion.measure fetch jats                                 # the 18 XML files
uv run python -m evals.ingestion.measure index-home local/homes/eval-<commit>       # about 15 minutes
uv run python -m evals.ingestion.measure pdf-text local/homes/eval-<commit> <label>
uv run python -m evals.ingestion.measure pdf-text local/homes/eval-<commit> <label> --compare <earlier label>
```

The measure reads the home's cached markdown read-only and runs in about a second. It writes per
paper the scores, the paragraphs found below 90%, and the commonest added runs of each kind to
`<corpus>/outputs/pdf-text-<label>.json`. Any home built by `index-home` will do, the quick one
included (`--quick`, about 4 minutes, 6 of the 18 papers).
