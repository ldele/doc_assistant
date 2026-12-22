<!-- status: active · updated: 2026-12-22 (bold-line headings beside one styled heading: DOCX headings 0.84 to 0.97, ODT 0.89 to 1.00; an EPUB is parsed as XML); 2026-12-21 (the plain-text limit as it is since 2026-12-19); 2026-12-19 (files not saved in UTF-8 keep their accents); 2026-12-10 (a body line opening with `#` stays text: five false headings gone); 2026-12-08 (DOCX italic subsections: headings 0.78 to 0.84); 2026-12-08 (EPUB contents pages left out: furniture 0.80 to 0.64); 2026-12-07 (created from § The non-PDF readers of evals/README.md, re-run at 46fc674 with the scorer moved into the repository) · class: living -->

# Text formats — HTML, EPUB, DOCX, ODT

What do the HTML, EPUB, DOCX and ODT readers keep of a document, and what do they let in that is
not the document? Measured on 32 public files against notes written before any reader ran.

## How it is read

Every format goes through one entry point, `extractors.extract_to_markdown`, which writes the
markdown the library caches and cuts into passages. Cleaning is a derived layer: the source file
is never changed (ADR-043).

- **HTML** (BeautifulSoup). The page is read from its one `main` (else its one `article`) when
  that holds most of the page's words, with the title block when the `h1` sits above it.
  Navigation, search, banner and site-footer landmarks, hidden elements and asides that are not
  notes are dropped. A data table becomes a framed markdown grid; an equation a converter laid out
  as a table (no header cell, math in most cells) stays text. MathML becomes its TeX, once.
- **EPUB** (ebooklib, then the HTML reader per chapter, parsed as XML). The spine is read in reading order; the
  book title is stated only when no heading already does. A contents page the book prints as a
  chapter is left out: a block with at least three links into the book whose words are mostly
  link text (`extractors._drop_contents_pages`).
- **DOCX** (python-docx). Headings come from heading styles, the Title style and outline levels;
  a caption or a whole paragraph set in a heading style stays text. In a document whose styles give
  it one heading or none, a whole bold line of at most 14 words that does not end like a sentence is a
  heading and, under such headings, a whole italic line of the same shape is a subheading when a
  plain paragraph follows it (a template's italic guidance runs into a heading, a table or more
  italics, and stays text). Footnotes and endnotes follow their paragraph as `[^n]`; tracked insertions are read,
  deleted text, comments and the contents page are not. A table becomes a grid when it has two
  rows and two filled columns, and either no cell over 500 characters or three or more columns
  (ADR-072, point 3).
- **ODT** (odfpy). The body is walked in order with the same rules as DOCX: headings by outline
  level or style, every run, lists, tables, notes after their paragraph.
- **Markdown** is read as it is. **Plain text** too, and **RTF** through striprtf, both with the
  escape below.

HTML, Markdown, plain text and RTF are read in the encoding the file was saved in: a byte order
mark, valid UTF-8, what the file declares, else Windows-1252 (`extractors._decode_text`). The last
is a guess, so a file in another script that declares nothing comes out as wrong letters. Until
2026-12-19 all four were read as UTF-8 with the rest dropped, and a Windows-1252 file lost every
accent and curly quote. **The set cannot see this:** its 32 files are all UTF-8, and their text is
the same, byte for byte, before and after. Made-up files in six encodings hold it
(`tests/unit/ingest/test_extractors_formats.py`).

In every reader but Markdown's, a line of the document's text that opens with one to six `#` and
a space is escaped (`\#`): the passage splitter would otherwise cut a section there, and a
reader that writes its own headings meets such a line only as text, a script's comment or a
transcriber's label (`extractors._escape_body_hashes`). The cost is the backslash in a passage
shown as plain text. The PDF reader's page text is markdown already and is not escaped.

## How it is measured

**The set.** 32 files ([manifest](corpus/text-formats.yaml)): 8 HTML pages (two journal
articles, three arXiv HTML renderings, a Wikipedia article, a Python documentation page, a GOV.UK
guidance page), 6 EPUB books (four Project Gutenberg, two open textbooks), 12 DOCX and 6 ODT
documents deposited on Zenodo under open licences, plus a GOV.UK form. One document is in both
DOCX and ODT.

**The truth.** One note per file, drafted from the raw markup by a script that never imports the
app's readers (lxml for HTML and EPUB, the XML parts for DOCX and ODT), then checked by hand.
A note lists the file's headings in order, the first and last sentence of each section, its data
tables by their first cell, its notes, references and lists, and the furniture present (menus,
cookie banner, running heads, contents page), each named by a string it contains. What the markup
cannot decide (which bold lines are headings, where a page's body starts) is a hand decision kept
in [`truth/text-formats/hand.yaml`](truth/text-formats/hand.yaml). The notes were final on
2026-12-05, before any reader change they measure.

**The scores**, per file, then the mean over a format's files:

| Column | Share of the note's … found in the output | Good |
|---|---|---|
| body | first and last sentences of each section (words in order; case, punctuation, markdown ignored) | high |
| furniture | furniture strings | **low** |
| headings | headings, as markdown heading lines | high |
| heading precision | output heading lines that are a heading of the note | high |
| grids | data tables, as markdown grids (by first cell) | high |
| notes | footnote and endnote samples | high |

The scorer also reports heading order, heading text found anywhere, table text found anywhere,
grids that match no table (a layout table read as data), reference samples and encoding faults;
each is defined in the scorer's docstring
([`measure/text_formats.py`](measure/text_formats.py)).

## Results

**At `46fc674`, 2026-12-07**, all 32 files (29 from a clone; see *Re-run*), one run (the
readers are deterministic):

| Format (files) | Body | Furniture | Headings | Heading precision | Grids | Notes | Encoding faults |
|---|---|---|---|---|---|---|---|
| HTML (8) | 1.00 | 0.10 | 1.00 | 0.96 | 1.00 | 1.00 | 0 |
| EPUB (6) | 1.00 | 0.80 | 1.00 | 0.97 | 1.00 | 1.00 | 0 |
| DOCX (12) | 0.99 | 0.04 | 0.78 | 0.89 | 0.89 | 1.00 | 0 |
| ODT (6) | 0.98 | 0.34 | 0.89 | 0.97 | 0.70 | 1.00 | 0 |

**After the EPUB contents-page rule, 2026-12-08**, all 32 files: EPUB furniture **0.80 → 0.64**;
every other EPUB column, and every HTML, DOCX and ODT column, unchanged (body 1.00 on all six
books). Line by line against the reader before it, only the five contents lists left (372, 462,
58, 887 and 130 words; Opticks prints none) and nothing was added. One book moved on the score
(Pressbooks' Canadian history, 1.00 → 0.00): in the others the contents strings left are the
book's own headings (*Preface*, *Letter 1*), which the body also holds, and Gutenberg's licence
lines, kept on purpose.

**After the DOCX italic-subsection rule, 2026-12-08**, all 32 files: DOCX headings **0.78 → 0.84**,
heading precision **0.89 → 0.91**; every other column of every format unchanged, the quick subset
too (it holds no document without heading styles). One file moved: the genomics manuscript with
no heading style, headings 0.24 → 0.97 (61 of 63) and precision 0.79 → 0.94. A first version that
took every italic short line also turned nine of the HardwareX template's italic instructions
into headings (its precision 0.96 → 0.69); requiring a plain paragraph after the line took them
all back out and lost none of the manuscript's 46 subsections.

**After the `#` escape, 2026-12-10**, all 32 files: two files moved, both on heading precision
only, five false headings gone. The genomics manuscript **0.94 → 1.00** (the four comment lines
of the R script it prints are text again) and Gutenberg's *Wealth of Nations* **0.95 → 0.97** (a paragraph the transcriber
wrote as `# PRICES OF WHEAT`). Format means DOCX 0.906 → 0.912 and EPUB 0.972 → 0.975, both
still 0.91 and 0.97 at two decimals; every other column of every file unchanged.

**After the mixed-document rule, 2026-12-22**, all 32 files: DOCX headings **0.84 → 0.97** and
heading precision **0.91 → 0.98**; ODT headings **0.89 → 1.00**. The bold-line rule used to stop at
the first styled heading; it now runs when the styles give the document at most one, because one
heading divides nothing. Three files moved and the other 29 outputs are the same, byte for byte:
the genomics manuscript 0.08 → 1.00, the GOV.UK form 0.33 → 1.00, the IPBES summary 0.00 → 0.65
(precision 0.80). The number is not finely balanced here: those three have one styled heading
each, and every file its styles do divide has 14 or more. But the rule was written after looking at these three files, so the set shows that
it does no harm to the rest, not how often it will be right on a new document. Captions numbered by
a report's part (*Table SPM.1*) are now known as captions, which kept two of them out of the headings.

**Parsing an EPUB as XML, 2026-12-22**: the six books' text is the same, byte for byte. It changes
one thing the set does not hold, a formula whose tags carry a namespace prefix (`m:math`), which
came out as a line per symbol.

**How it got here.** Before the 2026-12-07 reader work (`9d4b14b`) the same set scored, among
others: ODT body 0.28 and headings 0.00 (KI-103: the reader kept only the text directly inside a
paragraph), HTML and EPUB grids 0.00 (tables flattened a cell to a line), HTML furniture 0.46
(Wikipedia kept 82% of its furniture strings), DOCX notes 0.20. Each cause and its fix is in the
DEVLOG entries of 2026-12-07 and in ADR-072 for the wide tables (DOCX grids 0.87 → 0.89).

**The quick subset** (14 files, `--quick`) at the same commit. Its levels differ from the full
set's, because it holds the hard cases on purpose; what it is for is direction, and on every
before and after run so far it moved the same way as the full set on every column.

| Format (files) | Body | Furniture | Headings | Heading precision | Grids | Notes |
|---|---|---|---|---|---|---|
| HTML (4) | 1.00 | 0.06 | 1.00 | 0.95 | 1.00 | 1.00 |
| EPUB (2) | 1.00 | 0.66 | 1.00 | 0.97 | 1.00 | 1.00 |
| DOCX (4) | 0.98 | 0.00 | 0.75 | 0.74 | 0.80 | 1.00 |
| ODT (4) | 0.99 | 0.00 | 0.83 | 0.98 | 0.65 | 1.00 |

## Limitations

**Of the readers**, by what the scores show:

- **EPUB furniture 0.64.** The contents pages are left out since 2026-12-08; what the score still
  counts is the books' own headings that a contents page also named (the body holds them, so the
  share is an upper bound) and Project Gutenberg's licence header, kept by the owner's choice (0
  to 0.4% of a book's words; its closing licence is already absent). A chapter's own list of its
  sections, one link per paragraph, is still read (Pressbooks' sociology book).
- **Bold-line headings beside two or more styled headings** would be missed. The set holds none: of
  the 89 bold lines in its seven files of that kind, 72 are labels, and the other 17 repeat a
  heading already read from its style.
- **A bold heading over 14 words is missed**: the spatial manuscript's Appendix 1 and 4 titles (16
  and 24 words) and the IPBES summary's lettered messages.
- **Grids in DOCX 0.89, ODT 0.70.** The tables not found as grids are two-column tables with a
  paragraph-sized cell (kept as text by choice: a label beside a paragraph reads as well as a
  grid), forms with merged cells, and a few where the note's first cell glues several
  paragraphs and cannot match a grid that is there.
- **ODT furniture 0.34** is almost all one file (1.00) whose running-header string also appears
  in its body; one other keeps 3% of its furniture strings.
- **Plain text that is not UTF-8 is read as Windows-1252**, a guess made silently: a Latin-1 `.txt`
  keeps its accented letters, a file in another script comes out as wrong letters. Not measured.

**Of the measure:**

- **Unmeasured formats:** Markdown, plain text and RTF; the ten *pending* files (four journal
  HTML pages, six EPUBs from Springer and Standard Ebooks) until they are saved by hand.
- **A sample, not every sentence.** Body is the first and last sentence of each section; text
  lost in the middle of a section is not seen. Lists are counted, not scored.
- **Furniture also in the body counts as kept**, so a furniture share above zero is an upper bound.
- **Small set.** With 6 to 12 files a format, one file moves a format's mean by 0.08 to 0.17.
  Indicative, not a benchmark.

## What could improve

- **Plain-text encoding**: detect the encoding (or say on the document page that bytes were
  dropped) instead of dropping undecodable bytes silently.
- **Merged-cell forms**: read a form's merged cells into a grid, or leave forms as text on
  purpose and say so.

## Next steps

In the order the scores rank them (the cleaning plan, local `docs/plans/`):

1. ~~The EPUB contents-page rule~~: done 2026-12-08, furniture 0.80 → 0.64, body 1.00.
2. ~~Italic subsections in a document with no heading style~~: done 2026-12-08, DOCX headings
   0.78 → 0.84, precision 0.89 → 0.91. The ODT reader has the bold-line rule but not this one
   (no ODT in the set needs it).
3. ~~A body line starting with `#`~~: done 2026-12-10, escaped in every reader but Markdown's;
   five false headings gone (the manuscript's four, one in *Wealth of Nations*).
4. ~~Bold-line headings in mixed documents~~: done 2026-12-22, DOCX headings 0.84 → 0.97,
   precision 0.91 → 0.98, ODT headings 0.89 → 1.00.
5. The ten pending files, then re-run the full set; add a Markdown, a plain-text (non-UTF-8) and
   an RTF file to the set, with notes, so every supported format is measured.
6. A middle-of-section sample in the notes (one sentence per section from the middle), so text
   lost inside a section shows.

## Re-run

```bash
uv run python -m evals.ingestion.measure fetch text-formats       # the 32 files, hash-checked
uv run python -m evals.ingestion.measure text-formats --quick     # 14 files, about 3 seconds
uv run python -m evals.ingestion.measure text-formats <label>     # all of them, about 11 seconds
uv run python -m evals.ingestion.measure text-formats <label> --compare <earlier label>
```

`--only NAME ...` scores some files; `--dump` writes each reader output beside the scores, for
reading; `--extractors FILE` reads with another copy of `extractors.py` (a `git show HEAD:` copy,
for a before and after on identical files). Results go to `<corpus>/outputs/`. From a clone the
three arXiv HTML papers have no note (their licence does not allow re-hosting the sentences a
note quotes), so 29 files are scored and the HTML row covers 5 pages.

Redrafting the notes (after a hand decision changes, or a new file joins the set):

```bash
uv run python -m evals.ingestion.measure.text_formats_notes            # all notes
uv run python -m evals.ingestion.measure.text_formats_notes --out DIR  # into DIR, to compare
```
