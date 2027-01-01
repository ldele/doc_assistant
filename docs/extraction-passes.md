<!-- status: active · updated: 2027-01-01 (the average kept for similar papers); 2026-12-29 (a reference list marked by a person); 2026-12-29 (references: page numbers, headings inside a list); 2026-12-28 (a misnamed list entry, a DOI low on page 1); 2026-12-27 (columns, joined letters, tables with no caption, turned pages); 2026-12-24 (files that moved, and when a stored text is good; the year's rules; turned pages); 2026-12-24 (what keeps a document whose file is gone; a copied library); 2026-12-24 (a text re-run closed half-way; scans told apart by their file); 2026-12-24 (companion files, a missing library folder, RTF bytes); 2026-12-24 (references: the new reader, and links made when the cited paper arrives); 2026-12-24 (§6: where the reasons come from); 2026-12-24 (a document with no passages is cleaned up); 2026-12-22 (bold-line headings beside one styled heading; an EPUB is parsed as XML); 2026-12-21 (created) · class: living -->

# The extraction passes

What happens to a file between *add* and *searchable*, pass by pass: what goes in, what comes out,
the numbers each pass uses, and what it is known to get wrong.

- **How well each pass does** is measured in [`evals/ingestion/`](../evals/ingestion/README.md).
  This page names the limits and links there for the figures.
- **Why a pass works the way it does** is in the ADR each section names.
- **The numbers are checked.** `tests/unit/repo/test_extraction_passes_doc.py` compares every
  constant below with the code, and fails when a pass gains one this page does not list. The
  words around them are not checked: a change to a rule changes its section too.

## The order

| # | Pass | Code (`src/doc_assistant/`) | Runs on | Writes |
|---|---|---|---|---|
| 1 | [Is the stored text still good?](#1-is-the-stored-text-still-good) | `ingest/cache.py` | every file | nothing |
| 2 | [File to text](#2-file-to-text) | `ingest/extractors.py`; for a PDF also `ingest/column_order.py`, `ingest/pdf_fonts.py` | every new or changed file | (handed on) |
| 3 | [Read as the page shows](#3-read-as-the-page-shows) | `ingest/reading.py` | PDF | `.reading.json` |
| 4 | [Tables](#4-tables) | `ingest/tables.py`, `ingest/table_rules.py`, `ingest/tables_marker.py` | PDF | `.tables.json`, then the stored text |
| 5 | [Passages](#5-passages) | `ingest/chunking.py` | new text only | both search stores |
| 6 | [Health](#6-health) | `ingest/health.py` | new text only | the document's row |
| 7 | [Metadata](#7-metadata) | `ingest/metadata_extractor.py`, `ingest/self_statements.py` | new text only | the document's blank fields |
| 8 | [Text addressed to an AI](#8-text-addressed-to-an-ai) | `checks/document_checks.py` | new text only | one check row |
| 9 | [Figures](#9-figures) | `ingest/figures.py`, `ingest/regions.py` | PDF, new text only | figure rows and images |
| 10 | [References](#10-references) | `ingest/citations.py` | new text only | reference rows |
| 11 | [The record and its warnings](#11-the-record-and-its-warnings) | `ingest/record.py` | new text only | one record row |

Passes 1 to 4 make the stored text. Passes 5 and 6 run file by file. Passes 7 to 11 run once, after
the last file, over the documents this run indexed.

**A pass that fails never loses the document.** An error in pass 3 leaves the text as pass 2 gave
it; an error in 4 leaves it without tables; an error in 7 to 11 is logged, and for 9 and 10
recorded. An error in 1, 2, 5 or 6 fails that file alone, and the reason is shown on its row.

**A text re-run closed half-way loses nothing.** *Re-run… > Text & chunks* reads the file into a
folder of its own and notes what it is about to replace; the text, passages and images in use stay
until the new ones are all stored. At the next start, or the next run, `ingest/reread.py` puts the
old ones back, or finishes the change if it had been made.

**"New text only" is the rule to remember.** A document is known by the hash of its stored text (of
its file as well when the text has no words, so that two scans of as many pages are two documents).
Same hash, and passes 5 to 11 do not run. So a fix to the figure or reference code does not reach
documents already indexed: *Re-run…* does that, part by part (ADR-048).

**Files left out before pass 1.** Another program's companion files carry a document's extension and
are not one: Word's lock file (`~$paper.docx`) and what macOS leaves on a shared drive
(`._paper.pdf`). They are skipped by name.

**A run over the whole library also takes out what was deleted**: a document whose file is gone goes,
with its rows. Two things keep it. The folder its file belongs to cannot be reached, since an
unplugged drive would then read as every file deleted. Or somebody worked on it: put it in a folder,
gave it a tag, a note, a title or a field of their own, or archived it. It then stays, findable, and
its page says the file is missing. A run started from the window never takes a document out.

**A file that moved is followed, not deleted and added.** Before anything is removed, a document
whose file is gone is matched to a new file by the bytes recorded for it, then by the text, never by
name, and keeps its folders, tags, notes and passages.

**A library copied or moved to another folder** still names its old place in every row. Each reader
looks for the library's own copy of the file instead, inside the library's own folders, and a run
over the whole library then writes the new place into its rows.

## One paper through the passes

*Dense Passage Retrieval* (Karpukhin et al., 2020), 13 pages, two columns, from the public
evaluation set:

| Pass | What it did |
|---|---|
| 2 | 13 pages to 58,211 characters. No letter-spacing to close. |
| 3 | 16 line-end hyphens put back (*dual-encoder*, *open-domain*). One figure's axis labels taken out of page 5. No running lines. |
| 4 | 6 pages carry a table caption. 6 tables placed after their captions; the text is now 61,351 characters. Two captions with no table: one is Table 7 on page 13 (sentence-sized cells, not found), the other is a sentence on page 12 that opens *Table 3. This is due to…* and only looks like a caption. |
| 5 | 47 passages to read, 237 pieces to search. |
| 7 | Title, 8 authors, 2020. No DOI is printed. |
| 9 | One figure (page 5), its pieces joined under its caption. |
| 10 | 48 references. |
| 11 | Tables: *partial*. The warning says page 13 names a table that wasn't extracted. |

## 1. Is the stored text still good?

**In:** the file's path. **Out:** the stored text, or a request to read the file again.

The text of every file is kept in `data/cache/`. It is reused when the file still has the size and
date it had when it was read, kept beside the text in `<entry>.source.json` with the file's SHA-256,
and its *fingerprint* still matches. A file with a new date and the same bytes is not read again;
one with an older date and other bytes is. A text stored before 2026-12-24 has no such record: it is
reused when it is not older than the file, and is then given one.

The fingerprint is a hash of the code that reads this format, its constants, and the versions of the
libraries it calls. A change to the EPUB reader re-reads EPUBs and nothing else. A change anywhere in
passes 3 and 4, or in the two PDF modules of pass 2, re-reads every PDF, comments aside.

Before a file is read it can be refused, with a sentence for the person who added it:

| Constant | Value | What it is for |
|---|---|---|
| `config.MAX_INGEST_FILE_BYTES` | 1073741824 | A larger file is refused (1 GiB; `DOC_MAX_INGEST_BYTES`) |
| `config.MAX_ARCHIVE_EXPANDED_BYTES` | 1073741824 | An EPUB, DOCX or ODT that unpacks to more is refused (`DOC_MAX_ARCHIVE_BYTES`) |
| `config.MAX_ARCHIVE_ENTRY_RATIO` | 1000 | So is one holding a part packed more tightly than this |
| `cache._EXTRACTION_VERSION` | 2 | Raised by hand to re-read everything |
| `cache._DATE_STEP_NS` | 2000000000 | Two dates this close (2 seconds) are one: some disks store no finer |

**Known limits**

- **Tesseract is not in the fingerprint.** Installing or removing it changes what a scan gives, and
  the stored text does not notice ([KI-47](KNOWN_ISSUES.md)).
- **A document with no passages keeps one row.** When a scan becomes readable, its empty row gives
  its folders and tags to the readable one and goes. An empty row alone for its file stays, because
  a file that gave no text this time may give some next time.

## 2. File to text

**In:** the file. **Out:** markdown. A PDF's has a `<!-- page:N -->` line before each page; the
other formats have no pages.

### PDF

Each page goes through PyMuPDF4LLM on its own, with five additions:

1. **OCR, only if Tesseract is installed** (`tesseract_data`). Provenote does not ship it. When a
   scan's own text layer is drawn over the page image, that text is painted out first, so OCR does
   not read it a second time (KI-102).
2. **A lost page is recovered.** When the markdown keeps under half of the page's text layer, the
   text layer is used instead.
3. **Letter-spacing is closed** (ADR-056): a title set as `N E U R O N S` becomes `NEURONS`, when
   the PDF shows no real space between the letters. Runs in formulas, pictures and tables are left
   alone, and so are scans, whose letter positions are estimates. Each run is recorded, and a user
   can choose to keep one.
4. **Columns are read one after the other** (`column_order`). PyMuPDF4LLM cuts a page at every blank
   strip as wide as the page, and read a two-column page top left, top right, bottom left, bottom
   right. Parts that share a gutter are now one part. Each column is ordered by the same steps, so a
   logo in the margin does not count as a column. A formula beside its label is a row, and so is a
   line of a grid of authors, centred or not. A caption set in two columns is read whole, and a journal's sidebar
   comes after the title, before the page's last heading, where it cuts no paragraph. A reference list
   that starts in two new columns under the end of the text is read after it, in one piece, also when
   the layout model calls its first entry a caption. Only the order changes, never a letter.
5. **Two letters printed as one glyph are both read** (`pdf_fonts`, KI-118). Some fonts name such a
   glyph `Q_u` and do not say which text it stands for; MuPDF then keeps the *Q*. The font is given
   the map it lacks, in memory. The search inside a paper and the mark on a cited passage open the
   PDF the same way, so they find the same words.

A page that raises in step 3 keeps its spacing; the rest of the file goes on.

| Constant | Value | What it is for |
|---|---|---|
| `extractors._SCAN_TEXT_OVER_IMAGE_MIN` | 0.8 | Share of a page's drawn characters lying over an image that makes it a scan with drawn text |
| `extractors._TEXT_LAYER_KEPT_MIN` | 0.5 | Share of the text layer the markdown must keep, or the page counts as lost |
| `extractors._HAIR` | 0.01 | Width in points given to a zero-width letter, so table cells keep the *i* of *fine* (KI-64) |
| `extractors._HALF_SPACE_EM` | 0.125 | Gap that separates a word break from letter-spacing, in em |
| `extractors._TOUCH_EM` | 0.05 | Letters closer than this touch, in em |
| `extractors._BASELINE_EM` | 0.1 | Letters further than this off the line are sub- or superscript, in em |
| `extractors._SCANNED_PAGE_MIN` | 0.8 | A page one image covers this much of is a scan |
| `column_order.GUTTER_MIN` | 3.0 | Boxes further apart than this, side to side, are in two columns (points; the library's own) |
| `column_order.SIDEBAR_SHARE` | 0.5 | A left column narrower than this share of the widest is a sidebar… |
| `column_order.SIDEBAR_BOXES` | 2 | …when it holds this many boxes; one alone is a mark in the margin |
| `column_order.STRIP_MIN` | 12.0 | A blank strip across the page this high can part it (points; the library's own) |
| `column_order.LEVEL` | 3.0 | Boxes whose tops and bottoms differ by no more are one row (points) |
| `pdf_fonts.CMAP_LINES` | 100 | Most glyphs one font's map can name (the PDF format's limit) |

**Known limits** ([measured](../evals/ingestion/pdf-text.md))

- **A scan with no text layer gives nothing without Tesseract**, and OCR reads English only.
- **A page PyMuPDF4LLM cannot read fails the whole file**, not just the page.
- **OCR text looks like any other text** once stored (ADR-039 would mark it; not built).
- **Formulas** come out glyph by glyph.
- **First-page matter** (e-mail addresses, banners) can land inside the abstract.
- **A page whose boxes no straight line parts** (a table reaching into the next column) is still
  read in the library's order.
- A PDF that holds no space characters at all keeps its spaced words.

### HTML and EPUB

One reader for both. It decodes the file (byte-order mark, then valid UTF-8, then the declared
encoding, then a guess at Windows-1252), takes the page's main part when one holds more than half
the words, and drops menus, banners, footers, hidden elements and asides that are not notes.
Headings, formulas (MathML, as TeX) and tables with their captions are kept. A line of body text
that opens with `#` is escaped, so it is not read as a heading.

An EPUB's files are read in reading order, then any file the reading order leaves out. The
navigation file and contents pages are skipped. The book's title is added on top unless a heading
already says it. A chapter is parsed as XML (`extractors._EPUB_PARSER`), a web page as HTML.

| Constant | Value | What it is for |
|---|---|---|
| `extractors.CONTENTS_MIN_LINKS` | 3 | A block with this many links into the book, mostly link text, is a contents page |

**Known limits** ([measured](../evals/ingestion/text-formats.md))

- **A wrong guess at the encoding is silent**: no warning says the file was guessed.
- **List bullets are lost.** Tables inside tables, and tables used for layout, stay as text.
- A chapter's own list of its sections, one link per paragraph, is still read.

### DOCX and ODT

Paragraphs and tables in order, with headings, footnotes and endnotes, text boxes and accepted
insertions. A heading is found by its style. In a document whose styles give it one heading or
none, a short bold line is one too, and in DOCX a short italic line followed by a plain paragraph is
a sub-heading.

A table becomes a grid when it has the shape of one; otherwise its cells are read as paragraphs.
The same test decides HTML and EPUB tables.

| Constant | Value | What it is for |
|---|---|---|
| `extractors.STYLED_HEADING_MAX_WORDS` | 50 | A longer paragraph set in a heading style is a paragraph |
| `extractors.STYLED_HEADINGS_TOO_FEW` | 1 | With more styled headings than this, bold lines stay text |
| `extractors.BOLD_HEADING_MAX_WORDS` | 14 | A longer bold line is emphasis, not a heading |
| `extractors.DOCX_TABLE_MIN_ROWS` | 2 | Fewest rows of a grid |
| `extractors.DOCX_TABLE_MIN_COLS` | 2 | Fewest columns of a grid |
| `extractors.DOCX_TABLE_MAX_CELL_CHARS` | 500 | A longer cell makes it a layout, not a grid… |
| `extractors.WIDE_TABLE_MIN_COLS` | 3 | …unless this many columns are filled (ADR-072) |
| `extractors._ODT_MAX_REPEAT` | 64 | Most repeated columns followed in an ODT row |

**Known limits** ([measured](../evals/ingestion/text-formats.md))

- **Not read:** headers, footers, comments, deleted text, images. DOCX list numbering is lost.
- **Two styled headings turn the bold-line rule off** for the whole document, so any bold headings
  beside them are missed.
- A table with a paragraph-sized cell and two columns stays as text, by choice.

### RTF, Markdown and plain text

RTF through `striprtf`, with the encoding the file declares; a byte that encoding does not define
becomes a replacement mark (�) and the rest is read. Markdown is stored word for word.
Plain text too, except that a line opening with `#` is escaped. None of the three is measured.

## 3. Read as the page shows

**In:** a PDF's text and the PDF. **Out:** the text with four changes, and a file beside it listing
each one (ADR-068). In this order:

1. **A page that repeats the page before** is read again from the text layer (KI-57).
2. **Line-end hyphens.** Pass 2 joins every one, so *dual-* / *encoder* became *dualencoder*. The
   hyphen comes back when the document spells the word with a hyphen elsewhere (`spelled`), or when
   both halves occur as words of their own and the joined form never does (`words`).
3. **Text read off a figure** (axis labels, legends) leaves the page.
4. **Running headers and footers** leave every page but the first: a line among a page's first or
   last few that recurs across the document, digits ignored. Table rows and caption labels never
   count.

Nothing is removed without being recorded.

| Constant | Value | What it is for |
|---|---|---|
| `reading.RUNNING_MIN_PAGES` | 3 | Fewest pages a running line recurs on… |
| `reading.RUNNING_MIN_SHARE` | 0.2 | …and the least share of the pages, so a chapter title in a long book stays |
| `reading.RUNNING_MIN_CHARS` | 4 | Shorter lines are page numbers and stray marks |
| `reading.RUNNING_EDGE_LINES` | 2 | Lines looked at, at each end of a page |
| `reading.EXAMPLES_KEPT` | 5 | Examples the extraction record shows (the file beside the text keeps all) |
| `reading.READING_VERSION` | 2 | Shape of that file |

**Known limits** ([measured](../evals/ingestion/pdf-text.md))

- **A hyphen with no evidence stays joined**: a name such as *Mann-Whitney* that the paper never
  writes inside a line.
- **A hyphen can come back wrongly.** A word broken in two real words is hyphenated: *al-low*,
  *frame-work*.
- **English letters only.** A compound with an accent is not restored.
- A running line of a two-page document, or one that changes on every page, stays.

## 4. Tables

**In:** the PDF and its text. **Out:** each table as a grid on its own page, right after its
caption, and a file listing what was found, left out or not found (ADR-071).

A page is read when a line on it is a table caption (*Table 3.*, *Supplementary Table 6.*, *TABLE I*
alone on its line), or when it opens with a table carried over from the page before. On any other
page only a table that needs no caption is kept: its heads stand between its first two rules and fill
every column, none of them a number; most rows below fill two cells or more; and it has no more rules
than one a row. A page saved turned is stood upright first (KI-119).

On a page that is read:

1. **Rules.** Horizontal lines whose ends line up bound a table.
2. **Not a table:** a stretch holding running text, a caption, a picture, or a chart's curves.
3. **Rows outside the rules.** Heads just above the top rule are taken in, and a table with no rule
   at its foot is followed down over its rows. There, a line that starts under a head after the
   first is a cell running on, not running text.
4. **Cells.** Each line is cut at wide gaps, at drawn verticals, and between two numbers. Wrapped
   lines are folded into the cell above.
5. **Checks.** A table with running text or a caption inside it is *uncertain*: it is recorded and
   kept out of the passages.

| Constant | Value | What it is for |
|---|---|---|
| `tables.MIN_ROWS` | 2 | Fewest rows of a table that is kept |
| `tables.MIN_COLS` | 2 | Fewest columns with something in them |
| `tables.MAX_CELL_CHARS` | 500 | A longer cell is prose, and the table is dropped |
| `table_rules.RULE_THICKNESS` | 3.0 | A thicker stroke is a frame or a fill (points) |
| `table_rules.RULE_MIN_LENGTH` | 60.0 | A shorter one is an underline (points) |
| `table_rules.RULE_ALIGN` | 8.0 | How closely two rules' ends line up (points) |
| `table_rules.MAX_TABLE_SHARE` | 0.6 | Most of a page's height one table covers |
| `table_rules.SLANT_MIN` | 0.1 | A slanted stroke longer than this counts as a chart's (points) |
| `table_rules.CHART_STROKES` | 3 | This many curves or slants make a chart |
| `table_rules.PICTURE_MIN` | 15.0 | A larger image makes the box a figure (points) |
| `table_rules.CELL_GAP_SHARE` | 0.6 | A gap wider than this share of the line's height starts a cell… |
| `table_rules.CELL_GAP_MIN` | 4.5 | …and never less than this (points) |
| `table_rules.GUTTER_SHARE` | 1.5 | A wider gap is the space between two text columns |
| `table_rules.PROSE_WORDS` | 8 | Words in one cell that make a line running text… |
| `table_rules.PROSE_WIDTH` | 0.6 | …when it spans this share of the box |
| `table_rules.PROSE_COLUMN_WORDS` | 6 | The same test for text in two or three columns: words… |
| `table_rules.PROSE_COLUMN_WIDTH` | 0.3 | …and share of the box, each |
| `table_rules.PROSE_CELL_CHARS` | 80 | A longer cell alone on its row is running text |
| `table_rules.NESTED_SHARE` | 0.9 | A box this much inside another is the same table |
| `table_rules.CONTINUED_LINES_ABOVE` | 2 | Most lines above a table carried over from the page before |
| `table_rules.HEAD_LINES` | 3 | Two rules holding no more lines than this are a table's heads |
| `table_rules.OPEN_FOOT_GAP` | 1.1 | With no foot rule, a gap wider than this share of a line ends the rows |
| `table_rules.CAPTION_LEADING` | 0.6 | A wider gap ends the caption (share of a line) |
| `table_rules.WRAP_MARGIN` | 0.05 | How much closer a cell's second line sits than the next row (share of a line) |

**Known limits** ([measured](../evals/ingestion/pdf-tables.md))

- **Not found:** a table with no horizontal rules, printed sideways on an upright page, or in a scan;
  and one with no caption when a column has no head.
- **A table's text is stored twice.** The reader's own flat copy stays above the grid.
- **A merged cell** lands in one column. Heads set at an angle are left out.
- **A table dropped for its shape or a long cell is not recorded as dropped.** The page is still
  named by the warning, when its caption is in the text and no other table was kept there.
- **A sentence can pass for a caption** (*Table 3. This is due to…*). It costs a line in the record,
  not a wrong table.

`scripts/extract_tables_marker.py` is another table reader (Marker), run by hand. Indexing never
calls it.

## 5. Passages

**In:** the stored text. **Out:** two sets of passages, embedded and stored.

- **The default set** has two sizes. A long *parent* is what the model reads. Each is cut into short
  *children*, which are what the search matches. Every child carries its parent's text.
- **The baseline set** has one size. The health check, document similarity and some of the
  knowledge layer read it, and so does search when `USE_PARENT_CHILD` is off.

A cut falls at a heading if it can, then a paragraph, a line, a sentence. **Tables are cut
differently** (ADR-072): a table stays whole with its caption, one longer than a parent is cut
between rows with the caption and header row repeated, and each child from a table carries both in
front.

Each passage stores where it starts and ends in the stored text. A place that cannot be confirmed
is left out, not guessed.

| Constant | Value | What it is for |
|---|---|---|
| `config.PARENT_CHUNK_SIZE` | 2000 | Characters in a parent. **Locked** |
| `config.PARENT_CHUNK_OVERLAP` | 200 | Characters two parents share. **Locked** |
| `config.CHILD_CHUNK_SIZE` | 400 | Characters in a child. **Locked** |
| `config.CHILD_CHUNK_OVERLAP` | 50 | Characters two children share. **Locked** |
| `config.BASELINE_CHUNK_SIZE` | 1000 | Characters in a baseline passage. **Locked** |
| `config.BASELINE_CHUNK_OVERLAP` | 200 | Characters two of them share. **Locked** |
| `chunking._MAX_ABSORBED_CAPTION_CHARS` | 1000 | A longer paragraph above a table is not its caption |
| `chunking._TABLE_PIECE_CAPTION_CHARS` | 300 | How much of the caption goes in front of a table's child |
| `chunking._LOCATE_PROBE_CHARS` | 60 | Characters at each end used to find a passage in the stored text |

A locked value changes only through an experiment with the evaluation harness.

**Known limits** ([measured](../evals/ingestion/passages.md))

- **Outside tables, text is cut by size, not by meaning.** A definition and its use can land in two
  passages.
- **A table row longer than a parent is kept whole**, so that passage is longer than the rest.
- **The default set stores no page and no section.** The page is worked out from the passage's place
  when it is opened, and is the page the passage *starts* on (ADR-050). The baseline set stores the
  page the passage *ends* on.

## 6. Health

**In:** the baseline passages and the page count. **Out:** a score from 0 to 100, and *healthy*
(75 and up), *marginal* (40 and up) or *broken*. It informs and blocks nothing.

The score starts at 100. Penalties: no text, or several pages in one passage, or a scrap (−100);
too little text per page (−70 or −30); more than 15 passages per page (−30); very short passages
(−40 under 100 characters on average, −25 under 300); a PDF with no pages (−25); headings found
for under 5% of passages (−15).

| Constant | Value | What it is for |
|---|---|---|
| `health.SCRAP_CHARS` | 200 | A single passage under this is a scrap (Markdown and plain text excepted); a page averaging less gave up no text |
| `health.SPARSE_PAGE_CHARS` | 500 | Characters per page under which a document is thin |

**Known limits**

- **It judges amount, not quality.** Garbled text of a normal length is *healthy*.
- **The penalty for a document that is mostly references never applies**: the share it needs is
  always given as 0.
- **Only the word is stored.** The reasons shown on the document page and in the Library's *Summary*
  are worked out again from the stored passages, by the same rules
  (`library/document_health.py`). When the rules have changed since indexing, the page shows the
  stored word and says what the check gives now.

## 7. Metadata

**In:** the stored text and the file's name. **Out:** title, authors, year and DOI, written only
where the document has none. A catalogue's value (a Zotero import) comes first, and a user's own
edit always wins (ADR-013, ADR-049).

- **Title:** the first heading or bold line on its own that is not page furniture (*Open Access*,
  *Research article*, a link). Failing that, the title in the publisher's citation line.
- **Authors:** the names between the title and the abstract, line by line. A line that reads as a
  sentence is refused (KI-89, KI-115). Failing that, the names in the citation line.
- **Year**, the first that is found: an arXiv number in the file's name; the version-of-record
  date; *published* or *©* in the head; arXiv's own stamp, or an arXiv number above the abstract; a
  year inside the DOI; a dated copyright or publication line anywhere; a month and year above the
  abstract; *received* or *accepted*; a loose year above the abstract. A year after *cited by* or
  *citation*, one later than next year, and an arXiv number with an impossible month are never this
  paper's. A year in the file's name replaces the ones that
  are guesses: the month and year, the loose year, and an arXiv number that is not arXiv's own
  stamp above the abstract (`arXiv:1706.03762v7 [cs.CL]`), since it may be a cited paper's.
- **DOI:** the head's, else the one the journal prints on its pages, else the one the first page
  labels (*doi:*, *Digital Object Identifier*), when it prints no other and not in a footnote.

| Constant | Value | What it is for |
|---|---|---|
| `self_statements.HEAD_CHARS` | 3000 | The characters at the start that count as the head |
| `self_statements._EDGE_LINES` | 2 | Lines at each end of a page read for the journal's line |
| `metadata_extractor._AUTHOR_BLOCK_LINES` | 15 | Most lines an author block runs |
| `metadata_extractor._NAME_LOWERCASE_RUN_MAX` | 3 | Lowercase words in a row a name list can hold (*and van der*) |
| `metadata_enrich._FILL_BATCH` | 100 | Documents' texts held in memory at once |

**Known limits** ([measured](../evals/ingestion/metadata-and-warnings.md))

- **A journal's bare name can be taken as the title** (KI-54).
- **A preprint that prints its venue's year is given that year.**
- **A sentence such as *data published in 1998* near the top** can still give its year.
- **arXiv's stamp is lost from a PDF**: it is printed up the margin and does not reach the text. So
  a 2017 preprint saved as `name_2019.pdf` is given 2019; saved as a web page, it is given 2017.
- **A title under 10 characters is skipped**, and the next heading is taken instead.
- **A stored value is not replaced by a better one** on a re-read. The *Metadata* part of
  *Re-run…* replaces it, but only with something: a value the reader no longer finds stays (KI-89).
- Old scans have no title in their text at all (KI-26).

## 8. Text addressed to an AI

**In:** the stored text. **Out:** a mark on the document when it holds text written to an AI
assistant, such as planted instructions. The text is not changed. The rules and their limits are in
[`security.md`](security.md) (S5).

## 9. Figures

**In:** the PDF. **Out:** a row for each figure (page, place, caption) and its image as a PNG.
Nothing is added to the text.

1. **Which pages.** A page is looked at when it has a figure caption, a large image, or a chart's
   worth of curves (`regions.py`).
2. **One figure per caption** (ADR-070). Images and drawings that touch are joined, and each caption
   gathers the pieces nearest to it without covering running text or another caption. Captions below
   the figures and captions above them are both tried, and the reading that places more captions
   wins.
3. **No caption gathered anything:** each large image is a figure, or all the drawings of a chart
   page together, or the largest block. Each takes the nearest caption left.
4. **Captions** are followed into the next column when they carry on there.
5. **A page-sized image is the page itself**, not a figure, unless it has a caption and hardly any
   other text.
6. **A page that cannot be read** costs its own figures, and the log says which.

| Constant | Value | What it is for |
|---|---|---|
| `regions.CHART_CURVE_MIN` | 1000 | Curves that make a page a chart page |
| `regions.IMAGE_AREA_MIN` | 0.05 | Share of a page covered by images that makes it a figure page |
| `config.FIGURE_MIN_AREA_FRACTION` | 0.02 | A smaller region is a logo or an icon (share of the page) |
| `config.FIGURE_MAX_AREA_FRACTION` | 0.85 | A larger one is the page itself… |
| `config.FIGURE_PLATE_MAX_TEXT_LINES` | 20 | …unless it has a caption and no more lines than this |
| `config.FIGURE_RENDER_DPI` | 150 | Resolution of the image |
| `figures.MIN_REGION_DIM` | 1.0 | A thinner region cannot be drawn (points) |
| `figures.CAPTION_ROW_TOLERANCE` | 0.5 | How level a caption's next column starts (share of its type size) |
| `figures.CAPTION_SIZE_TOLERANCE` | 0.25 | How close its type size is (points) |
| `figures.PROSE_MIN_LINE_CHARS` | 30 | Mean characters a line that make a block running text… |
| `figures.PROSE_MIN_CHARS` | 60 | …when it holds at least this many |

**Known limits** ([measured](../evals/ingestion/pdf-figures.md))

- **PDF only.** Images in the other formats are not read.
- **A page saved turned** (a landscape table's) has its figures cut out in the right place since
  2026-12-24. Its tables are still not found.
- **A long caption is cut** where it goes on in a block below it.
- **A figure inside a scanned page of prose is lost** with the page.
- **A page's one label** decides chart or photo; a page with both gets one.

**The description is a separate, paid step** and never part of indexing:
`scripts/describe_figures.py` sends the image to a vision model. A described figure becomes
searchable the next time its document is indexed, which today takes a full rebuild (KI-44).

| Constant | Value | What it is for |
|---|---|---|
| `config.MAX_VLM_CALLS_PER_DOC` | 30 | Most calls for one document |
| `config.FIGURE_CAPTION_DESC_MIN_CHARS` | 300 | A longer caption needs no description |
| `figures.VLM_DESCRIBE_ATTEMPTS` | 2 | Tries for one figure |
| `figures.ERROR_REASON_MAX_CHARS` | 400 | Characters kept of a failure's reason |

## 10. References

**In:** the stored text, its running lines taken out. **Out:** a row for each reference (its text,
its number and place in the list, authors, year, title, DOI) and, where one matches, the document in
the library it names.

1. **Find the list:** under a *References*, *Reference List* or *Bibliography* heading, up to the
   next heading that holds a word (a logo read as `ll` does not end it). The heading may sit in a
   table cell (KI-101). With no heading, the longest run of `[1] [2] [3]…` or
   `1 2 3…` that reads as a list.
2. **Split it.** A numbered list by its own numbers: a missing number is looked for in the entry
   before it, then after the section, and one the text never prints is not invented. Numbers inside
   a line split it only when they count up, so the page number that ends an entry (*Sensors 18,
   873.*) does not open the next one. An author-year list by its bullets and by paragraphs that open like an author list.
3. **Look outside the section** for the rest of an author-year list, past any number of sections set
   inside it. What is taken is a run of entries in alphabetical order that carries on from the last
   one, so a second list in an appendix is left alone.
4. **Read each entry** (`reference_entry.py`): take off its own number, then the DOI, the arXiv id
   and the year. Authors end where the text stops reading as names; the title is the next sentence
   or the quoted text; where it was published is what follows, up to the volume and pages. A part
   that cannot be told apart is left out, never guessed. The date an entry gives for a visit to a
   web page is not its year.
5. **Match it:** the same DOI; or the first author, the year and an agreeing title; or a close
   title. Surname and year alone never match (KI-45). A paper that lists itself is not linked.
6. **After the run, link the other way** (`library/reference_links.py`): the stored references of
   every other document are matched against the documents just indexed, by the same rules.

**When a person marked the list** (ADR-077, `ingest/marked_list.py`, `library/reference_marks.py`), steps
1 to 3 are not used. The words printed on the PDF's pages are read from the first entry marked to the
last, column by column, and cut where an entry starts: at numbers that count up or keys in brackets;
else at lines on the column's edge, at a wider space, or at a line that opens with author names,
whichever gives the most entries that read like one. Running heads, and text set in another size, are
left out. The last entry ends where the next one starts, or at a space wider than the list's own. Steps
4 to 6 are the same. If the entries at the two places do not open with the words kept with the mark,
the mark is not used, and *Needs a look* says so.

**When the reader gets better.** Each row keeps its entry's text and the version of the reader that
read it (`reference_entry.READER_VERSION`). A row read by an older version is read again from that
text, with no file opened, in the next index runs; and a document's page reads each entry afresh as
it is shown, so it never waits. *Re-run… › References* reads the whole list again.

| Constant | Value | What it is for |
|---|---|---|
| `citations.ENTRY_MAX_CHARS` | 1500 | A longer text is body, not one entry |
| `citations.OUTSIDE_RUN_MIN` | 3 | Fewest entries in a row taken from outside the section |
| `citations.CITED_SHARE` | 0.5 | Share of 1 to N the body must cite before N counts as the list's length |
| `citations.FUZZY_TITLE_THRESHOLD` | 0.8 | How alike two titles are to be one paper… |
| `citations.MIN_TITLE_WORD_COVERAGE` | 0.8 | …and the share of the shorter one's words in the longer |
| `citations.MIN_CONTAINED_TITLE_CHARS` | 20 | A shorter title inside another proves nothing |
| `marked_list.MAX_COLUMNS` | 3 | Most columns a marked page is read in |
| `marked_list.COUNTED_MIN` | 3 | Entries that count up before the numbers are believed… |
| `marked_list.NUMBERS_SKIPPED` | 3 | …and numbers that may be missing between two of them |
| `marked_list.WIDER_SPACE` | 1.25 | A space this many times the usual one parts two entries… |
| `marked_list.LIST_ENDS` | 1.9 | …and one this many times ends the list |
| `marked_list.SIZE_APART` | 0.6 | Points between two sizes of type before one is not the list's |
| `marked_list.OPENING_LETTERS` | 40 | Letters compared to tell that a marked entry is still at its place |
| `reference_entry.READER_VERSION` | 1 | Raised when the reader reads differently, so old rows are read again |
| `reference_entry.MIN_DOI_SUFFIX` | 3 | A DOI with less after its slash was cut short |
| `reference_entry.AUTHORS_MAX_PLAIN_WORDS` | 2 | Ordinary words an author list may hold before it reads as a sentence |
| `reference_entry.MIN_TITLE_CHARS` | 5 | A shorter text is not a title |
| `reference_entry.MIN_VENUE_CHARS` | 2 | A shorter text does not name where a work was published |
| `reference_entry.MAX_VENUE_CHARS` | 250 | A longer one is the rest of the entry, or the next one |

**Known limits** ([measured](../evals/ingestion/references.md))

- **The kept test measures the count.** Authors, title and year were checked once, on 2026-12-24.
- **Two entries run together** now and then, in author-year lists above all.
- **Only the first list is read.** A book with a list after each chapter keeps the first one.
- **English headings only.** A list under a heading in another language is found only if it is
  numbered.
- **An entry broken by the page** can lose a part: a hyphen lost at a line's end breaks a DOI, and
  a journal set in the title's own italics stays in the title.
- **A marked list needs words on the page.** A scan has none, and other formats have no page.
- **A link follows an index run or a metadata re-run**, not an edit of a title by hand.

## 11. The record and its warnings

**In:** what passes 3, 4, 7, 9 and 10 found. **Out:** one row for the run, with a state for each
of references, figures and tables, and the facts the warnings read. The warnings are worked out
when the row is shown, so correcting a year clears its warning at once. The states, the facts and
all the warnings are in the spec, [`ingestion-record.md`](specs/ingestion-record.md).

| Constant | Value | What it is for |
|---|---|---|
| `record.RECORD_VERSION` | 9 | Shape of the row |
| `record.RECORDS_KEPT` | 5 | Rows kept for each document |
| `record.REFERENCES_FEW` | 5 | A shorter reference list is *partial* |
| `record.EMPTY_PAGES_SHARE` | 0.2 | Share of empty pages that warns |
| `record.LATER_REFERENCES` | 2 | References newer than the document that contradict its year… |
| `record.YEAR_SLACK` | 1 | …by more than this many years |
| `record.OPENING_CHARS` | 1000 | Letters and digits kept from the first page |
| `record.TITLE_ON_OPENING` | 0.5 | Share of the title that must be found there |
| `record._TITLE_RUN` | 4 | Shorter agreement is chance |

**Known limits** ([measured](../evals/ingestion/metadata-and-warnings.md))

- **No warning is not proof.** Most papers do not print the facts the cross-checks need.
- **A missing table with no caption is invisible**, here as in pass 4.

## Not part of indexing

Keywords, concepts, the stored pairs of similar documents and figure descriptions are made later, by
their own commands, from the stored text or the passages. They are described in
[`knowledge-layer.md`](knowledge-layer.md) and [`architecture.md`](architecture.md).

One thing is made at the end of an index run and is not an extraction: the average of each document's
passages, which *Similar papers* compares (ADR-080, `library/averages.py`).
