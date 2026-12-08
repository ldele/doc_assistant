<!-- status: active · updated: 2026-12-08 (amendment to point 1 accepted as recommended, all four points; proposed the same day); 2026-11-28 (accepted as recommended; built the same day, As built at the end) · class: append-only -->

# ADR-068 — Passage text is read as the page shows it, and what the reader leaves out is recorded

- **Status:** accepted as recommended (owner, 2026-11-28: "Accept as recommended"), all six points.
  Proposed by Claude Code the same day, for 0.9.0 session 4.
- **Date:** 2026-11-28
- **Deciders:** owner + Claude Code
- **Builds on:** [ADR-043](ADR-043-received-content-is-preserved-verbatim.md) (a user's document is
  never silently rewritten; its user-facing half "needs its own ADR before anything is built"; this
  is that ADR for the passage text), [ADR-056](ADR-056-a-space-the-page-does-not-show-is-not-text.md)
  (the line between correcting how a page is read and normalising what it says, and the record of
  each change), the extraction record of `docs/specs/ingestion-record.md` (0.9.0 session 3).
- **In one sentence:** four faults put words in a passage that the page does not have there, or
  take out words it does: a hyphen the page draws is dropped, a figure's labels are spliced into
  the prose, a running header repeats inside the text, and one page's text can stand in for the
  next; this fixes the first and last as corrections of how the page is read, moves the other two
  out of the passage into a record the reader can open, and keeps every change countable.

**To decide** (each with a recommendation):

1. **A line-end hyphen the page draws.** *Recommended:* keep it when the same document writes that
   compound with a hyphen inside a line (`position-wise`); join it otherwise (`exam-` / `ple`).
   The evidence is the PDF's own text layer and the document's own spelling, no word list.
2. **Text read off a figure** (the `Start of picture text` blocks). *Recommended:* leave it out of
   the passage text and keep it, per page, in a sidecar beside the cache, so the figure layer can
   take it up later. Not deleted: the record keeps every block.
3. **Running headers and footers.** *Recommended:* leave a line out of the passages when it opens or
   closes at least a fifth of the document's pages and at least three (the share the session-2
   review measured with, derived from each document, not tuned). The first page keeps it. Each
   line left out is in the record with its pages. **No setting yet**: the seam is ADR-056's ignore
   list, which can take a per-document "keep running lines" entry when a document shows it wrong.
4. **A page that repeats the page before it** (KI-57). *Recommended:* a page segment byte-identical
   to the one before is read again from the PDF's text layer, as `_recover_lost_page` already does
   for a lost page. A bug fix, with a count in the record.
5. **What the record holds and where it shows.** *Recommended:* the extraction record's `text`
   section gains a count per kind and the first examples (`record_version` 2); the full list goes
   to one sidecar, `<name>.md.reading.json`. *What indexing found* adds one line ("12 hyphens kept ·
   3 running lines and 8 figure texts left out · 1 page read again"); the Library summary is
   unchanged.
6. **When it lands and what it costs.** *Recommended:* in 0.9.0, with session 3's table splice, so
   the one re-read on upgrade that the splice already forces covers this too. The private eval set
   runs before and after on `llama3.1:8b` (free, `--repeat`); no locked setting moves.

## What it does to real pages (the 18 public papers of the demo corpus, 2026-11-28)

**1. Hyphens.** The Transformer paper's cache, the text its passages are cut from today:

> …achieves 28.4 BLEU on the WMT 2014 **Englishto-German** translation task…
> …and the second is a simple, **positionwise** fully connected feed-forward network.

The PDF draws `English-` and `position-` at a line end. The same paper writes `position-wise`
elsewhere inside a line, so point 1 restores *English-to-German* and *position-wise*. ResNet's cache
has `parameterfree` and `testdev` the same way. 17 of the 18 papers spell at least one compound
both ways; the line-end check above confirmed the examples quoted, not every pair. A word broken only at a line end and written nowhere else (`pre-` / `trained` with no
`pre-trained` in the paper) stays joined, as today.

**2. Figure text.** ResNet, page 1, between a footnote and the caption of Figure 1:

> `----- Start of picture text -----` 20 20 56-layer 10 10 20-layer 56-layer 20-layer
> 0 0 1 2 3 4 5 6 00 1 2 3 4 5 6 iter. (1e4) iter. (1e4) test error (%) training error (%)
> `----- End of picture text -----`

These are the plot's axis ticks and legend. The passage that holds them scores against a question
on those tokens, and the model reads them as prose. 17 of the 18 papers have such blocks, 92 in
all. Point 2 takes them out of the passage; the caption stays where it is.

**3. Running lines.** *Published as a conference paper at ICLR 2015* opens all 15 pages of the
attention paper (Bahdanau et al.), and five papers carry such a line. `mpnn_gilmer_2017` repeats
its own title on all 14 pages. Point 3 keeps each on page 1 and records the rest.

**4. A repeated page.** None of the public papers has one. The local review found it in one
scanned book: 13 pages whose text is the previous page's, so 13 pages of text never reach an answer.

## Context

ADR-043 put two rules on the user's documents: the original is never edited, and a change between
the PDF and a quoted passage can be inspected. ADR-056 then drew the line that decides where a
change may live. **A correction of how the page is read** (a space the page does not show) belongs
in the extractor, recorded. **A normalisation of what the page says** must be visible and
reversible.

Points 1 and 4 are corrections. The page draws the hyphen, and the page holds its own text;
the reader got both wrong. Points 2 and 3 take out words the page does print. They are
normalisations, so they move into a record instead of disappearing.

The session-2 review (`docs/reviews/REVIEW_2026-11-27_extraction-faults.md`, local-only) ranked
these four first because they sit in the text that retrieval scores and the model reads. Every
other fault is in metadata or a sidecar.

## Options

1. **Fix in the extractor, record each change** (recommended). One extraction path (ADR-039), so
   the cache, chunks, keywords, quotes and the source viewer's offsets read the same text.
2. **A derived reading layer:** the cache keeps today's text, and the chunker reads a cleaned copy.
   Rejected for 1 and 4: they are wrong readings, and two copies of the text disagree on offsets.
   For 2 and 3 it is what the sidecar already gives, without a second copy of the text.
3. **Leave it to retrieval:** rerank figure text down, filter running lines at query time. Rejected:
   every consumer (keywords, the concept graph, quotes) would need the same filter.
4. **Settings for each:** rejected for now (ADR-037: corpus facts, not knobs): no document has yet shown a default
   wrong. The ignore list is the seam when one does.

## Consequences

- **Easier:** passages lose the axis ticks and the repeated header lines that today match a
  question for no reason. Compounds are spelled as the paper spells them, so keyword search finds
  `position-wise` in both places.
- **Harder:** the extraction fingerprint moves (every PDF re-read once on upgrade, as the table
  splice already forces), and the record gains a sidecar per document.
- **Must revisit:** figure text joining the figure layer (point 2's seam), and the running-line rule
  on a document that prints a real repeated line, for example a form or a play's speaker names.

## Confidence

- ✓ The joined compounds are read against the PDF: the text layer, read without MuPDF's
  dehyphenation, has the line-end hyphen for each example above.
- ✓ The counts above are re-runnable on the public set (`scripts/extraction_report.py` and the
  check in this session's DEVLOG entry).
- ⚠ Nobody has checked point 3's rule by hand on documents other than papers. The before-and-after
  on session 2's three sets is the check.
- ⚠ What the change does to answers is not measured yet. The eval before and after (point 6)
  measures it.

## As built (2026-11-28)

- **Where:** `src/doc_assistant/ingest/reading.py`, run by `cache.load_or_extract` on a PDF's
  fresh text before the table splice; the sidecar is `<name>.md.reading.json`
  (`cache.reading_record_path`), deleted with the cache. The module is hashed into the PDF
  fingerprint beside the splice (`cache._table_fingerprint`), so EPUB, HTML and DOCX caches stay
  fresh. The record's `text.reading` (`record_version` 2) carries the counts; *What indexing
  found* shows them on a *Text* line. The running-line rule moved here from the session-2 report,
  which now imports it, so the report and the reading cannot disagree.
- **Beyond the drawing of point 3:** a page-edge line that is a table row or a caption's label on
  its own line (`Figure 3.`) is never a running line. No caption label was removed on the measured
  set; the guard is for documents that set one at a page's top.
- **Measured on the 18 public papers**, each indexed from scratch before and after: figure-text
  blocks in the passages 92 → 0 (17 papers), running-line hits at page edges 78 → 0 (6 papers),
  56 line-end hyphens put back. The owner's library, in the local review, shows the same, and
  KI-57's 13 repeated pages read again.

## Amendment — point 1 takes the document's own words as evidence (accepted, 2026-12-08)

- **Status:** accepted as recommended (owner, 2026-12-08: "Accept as recommended"), all four
  points. Proposed by Claude Code the same day, for 0.9.0's fast-track fixes (the PDF text
  report's first *Next step*). Points 2 to 6 are unchanged.
- **In one sentence:** a line-end hyphen the page draws is also kept when both halves occur as words
  elsewhere in the same document and the closed form occurs nowhere in it; on the 18 journal papers
  this keeps 185 of 221 real hyphens instead of 140, and hyphenates none of 552 breaks the
  publisher writes closed.

**To decide** (each with a recommendation):

1. **Widen point 1 with the document's own words (rule R1 below).** *Recommended:* yes. The
   evidence stays inside the document: its text layer says where the page drew a hyphen, its words
   say whether each half stands alone and whether the paper ever writes the word closed. No word
   list, no constant.
2. **Also veto a hyphen when another document of the library writes the closed form (rule R4).**
   *Recommended:* not now. It removes most of R1's slips on arXiv papers (below), but one
   document's reading would then depend on which other documents are in the library: the same PDF
   read in two libraries could differ, and adding a document would leave earlier readings stale
   until they are re-read. Named as the seam: when the library has a vocabulary that reading can
   consult at a stated cost, R4 is the next step, with this measure as its before.
3. **The example in *What it does to real pages*.** Point 1 said `pre-` / `trained`, with no
   `pre-trained` in the paper, stays joined. Under R1 it becomes `pre-trained` when the paper uses
   `pre` and `trained` as words and never writes `pretrained`. *Recommended:* accept that; the
   paragraph above stays as written (append-only), and this amendment is the correction.
4. **The record names the evidence.** *Recommended:* each kept hyphen in the sidecar says which
   rule kept it (`spelled`: the paper writes the compound inside a line; `words`: the halves stand
   alone and the closed form is absent), so the two count apart in *What indexing found* and a
   wrong `words` hyphen can be traced. `READING_VERSION` goes to 2, so every PDF is re-read once;
   0.9.0 re-reads every PDF on upgrade already, so landing before the release adds no second
   re-read.

**Worked example (public papers, `local/public-corpus`, 2026-12-08).** Today's stored text has
*timerestricted* on pages 1 and 4 of V03, *deidentified* twice in V06, and *largescale*,
*highquality*, *selfadministered*, *middleaged* in others: the page draws each hyphen at a line
end, the publisher's XML writes each hyphenated, and none of these papers writes the compound
inside a line, so point 1 has no evidence. Each paper does use both halves as words (*time*,
*restricted*; *identified*) and never writes the word closed. R1 keeps the hyphen in all of them.
What R1 does not reach: a compound whose halves never stand alone in that paper, mostly names
(*Mann-Whitney*, *Kruskal-Wallis*, *Johnson-Neyman*) and words used only in that compound
(*in-person*, *time-consuming*). Those stay joined, as today.

**The measure.** Every line-end break in each PDF's text layer read without dehyphenation
(`reading._layer`, `reading._LINE_END_BREAK`), labelled by the publisher's JATS XML for the 18
journal papers: *real* when the XML writes `first-second` and not `firstsecond`, *break* for the
opposite, *both* or *none* otherwise (none: reference lists, figure text, running lines). Probe kept
in the session's scratchpad, not in the repo.

| Rule (keeps the hyphen when…) | Real kept, of 221 | Breaks hyphenated, of 552 | Unlabelled kept, of 27 |
|---|---|---|---|
| R0, point 1 today: the paper writes the compound inside a line | 140 | 0 | 0 |
| **R1:** R0, or both halves are words in the paper and the closed form is absent | **185** | **0** | 20 |
| R2: R0, or the closed form is absent | 221 | 114 | 27 |
| L0: R0 with all 52 papers' spelling pooled | 160 | 2 | 1 |
| R4: R1, vetoed when another paper of the 52 writes the closed form | 184 | 0 | 20 |

R2 fails on ordinary breaks (*assump-tion*, *com-paring*). Of the 20 unlabelled breaks R1 keeps,
most are a compound continued across a line, where the hyphen is right: *out-of-sample*,
*width-to-height*, *emotion- and motivation-related*.

**On the 34 arXiv papers** (no XML, so no labels): 2,966 breaks; R0 keeps 232, R1 adds 86. Read by
eye, not against the page, about 14 of the 86 are TeX hyphenating a closed word at a part-word
boundary: *frame-work*, *al-low* (twice), *other-wise*, *some-what*, *out-perform* (twice),
*work-load*, *re-place*, *sub-samples*. Both halves are words in those papers and the closed form
appears nowhere else in them, so R1 cannot tell them apart. R4 vetoes all of these, plus
*hyper-parameters* and *pre-trained*, where both spellings are in use; on the journals it loses
*pro-inflammatory*.

**Consequences.**

- **Easier:** about one in five of the real line-end hyphens on journal pages, lost today, is
  kept, so a search for *time-restricted* finds the passage that prints it at a line end.
- **Harder:** on TeX-set papers about one in six of R1's additions is a closed word stored with a
  hyphen (*frame-work*), the mirror of today's fault, and the record shows each one.
- **Scale and robustness:** one word count per document, built from the pages reading already
  opens; no library-wide pass, so the cost per document does not grow with the library. An empty
  library is unaffected; a document with no line-end hyphen is unchanged.

**Confidence.**

- ✓ The journal figures are labelled by the publisher's XML, written for the journal and blind to
  the reader. 0 of 552: with none seen, the true rate of wrong hyphens on such pages is below
  about 0.5% (rule of three, 95%).
- ⚠ The arXiv reading is by eye, on words only; nobody checked the 86 against the pages. The
  LaTeX sources (the PDF text report's *Next step* 3) would label them.
- ⚠ Not yet re-measured end to end: once built, the PDF text measure's *joined* count (116) and the
  passages measure, before and after, on a fresh scratch home.

**What would reverse it:** R1's wrong hyphens outnumbering the real ones it restores on a labelled
set of TeX-set papers; then R4, or point 1 as it was.

### As built (2026-12-08)

- **Where:** `reading.document_words` counts the document's words outside the line-end breaks,
  from every page's text layer read once; `keep_line_end_hyphens` takes them and returns each
  compound with `by` (`spelled` or `words`); the sidecar's entries carry `by`, and
  `READING_VERSION` is 2. `summary` adds `hyphens_from_words`, carried by the API's
  `ReadingSection` and shown in *What indexing found* as "12 hyphens kept (5 inferred)".
- **Two matching faults found by the first build, fixed in this change:** the text layer writes
  ligatures (`speciﬁc`) that the markdown spells out, so a break before one never matched;
  and some typesetters follow the drawn hyphen with a soft hyphen (U+00AD), which the break pattern
  did not allow. The hyphen pass now reads the layer with ligatures spelled out and allows that
  soft hyphen. A soft hyphen alone (909 line ends on the 52 PDFs) is the PDF marking a typesetting
  break and stays joined. Both fixes also reach the `spelled` rule: 298 hyphens kept that way
  before, 319 after.
- **Measured** on two fresh scratch homes of the 52 public PDFs (and the two wide DOCX), before
  (`73a9e41`) and after, with the PDF text measure: *joined* words 116 → **47**, body recall
  0.979 → **0.983**, no paper lower on recall or order, added words 3,980 → 3,894. Hyphens kept by
  `words`: 158 across the 52 PDFs. The passages measure (28 retrieval cases) moved nothing. What
  stays joined: names and words that occur only in the compound (*Mann-Whitney*, *in-person*), and
  words run together by a dropped space (*accordingto*), which is another fault.
