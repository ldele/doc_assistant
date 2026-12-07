<!-- status: active · updated: 2026-12-07 (created: the figure finder measured at 5ef6ae4 with the scorer moved into the repository) · class: living -->

# PDF figures and captions

Does indexing find every figure of a PDF, with its own caption, whole? Measured on the 18 journal
papers of the PDF set against their publishers' XML, which names every figure and gives its
caption.

## How it is read

The figure finder (`ingest/figures.py`) is geometry over the PDF page, with no model:

- **Which pages.** Each page is classified once (`ingest/regions.py`); only pages classed as
  holding a figure are read for figures.
- **Captions.** A block that opens with a figure label (*Figure 2*, *Fig. 3*, *Appendix 1—figure
  4*) is a caption. A caption set across two or three columns is read whole: the blocks that start
  on its first line, lie to its right and share its type size are joined onto it (2026-12-03).
- **Regions.** On a page with captions, the pieces under each caption (images, tiles, drawn
  lines) are one figure (ADR-070). Large images left over pair with a caption left over; where no
  caption gathers anything, each region pairs with its nearest unused caption. A figure-captioned
  page with no region found keeps the caption alone (*caption only*); a region with neither a box
  nor a caption is dropped.
- **What is stored.** Each region becomes one figure row (page, box, kind, caption); the crop is
  rendered to an image, and a picture model may describe it if the owner turns that on (not
  measured here).

## How it is measured

**The set.** The 18 journal papers of the PDF set's unseen part
([manifest](corpus/pdf-unseen.yaml)): PLOS ONE, eLife and BMC Public Health (first set), Scientific
Reports, Frontiers in Psychology and Nature Communications (second set), three each, all CC BY.

**The truth.** Each paper's JATS XML from Europe PMC (`fetch jats`), the publisher's own record:
86 figures with their labels and captions. eLife's 13 figure supplements and videos are left out:
the PDF lists their captions under the main legend and the images are online only. The XML was
not written for this measure, so it is blind to the finder.

**The scores** (`measure/pdf_figures.py`), from the finder as indexing calls it
(`detect_figure_regions`, whose regions become the library's rows one for one):

| Score | What counts | Good |
|---|---|---|
| matched | XML figures whose label a found region carries (labels reduced to a key: `figure 1`, `appendix 1 figure 3`) | high |
| labelled regions that match | precision of the same | high |
| no label | regions with no label, which cannot be checked by label | low |
| caption only | regions with a caption and no box | low |
| caption word recall | share of the XML caption's words (label off, counted with repeats) in the found caption, per matched figure | high |
| caption word precision | share of the found caption's words that are the XML's | high |

## Results

**At `5ef6ae4`, 2026-12-07**, one run (deterministic), 18 papers in about 25 seconds:

| | Result |
|---|---|
| figures matched by label | 86 of 86 |
| labelled regions that match | 86 of 86 |
| regions with no label | 0 |
| caption only (no box) | 1 (a Nature Communications figure) |
| caption word recall, median / mean | 1.00 / 0.965 |
| caption word precision, median / mean | 1.00 / 0.991 |
| captions with word recall of 0.9 or more | 78 of 86 |

One paper (Frontiers, V04) has no figure; the finder finds none.

**How it got here.** Before the two-column caption join (`b620c31`, 2026-12-03) the same scorer
gave 60 of 86 captions at 0.9 or more, mean recall 0.877: the shortest captions were all cut at
the end of their column. ADR-070 (2026-11-29) joined figures drawn in pieces under one caption.

**The quick subset** (`--quick`, 6 papers, one per publisher, chosen to hold each failure kind,
about 13 seconds): 32 of 32 matched, mean caption recall 0.938, 27 of 32 at 0.9 or more.

## Limitations

**Of the finder**, by what the scores show:

- **Long captions cut short** (8 of 86 below 0.9 recall). Each is cut where its text carries on
  into a block below, not beside it: two PLOS ONE captions keep a third to two fifths of their
  words (U02), an eLife caption two thirds (U04), the others 0.78 to 0.89. The 2026-12-03 join
  takes blocks to the right of a caption's first line only.
- **One caption-only figure** (no crop), on a Nature Communications page.

**Of the measure:**

- **Labels and words, not boxes.** A region matched by label may crop the wrong part of the page;
  the box is not checked. The figure's kind (chart, photo, diagram) is not checked either.
- **34 papers unmeasured:** the 28 arXiv papers of the eval collections and the 6 arXiv unseen
  papers have no publisher XML. Their figures are not truthed.
- **Fitted where it is not measured.** ADR-070's rules were written on the arXiv demo papers,
  which have no XML; the 18 journal papers are the blind check, and only for labels and captions.

## What could improve

- **Join a caption's continuation below it**: a block under the caption's last line, in the same
  column and type size, that is not a caption and does not start a paragraph of the body.
- **Check the boxes**: compare each crop's box with the figure's area on the page, from a hand
  box per figure on a sample of pages.

## Next steps

1. The caption continuation below, measured here (the 8 short captions must rise; precision must
   stay at 0.99).
2. Figure truth for the arXiv papers: per figure, its label, page and a hand box, on the quick
   subset of the PDF set first, written before reading the finder's output.
3. A box score (overlap of crop and hand box) once that truth exists.

## Re-run

```bash
uv run python -m evals.ingestion.measure fetch pdf        # the PDFs, hash-checked
uv run python -m evals.ingestion.measure fetch jats       # the 18 publishers' XML files
uv run python -m evals.ingestion.measure pdf-figures --quick       # 6 papers, about 13 seconds
uv run python -m evals.ingestion.measure pdf-figures <label>       # all 18, about 25 seconds
uv run python -m evals.ingestion.measure pdf-figures <label> --compare <earlier label>
```

No data home and no model are needed: the measure calls the finder on each PDF. Nine of the
papers come from Springer Nature, whose site answers a script with a bot check; see
[pdf-tables.md](pdf-tables.md#re-run). Results go to `<corpus>/outputs/pdf-figures-<label>.json`.
