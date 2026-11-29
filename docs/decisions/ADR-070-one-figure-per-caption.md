<!-- status: active · updated: 2026-11-29 (accepted and built for 0.9.0 session 5) · class: append-only -->

# ADR-070 — A figure drawn in pieces is one figure, joined under its caption

- **Status:** accepted (owner, 2026-11-29: "Accept as recommended"), all four points; built the
  same day. Proposed by Claude Code for 0.9.0 session 5. See *As built*.
- **Date:** 2026-11-29
- **Deciders:** owner + Claude Code
- **Builds on:** Feature 4b's region geometry (`ingest/figures.py`, `select_region_bboxes`), ADR-048
  (a re-run of figures is per document and never pays a model), KI-55 (a description is carried
  only to the same rectangle).
- **In one sentence:** a figure printed as several images, many small tiles or many drawn lines is
  stored today as several uncaptioned pieces or as a caption with no image; this joins the pieces
  that belong to one caption into one rectangle.

**To decide** (each with a recommendation):

1. **Which pieces belong to a caption.** *Recommended:* every image and drawing on the page goes to
   the nearest caption it shares a column with (horizontal overlap), above or below it; the figure
   is the smallest rectangle around them, kept if it clears today's area floor. A block of running
   text between a piece and the caption stops the join, so a rule or a logo across the page is not
   swallowed.
2. **Lines on a page not classed as a chart.** *Recommended:* drawings count as pieces whenever the
   page has a figure caption, whatever its class.
3. **Pages with no caption.** *Recommended:* unchanged. With nothing to join under, guessing would
   merge separate figures.
4. **A paid description on a joined figure.** *Recommended:* drop it and say how many in the re-run
   result, as a re-run already does when a rectangle moves. A description of one panel would
   misdescribe the whole.

## What it does to real pages (public papers of the demo corpus, read 2026-11-29)

**Panels.** `nmt_attention_bahdanau_2014` page 6 prints Figure 3, four alignment plots in a two by
two grid. Today: four figures, one captioned *Figure 3*, three with none. With this: one figure,
captioned, covering the four plots.

**Lines.** `resnet_he_2015` page 4 prints Figure 3, three network diagrams drawn as lines in the
left column. Today: *Figure 3* with no image (the page is not classed as a chart). With this: one
image of the column above the caption.

**Tiles.** `rnn_regularization_zaremba_2014` page 3 prints Figures 1 and 2 as hundreds of tiny
images, each under 0.05 % of the page. Today: *Figure 1* with no image. With this: two figures,
each the rectangle around its own tiles.

## Context

Session 5 measured why figures lose their caption or image, over both sets. After the wider caption
pattern (part 1), the largest causes left are geometric: a page where every caption is already
taken and pieces remain (178 figures), pieces each below the area floor (45 caption-only) and line
drawings on pages not classed as charts (23 caption-only). The first two counts include the
private set; the ratios hold on the public one.

## Options

1. **Join under a caption (chosen).** Uses only geometry the page already gives; captioned pages
   only.
2. **Join pieces that touch or nearly touch.** Needs a distance constant, which is tuned to the
   pages looked at, and separate figures set close together would merge.
3. **Render the region between the caption and the text above it.** Robust to any drawing method,
   but it guesses the region from the text layout, which fails in multi-column pages; left to the
   in-depth track (session 6).
4. **Leave it to the in-depth track.** These are the commonest figure layouts in the papers
   measured, and the fast track has what it needs to read them.

## Consequences

- Fewer figure rows, larger crops; a caption-only row gains an image where pieces exist.
- Re-reading a document replaces its figure rows; descriptions on joined figures are dropped
  (point 4) and would need paying again.
- A caption set beside its figure (no column shared) still gets nothing: a written limit.
- Cases with no image or drawing on the caption's page (24 measured) stay caption-only.

## Confidence

The counts say where the pieces are, not that the join rule gets them right. The build is judged by
looking at the crops: every changed figure on the public set, before and after, with the wrong
joins counted.

## As built (2026-11-29)

`ingest/figures.py`, `join_under_captions`. Three things the points above did not say, each found by
looking at the crops:

- **A page sets its captions on one side of its figures.** With nearness alone, a caption closer to
  the next figure than to its own took the next one (`ntm_graves_2014` page 13: *Figure 5* on Figure
  6's image). The join is tried with every caption under its figure and with every caption over it;
  the way that gives more captions a figure wins, then the larger area, then captions underneath. A
  page mixing the two layouts serves one of them; the rest pair as before.
- **Nearest means nearest to what the caption already holds**, so a figure grows piece by piece and a
  panel sharing no column with a short caption still joins through the pieces under it.
- **Never worse than before.** Where no caption gathers anything, the old choice runs, including the
  pairing of a caption set beside its figure. A large image no caption gathered stays a figure.

*Running text* is a block whose lines average 30 characters or more and that holds 60 or more.

**Measured on the 18 public papers**, from the state after the wider caption pattern: figures 139 to
129, without a caption 19 to 0, caption only 36 to 12, captioned with an image 84 to 117. All 89
changed crops were looked at: none holds two figures or running text. **At least 14 cut off labels or
an edge** that the page draws as text or as hairlines, outside every image and drawing; one line
diagram (`rnn_regularization_zaremba_2014`, Figure 3) loses part of its boxes.

**Point 4 at indexing.** Indexing runs the same figure pass on what it re-reads, and *Re-run…*'s
result line is not shown there. The count is now in the extraction record (owner, 2026-11-29: "Yes,
add that"): the warning *N figure descriptions dropped because the figure areas changed* on the
indexing row and the document page, and a count in the Library summary. A later figure run that
drops none clears it.
