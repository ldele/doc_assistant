<!-- status: active · updated: 2026-12-30 (built; ADR-078 accepted) · class: living -->

# Wireframe: a paper's keywords, yours and the app's (ROADMAP 133)

The scene is `keywords.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/keywords.excalidraw`, mark it up, and export it back over the same
file. Built 2026-12-30, all five screens.

1. **Paper page: keywords have their own block** (`[k1]`)
2. **Paper page: editing the keywords** (`[k2]`)
3. **Library: one keyword on several papers** (`[k3]`)
4. **Filter by keyword: yours first** (`[k4]`)
5. **Paper page: the app found no words** (`[k5]`), what a library made by the installer shows

The papers and the app's words are from the public demo library; the words under *Yours* are made up.

## Why

A script finds 15 words for each paper, by how rare they are in the library; the installed app does not run it yet
(ROADMAP 109). Two faults follow:

- **Some are no keywords.** `wsj` and `keys` stand on *Attention Is All You Need* (KI-104).
- **Almost none is shared.** On the 28 public papers, 394 of 407 words are on one paper only, so a filter made of
  them groups nothing. Removing the wrong ones does not change that; a word a person puts on several papers does.

## What the drawing proposes

- **Two rows: *Yours*, then *Found by the app*.** A row with nothing in it is left out.
- **The block turns into its editor**, no window. Each press is kept at once, and a removed word waits below with
  *Put back*.
- **`x` removes a word from this paper only. `+` makes one of the app's words yours.**
- **Typing offers first the words other papers already have**, so the same subject is not written two ways.
- **Finding the app's words again changes the app's row only.** It never drops one of yours, nor brings back one you
  removed.
- **Keywords do not change an answer**, as today: they sort and filter the Library.

## Decided, and still open

- **All four screens are in the first version** (the owner, 2026-12-29).
- The app's row stays in view beside yours, and your words stand first in the filter even on one paper: as drawn, not
  commented on.
- How it is kept, spelling, concepts and what the words change: the seven points of
  [ADR-078](../decisions/ADR-078-a-readers-keywords-are-kept-apart.md), accepted.
- **In the build:** *Enter* takes the word as typed; the arrows or a press take one that is offered. *Esc* drops a half-typed word,
  *Done* keeps it. The app's row shows eight words before *N more*.

Each screen's `-why` text explains the proposal and is not part of the screen.

## Revisions

- **2, 2026-12-29.** *Found at indexing* was wrong: neither indexing nor a re-run finds these words, a script does. It now
  says *Found by the app*, and screen 5 shows a paper without any.
- **1, 2026-12-29.** First drawing. No markup on it.

## The reading

`screens 5 · fallbacks 0 · inferred 0 · unnamedScreens 0 · orphans 0`, read from the canvas as exported.

```text
## Wireframe reading
5 screens, 252 components, 2 connections, 0 annotations.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (17 elements), the key to the markup colours rather than part of the design.

### Drawing quality
  ⚠️  [k4-y0] overlaps [k4-p0] by 25% of its height but reads as a new row: give them one y.  (row-split)
  ⚠️  [k4-p2] overlaps [k4-y1] by 25% of its height but reads as a new row: give them one y.  (row-split)
  `wireframe --lint` lists every finding, house style included.

### Screen 1 "1 Paper page - keywords have their own block"  [k1] frame 1280x900
  1. header  [k1-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [k1-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [k1-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [k1-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [k1-side] rectangle 260x694 · fill #ffffff
    2.1. input "Search this paper and others..."  [k1-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [k1-side0] rectangle 244x34 · fill #efece5
    2.3. list-item "Needs a look 1"  [k1-side1] rectangle 244x34 · fill #ffffff
    2.4. list-item "Folder: Attention papers 9"  [k1-side2] rectangle 244x34 · fill #ffffff
  3. text "Library > Attention Is All You Need"  [k1-crumbs] text 273x16 · 13px
  4. button "About"  [k1-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [k1-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [k1-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [k1-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [k1-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [k1-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [k1-source] rectangle 90x30 · fill #ffffff
  11. heading "Attention Is All You Need"  [k1-h-title] text 284x25 · 20px
  12. button "Re-run..."  [k1-rerun] rectangle 90x30 · fill #ffffff
  13. text "Healthy"  [k1-line] text 51x15 · 12px
  14. card  [k1-meta] rectangle 982x116 · fill #ffffff
    14.1. text "Metadata"  [k1-meta-h] text 76x20 · 16px
    14.2. button "Edit metadata..."  [k1-meta-edit] rectangle 128x30 · fill #ffffff
    14.3. text "Authors: Ashish Vaswani, Noam Shazeer, Niki Par…"  [k1-meta-t] text 594x48 · 13px
  15. card  [k1-kw] rectangle 982x214 · fill #ffffff
    15.1. text "Keywords"  [k1-kw-h] text 76x20 · 16px
    15.2. button "Edit keywords..."  [k1-edit] rectangle 128x30 · fill #ffffff
    15.3. text "Yours"  [k1-yours-h] text 40x16 · 13px
    15.4. button "machine translation"  [k1-yours0] rectangle 162x30 · fill #efece5
    15.5. button "alignment"  [k1-yours1] rectangle 90x30 · fill #efece5
    15.6. text "Found by the app"  [k1-found-h] text 120x16 · 13px
    15.7. button "self-attention"  [k1-found0] rectangle 126x30 · fill #ffffff
    15.8. button "positional"  [k1-found1] rectangle 97x30 · fill #ffffff
    15.9. button "transduction"  [k1-found2] rectangle 111x30 · fill #ffffff
    15.10. button "sub-layer"  [k1-found3] rectangle 90x30 · fill #ffffff
    15.11. button "dot-product attention"  [k1-found4] rectangle 177x30 · fill #ffffff
    15.12. button "semi-supervised"  [k1-found5] rectangle 133x30 · fill #ffffff
    15.13. button "multi-head attention"  [k1-found6] rectangle 170x30 · fill #ffffff
    15.14. button "6 more"  [k1-more] rectangle 72x28 · fill #ffffff
  16. card  [k1-abs] rectangle 982x180 · fill #ffffff
    16.1. text "Abstract"  [k1-abs-h] text 76x20 · 16px
    16.2. text "The abstract, then the sections, as today."  [k1-abs-t] text 310x16 · 13px
  17. text "Today: one grey line of 15 words the app found,…"  [k1-why] text 1103x48 · 13px

### Screen 2 "2 Paper page - editing the keywords"  [k2] frame 1280x900
  1. header  [k2-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [k2-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [k2-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [k2-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [k2-side] rectangle 260x694 · fill #ffffff
    2.1. input "Search this paper and others..."  [k2-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [k2-side0] rectangle 244x34 · fill #efece5
    2.3. list-item "Needs a look 1"  [k2-side1] rectangle 244x34 · fill #ffffff
    2.4. list-item "Folder: Attention papers 9"  [k2-side2] rectangle 244x34 · fill #ffffff
  3. text "Library > Attention Is All You Need"  [k2-crumbs] text 273x16 · 13px
  4. button "About"  [k2-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [k2-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [k2-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [k2-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [k2-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [k2-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [k2-source] rectangle 90x30 · fill #ffffff
  11. heading "Attention Is All You Need"  [k2-h-title] text 284x25 · 20px
  12. button "Re-run..."  [k2-rerun] rectangle 90x30 · fill #ffffff
  13. text "Healthy"  [k2-line] text 51x15 · 12px
  14. card  [k2-meta] rectangle 982x116 · fill #ffffff
    14.1. text "Metadata"  [k2-meta-h] text 76x20 · 16px
    14.2. button "Edit metadata..."  [k2-meta-edit] rectangle 128x30 · fill #ffffff
    14.3. text "Authors: Ashish Vaswani, Noam Shazeer, Niki Par…"  [k2-meta-t] text 594x48 · 13px
  15. card  [k2-kw] rectangle 982x372 · fill #ffffff
    15.1. text "Keywords"  [k2-kw-h] text 76x20 · 16px
    15.2. button "Done"  [k2-done] rectangle 76x30 · fill #4a3fa6
    15.3. text "Yours"  [k2-yours-h] text 40x16 · 13px
    15.4. card  [k2-yours0] rectangle 188x30 · fill #efece5
      15.4.1. text "machine translation"  [k2-yours0-t] text 142x16 · 13px
      15.4.2. button "x"  [k2-yours0-x] rectangle 24x24 · fill #efece5
    15.5. input "align|"  [k2-add] rectangle 320x32 · fill #ffffff
    15.6. text "Found by the app"  [k2-found-h] text 120x16 · 13px
    15.7. card  [k2-found0] rectangle 178x30 · fill #ffffff
      15.7.1. text "self-attention"  [k2-found0-t] text 106x16 · 13px
      15.7.2. button "+"  [k2-found0-keep] rectangle 24x24 · fill #ffffff
      15.7.3. button "x"  [k2-found0-x] rectangle 24x24 · fill #ffffff
    15.8. card  [k2-found1] rectangle 149x30 · fill #ffffff
      15.8.1. text "positional"  [k2-found1-t] text 77x16 · 13px
      15.8.2. button "+"  [k2-found1-keep] rectangle 24x24 · fill #ffffff
      15.8.3. button "x"  [k2-found1-x] rectangle 24x24 · fill #ffffff
    15.9. card  [k2-found2] rectangle 163x30 · fill #ffffff
      15.9.1. text "transduction"  [k2-found2-t] text 91x16 · 13px
      15.9.2. button "+"  [k2-found2-keep] rectangle 24x24 · fill #ffffff
      15.9.3. button "x"  [k2-found2-x] rectangle 24x24 · fill #ffffff
    15.10. card  [k2-found3] rectangle 142x30 · fill #ffffff
      15.10.1. text "sub-layer"  [k2-found3-t] text 70x16 · 13px
      15.10.2. button "+"  [k2-found3-keep] rectangle 24x24 · fill #ffffff
      15.10.3. button "x"  [k2-found3-x] rectangle 24x24 · fill #ffffff
    15.11. card  [k2-found4] rectangle 229x30 · fill #ffffff
      15.11.1. text "dot-product attention"  [k2-found4-t] text 157x16 · 13px
      15.11.2. button "+"  [k2-found4-keep] rectangle 24x24 · fill #ffffff
      15.11.3. button "x"  [k2-found4-x] rectangle 24x24 · fill #ffffff
    15.12. card  [k2-found5] rectangle 185x30 · fill #ffffff
      15.12.1. text "semi-supervised"  [k2-found5-t] text 113x16 · 13px
      15.12.2. button "+"  [k2-found5-keep] rectangle 24x24 · fill #ffffff
      15.12.3. button "x"  [k2-found5-x] rectangle 24x24 · fill #ffffff
    15.13. card  [k2-found6] rectangle 222x30 · fill #ffffff
      15.13.1. text "multi-head attention"  [k2-found6-t] text 150x16 · 13px
      15.13.2. button "+"  [k2-found6-keep] rectangle 24x24 · fill #ffffff
      15.13.3. button "x"  [k2-found6-x] rectangle 24x24 · fill #ffffff
    15.14. card  [k2-found7] rectangle 98x30 · fill #ffffff
      15.14.1. text "wmt"  [k2-found7-t] text 26x16 · 13px
      15.14.2. button "+"  [k2-found7-keep] rectangle 24x24 · fill #ffffff
      15.14.3. button "x"  [k2-found7-x] rectangle 24x24 · fill #ffffff
    15.15. card  [k2-found8] rectangle 200x30 · fill #ffffff
      15.15.1. text "english-to-german"  [k2-found8-t] text 128x16 · 13px
      15.15.2. button "+"  [k2-found8-keep] rectangle 24x24 · fill #ffffff
      15.15.3. button "x"  [k2-found8-x] rectangle 24x24 · fill #ffffff
    15.16. card  [k2-found9] rectangle 156x30 · fill #ffffff
      15.16.1. text "transformer"  [k2-found9-t] text 84x16 · 13px
      15.16.2. button "+"  [k2-found9-keep] rectangle 24x24 · fill #ffffff
      15.16.3. button "x"  [k2-found9-x] rectangle 24x24 · fill #ffffff
    15.17. card  [k2-found10] rectangle 207x30 · fill #ffffff
      15.17.1. text "attention function"  [k2-found10-t] text 135x16 · 13px
      15.17.2. button "+"  [k2-found10-keep] rectangle 24x24 · fill #ffffff
      15.17.3. button "x"  [k2-found10-x] rectangle 24x24 · fill #ffffff
    15.18. card  [k2-found11] rectangle 149x30 · fill #ffffff
      15.18.1. text "sub-layers"  [k2-found11-t] text 77x16 · 13px
      15.18.2. button "+"  [k2-found11-keep] rectangle 24x24 · fill #ffffff
      15.18.3. button "x"  [k2-found11-x] rectangle 24x24 · fill #ffffff
    15.19. card  [k2-found12] rectangle 207x30 · fill #ffffff
      15.19.1. text "scaled dot-product"  [k2-found12-t] text 135x16 · 13px
      15.19.2. button "+"  [k2-found12-keep] rectangle 24x24 · fill #ffffff
      15.19.3. button "x"  [k2-found12-x] rectangle 24x24 · fill #ffffff
    15.20. text "Removed"  [k2-removed-h] text 55x16 · 13px
    15.21. text "wsj"  [k2-removed-t] text 26x16 · 13px
    15.22. button "Put back"  [k2-back0] rectangle 86x28 · fill #ffffff
    15.23. text "keys"  [k2-removed-u] text 33x16 · 13px
    15.24. button "Put back"  [k2-back1] rectangle 86x28 · fill #ffffff
  16. text "Proposed: the block itself turns into its edito…"  [k2-why] text 1052x48 · 13px
  17. menu  [k2-menu] rectangle 360x74 · fill #ffffff · over [k2], centre
    17.1. list-item "alignment, on 1 other paper"  [k2-sug0] rectangle 352x32 · fill #efece5
    17.2. list-item "Add "align" as a new keyword"  [k2-sug1] rectangle 352x32 · fill #ffffff

### Screen 3 "3 Library - one keyword on several papers"  [k3] frame 1280x900
  1. header  [k3-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [k3-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [k3-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [k3-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [k3-side] rectangle 260x694 · fill #ffffff
    2.1. input "Filter library..."  [k3-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [k3-side0] rectangle 244x34 · fill #efece5
    2.3. list-item "Needs a look 1"  [k3-side1] rectangle 244x34 · fill #ffffff
    2.4. list-item "Folder: Attention papers 9"  [k3-side2] rectangle 244x34 · fill #ffffff
  3. text "Library"  [k3-crumbs] text 55x16 · 13px
  4. text "3 selected"  [k3-count] text 77x16 · 13px
  5. button "Clear"  [k3-none] rectangle 64x30 · fill #ffffff
  6. button "Add to folder..."  [k3-folder] rectangle 144x30 · fill #ffffff
  7. button "Add keyword..."  [k3-kw] rectangle 130x30 · fill #efece5
  8. button "Re-run..."  [k3-rerun] rectangle 94x30 · fill #ffffff
  9. button "Done"  [k3-cancel] rectangle 57x30 · fill #ffffff
  10. card  [k3-tile0] rectangle 314x130 · fill #ffffff
    10.1. checkbox "Neural Machine Translation by Jointly Learning …"  [k3-tile0-c] rectangle 20x20 · fill #4a3fa6
  11. card  [k3-tile1] rectangle 314x130 · fill #ffffff
    11.1. checkbox "Attention Is All You Need"  [k3-tile1-c] rectangle 20x20 · fill #4a3fa6
  12. card  [k3-tile2] rectangle 314x130 · fill #ffffff
    12.1. checkbox "Pointer Networks"  [k3-tile2-c] rectangle 20x20 · fill #ffffff
  13. card  [k3-tile3] rectangle 314x130 · fill #ffffff
    13.1. checkbox "Order Matters: Sequence to Sequence for Sets"  [k3-tile3-c] rectangle 20x20 · fill #4a3fa6
  14. text "These 3 papers get it. One that has it already …"  [k3-dlg-t] text 470x16 · 13px
  15. card  [k3-tile4] rectangle 314x130 · fill #ffffff
    15.1. checkbox "Deep Speech 2"  [k3-tile4-c] rectangle 20x20 · fill #ffffff
  16. card  [k3-tile5] rectangle 314x130 · fill #ffffff
    16.1. checkbox "Deep Residual Learning for Image Recognition"  [k3-tile5-c] rectangle 20x20 · fill #ffffff
  17. text "Today: Select has Add to folder... and Re-run..…"  [k3-why] text 645x48 · 13px
  18. dialog "Add a keyword to 3 papers"  [k3-dlg] rectangle 480x240 · fill #ffffff · over [k3], centre
    18.1. heading "Add a keyword to 3 papers"  [k3-dlg-h] text 284x25 · 20px
    18.2. input "sequence to sequence|"  [k3-dlg-in] rectangle 432x34 · fill #ffffff
    18.3. button "Cancel"  [k3-dlg-cancel] rectangle 80x34 · fill #ffffff
    18.4. button "Add"  [k3-dlg-add] rectangle 88x34 · fill #4a3fa6
    18.5. menu  [k3-dlg-menu] rectangle 432x40 · fill #ffffff · over [k3], centre
      18.5.1. list-item "Add "sequence to sequence" as a new keyword"  [k3-dlg-s0] rectangle 424x32 · fill #efece5

### Screen 4 "4 Filter by keyword - yours first"  [k4] frame 1280x900
  1. header  [k4-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [k4-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [k4-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [k4-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [k4-side] rectangle 260x694 · fill #ffffff
    2.1. input "Filter library..."  [k4-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [k4-side0] rectangle 244x34 · fill #efece5
    2.3. list-item "Needs a look 1"  [k4-side1] rectangle 244x34 · fill #ffffff
    2.4. list-item "Folder: Attention papers 9"  [k4-side2] rectangle 244x34 · fill #ffffff
  3. text "Library"  [k4-crumbs] text 55x16 · 13px
  4. button "Filter by keyword..."  [k4-open] rectangle 160x30 · fill #ffffff
  5. card  [k4-grid] rectangle 982x590 · fill #ffffff
    5.1. text "The documents, as today."  [k4-grid-t] text 179x16 · 13px
  6. text "Today: one list, the most used first. On the 28…"  [k4-why] text 943x32 · 13px
  7. dialog "Filter by keyword"  [k4-dlg] rectangle 832x576 · fill #ffffff · over [k4], centre
    7.1. heading "Filter by keyword"  [k4-dlg-h] text 194x25 · 20px
    7.2. button "x"  [k4-dlg-x] rectangle 32x30 · fill #ffffff
    7.3. input "Search keywords"  [k4-dlg-search] rectangle 380x34 · fill #ffffff
    7.4. text "3 documents"  [k4-prev-h] text 84x16 · 13px
    7.5. text "Yours"  [k4-yours-h] text 40x16 · 13px
    7.6. list-item "Neural Machine Translation by Jointly ..."  [k4-p0] rectangle 372x42 · fill #ffffff
    7.7. list-item "sequence to sequence"  [k4-y0] rectangle 380x32 · fill #efece5
      7.7.1. text "3"  [k4-y0-n] text 11x16 · 13px
    7.8. list-item "alignment"  [k4-y1] rectangle 380x32 · fill #ffffff
      7.8.1. text "2"  [k4-y1-n] text 11x16 · 13px
    7.9. list-item "Attention Is All You Need"  [k4-p1] rectangle 372x42 · fill #ffffff
    7.10. list-item "machine translation"  [k4-y2] rectangle 380x32 · fill #ffffff
      7.10.1. text "2"  [k4-y2-n] text 11x16 · 13px
    7.11. list-item "Order Matters: Sequence to Sequence for Sets"  [k4-p2] rectangle 372x42 · fill #ffffff
    7.12. text "Found by the app, on 2 papers or more"  [k4-shared-h] text 273x16 · 13px
    7.13. list-item "lstm"  [k4-s0] rectangle 380x32 · fill #ffffff
      7.13.1. text "2"  [k4-s0-n] text 11x16 · 13px
    7.14. list-item "pointer"  [k4-s1] rectangle 380x32 · fill #ffffff
      7.14.1. text "2"  [k4-s1-n] text 11x16 · 13px
    7.15. list-item "retriever"  [k4-s2] rectangle 380x32 · fill #ffffff
      7.15.1. text "2"  [k4-s2-n] text 11x16 · 13px
    7.16. list-item "shortcut"  [k4-s3] rectangle 380x32 · fill #ffffff
      7.16.1. text "2"  [k4-s3-n] text 11x16 · 13px
    7.17. button "> Show rare (394), on 1 document"  [k4-rare] rectangle 380x32 · fill #ffffff
    7.18. button "Clear 1 selected"  [k4-clear] rectangle 130x30 · fill #ffffff
    7.19. button "Manage keywords..."  [k4-manage] rectangle 158x30 · fill #ffffff

### Screen 5 "5 Paper page - the app found no words"  [k5] frame 1280x900
  1. header  [k5-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [k5-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [k5-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [k5-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [k5-side] rectangle 260x694 · fill #ffffff
    2.1. input "Search this paper and others..."  [k5-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [k5-side0] rectangle 244x34 · fill #efece5
    2.3. list-item "Needs a look 1"  [k5-side1] rectangle 244x34 · fill #ffffff
    2.4. list-item "Folder: Attention papers 9"  [k5-side2] rectangle 244x34 · fill #ffffff
  3. text "Library > Attention Is All You Need"  [k5-crumbs] text 273x16 · 13px
  4. button "About"  [k5-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [k5-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [k5-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [k5-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [k5-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [k5-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [k5-source] rectangle 90x30 · fill #ffffff
  11. heading "Attention Is All You Need"  [k5-h-title] text 284x25 · 20px
  12. button "Re-run..."  [k5-rerun] rectangle 90x30 · fill #ffffff
  13. text "Healthy"  [k5-line] text 51x15 · 12px
  14. card  [k5-meta] rectangle 982x116 · fill #ffffff
    14.1. text "Metadata"  [k5-meta-h] text 76x20 · 16px
    14.2. button "Edit metadata..."  [k5-meta-edit] rectangle 128x30 · fill #ffffff
    14.3. text "Authors: Ashish Vaswani, Noam Shazeer, Niki Par…"  [k5-meta-t] text 594x48 · 13px
  15. card  [k5-kw] rectangle 982x100 · fill #ffffff
    15.1. text "Keywords"  [k5-kw-h] text 76x20 · 16px
    15.2. button "Edit keywords..."  [k5-edit] rectangle 128x30 · fill #ffffff
    15.3. text "None yet. A word you put on several papers grou…"  [k5-none] text 579x16 · 13px
  16. card  [k5-abs] rectangle 982x180 · fill #ffffff
    16.1. text "Abstract"  [k5-abs-h] text 76x20 · 16px
    16.2. text "The abstract, then the sections, as today."  [k5-abs-t] text 310x16 · 13px
  17. text "Today: nothing is shown. The installed app does…"  [k5-why] text 936x32 · 13px

### Navigation (2)
  button "Edit keywords..." [k1-edit] → screen "2 Paper page - editing the keyw…" [k2]   (arrow [f1])
  button "Add" [k3-dlg-add] → screen "4 Filter by keyword - yours fir…" [k4]   (arrow [f2])
```
