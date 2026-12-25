<!-- status: active · updated: 2026-12-24 (the missing-file mark, not drawn); 2026-12-22 (revision 1 drawn at rev 411, accepted by the user in chat, no markup) · class: living -->

# Wireframe: the Library's document tile (interface review item 12)

The scene is `library-tile.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/library-tile.excalidraw`, edit it, and export it back
over the same file. It covers the tile only, not the rest of the Library (ROADMAP 105).

**Revision 1, 2026-12-21.** Two screens. The user chose to build them as drawn, without markup or
ticks, so the reading below says `not approved yet`.

1. **The grid sorted by title** (`[s1]`)
2. **Sorted by date added, while selecting** (`[s2]`)

## What the drawing decides

- **The title leads**, on up to three lines, then author and year, then one line of keywords.
- **The file type shows only when it is not PDF** (`[s1-t4-fmt]`).
- **The date added shows only when the Library is sorted by it** (`[s2-t0-date]`), as one more line
  on every tile, so all tiles stay one height.
- **The ⋯ button is in the bottom corner** (`[s1-t1-corner]`), where it never covers the title. In
  select mode the tick box takes its place (`[s2-t1-corner]`).
- **Only whole keywords, no `+N` count** (the note's open question, answered by the user). A keyword
  the Library is filtered by still comes first (`[s1-t5-k0]`).
- **Pages, passages and the date** stay in the list view and on the document page.

## Amended 2026-12-24 (ROADMAP 35): not drawn

- **A document whose file is gone says so** in amber at the start of the author line, on the tile
  and in the list: *File missing*, or *Folder not reachable* when the folder it was added from is
  not there (a drive that is not connected). The tile keeps its height and gives up some of the
  authors. Its hover text says why and that the document can still be read and searched; *Reveal in
  file explorer* is greyed for it.

```text
+------------------------------+
| A simple neural network      |
| module for relational ...    |
|                              |
| [File missing] Adam S... 2017|
| clevr  relational  rns       |
+------------------------------+
```

## Wireframe

Reading at canvas rev 411: `screens 2 · components 117 · fallbacks 0 · inferred 0 ·
unnamedScreens 0 · orphans 0`. The grey `-why` notes are the reviewer's, never built.

```text
## Wireframe reading
2 screens, 117 components, 0 connections, 0 annotations.
Approved: 0 of 2 screens.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (18 elements), the key to the markup colours rather than part of the design.

### Screen 1 "S1 — The Library grid, sorted by title"  [s1] frame 1160x800 · not approved yet
  1. header  [s1-hdr] rectangle 1160x40 · fill #f8f7f3
  2. sidebar  [s1-rail] rectangle 220x760 · fill #f8f7f3
    2.1. list-item "All documents · 28"  [s1-all] rectangle 196x32 · fill #efece5
  3. text "Library"  [s1-title] text 120x21 · 16px
  4. button "Sort: Title A–Z"  [s1-sort] rectangle 180x30 · fill #ffffff
  5. button "Grid · List · Summary"  [s1-layout] rectangle 190x30 · fill #ffffff
  6. card  [s1-t0] rectangle 209x118 · fill #f8f7f3
    6.1. text "A simple neural network module for relational r…"  [s1-t0-name] text 187x52 · 13px
    6.2. text "Adam Santoro et al. · 2017"  [s1-t0-by] text 149x14 · 11px
    6.3. text "clevr"  [s1-t0-k0] rectangle 50x17 · fill #efece5
    6.4. text "relational"  [s1-t0-k1] rectangle 80x17 · fill #efece5
  7. card  [s1-t1] rectangle 209x118 · fill #f8f7f3
    7.1. text "ColBERT: Efficient and Effective Passage Search…"  [s1-t1-name] text 187x52 · 13px
    7.2. text "Omar Khatab et al. · 2020"  [s1-t1-by] text 149x14 · 11px
    7.3. text "colbert"  [s1-t1-k0] rectangle 62x17 · fill #efece5
    7.4. text "tis"  [s1-t1-k1] rectangle 38x17 · fill #efece5
    7.5. button "..."  [s1-t1-corner] rectangle 25x25 · fill #ffffff
  8. card  [s1-t2] rectangle 209x118 · fill #f8f7f3
    8.1. text "Attention Is All You Need"  [s1-t2-name] text 187x17 · 13px
    8.2. text "2017"  [s1-t2-by] text 149x14 · 11px
    8.3. text "self-attention"  [s1-t2-k0] rectangle 104x17 · fill #efece5
    8.4. text "wsj"  [s1-t2-k1] rectangle 38x17 · fill #efece5
  9. card  [s1-t3] rectangle 209x118 · fill #f8f7f3
    9.1. text "Dense Passage Retrieval for Open-Domain Questio…"  [s1-t3-name] text 187x52 · 13px
    9.2. text "Vladimir Karpukhin et al. · 2020"  [s1-t3-by] text 149x14 · 11px
    9.3. text "dpr"  [s1-t3-k0] rectangle 38x17 · fill #efece5
    9.4. text "passages"  [s1-t3-k1] rectangle 68x17 · fill #efece5
  10. card  [s1-t4] rectangle 209x118 · fill #f8f7f3
    10.1. text "A field guide in EPUB"  [s1-t4-name] text 187x17 · 13px
    10.2. text "EPUB"  [s1-t4-fmt] rectangle 40x16 · fill #efece5
    10.3. text "A. Author · 2019"  [s1-t4-by] text 149x14 · 11px
    10.4. text "guide"  [s1-t4-k0] rectangle 50x17 · fill #efece5
    10.5. text "field"  [s1-t4-k1] rectangle 50x17 · fill #efece5
  11. card  [s1-t5] rectangle 209x118 · fill #f8f7f3
    11.1. text "Deep Residual Learning for Image Recognition"  [s1-t5-name] text 187x35 · 13px
    11.2. text "2015"  [s1-t5-by] text 149x14 · 11px
    11.3. icon  [s1-t5-edited] ellipse 6x6 · fill #4a3fa6
    11.4. text "imagenet"  [s1-t5-k0] rectangle 68x17 · fill #4a3fa6
    11.5. text "conv"  [s1-t5-k1] rectangle 44x17 · fill #efece5
  12. card  [s1-t6] rectangle 209x118 · fill #f8f7f3
    12.1. text "Neural Message Passing for Quantum Chemistry"  [s1-t6-name] text 187x35 · 13px
    12.2. text "Justin Gilmer et al. · 2017"  [s1-t6-by] text 149x14 · 11px
    12.3. text "mpnns"  [s1-t6-k0] rectangle 50x17 · fill #efece5
    12.4. text "dft"  [s1-t6-k1] rectangle 38x17 · fill #efece5
  13. card  [s1-t7] rectangle 209x118 · fill #f8f7f3
    13.1. text "Neural Turing Machines"  [s1-t7-name] text 187x17 · 13px
    13.2. text "2014"  [s1-t7-by] text 149x14 · 11px
    13.3. text "ntm"  [s1-t7-k0] rectangle 38x17 · fill #efece5
    13.4. text "memory"  [s1-t7-k1] rectangle 56x17 · fill #efece5
  14. text "Today: icon, PDF badge, title cut at two lines,…"  [s1-why] text 860x122 · 13px

### Screen 2 "S2 — Sorted by date added, while selecting"  [s2] frame 1160x800 · not approved yet
  1. header  [s2-hdr] rectangle 1160x40 · fill #f8f7f3
  2. sidebar  [s2-rail] rectangle 220x760 · fill #f8f7f3
    2.1. list-item "All documents · 28"  [s2-all] rectangle 196x32 · fill #efece5
  3. text "Library"  [s2-title] text 120x21 · 16px
  4. button "Sort: Recently added"  [s2-sort] rectangle 180x30 · fill #ffffff
  5. button "Grid · List · Summary"  [s2-layout] rectangle 190x30 · fill #ffffff
  6. card  [s2-t0] rectangle 209x138 · fill #f8f7f3
    6.1. text "A simple neural network module for relational r…"  [s2-t0-name] text 187x52 · 13px
    6.2. text "Adam Santoro et al. · 2017"  [s2-t0-by] text 149x14 · 11px
    6.3. text "Added 11/9/2026"  [s2-t0-date] text 187x14 · 11px
    6.4. text "clevr"  [s2-t0-k0] rectangle 50x17 · fill #efece5
    6.5. text "relational"  [s2-t0-k1] rectangle 80x17 · fill #efece5
    6.6. checkbox  [s2-t0-corner] rectangle 25x25 · fill #ffffff
  7. card  [s2-t1] rectangle 209x138 · fill #f8f7f3
    7.1. text "ColBERT: Efficient and Effective Passage Search…"  [s2-t1-name] text 187x52 · 13px
    7.2. text "Omar Khatab et al. · 2020"  [s2-t1-by] text 149x14 · 11px
    7.3. text "Added 11/9/2026"  [s2-t1-date] text 187x14 · 11px
    7.4. text "colbert"  [s2-t1-k0] rectangle 62x17 · fill #efece5
    7.5. text "tis"  [s2-t1-k1] rectangle 38x17 · fill #efece5
    7.6. checkbox "✓"  [s2-t1-corner] rectangle 25x25 · fill #4a3fa6
  8. card  [s2-t2] rectangle 209x138 · fill #f8f7f3
    8.1. text "Attention Is All You Need"  [s2-t2-name] text 187x17 · 13px
    8.2. text "2017"  [s2-t2-by] text 149x14 · 11px
    8.3. text "Added 11/9/2026"  [s2-t2-date] text 187x14 · 11px
    8.4. text "self-attention"  [s2-t2-k0] rectangle 104x17 · fill #efece5
    8.5. text "wsj"  [s2-t2-k1] rectangle 38x17 · fill #efece5
    8.6. checkbox "✓"  [s2-t2-corner] rectangle 25x25 · fill #4a3fa6
  9. card  [s2-t3] rectangle 209x138 · fill #f8f7f3
    9.1. text "Dense Passage Retrieval for Open-Domain Questio…"  [s2-t3-name] text 187x52 · 13px
    9.2. text "Vladimir Karpukhin et al. · 2020"  [s2-t3-by] text 149x14 · 11px
    9.3. text "Added 11/9/2026"  [s2-t3-date] text 187x14 · 11px
    9.4. text "dpr"  [s2-t3-k0] rectangle 38x17 · fill #efece5
    9.5. text "passages"  [s2-t3-k1] rectangle 68x17 · fill #efece5
    9.6. checkbox  [s2-t3-corner] rectangle 25x25 · fill #ffffff
  10. card  [s2-t4] rectangle 209x138 · fill #f8f7f3
    10.1. text "A field guide in EPUB"  [s2-t4-name] text 187x17 · 13px
    10.2. text "EPUB"  [s2-t4-fmt] rectangle 40x16 · fill #efece5
    10.3. text "A. Author · 2019"  [s2-t4-by] text 149x14 · 11px
    10.4. text "Added 11/9/2026"  [s2-t4-date] text 187x14 · 11px
    10.5. text "guide"  [s2-t4-k0] rectangle 50x17 · fill #efece5
    10.6. text "field"  [s2-t4-k1] rectangle 50x17 · fill #efece5
    10.7. checkbox  [s2-t4-corner] rectangle 25x25 · fill #ffffff
  11. card  [s2-t5] rectangle 209x138 · fill #f8f7f3
    11.1. text "Deep Residual Learning for Image Recognition"  [s2-t5-name] text 187x35 · 13px
    11.2. text "2015"  [s2-t5-by] text 149x14 · 11px
    11.3. icon  [s2-t5-edited] ellipse 6x6 · fill #4a3fa6
    11.4. text "Added 11/9/2026"  [s2-t5-date] text 187x14 · 11px
    11.5. text "imagenet"  [s2-t5-k0] rectangle 68x17 · fill #efece5
    11.6. text "conv"  [s2-t5-k1] rectangle 44x17 · fill #efece5
    11.7. checkbox  [s2-t5-corner] rectangle 25x25 · fill #ffffff
  12. card  [s2-t6] rectangle 209x138 · fill #f8f7f3
    12.1. text "Neural Message Passing for Quantum Chemistry"  [s2-t6-name] text 187x35 · 13px
    12.2. text "Justin Gilmer et al. · 2017"  [s2-t6-by] text 149x14 · 11px
    12.3. text "Added 11/9/2026"  [s2-t6-date] text 187x14 · 11px
    12.4. text "mpnns"  [s2-t6-k0] rectangle 50x17 · fill #efece5
    12.5. text "dft"  [s2-t6-k1] rectangle 38x17 · fill #efece5
    12.6. checkbox  [s2-t6-corner] rectangle 25x25 · fill #ffffff
  13. card  [s2-t7] rectangle 209x138 · fill #f8f7f3
    13.1. text "Neural Turing Machines"  [s2-t7-name] text 187x17 · 13px
    13.2. text "2014"  [s2-t7-by] text 149x14 · 11px
    13.3. text "Added 11/9/2026"  [s2-t7-date] text 187x14 · 11px
    13.4. text "ntm"  [s2-t7-k0] rectangle 38x17 · fill #efece5
    13.5. text "memory"  [s2-t7-k1] rectangle 56x17 · fill #efece5
    13.6. checkbox  [s2-t7-corner] rectangle 25x25 · fill #ffffff
  14. text "Sorted by date: every tile gains one line for t…"  [s2-why] text 860x35 · 13px
```
