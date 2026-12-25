<!-- status: active · updated: 2026-12-25 (revision 2, tried as a mock and built) · class: living -->

# Wireframe: one search box in the Library (ROADMAP 127)

The scene is `library-search.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/library-search.excalidraw`, mark it up, and export it back over
the same file.

**Revision 2, 2026-12-25, approved after a clickable mock.** Two screens:

1. **One box: this paper first, then the others** (`[s1]`)
2. **A page pressed: it opens beside the paper, with the words marked** (`[s2]`)

Revision 1 had a second box on the paper's page and a bar of its own to walk the matches. The owner
found it complicated, and it was: two boxes, each with its own idea of where it looks.

## What the drawing decides

- **The sidebar's box is the only one.** With no paper open it narrows the list, as before. With one
  open there is no list to narrow, so it searches that paper, then the others by title, authors and
  file name. *Ctrl+F* goes to it.
- **One line a page**, with how many times the words are on it. One line a match gave 97 lines for a
  common word in one paper; its 14 pages can be read. Five are shown, so the other papers stay in
  view.
- **A page opens in the *Source* pane that was already there**, with every match on it marked. The
  arrow keys go from line to line and the page follows; *Enter* goes on to the next one.
- **Another paper opens on Enter or a press**, and the words stay, now about that paper.
- ***Search inside all papers…*** opens the search window (*Ctrl+K*) with the same words.
- **The words are looked for as typed**, in the order typed: capitals, accents, line ends and
  hyphens at a line's end make no difference. Finding by meaning is the search window's.

## When there is less to show

| | What is said |
|---|---|
| Nothing found | *Not in this paper.* |
| … and some pages gave no text | *3 pages gave no text, so it could still be on them.* |
| One letter typed | *Type one more letter.* |
| No page can be shown (an EPUB, a missing file) | one line a place, and the pane shows the text around it |
| Listed, but not placed on the picture | *… is on this page, but its place on it could not be found.* |

## The reading

```text
2 screens, 69 components, 1 connection, 0 annotations.
Approved: 0 of 2 screens.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

### Screen 1 "S1 — One box: this paper first, then the others"  [s1] frame 1100x780 · not approved yet
  1. header  [s1-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s1-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s1-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s1-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s1-side] rectangle 236x710 · fill #f8f7f3
    2.1. input "detached ring"  [s1-filter] rectangle 184x30 · fill #ffffff
    2.2. button "x"  [s1-clear] rectangle 28x30 · fill #f8f7f3
    2.3. text "In this paper 6 pages"  [s1-g1] text 180x14 · 11px
    2.4. list-item "p. 1 by a detached outer ring, but"  [s1-pl0] rectangle 216x30 · fill #f8f7f3
    2.5. list-item "p. 2 by a detached blue ring. Alth"  [s1-pl1] rectangle 216x30 · fill #f8f7f3
    2.6. list-item "p. 4 whose detached ring is seen in"  [s1-pl2] rectangle 216x30 · fill #f8f7f3
    2.7. list-item "p. 9 of the detached ring against"  [s1-pl3] rectangle 216x30 · fill #f8f7f3
    2.8. button "2 more pages"  [s1-more] rectangle 110x28 · fill #ffffff
    2.9. text "Other papers 1"  [s1-g2] text 180x14 · 11px
    2.10. list-item "Detached Rings in Nearby Gala... A. Author, 2021"  [s1-hit0] rectangle 216x44 · fill #f8f7f3
    2.11. button "Search inside all papers"  [s1-inside] rectangle 216x28 · fill #ffffff
  3. button "<"  [s1-back] rectangle 30x28 · fill #ffffff
  4. button "Library"  [s1-lib2] rectangle 64x28 · fill #ffffff
  5. text "> Hoag-type Galaxies: A Photometric Study of th…"  [s1-crumb] text 696x15 · 12px
  6. button "About"  [s1-ix-about] rectangle 60x28 · fill #ffffff
  7. button "What indexing found"  [s1-ix-what] rectangle 138x28 · fill #ffffff
  8. button "Connections"  [s1-ix-connections] rectangle 90x28 · fill #ffffff
  9. button "Figures"  [s1-ix-figures] rectangle 64x28 · fill #ffffff
  10. button "References"  [s1-ix-references] rectangle 84x28 · fill #ffffff
  11. button "Source"  [s1-source] rectangle 82x28 · fill #ffffff
  12. heading "Hoag-type Galaxies: A Photometric Study of the …"  [s1-title] text 816x25 · 20px
  13. text "Jingshuo Yang, Cheng Li, 2026"  [s1-by] text 200x16 · 13px
  14. button "Edit metadata..."  [s1-edit] rectangle 122x28 · fill #ffffff
  15. text "Abstract"  [s1-ah] text 100x15 · 12px
  16. text "Hoag-type galaxies contain a smooth central cor…"  [s1-ab] text 816x32 · 13px
  17. text "Reviewer. Revision 2: no second box, no bar, no…"  [s1-why] text 816x60 · 12px
  18. footer  [s1-foot] rectangle 1100x30 · fill #f8f7f3
    18.1. text "52 documents llama3.1 on this computer"  [s1-st] text 410x14 · 11px

### Screen 2 "S2 — A page pressed: the page opens beside the …"  [s2] frame 1100x780 · not approved yet
  1. header  [s2-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s2-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s2-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s2-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s2-side] rectangle 236x710 · fill #f8f7f3
    2.1. input "detached ring"  [s2-filter] rectangle 184x30 · fill #ffffff
    2.2. button "x"  [s2-clear] rectangle 28x30 · fill #f8f7f3
    2.3. text "In this paper 6 pages"  [s2-g1] text 180x14 · 11px
    2.4. list-item "p. 1 by a detached outer ring, but"  [s2-pl0] rectangle 216x30 · fill #f8f7f3
    2.5. list-item "p. 2 by a detached blue ring. Alth"  [s2-pl1] rectangle 216x30 · fill #e9e6fa
    2.6. list-item "p. 4 whose detached ring is seen in"  [s2-pl2] rectangle 216x30 · fill #f8f7f3
    2.7. list-item "p. 9 of the detached ring against"  [s2-pl3] rectangle 216x30 · fill #f8f7f3
    2.8. button "2 more pages"  [s2-more] rectangle 110x28 · fill #ffffff
    2.9. text "Other papers 1"  [s2-g2] text 180x14 · 11px
    2.10. list-item "Detached Rings in Nearby Gala... A. Author, 2021"  [s2-hit0] rectangle 216x44 · fill #f8f7f3
    2.11. button "Search inside all papers"  [s2-inside] rectangle 216x28 · fill #ffffff
  3. button "<"  [s2-back] rectangle 30x28 · fill #ffffff
  4. button "Library"  [s2-lib2] rectangle 64x28 · fill #ffffff
  5. text "> Hoag-type Galaxies: A Photometric Study of th…"  [s2-crumb] text 696x15 · 12px
  6. button "About"  [s2-ix-about] rectangle 60x28 · fill #ffffff
  7. button "What indexing found"  [s2-ix-what] rectangle 138x28 · fill #ffffff
  8. button "Connections"  [s2-ix-connections] rectangle 90x28 · fill #ffffff
  9. button "Figures"  [s2-ix-figures] rectangle 64x28 · fill #ffffff
  10. button "References"  [s2-ix-references] rectangle 84x28 · fill #ffffff
  11. button "Source"  [s2-source] rectangle 82x28 · fill #ffffff
  12. heading "Hoag-type Galaxies: A Photometric Study of the …"  [s2-title] text 380x75 · 20px
  13. text "Jingshuo Yang, Cheng Li, 2026"  [s2-by] text 200x16 · 13px
  14. button "Edit metadata..."  [s2-edit] rectangle 122x28 · fill #ffffff
  15. text "Abstract"  [s2-ah] text 100x15 · 12px
  16. text "Hoag-type galaxies contain a smooth central cor…"  [s2-ab] text 380x65 · 13px
  17. image "Source, page 2 of 19. Every match on it in yell…"  [s2-page] rectangle 416x500 · fill #ffffff
  18. text "Reviewer. This is the Source pane the app alrea…"  [s2-why] text 816x30 · 12px
  19. footer  [s2-foot] rectangle 1100x30 · fill #f8f7f3
    19.1. text "52 documents llama3.1 on this computer"  [s2-st] text 410x14 · 11px

### Navigation (1)
  list-item "p. 2 by a detached blue ring. A…" [s1-pl1] → screen "S2 — A page pressed: the page o…" [s2]   (arrow [go-place])
```
