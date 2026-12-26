<!-- status: active · updated: 2026-12-25 (revision 1, approved and built) · class: living -->

# Wireframe: what needs a look, and older papers read again (ROADMAP 127)

The scene is `needs-a-look.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/needs-a-look.excalidraw`, mark it up, and export it back over
the same file.

**Revision 1, 2026-12-25, approved as drawn.** Four screens:

1. **After an update: one offer for the whole library** (`[s1]`)
2. ***Needs a look*: what only a person can settle** (`[s2]`)
3. **A paper: only what needs the reader** (`[s3]`)
4. ***Add more…*** (`[s4]`), not built: see *Left out*.

## What the drawing decides

A paper's page said *Not done yet for this document…* for every paper an older version had read. It
mixed three things, so nobody could tell what it asked for. They are apart now:

| | Where it is said | Who acts |
|---|---|---|
| An older version read the paper; nothing is wrong | one card for the whole library (`[s1-offer]`), and the *Summary* | one press, *Read them again* |
| Something may be wrong, and a rule cannot say | *Needs a look* in the sidebar (`[s1-look]`), its list (`[s2]`), an amber box on the paper (`[s3]`) | a person, a line at a time |
| Everything is as it should be | nowhere | nobody |

- **Asked, never started alone.** Reading again can take minutes a paper (two public papers took 2 min 25 s and
  3 min 45 s without a graphics card), so it waits for *Read them again*. *Not now* puts the card away until the next version; the *Summary* keeps it.
- **Each line says what is wrong, then what it changes in an answer**, with the one button that
  settles it. *It's fine* is remembered until the finding itself changes, and has an *Undo*.
- **The row is there only when it has something to say.** No paper in the list: no row.
- The same line and the same buttons on the list and on the paper, so an answer given in one place
  holds in the other.

## What is in the list

| Finding | Said when | Its button |
|---|---|---|
| No text could be read | the paper has no passages | *Look at the pages* |
| The last re-run failed, or stopped | its report says so | *See why…* |
| Text addressed to an AI | the check marked a paragraph | *Read it* |
| Pages without text | some pages gave none | *Look at the pages* |
| Hard to read | the automatic check says *marginal* or *broken* | *See why* |
| No title, or one that is not a title; the details disagree with the paper | the record's own checks | *Edit metadata…* |

A missing author or year is not in the list: many papers print none, and the Summary counts them.

## Left out

- ***Add more…*** waits until the app can make an extra by itself (ROADMAP 109). A door to nothing
  would be worse than none.
- *Find in this paper* on the drawing's third screen was replaced by the one box of
  `library-search.md`.

## The reading

```text
4 screens, 136 components, 0 connections, 0 annotations.
Approved: 0 of 4 screens.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

### Screen 1 "S1 — After an update: one offer for the whole l…"  [s1] frame 1100x780 · not approved yet
  1. header  [s1-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s1-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s1-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s1-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s1-side] rectangle 236x710 · fill #f8f7f3
    2.1. input "Filter library..."  [s1-filter] rectangle 216x30 · fill #ffffff
    2.2. list-item "All documents 52"  [s1-all] rectangle 216x30 · fill #efece5
    2.3. list-item "Needs a look 3"  [s1-look] rectangle 216x30 · fill #f8f7f3
    2.4. text "Folders"  [s1-fh] text 120x14 · 11px
    2.5. list-item "Demo corpus 18"  [s1-f1] rectangle 216x30 · fill #f8f7f3
  3. text "Library"  [s1-h] text 200x18 · 14px
  4. button "Summary"  [s1-sum] rectangle 84x28 · fill #ffffff
  5. button "+ Add documents..."  [s1-add] rectangle 138x28 · fill #4a3fa6
  6. card  [s1-offer] rectangle 816x110 · fill #ffffff
    6.1. text "28 papers were indexed by an older version of P…"  [s1-o1] text 776x18 · 14px
    6.2. text "Chat works with them as they are. Reading them …"  [s1-o2] text 776x30 · 12px
    6.3. button "Read them again"  [s1-go] rectangle 140x28 · fill #4a3fa6
    6.4. button "Not now"  [s1-later] rectangle 84x28 · fill #ffffff
  7. card "Attention Is All You Need"  [s1-tile0] rectangle 195x100 · fill #ffffff
  8. card "ColBERT: Efficient Passage Search"  [s1-tile1] rectangle 195x100 · fill #ffffff
  9. card "Deep Residual Learning"  [s1-tile2] rectangle 195x100 · fill #ffffff
  10. card "GPipe: Easy Scaling"  [s1-tile3] rectangle 195x100 · fill #ffffff
  11. card "Neural Turing Machines"  [s1-tile4] rectangle 195x100 · fill #ffffff
  12. card "Pointer Networks"  [s1-tile5] rectangle 195x100 · fill #ffffff
  13. card "Scaling Laws for Language Models"  [s1-tile6] rectangle 195x100 · fill #ffffff
  14. card "Sentence-BERT"  [s1-tile7] rectangle 195x100 · fill #ffffff
  15. text "Reviewer. Today: every older paper shows "Not d…"  [s1-why] text 816x90 · 12px
  16. footer  [s1-foot] rectangle 1100x30 · fill #f8f7f3
    16.1. text "52 documents llama3.1 on this computer"  [s1-st] text 410x14 · 11px

### Screen 2 "S2 — Needs a look: what only a person can settle"  [s2] frame 1100x780 · not approved yet
  1. header  [s2-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s2-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s2-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s2-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s2-side] rectangle 236x710 · fill #f8f7f3
    2.1. input "Filter these..."  [s2-filter] rectangle 216x30 · fill #ffffff
    2.2. list-item "All documents 52"  [s2-all] rectangle 216x30 · fill #f8f7f3
    2.3. list-item "Needs a look 3"  [s2-look] rectangle 216x30 · fill #efece5
    2.4. text "Folders"  [s2-fh] text 120x14 · 11px
    2.5. list-item "Demo corpus 18"  [s2-f1] rectangle 216x30 · fill #f8f7f3
  3. text "Needs a look"  [s2-h] text 300x18 · 14px
  4. text "Chat works with these papers, but something may…"  [s2-h2] text 816x15 · 12px
  5. card  [s2-n0] rectangle 816x76 · fill #ffffff
    5.1. button "Hoag-type Galaxies: A Photometric Study of the …"  [s2-n0t] rectangle 520x28 · fill #ffffff
    5.2. text "5 pages have no text. Chat cannot find what is …"  [s2-n0a] text 470x15 · 12px
    5.3. button "Look at the pages"  [s2-n0b] rectangle 132x28 · fill #ffffff
    5.4. button "It's fine"  [s2-n0ok] rectangle 84x28 · fill #ffffff
  6. card  [s2-n1] rectangle 816x76 · fill #ffffff
    6.1. button "mdl_tutorial_grunwald_2004.pdf"  [s2-n1t] rectangle 520x28 · fill #ffffff
    6.2. text "No title was found. Answers name it by its file…"  [s2-n1a] text 470x15 · 12px
    6.3. button "Edit metadata..."  [s2-n1b] rectangle 122x28 · fill #ffffff
    6.4. button "It's fine"  [s2-n1ok] rectangle 84x28 · fill #ffffff
  7. card  [s2-n2] rectangle 816x76 · fill #ffffff
    7.1. button "Dense Passage Retrieval for Open-Domain Questio…"  [s2-n2t] rectangle 520x28 · fill #ffffff
    7.2. text "The last re-run failed. The paper is as it was …"  [s2-n2a] text 470x15 · 12px
    7.3. button "See why..."  [s2-n2b] rectangle 90x28 · fill #ffffff
    7.4. button "It's fine"  [s2-n2ok] rectangle 84x28 · fill #ffffff
  8. text "Reviewer. Today: these are only in Summary and …"  [s2-why] text 816x90 · 12px
  9. footer  [s2-foot] rectangle 1100x30 · fill #f8f7f3
    9.1. text "52 documents llama3.1 on this computer Reading …"  [s2-st] text 410x14 · 11px
    9.2. button "Show"  [s2-show] rectangle 60x26 · fill #ffffff

### Screen 3 "S3 — A paper: only what needs you, and a door t…"  [s3] frame 1100x780 · not approved yet
  1. header  [s3-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s3-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s3-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s3-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s3-side] rectangle 236x710 · fill #f8f7f3
    2.1. input "Find a paper..."  [s3-filter] rectangle 216x30 · fill #ffffff
    2.2. list-item "All documents 52"  [s3-all] rectangle 216x30 · fill #efece5
    2.3. list-item "Needs a look 3"  [s3-look] rectangle 216x30 · fill #f8f7f3
    2.4. text "Folders"  [s3-fh] text 120x14 · 11px
    2.5. list-item "Demo corpus 18"  [s3-f1] rectangle 216x30 · fill #f8f7f3
  3. button "<"  [s3-back] rectangle 30x28 · fill #ffffff
  4. button "Library"  [s3-lib2] rectangle 64x28 · fill #ffffff
  5. text "> Hoag-type Galaxies: A Photometric Study of th…"  [s3-crumb] text 696x15 · 12px
  6. button "About"  [s3-ix-about] rectangle 60x28 · fill #ffffff
  7. button "What indexing found"  [s3-ix-what] rectangle 138x28 · fill #ffffff
  8. button "Connections"  [s3-ix-connections] rectangle 90x28 · fill #ffffff
  9. button "Figures"  [s3-ix-figures] rectangle 64x28 · fill #ffffff
  10. button "References"  [s3-ix-references] rectangle 84x28 · fill #ffffff
  11. button "Find in this paper"  [s3-findbtn] rectangle 132x28 · fill #ffffff
  12. button "Source"  [s3-source] rectangle 82x28 · fill #ffffff
  13. heading "Hoag-type Galaxies: A Photometric Study of the …"  [s3-title] text 816x25 · 20px
  14. text "Jingshuo Yang, Cheng Li, 2026"  [s3-by] text 200x16 · 13px
  15. button "Edit metadata..."  [s3-edit] rectangle 122x28 · fill #ffffff
  16. card  [s3-need] rectangle 816x44 · fill #fbeecb
    16.1. text "5 pages have no text. Chat cannot find what is …"  [s3-need1] text 460x15 · 12px
    16.2. button "Look at the pages"  [s3-needb] rectangle 132x28 · fill #ffffff
    16.3. button "It's fine"  [s3-needok] rectangle 88x28 · fill #ffffff
  17. text "Healthy, 52 references, 15 figures, 2 tables"  [s3-found] text 280x15 · 12px
  18. button "Details"  [s3-details] rectangle 70x28 · fill #ffffff
  19. button "Add more..."  [s3-more] rectangle 92x28 · fill #ffffff
  20. button "Re-run..."  [s3-rerun] rectangle 82x28 · fill #ffffff
  21. text "Abstract"  [s3-ah] text 100x15 · 12px
  22. text "Hoag-type galaxies contain a smooth central cor…"  [s3-ab] text 816x32 · 13px
  23. text "Reviewer. Today: a grey box with "Run them..." …"  [s3-why] text 816x75 · 12px
  24. footer  [s3-foot] rectangle 1100x30 · fill #f8f7f3
    24.1. text "52 documents llama3.1 on this computer"  [s3-st] text 410x14 · 11px

### Screen 4 "S4 — Add more to this paper: the extras, each w…"  [s4] frame 1100x780 · not approved yet
  1. header  [s4-hdr] rectangle 1100x40 · fill #f8f7f3
    1.1. button "Chat"  [s4-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s4-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s4-graph] rectangle 90x28 · fill #f8f7f3
  2. sidebar  [s4-side] rectangle 236x710 · fill #f8f7f3
    2.1. input "Find a paper..."  [s4-filter] rectangle 216x30 · fill #ffffff
    2.2. list-item "All documents 52"  [s4-all] rectangle 216x30 · fill #efece5
    2.3. list-item "Needs a look 3"  [s4-look] rectangle 216x30 · fill #f8f7f3
    2.4. text "Folders"  [s4-fh] text 120x14 · 11px
    2.5. list-item "Demo corpus 18"  [s4-f1] rectangle 216x30 · fill #f8f7f3
  3. button "<"  [s4-back] rectangle 30x28 · fill #ffffff
  4. button "Library"  [s4-lib2] rectangle 64x28 · fill #ffffff
  5. text "> Hoag-type Galaxies: A Photometric Study of th…"  [s4-crumb] text 696x15 · 12px
  6. text "Reviewer. Today: these are made only by scripts…"  [s4-why] text 816x90 · 12px
  7. footer  [s4-foot] rectangle 1100x30 · fill #f8f7f3
    7.1. text "52 documents llama3.1 on this computer"  [s4-st] text 410x14 · 11px
  8. dialog "Add more to this paper"  [s4-dlg] rectangle 620x384 · fill #ffffff · over [s4], centre
    8.1. heading "Add more to this paper"  [s4-dh] text 500x25 · 20px
    8.2. button "x"  [s4-dx] rectangle 28x28 · fill #ffffff
    8.3. text "Chat already works with this paper. These are e…"  [s4-dl] text 560x16 · 13px
    8.4. card  [s4-e0] rectangle 572x72 · fill #ffffff
      8.4.1. text "Describe its 15 figures"  [s4-e0a] text 400x18 · 14px
      8.4.2. text "Chat can then find a figure by what it shows."  [s4-e0b] text 420x15 · 12px
      8.4.3. button "Describe..."  [s4-e0d] rectangle 96x28 · fill #ffffff
      8.4.4. text "Needs a model that can read pictures."  [s4-e0c] text 420x14 · 11px
    8.5. card  [s4-e1] rectangle 572x72 · fill #ffffff
      8.5.1. text "Find related papers"  [s4-e1a] text 400x18 · 14px
      8.5.2. text "Lists the papers of your library closest to thi…"  [s4-e1b] text 420x15 · 12px
      8.5.3. button "Find"  [s4-e1d] rectangle 64x28 · fill #ffffff
      8.5.4. text "Runs on this computer."  [s4-e1c] text 420x14 · 11px
    8.6. card  [s4-e2] rectangle 572x72 · fill #ffffff
      8.6.1. text "Suggest keywords"  [s4-e2a] text 400x18 · 14px
      8.6.2. text "Lets you filter the library by subject."  [s4-e2b] text 420x15 · 12px
      8.6.3. button "Suggest"  [s4-e2d] rectangle 78x28 · fill #ffffff
      8.6.4. text "Runs on this computer."  [s4-e2c] text 420x14 · 11px
    8.7. button "Close"  [s4-dclose] rectangle 72x28 · fill #ffffff
```
