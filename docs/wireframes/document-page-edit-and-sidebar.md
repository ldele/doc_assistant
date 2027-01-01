<!-- status: active · updated: 2027-01-01 (similar papers have their own drawing); 2026-12-30 (the sidebar built); 2026-12-29 (the *Edit* menu built, tried and taken out) · class: living -->

# Wireframe: edit buttons on the document page, and documents in the sidebar (ROADMAP 133, 134)

The scene is `document-page-edit-and-sidebar.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/document-page-edit-and-sidebar.excalidraw`, mark it up, and
export it back over the same file. Screen 1 was built, tried on a real
library and taken out the same day (revision 3). Screen 2 is built, with a
plain scrolling list in place of the short one it draws (revision 5); 3 is not built.

1. **Document page: one *Edit* menu on every section** (`[e2]`), dropped after use
2. **Sidebar: the documents inside a folder** (`[b1]`)
3. **Later, not to build now: similar papers** (`[l1]`)

## The rule

A section has an edit control only when there is something of its own to correct, and it stands beside what
it corrects. A re-run is not a correction: the page has one *Re-run…*, beside the title, and another only
beside a warning that needs it. (The owner, 2026-12-29, after using the menus.)

**Dropped:** one *Edit* menu per section (built; four of the five offered little but *Re-run…*), a named
button on each section, and an *Edit* switch for the whole page. The menu can come back when figures,
tables or notes can be corrected.

| Section | What it has |
|---|---|
| Title | *Re-run…* |
| Metadata | one line a field, a mark on what is missing or doubtful, *It's fine*, *Edit metadata…* |
| Connections, Chunks, Figures | nothing |
| References | *As printed*, *Mark the list…*, and *Use the app's own list* once a list is marked |
| What indexing found | folded at the foot of the page; *Re-run…* or *Mark the list…* beside a warning |

In the Library, *Metadata to check* above the documents lists the papers with a mark, each with *Edit…*.

## The sidebar

- **The arrow folds and unfolds a folder; the folder's name does what it does today** and shows its
  documents in the main area.
- **Opening a paper unfolds the folder it was opened from** and marks the paper.
- **An unfolded folder lists every document, in the Library's order, and scrolls.** The open one is marked
  where it stands; no row moves. The folder's own row stays on top while its documents scroll by.
- **What you fold or unfold stays so,** also after a restart, and a folder that unfolded for a paper stays
  unfolded when the paper is closed.
- **Signs:** a folder, open or closed; a page, or a book for an EPUB or more than 100 pages; the file type in a
  box when it is not a PDF.
- **A paper opened from a search, a chat or *All documents* unfolds nothing;** it is marked in the folders
  that are already unfolded (the owner, 2026-12-30).
- **Moving inside one paper stays as it is** (the owner, 2026-12-29).

A paper in two folders is listed, and marked, in both. A paper in no folder is only under *All documents*.

## Later: similar papers

Drawn since in [`similar-papers.md`](similar-papers.md), which replaces `[l1]`.

The owner wants to try versions side by side before choosing one. `[l1]` holds two: highlight the similar
papers in the list, or give them a block of their own with a proposed folder of related papers and ideas,
perhaps tied to Graph. Today's similarity gives an order but no usable strength: papers of one field all score
about the same (`docs/knowledge-layer.md`). So both sketches show a rank and no number. The groupings
in the sketch are drawn by hand.

Each screen's `-why` texts explain the proposal and are not part of the screen.

## Revisions

- **5, 2026-12-30.** The owner, after use: the open paper on top with the next ones under it is bad design; show all
  of them and scroll, with signs for what each one is. The scene still draws the short list. Six rows were
  compared on real titles: the type on every row left 153 px of 184 for the title and said *PDF* each time.
- **4, 2026-12-30.** The owner accepted screen 2 as drawn; opening from a search unfolds none. The scene is
  unchanged.
- **3, 2026-12-29.** Used on a copy of the owner's library, the menus felt empty and all led to the same
  re-run. Taken out; the metadata got its own block and a list in the Library. The scene still shows screen 1
  as it was chosen.
- **2, 2026-12-29.** The owner chose the *Edit* menu. The two other layouts are off the drawing; revision 1
  keeps them in git.
- **1, 2026-12-29.** Three layouts, the sidebar, and the *later* sketch.

## The reading

`screens 3 · fallbacks 0 · inferred 0 · unnamedScreens 0 · orphans 0`, read from the canvas as exported.

```text
## Wireframe reading
3 screens, 137 components, 0 connections, 0 annotations.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (17 elements), the key to the markup colours rather than part of the design.

### Screen 1 "Document page - one Edit menu on every section"  [e2] frame 1280x1010
  1. header  [e2-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [e2-chat] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [e2-library] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [e2-graph] rectangle 86x32 · fill #f8f7f3
  2. card  [e2-side] rectangle 260x774 · fill #ffffff
    2.1. input "Search this paper and others..."  [e2-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 52"  [e2-side-r0] rectangle 244x34 · fill #ffffff
    2.3. list-item "Needs a look 3"  [e2-side-r1] rectangle 244x34 · fill #ffffff
    2.4. text "Folders"  [e2-side-h2] text 44x15 · 12px
    2.5. button "Manage..."  [e2-side-man2] rectangle 68x26 · fill #ffffff
    2.6. list-item "v 2026 papers 4"  [e2-side-r3] rectangle 244x34 · fill #ffffff
    2.7. list-item "HuBMAP Data Portal: a reso ..."  [e2-side-r4] rectangle 216x28 · fill #ffffff
    2.8. list-item "Network Origins of the Mon ..."  [e2-side-r5] rectangle 216x28 · fill #ffffff
    2.9. list-item "Substantial Neotropical ba ..."  [e2-side-r6] rectangle 216x28 · fill #ffffff
    2.10. list-item "Techno-economic and enviro ..."  [e2-side-r7] rectangle 216x28 · fill #efece5
    2.11. list-item "> Deep learning classics 10"  [e2-side-r8] rectangle 244x34 · fill #ffffff
    2.12. list-item "> Demo corpus 18"  [e2-side-r9] rectangle 244x34 · fill #ffffff
    2.13. list-item "> Retrieval 8"  [e2-side-r10] rectangle 244x34 · fill #ffffff
  3. text "Library > 2026 papers > Techno-economic and env…"  [e2-crumbs] text 777x16 · 13px
  4. button "About"  [e2-nav0] rectangle 57x26 · fill #ffffff
  5. button "What indexing found"  [e2-nav1] rectangle 155x26 · fill #ffffff
  6. button "Connections"  [e2-nav2] rectangle 99x26 · fill #ffffff
  7. button "Chunks"  [e2-nav3] rectangle 64x26 · fill #ffffff
  8. button "Figures"  [e2-nav4] rectangle 71x26 · fill #ffffff
  9. button "References"  [e2-nav5] rectangle 92x26 · fill #ffffff
  10. button "Source"  [e2-source] rectangle 88x30 · fill #ffffff
  11. text "Techno-economic and environmental assessment of…"  [e2-h-title] text 796x23 · 18px
  12. button "Edit v"  [e2-about] rectangle 78x30 · fill #ffffff
  13. text "Simon Schlehuber, Moritz Gutsch, Luca Stegemann…"  [e2-by] text 349x15 · 12px
  14. text "What indexing found"  [e2-h-found] text 158x20 · 16px
  15. button "Edit v"  [e2-found] rectangle 78x30 · fill #ffffff
  16. text "This document is healthy. The amounts look norm…"  [e2-found-t] text 312x15 · 12px
  17. text "Connections"  [e2-h-conn] text 92x20 · 16px
  18. text "No connections computed for this document yet."  [e2-conn-t] text 287x15 · 12px
  19. text "> Chunks 108 passages"  [e2-h-chunks] text 191x20 · 16px
  20. button "Edit v"  [e2-chunks] rectangle 78x30 · fill #ffffff
  21. text "Figures 7"  [e2-h-figs] text 83x20 · 16px
  22. button "Edit v"  [e2-figures] rectangle 78x30 · fill #ffffff
  23. image "Fig. 1"  [e2-fig0] rectangle 168x96 · fill #ffffff
  24. image "Fig. 2"  [e2-fig1] rectangle 168x96 · fill #ffffff
  25. image "Fig. 3"  [e2-fig2] rectangle 168x96 · fill #ffffff
  26. image "Fig. 4"  [e2-fig3] rectangle 168x96 · fill #ffffff
  27. text "References 75"  [e2-h-refs] text 116x20 · 16px
  28. button "As printed"  [e2-printed] rectangle 108x30 · fill #ffffff
  29. button "Edit v"  [e2-refs] rectangle 78x30 · fill #efece5
  30. list-item "1 IPCC. Special Report on Climate Change and La…"  [e2-ref1] rectangle 700x34 · fill #ffffff
  31. list-item "6 Sachs, J. D. et al. Six Transformations to ac…"  [e2-ref6] rectangle 700x34 · fill #ffffff
  32. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [e2-ref7] rectangle 700x34 · fill #ffffff
  33. list-item "9 Gerten, D. & Kummu, M. Feeding the world in a…"  [e2-ref8] rectangle 700x34 · fill #ffffff
  34. card  [e2-menu] rectangle 262x122 · fill #ffffff
    34.1. button "Mark the list..."  [e2-m1] rectangle 246x30 · fill #efece5
    34.2. button "Re-run..."  [e2-m2] rectangle 246x30 · fill #ffffff
    34.3. button "Use the app's own list (off)"  [e2-m3] rectangle 246x30 · fill #ffffff
  35. list-item "10 You, L. et al. Optimized agricultural manage…"  [e2-ref10] rectangle 700x34 · fill #ffffff
  36. footer "52 documents"  [e2-status] rectangle 1280x34 · fill #f8f7f3
  37. text "Proposed: the same word in the same place on ev…"  [e2-why] text 1311x49 · 13px

### Screen 2 "Sidebar - the documents inside a folder"  [b1] frame 1280x1010
  1. text "A paper is open"  [b1-t1] text 125x20 · 16px
  2. text "A very large folder"  [b1-t2] text 158x20 · 16px
  3. text "No paper is open: folded, as today"  [b1-t3] text 283x20 · 16px
  4. card  [b1-a-side] rectangle 260x774 · fill #ffffff
    4.1. input "Search this paper and others..."  [b1-a-filter] rectangle 232x32 · fill #ffffff
    4.2. list-item "All documents 52"  [b1-a-side-r0] rectangle 244x34 · fill #ffffff
    4.3. list-item "Needs a look 3"  [b1-a-side-r1] rectangle 244x34 · fill #ffffff
    4.4. text "Folders"  [b1-a-side-h2] text 44x15 · 12px
    4.5. button "Manage..."  [b1-a-side-man2] rectangle 68x26 · fill #ffffff
    4.6. list-item "v 2026 papers 4"  [b1-a-side-r3] rectangle 244x34 · fill #ffffff
    4.7. list-item "HuBMAP Data Portal: a reso ..."  [b1-a-side-r4] rectangle 216x28 · fill #ffffff
    4.8. list-item "Network Origins of the Mon ..."  [b1-a-side-r5] rectangle 216x28 · fill #ffffff
    4.9. list-item "Substantial Neotropical ba ..."  [b1-a-side-r6] rectangle 216x28 · fill #ffffff
    4.10. list-item "Techno-economic and enviro ..."  [b1-a-side-r7] rectangle 216x28 · fill #efece5
    4.11. list-item "> Deep learning classics 10"  [b1-a-side-r8] rectangle 244x34 · fill #ffffff
    4.12. list-item "> Demo corpus 18"  [b1-a-side-r9] rectangle 244x34 · fill #ffffff
    4.13. list-item "> Retrieval 8"  [b1-a-side-r10] rectangle 244x34 · fill #ffffff
  5. card  [b1-b-side] rectangle 260x774 · fill #ffffff
    5.1. input "Search this paper and others..."  [b1-b-filter] rectangle 232x32 · fill #ffffff
    5.2. list-item "All documents 9,840"  [b1-b-side-r0] rectangle 244x34 · fill #ffffff
    5.3. list-item "Needs a look 212"  [b1-b-side-r1] rectangle 244x34 · fill #ffffff
    5.4. text "Folders"  [b1-b-side-h2] text 44x15 · 12px
    5.5. button "Manage..."  [b1-b-side-man2] rectangle 68x26 · fill #ffffff
    5.6. list-item "v Demo corpus 2,140"  [b1-b-side-r3] rectangle 244x34 · fill #ffffff
    5.7. list-item "Attention Is All You Need"  [b1-b-side-r4] rectangle 216x28 · fill #efece5
    5.8. list-item "A simple neural network mo ..."  [b1-b-side-r5] rectangle 216x28 · fill #ffffff
    5.9. list-item "Deep Residual Learning for ..."  [b1-b-side-r6] rectangle 216x28 · fill #ffffff
    5.10. list-item "Deep Speech 2: End-to-End ..."  [b1-b-side-r7] rectangle 216x28 · fill #ffffff
    5.11. list-item "GPipe: Easy Scaling with M ..."  [b1-b-side-r8] rectangle 216x28 · fill #ffffff
    5.12. list-item "Identity Mappings in Deep ..."  [b1-b-side-r9] rectangle 216x28 · fill #ffffff
    5.13. list-item "Show all 2,140"  [b1-b-side-r10] rectangle 216x28 · fill #ffffff
    5.14. list-item "> Retrieval 310"  [b1-b-side-r11] rectangle 244x34 · fill #ffffff
  6. card  [b1-c-side] rectangle 260x774 · fill #ffffff
    6.1. input "Filter library..."  [b1-c-filter] rectangle 232x32 · fill #ffffff
    6.2. list-item "All documents 52"  [b1-c-side-r0] rectangle 244x34 · fill #ffffff
    6.3. list-item "Needs a look 3"  [b1-c-side-r1] rectangle 244x34 · fill #ffffff
    6.4. text "Folders"  [b1-c-side-h2] text 44x15 · 12px
    6.5. button "Manage..."  [b1-c-side-man2] rectangle 68x26 · fill #ffffff
    6.6. list-item "> 2026 papers 4"  [b1-c-side-r3] rectangle 244x34 · fill #ffffff
    6.7. list-item "> Deep learning classics 10"  [b1-c-side-r4] rectangle 244x34 · fill #ffffff
    6.8. list-item "> Demo corpus 18"  [b1-c-side-r5] rectangle 244x34 · fill #ffffff
    6.9. list-item "> Retrieval 8"  [b1-c-side-r6] rectangle 244x34 · fill #ffffff
  7. text "The arrow folds and unfolds. The folder's name …"  [b1-rules-why] text 250x195 · 13px
  8. text "Today: a folder row only shows its documents in…"  [b1-why] text 967x65 · 13px

### Screen 3 "LATER, not to build now - similar papers, two w…"  [l1] frame 1280x1010
  1. text "A - highlight them in the list"  [l1-t1] text 250x20 · 16px
  2. text "B - a block, and a proposed folder"  [l1-t2] text 283x20 · 16px
  3. card  [l1-a-side] rectangle 260x774 · fill #ffffff
    3.1. input "Search this paper and others..."  [l1-a-filter] rectangle 232x32 · fill #ffffff
    3.2. list-item "All documents 52"  [l1-a-side-r0] rectangle 244x34 · fill #ffffff
    3.3. list-item "Needs a look 3"  [l1-a-side-r1] rectangle 244x34 · fill #ffffff
    3.4. text "Folders"  [l1-a-side-h2] text 44x15 · 12px
    3.5. button "Manage..."  [l1-a-side-man2] rectangle 68x26 · fill #ffffff
    3.6. list-item "v Demo corpus 18"  [l1-a-side-r3] rectangle 244x34 · fill #ffffff
    3.7. list-item "Attention Is All You Need"  [l1-a-side-r4] rectangle 216x28 · fill #efece5
    3.8. list-item "NEURAL MACHINE TRANS ..."  [l1-a-side-r5] rectangle 216x28 · fill #d9d5f2
    3.9. list-item "Deep Residual Learning for ..."  [l1-a-side-r6] rectangle 216x28 · fill #ffffff
    3.10. list-item "ORDER MATTERS: SEQUE ..."  [l1-a-side-r7] rectangle 216x28 · fill #d9d5f2
    3.11. list-item "Neural Message Passing for ..."  [l1-a-side-r8] rectangle 216x28 · fill #ffffff
    3.12. list-item "Pointer Networks"  [l1-a-side-r9] rectangle 216x28 · fill #d9d5f2
    3.13. list-item "Scaling Laws for Neural La ..."  [l1-a-side-r10] rectangle 216x28 · fill #ffffff
    3.14. list-item "> Retrieval 8"  [l1-a-side-r11] rectangle 244x34 · fill #ffffff
  4. card  [l1-b-side] rectangle 260x774 · fill #ffffff
    4.1. input "Search this paper and others..."  [l1-b-filter] rectangle 232x32 · fill #ffffff
    4.2. list-item "All documents 52"  [l1-b-side-r0] rectangle 244x34 · fill #ffffff
    4.3. list-item "Needs a look 3"  [l1-b-side-r1] rectangle 244x34 · fill #ffffff
    4.4. text "Folders"  [l1-b-side-h2] text 44x15 · 12px
    4.5. button "Manage..."  [l1-b-side-man2] rectangle 68x26 · fill #ffffff
    4.6. list-item "> Demo corpus 18"  [l1-b-side-r3] rectangle 244x34 · fill #ffffff
    4.7. list-item "> Retrieval 8"  [l1-b-side-r4] rectangle 244x34 · fill #ffffff
    4.8. text "Similar to this paper, nearest first"  [l1-b-side-h5] text 225x15 · 12px
    4.9. list-item "1 NEURAL MACHINE TRANS ..."  [l1-b-side-r6] rectangle 216x28 · fill #ffffff
    4.10. list-item "2 Pointer Networks"  [l1-b-side-r7] rectangle 216x28 · fill #ffffff
    4.11. list-item "3 ORDER MATTERS: SEQUE ..."  [l1-b-side-r8] rectangle 216x28 · fill #ffffff
    4.12. text "Proposed folder"  [l1-b-side-h9] text 94x15 · 12px
    4.13. list-item "Attention and sequences 6"  [l1-b-side-r10] rectangle 244x34 · fill #ffffff
    4.14. text "Four papers and two concepts from Graph. Keep i…"  [l1-b-side-n11] text 194x28 · 11px
  5. text "To try side by side in the app, on your own lib…"  [l1-rules-why] text 500x114 · 13px
  6. text "From your message of 29 Dec 2026: a quick way t…"  [l1-why] text 967x33 · 13px
```
