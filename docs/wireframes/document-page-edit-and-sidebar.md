<!-- status: active · updated: 2026-12-29 (revision 1 drawn, waiting for the owner's choice) · class: living -->

# Wireframe: edit buttons on the document page, and documents in the sidebar (ROADMAP 133, 134)

The scene is `document-page-edit-and-sidebar.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/document-page-edit-and-sidebar.excalidraw`, mark it up, and
export it back over the same file. Nothing is built.

1. **Layout 1: each section names its own button** (`[e1]`)
2. **Layout 2: one *Edit* menu on every section** (`[e2]`), recommended
3. **Layout 3: an *Edit* switch for the whole page** (`[e3]`)
4. **Sidebar: the documents inside a folder** (`[b1]`)
5. **Later, not to build now: similar papers** (`[l1]`)

## The rule to approve

Every section of a document offers its own correction, in the same place and in the same way. A section
where nothing can be corrected yet, *Connections* today, has no button.

## The three layouts

| Layout | For | Against |
|---|---|---|
| 1. Named button | one press; says what it does | a second correction needs a second button: a marked reference list would have four |
| 2. *Edit* menu | the same word everywhere; a new correction adds a line, not a button | one more press; the menu must be opened to see what is possible; *What indexing found* and *Chunks* have one line in it today |
| 3. *Edit* switch | the page stays clean for reading; can reach single references or figures | a reader who meets a wrong list sees no way to mend it |

Layout 2 is recommended because corrections of figures, tables and notes are meant to follow the
reference list.

| Section | Today | In the menu |
|---|---|---|
| About | *Edit metadata…* | *Edit metadata…*, *Re-run…* |
| What indexing found | *Re-run…* beside a warning | *Re-run…* |
| Connections | nothing | no button |
| Chunks | nothing | *Re-run…* |
| Figures | nothing | *Re-run…*; later, *Mark a figure…* |
| References | *As printed* (a view, stays outside the menu) | *Mark the list…*, *Re-run…*, *Use the app's own list* |

## The sidebar

- **The arrow folds and unfolds a folder; the folder's name does what it does today** and shows its
  documents in the main area.
- **Opening a paper unfolds the folder it was opened from** and marks the paper.
- **A large folder** shows the open paper, a few more, then *Show all*, which opens the folder's page.
  Folders of thousands of documents must stay usable (the robustness contract).
- **Moving inside one paper stays as it is** (the owner, 2026-12-29).

## Open, for the markup

- Which layout, and is *Edit* the right word for a menu that also re-runs?
- A paper in two folders is listed in both. Which one unfolds when it is opened from a search?
- A paper in no folder is only under *All documents*. Is that enough?

## Later: similar papers

The owner wants to try versions side by side before choosing one. `[l1]` holds two: highlight the similar
papers in the list, or give them a block of their own with a proposed folder of related papers and ideas,
perhaps tied to Graph. Today's similarity gives an order but no usable strength: papers of one field all score
about the same (`docs/knowledge-layer.md`). So both sketches show a rank and no number. The groupings
in the sketch are drawn by hand.

Each screen's `-why` texts explain the proposal and are not part of the screen.

## The reading

`screens 5 · fallbacks 0 · inferred 0 · unnamedScreens 0 · orphans 0`, read from the canvas as exported.

```text
## Wireframe reading
5 screens, 247 components, 0 connections, 0 annotations.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (17 elements), the key to the markup colours rather than part of the design.

### Screen 1 "Layout 1 - Each section names its own button"  [e1] frame 1280x1010
  1. header  [e1-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [e1-chat] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [e1-library] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [e1-graph] rectangle 86x32 · fill #f8f7f3
  2. card  [e1-side] rectangle 260x774 · fill #ffffff
    2.1. input "Search this paper and others..."  [e1-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 52"  [e1-side-r0] rectangle 244x34 · fill #ffffff
    2.3. list-item "Needs a look 3"  [e1-side-r1] rectangle 244x34 · fill #ffffff
    2.4. text "Folders"  [e1-side-h2] text 44x15 · 12px
    2.5. button "Manage..."  [e1-side-man2] rectangle 68x26 · fill #ffffff
    2.6. list-item "v 2026 papers 4"  [e1-side-r3] rectangle 244x34 · fill #ffffff
    2.7. list-item "HuBMAP Data Portal: a reso ..."  [e1-side-r4] rectangle 216x28 · fill #ffffff
    2.8. list-item "Network Origins of the Mon ..."  [e1-side-r5] rectangle 216x28 · fill #ffffff
    2.9. list-item "Substantial Neotropical ba ..."  [e1-side-r6] rectangle 216x28 · fill #ffffff
    2.10. list-item "Techno-economic and enviro ..."  [e1-side-r7] rectangle 216x28 · fill #efece5
    2.11. list-item "> Deep learning classics 10"  [e1-side-r8] rectangle 244x34 · fill #ffffff
    2.12. list-item "> Demo corpus 18"  [e1-side-r9] rectangle 244x34 · fill #ffffff
    2.13. list-item "> Retrieval 8"  [e1-side-r10] rectangle 244x34 · fill #ffffff
  3. text "Library > 2026 papers > Techno-economic and env…"  [e1-crumbs] text 777x16 · 13px
  4. button "About"  [e1-nav0] rectangle 57x26 · fill #ffffff
  5. button "What indexing found"  [e1-nav1] rectangle 155x26 · fill #ffffff
  6. button "Connections"  [e1-nav2] rectangle 99x26 · fill #ffffff
  7. button "Chunks"  [e1-nav3] rectangle 64x26 · fill #ffffff
  8. button "Figures"  [e1-nav4] rectangle 71x26 · fill #ffffff
  9. button "References"  [e1-nav5] rectangle 92x26 · fill #ffffff
  10. button "Source"  [e1-source] rectangle 88x30 · fill #ffffff
  11. text "Techno-economic and environmental assessment of…"  [e1-h-title] text 796x23 · 18px
  12. button "Edit metadata..."  [e1-about] rectangle 142x30 · fill #ffffff
  13. text "Simon Schlehuber, Moritz Gutsch, Luca Stegemann…"  [e1-by] text 349x15 · 12px
  14. text "What indexing found"  [e1-h-found] text 158x20 · 16px
  15. button "Re-run..."  [e1-found] rectangle 90x30 · fill #ffffff
  16. text "This document is healthy. The amounts look norm…"  [e1-found-t] text 312x15 · 12px
  17. text "Connections"  [e1-h-conn] text 92x20 · 16px
  18. text "No connections computed for this document yet."  [e1-conn-t] text 287x15 · 12px
  19. text "> Chunks 108 passages"  [e1-h-chunks] text 191x20 · 16px
  20. button "Re-run text..."  [e1-chunks] rectangle 127x30 · fill #ffffff
  21. text "Figures 7"  [e1-h-figs] text 83x20 · 16px
  22. button "Re-run figures..."  [e1-figures] rectangle 149x30 · fill #ffffff
  23. image "Fig. 1"  [e1-fig0] rectangle 168x96 · fill #ffffff
  24. image "Fig. 2"  [e1-fig1] rectangle 168x96 · fill #ffffff
  25. image "Fig. 3"  [e1-fig2] rectangle 168x96 · fill #ffffff
  26. image "Fig. 4"  [e1-fig3] rectangle 168x96 · fill #ffffff
  27. text "References 75"  [e1-h-refs] text 116x20 · 16px
  28. button "As printed"  [e1-printed] rectangle 108x30 · fill #ffffff
  29. button "Mark the list..."  [e1-refs] rectangle 142x30 · fill #ffffff
  30. list-item "1 IPCC. Special Report on Climate Change and La…"  [e1-ref1] rectangle 700x34 · fill #ffffff
  31. list-item "6 Sachs, J. D. et al. Six Transformations to ac…"  [e1-ref6] rectangle 700x34 · fill #ffffff
  32. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [e1-ref7] rectangle 700x34 · fill #ffffff
  33. list-item "9 Gerten, D. & Kummu, M. Feeding the world in a…"  [e1-ref8] rectangle 700x34 · fill #ffffff
  34. list-item "10 You, L. et al. Optimized agricultural manage…"  [e1-ref10] rectangle 700x34 · fill #ffffff
  35. footer "52 documents"  [e1-status] rectangle 1280x34 · fill #f8f7f3
  36. text "Today: Edit metadata... and Re-run... sit at th…"  [e1-why] text 744x65 · 13px

### Screen 2 "Layout 2 - One Edit menu on every section (reco…"  [e2] frame 1280x1010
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
  37. text "Proposed: the same word in the same place on ev…"  [e2-why] text 1183x65 · 13px

### Screen 3 "Layout 3 - An Edit switch for the whole page"  [e3] frame 1280x1010
  1. header  [e3-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [e3-chat] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [e3-library] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [e3-graph] rectangle 86x32 · fill #f8f7f3
  2. card  [e3-side] rectangle 260x774 · fill #ffffff
    2.1. input "Search this paper and others..."  [e3-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 52"  [e3-side-r0] rectangle 244x34 · fill #ffffff
    2.3. list-item "Needs a look 3"  [e3-side-r1] rectangle 244x34 · fill #ffffff
    2.4. text "Folders"  [e3-side-h2] text 44x15 · 12px
    2.5. button "Manage..."  [e3-side-man2] rectangle 68x26 · fill #ffffff
    2.6. list-item "v 2026 papers 4"  [e3-side-r3] rectangle 244x34 · fill #ffffff
    2.7. list-item "HuBMAP Data Portal: a reso ..."  [e3-side-r4] rectangle 216x28 · fill #ffffff
    2.8. list-item "Network Origins of the Mon ..."  [e3-side-r5] rectangle 216x28 · fill #ffffff
    2.9. list-item "Substantial Neotropical ba ..."  [e3-side-r6] rectangle 216x28 · fill #ffffff
    2.10. list-item "Techno-economic and enviro ..."  [e3-side-r7] rectangle 216x28 · fill #efece5
    2.11. list-item "> Deep learning classics 10"  [e3-side-r8] rectangle 244x34 · fill #ffffff
    2.12. list-item "> Demo corpus 18"  [e3-side-r9] rectangle 244x34 · fill #ffffff
    2.13. list-item "> Retrieval 8"  [e3-side-r10] rectangle 244x34 · fill #ffffff
  3. text "Library > 2026 papers > Techno-economic and env…"  [e3-crumbs] text 777x16 · 13px
  4. button "About"  [e3-nav0] rectangle 57x26 · fill #ffffff
  5. button "What indexing found"  [e3-nav1] rectangle 155x26 · fill #ffffff
  6. button "Connections"  [e3-nav2] rectangle 99x26 · fill #ffffff
  7. button "Chunks"  [e3-nav3] rectangle 64x26 · fill #ffffff
  8. button "Figures"  [e3-nav4] rectangle 71x26 · fill #ffffff
  9. button "References"  [e3-nav5] rectangle 92x26 · fill #ffffff
  10. button "Edit"  [e3-edit] rectangle 70x30 · fill #efece5
  11. button "Source"  [e3-source] rectangle 88x30 · fill #ffffff
  12. text "Techno-economic and environmental assessment of…"  [e3-h-title] text 796x23 · 18px
  13. button "Edit metadata..."  [e3-about] rectangle 142x30 · fill #ffffff
  14. text "Simon Schlehuber, Moritz Gutsch, Luca Stegemann…"  [e3-by] text 349x15 · 12px
  15. text "What indexing found"  [e3-h-found] text 158x20 · 16px
  16. button "Re-run..."  [e3-found] rectangle 90x30 · fill #ffffff
  17. text "This document is healthy. The amounts look norm…"  [e3-found-t] text 312x15 · 12px
  18. text "Connections"  [e3-h-conn] text 92x20 · 16px
  19. text "No connections computed for this document yet."  [e3-conn-t] text 287x15 · 12px
  20. text "> Chunks 108 passages"  [e3-h-chunks] text 191x20 · 16px
  21. button "Re-run text..."  [e3-chunks] rectangle 127x30 · fill #ffffff
  22. text "Figures 7"  [e3-h-figs] text 83x20 · 16px
  23. button "Re-run figures..."  [e3-figures] rectangle 149x30 · fill #ffffff
  24. image "Fig. 1"  [e3-fig0] rectangle 168x96 · fill #ffffff
  25. image "Fig. 2"  [e3-fig1] rectangle 168x96 · fill #ffffff
  26. image "Fig. 3"  [e3-fig2] rectangle 168x96 · fill #ffffff
  27. image "Fig. 4"  [e3-fig3] rectangle 168x96 · fill #ffffff
  28. text "References 75"  [e3-h-refs] text 116x20 · 16px
  29. button "As printed"  [e3-printed] rectangle 108x30 · fill #ffffff
  30. button "Mark the list..."  [e3-refs] rectangle 142x30 · fill #ffffff
  31. list-item "1 IPCC. Special Report on Climate Change and La…"  [e3-ref1] rectangle 700x34 · fill #ffffff
  32. list-item "6 Sachs, J. D. et al. Six Transformations to ac…"  [e3-ref6] rectangle 700x34 · fill #ffffff
  33. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [e3-ref7] rectangle 700x34 · fill #ffffff
  34. list-item "9 Gerten, D. & Kummu, M. Feeding the world in a…"  [e3-ref8] rectangle 700x34 · fill #ffffff
  35. list-item "10 You, L. et al. Optimized agricultural manage…"  [e3-ref10] rectangle 700x34 · fill #ffffff
  36. card  [e3-band] rectangle 982x34 · fill #efece5
    36.1. text "Editing: the buttons show beside what can be co…"  [e3-band-t] text 343x15 · 12px
    36.2. button "Done"  [e3-done] rectangle 64x30 · fill #ffffff
  37. footer "52 documents"  [e3-status] rectangle 1280x34 · fill #f8f7f3
  38. text "Proposed: the page stays clean for reading. The…"  [e3-why] text 845x49 · 13px

### Screen 4 "Sidebar - the documents inside a folder"  [b1] frame 1280x1010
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

### Screen 5 "LATER, not to build now - similar papers, two w…"  [l1] frame 1280x1010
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
