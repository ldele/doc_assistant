<!-- status: active · updated: 2026-12-29 (built as drawn, ADR-077 accepted) · class: living -->

# Wireframe: mark the reference list (ROADMAP 104)

The scene is `mark-the-reference-list.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/mark-the-reference-list.excalidraw`, mark it up, and export it
back over the same file. The decision behind it is
[ADR-077](../decisions/ADR-077-the-reader-marks-the-reference-list.md), accepted. Built 2026-12-29:
`MarkList.svelte`, `PageEntries.svelte` and `SourceNav.svelte` in
`apps/desktop/src/screens/document-page/`.

Four screens, with a public paper where the app runs entries 8 and 9 together today:

1. **References: the way in** (`[s1]`)
2. **Marking: press the first entry, then the last** (`[s2]`)
3. **Before saving: what was read** (`[s3]`)
4. **After: the list, and the way back** (`[s4]`)

## What the drawing decides

- **One command, *Mark the list…***, a button at the *References* heading (`[s1-mark]`, drawn inside
  an *Edit* menu that was dropped after use) and beside a warning about the list in *What indexing found*. The
  rule is in [`document-page-edit-and-sidebar.md`](document-page-edit-and-sidebar.md).
- **Two presses on the page**, no boxes to draw (`[s2-st1]`, `[s2-st2]`). The entry under the pointer is
  outlined first. The list the app has now stays below, to compare.
- **The count comes before the save** (`[s3-res-h]`), with what is new, the columns to correct it
  (`[s3-c1]` to `[s3-c3]`) and the area shaded on the page.
- **A list shorter than the app's own is said in amber**, with how many entries would go.
- **The list says whose it is** (`[s4-src]`), with *Use the app's own list* as the way back (`[s4-own]`).
- **A mark that no longer fits is said, never applied** (`[s4-lost]`).

## New, and not only for this

- **A numbered list that skips a number says so** (`[s1-gap]`), between the two entries: *The numbers go
  from 7 to 9. An entry may be missing here.* It says *may*, because the app cannot know: in this paper
  the entry is there, hidden inside the one before it. No warning covers this today.
- **Moving in *Source*:** first page, last page, a page number to type, and the PDF's own contents
  (`[s2-first]` to `[s2-contents]`), from the 0.9.0 plan. A PDF without contents says so.

## Open, to see in use

- Is *Mark the list…* clear before it has been pressed once?
- On `[s2]`, is one page at a time enough for a list of several pages?
- After the last entry is pressed, should *Source* stay on that page or go back to the first one? Built:
  it stays.

Each screen's last text (`-why`) explains the proposal and is not part of the screen.

## Mock

A clickable mock covers the four screens, on the paper's real pages, with the entries and counts measured
on it: 76 entries as 2 columns. (Its counts for 1 and 3 columns, 2 and 51, are the trial script's; the
app gives 27 and 67.) It is kept out of the repository, because it
holds the paper's page pictures. Checked against the reading below:
`screens 4/4, flows 8/8, extra 0, states 0 on 0 screens`.

## Built, and not on the drawing

- *Show the page* on the card, when *Source* was closed meanwhile.
- A page that is a picture says it has no words to press; for a whole scan *Mark the list…* is off.
- On a narrow window the card stands above the page, each with a height of its own.

## Revisions

- **3, 2026-12-29.** Built without the *Edit* menu: *Mark the list…* is a plain button, with *Use the app's own
  list* beside it once a list is marked. The scene is unchanged.
- **2, 2026-12-29.** Redrawn on the app's real document page (sidebar, section strip, *Source* on the
  right), with the moves between screens as arrows. The way in moved into the *Edit* menu. The example was
  wrong and is corrected: *Gerten & Kummu* is not lost, it is shown as 9 in place of 8, and the lost entry
  is 9, *Fischer, K. et al.*
- **1, 2026-12-29.** First drawing. No markup on it.

## The reading

`screens 4 · fallbacks 0 · inferred 0 · unnamedScreens 0 · orphans 0`, read from the canvas as exported.

```text
## Wireframe reading
4 screens, 219 components, 8 connections, 0 annotations.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (17 elements), the key to the markup colours rather than part of the design.

### Screen 1 "S1 - References: the way in"  [s1] frame 1280x1010
  1. header  [s1-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [s1-chat] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [s1-library] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [s1-graph] rectangle 86x32 · fill #f8f7f3
  2. card  [s1-side] rectangle 260x774 · fill #ffffff
    2.1. input "Search this paper and others..."  [s1-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 52"  [s1-side-r0] rectangle 244x34 · fill #ffffff
    2.3. list-item "Needs a look 3"  [s1-side-r1] rectangle 244x34 · fill #ffffff
    2.4. text "Folders"  [s1-side-h2] text 44x15 · 12px
    2.5. button "Manage..."  [s1-side-man2] rectangle 68x26 · fill #ffffff
    2.6. list-item "v 2026 papers 4"  [s1-side-r3] rectangle 244x34 · fill #ffffff
    2.7. list-item "HuBMAP Data Portal: a reso ..."  [s1-side-r4] rectangle 216x28 · fill #ffffff
    2.8. list-item "Network Origins of the Mon ..."  [s1-side-r5] rectangle 216x28 · fill #ffffff
    2.9. list-item "Substantial Neotropical ba ..."  [s1-side-r6] rectangle 216x28 · fill #ffffff
    2.10. list-item "Techno-economic and enviro ..."  [s1-side-r7] rectangle 216x28 · fill #efece5
    2.11. list-item "> Deep learning classics 10"  [s1-side-r8] rectangle 244x34 · fill #ffffff
    2.12. list-item "> Demo corpus 18"  [s1-side-r9] rectangle 244x34 · fill #ffffff
    2.13. list-item "> Retrieval 8"  [s1-side-r10] rectangle 244x34 · fill #ffffff
  3. text "Library > 2026 papers > Techno-economic and env…"  [s1-crumbs] text 777x16 · 13px
  4. button "About"  [s1-nav0] rectangle 57x26 · fill #ffffff
  5. button "What indexing found"  [s1-nav1] rectangle 155x26 · fill #ffffff
  6. button "Connections"  [s1-nav2] rectangle 99x26 · fill #ffffff
  7. button "Chunks"  [s1-nav3] rectangle 64x26 · fill #ffffff
  8. button "Figures"  [s1-nav4] rectangle 71x26 · fill #ffffff
  9. button "References"  [s1-nav5] rectangle 92x26 · fill #ffffff
  10. button "Source"  [s1-source] rectangle 88x30 · fill #ffffff
  11. text "Figures 7"  [s1-fig-h] text 83x20 · 16px
  12. button "Edit v"  [s1-fig-edit] rectangle 78x30 · fill #ffffff
  13. image "the seven figures"  [s1-figs] rectangle 982x92 · fill #ffffff
  14. text "References 75"  [s1-refs-h] text 116x20 · 16px
  15. button "As printed"  [s1-printed] rectangle 108x30 · fill #ffffff
  16. button "Edit v"  [s1-edit] rectangle 78x30 · fill #efece5
  17. list-item "6 Sachs, J. D. et al. Six Transformations to ac…"  [s1-ref6] rectangle 700x34 · fill #ffffff
  18. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [s1-ref7] rectangle 700x34 · fill #ffffff
  19. text "The numbers go from 7 to 9. An entry may be mis…"  [s1-gap] text 385x16 · 13px
  20. list-item "9 Gerten, D. & Kummu, M. Feeding the world in a…"  [s1-ref8] rectangle 700x34 · fill #ffffff
  21. card  [s1-menu] rectangle 262x122 · fill #ffffff
    21.1. button "Mark the list..."  [s1-mark] rectangle 246x30 · fill #efece5
    21.2. button "Re-run..."  [s1-rerun] rectangle 246x30 · fill #ffffff
    21.3. button "Use the app's own list (off)"  [s1-own-off] rectangle 246x30 · fill #ffffff
  22. list-item "10 You, L. et al. Optimized agricultural manage…"  [s1-ref10] rectangle 700x34 · fill #ffffff
  23. list-item "11 El Jarroudi, M. et al. Leveraging edge artif…"  [s1-ref11] rectangle 700x34 · fill #ffffff
  24. footer "52 documents"  [s1-status] rectangle 1280x34 · fill #f8f7f3
  25. text "Today: a wrong list has only Re-run..., which r…"  [s1-why] text 1034x65 · 13px

### Screen 2 "S2 - Marking: press the first entry, then the l…"  [s2] frame 1280x1010
  1. header  [s2-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [s2-chat] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [s2-library] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [s2-graph] rectangle 86x32 · fill #f8f7f3
  2. card  [s2-side] rectangle 260x774 · fill #ffffff
    2.1. input "Search this paper and others..."  [s2-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 52"  [s2-side-r0] rectangle 244x34 · fill #ffffff
    2.3. list-item "Needs a look 3"  [s2-side-r1] rectangle 244x34 · fill #ffffff
    2.4. text "Folders"  [s2-side-h2] text 44x15 · 12px
    2.5. button "Manage..."  [s2-side-man2] rectangle 68x26 · fill #ffffff
    2.6. list-item "v 2026 papers 4"  [s2-side-r3] rectangle 244x34 · fill #ffffff
    2.7. list-item "HuBMAP Data Portal: a reso ..."  [s2-side-r4] rectangle 216x28 · fill #ffffff
    2.8. list-item "Network Origins of the Mon ..."  [s2-side-r5] rectangle 216x28 · fill #ffffff
    2.9. list-item "Substantial Neotropical ba ..."  [s2-side-r6] rectangle 216x28 · fill #ffffff
    2.10. list-item "Techno-economic and enviro ..."  [s2-side-r7] rectangle 216x28 · fill #efece5
    2.11. list-item "> Deep learning classics 10"  [s2-side-r8] rectangle 244x34 · fill #ffffff
    2.12. list-item "> Demo corpus 18"  [s2-side-r9] rectangle 244x34 · fill #ffffff
    2.13. list-item "> Retrieval 8"  [s2-side-r10] rectangle 244x34 · fill #ffffff
  3. text "Library > 2026 papers > Techno-economic and env…"  [s2-crumbs] text 777x16 · 13px
  4. button "About"  [s2-nav0] rectangle 57x26 · fill #ffffff
  5. button "What indexing found"  [s2-nav1] rectangle 155x26 · fill #ffffff
  6. button "Connections"  [s2-nav2] rectangle 99x26 · fill #ffffff
  7. button "Chunks"  [s2-nav3] rectangle 64x26 · fill #ffffff
  8. button "Figures"  [s2-nav4] rectangle 71x26 · fill #ffffff
  9. button "References"  [s2-nav5] rectangle 92x26 · fill #ffffff
  10. button "Source"  [s2-source] rectangle 88x30 · fill #efece5
  11. card  [s2-steps] rectangle 526x236 · fill #ffffff
    11.1. text "Mark the reference list"  [s2-steps-h] text 215x23 · 18px
    11.2. list-item "1 First entry, page 12: IPCC. Special Report on…"  [s2-st1] rectangle 494x38 · fill #efece5
    11.3. list-item "2 Now press the last entry of the list"  [s2-st2] rectangle 494x38 · fill #fbeecb
    11.4. text "Go to the page where the list ends and press it…"  [s2-help] text 406x33 · 13px
    11.5. button "Choose the first again"  [s2-again] rectangle 176x30 · fill #ffffff
    11.6. button "Cancel"  [s2-cancel] rectangle 80x30 · fill #ffffff
  12. text "References 75"  [s2-refs-h] text 116x20 · 16px
  13. list-item "1 IPCC. Special Report on Climate Change and La…"  [s2-ref1] rectangle 526x34 · fill #ffffff
  14. list-item "6 Sachs, J. D. et al. Six Transformations to ac…"  [s2-ref6] rectangle 526x34 · fill #ffffff
  15. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [s2-ref7] rectangle 526x34 · fill #ffffff
  16. list-item "9 Gerten, D. & Kummu, M. Feeding the world in a…"  [s2-ref8] rectangle 526x34 · fill #ffffff
  17. list-item "10 You, L. et al. Optimized agricultural manage…"  [s2-ref10] rectangle 526x34 · fill #ffffff
  18. list-item "11 El Jarroudi, M. et al. Leveraging edge artif…"  [s2-ref11] rectangle 526x34 · fill #ffffff
  19. card  [s2-pane] rectangle 440x682 · fill #f8f7f3
    19.1. text "V07_ncomm_78281.pdf"  [s2-pane-h] text 119x15 · 12px
    19.2. button "Fit page"  [s2-fit] rectangle 74x30 · fill #efece5
    19.3. button "Width"  [s2-width] rectangle 58x30 · fill #ffffff
    19.4. button "-"  [s2-zout] rectangle 28x30 · fill #ffffff
    19.5. text "100%"  [s2-zoom] text 25x15 · 12px
    19.6. button "+"  [s2-zin] rectangle 28x30 · fill #ffffff
    19.7. button "x"  [s2-close] rectangle 32x30 · fill #ffffff
    19.8. image "page 12 of the PDF, as printed"  [s2-page] rectangle 420x596 · fill #ffffff
      19.8.1. image "the entry you press"  [s2-p-last] rectangle 176x24 · fill #d9d5f2
      19.8.2. image "1. IPCC. Special Report"  [s2-p-e1] rectangle 176x20 · fill #d9d5f2
    19.9. button "First"  [s2-first] rectangle 48x30 · fill #ffffff
    19.10. button "<"  [s2-prev] rectangle 28x30 · fill #ffffff
    19.11. input "12"  [s2-pageno] rectangle 42x30 · fill #ffffff
    19.12. text "of 14"  [s2-of] text 31x15 · 12px
    19.13. button ">"  [s2-next] rectangle 28x30 · fill #ffffff
    19.14. button "Last"  [s2-last] rectangle 46x30 · fill #ffffff
    19.15. button "Contents..."  [s2-contents] rectangle 122x30 · fill #ffffff
  20. footer "52 documents"  [s2-status] rectangle 1280x34 · fill #f8f7f3
  21. text "Today: no way to point at a place on a page. Pr…"  [s2-why] text 1041x49 · 13px

### Screen 3 "S3 - Before saving: what was read"  [s3] frame 1280x1010
  1. header  [s3-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [s3-chat] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [s3-library] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [s3-graph] rectangle 86x32 · fill #f8f7f3
  2. card  [s3-side] rectangle 260x774 · fill #ffffff
    2.1. input "Search this paper and others..."  [s3-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 52"  [s3-side-r0] rectangle 244x34 · fill #ffffff
    2.3. list-item "Needs a look 3"  [s3-side-r1] rectangle 244x34 · fill #ffffff
    2.4. text "Folders"  [s3-side-h2] text 44x15 · 12px
    2.5. button "Manage..."  [s3-side-man2] rectangle 68x26 · fill #ffffff
    2.6. list-item "v 2026 papers 4"  [s3-side-r3] rectangle 244x34 · fill #ffffff
    2.7. list-item "HuBMAP Data Portal: a reso ..."  [s3-side-r4] rectangle 216x28 · fill #ffffff
    2.8. list-item "Network Origins of the Mon ..."  [s3-side-r5] rectangle 216x28 · fill #ffffff
    2.9. list-item "Substantial Neotropical ba ..."  [s3-side-r6] rectangle 216x28 · fill #ffffff
    2.10. list-item "Techno-economic and enviro ..."  [s3-side-r7] rectangle 216x28 · fill #efece5
    2.11. list-item "> Deep learning classics 10"  [s3-side-r8] rectangle 244x34 · fill #ffffff
    2.12. list-item "> Demo corpus 18"  [s3-side-r9] rectangle 244x34 · fill #ffffff
    2.13. list-item "> Retrieval 8"  [s3-side-r10] rectangle 244x34 · fill #ffffff
  3. text "Library > 2026 papers > Techno-economic and env…"  [s3-crumbs] text 777x16 · 13px
  4. button "About"  [s3-nav0] rectangle 57x26 · fill #ffffff
  5. button "What indexing found"  [s3-nav1] rectangle 155x26 · fill #ffffff
  6. button "Connections"  [s3-nav2] rectangle 99x26 · fill #ffffff
  7. button "Chunks"  [s3-nav3] rectangle 64x26 · fill #ffffff
  8. button "Figures"  [s3-nav4] rectangle 71x26 · fill #ffffff
  9. button "References"  [s3-nav5] rectangle 92x26 · fill #ffffff
  10. button "Source"  [s3-source] rectangle 88x30 · fill #efece5
  11. card  [s3-res] rectangle 526x512 · fill #ffffff
    11.1. text "76 entries, 1 to 76"  [s3-res-h] text 178x23 · 18px
    11.2. text "The app has 75 now. 1 is new, and 1 gets its ri…"  [s3-res-sub] text 392x16 · 13px
    11.3. text "Columns on the page"  [s3-cols-l] text 128x16 · 13px
    11.4. button "1"  [s3-c1] rectangle 40x30 · fill #ffffff
    11.5. button "2"  [s3-c2] rectangle 40x30 · fill #efece5
    11.6. button "3"  [s3-c3] rectangle 40x30 · fill #ffffff
    11.7. text "Wrong count? Try another."  [s3-cols-h] text 156x15 · 12px
    11.8. list-item "1 IPCC. Special Report on Climate Change and La…"  [s3-ref1] rectangle 494x34 · fill #ffffff
    11.9. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [s3-ref7] rectangle 494x34 · fill #ffffff
    11.10. list-item "8 Gerten, D. & Kummu, M. Feeding the world in a…"  [s3-ref8] rectangle 494x34 · fill #ffffff
    11.11. list-item "9 Fischer, K. et al. Progress towards sustainab…"  [s3-ref9] rectangle 494x34 · fill #fbeecb
    11.12. list-item "10 You, L. et al. Optimized agricultural manage…"  [s3-ref10] rectangle 494x34 · fill #ffffff
    11.13. button "Show all 76"  [s3-all] rectangle 116x30 · fill #ffffff
    11.14. text "Your PDF is not changed. The place is kept, and…"  [s3-keep] text 412x33 · 13px
    11.15. button "Use this list"  [s3-use] rectangle 120x30 · fill #4a3fa6
    11.16. button "Mark it again"  [s3-back] rectangle 116x30 · fill #ffffff
    11.17. button "Cancel"  [s3-cancel] rectangle 80x30 · fill #ffffff
  12. card  [s3-pane] rectangle 440x682 · fill #f8f7f3
    12.1. text "V07_ncomm_78281.pdf"  [s3-pane-h] text 119x15 · 12px
    12.2. button "Fit page"  [s3-fit] rectangle 74x30 · fill #efece5
    12.3. button "Width"  [s3-width] rectangle 58x30 · fill #ffffff
    12.4. button "-"  [s3-zout] rectangle 28x30 · fill #ffffff
    12.5. text "100%"  [s3-zoom] text 25x15 · 12px
    12.6. button "+"  [s3-zin] rectangle 28x30 · fill #ffffff
    12.7. button "x"  [s3-close] rectangle 32x30 · fill #ffffff
    12.8. image "page 12 of the PDF, as printed"  [s3-page] rectangle 420x596 · fill #ffffff
      12.8.1. image "read first"  [s3-sh-l] rectangle 176x40 · fill #d9d5f2
      12.8.2. image "read second"  [s3-sh-r] rectangle 176x542 · fill #d9d5f2
    12.9. button "First"  [s3-first] rectangle 48x30 · fill #ffffff
    12.10. button "<"  [s3-prev] rectangle 28x30 · fill #ffffff
    12.11. input "12"  [s3-pageno] rectangle 42x30 · fill #ffffff
    12.12. text "of 14"  [s3-of] text 31x15 · 12px
    12.13. button ">"  [s3-next] rectangle 28x30 · fill #ffffff
    12.14. button "Last"  [s3-last] rectangle 46x30 · fill #ffffff
    12.15. button "Contents..."  [s3-contents] rectangle 122x30 · fill #ffffff
  13. footer "52 documents"  [s3-status] rectangle 1280x34 · fill #f8f7f3
  14. text "Proposed (ADR-077, point 3): nothing is saved u…"  [s3-why] text 717x49 · 13px

### Screen 4 "S4 - After: the list, and the way back"  [s4] frame 1280x1010
  1. header  [s4-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [s4-chat] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [s4-library] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [s4-graph] rectangle 86x32 · fill #f8f7f3
  2. card  [s4-side] rectangle 260x774 · fill #ffffff
    2.1. input "Search this paper and others..."  [s4-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 52"  [s4-side-r0] rectangle 244x34 · fill #ffffff
    2.3. list-item "Needs a look 3"  [s4-side-r1] rectangle 244x34 · fill #ffffff
    2.4. text "Folders"  [s4-side-h2] text 44x15 · 12px
    2.5. button "Manage..."  [s4-side-man2] rectangle 68x26 · fill #ffffff
    2.6. list-item "v 2026 papers 4"  [s4-side-r3] rectangle 244x34 · fill #ffffff
    2.7. list-item "HuBMAP Data Portal: a reso ..."  [s4-side-r4] rectangle 216x28 · fill #ffffff
    2.8. list-item "Network Origins of the Mon ..."  [s4-side-r5] rectangle 216x28 · fill #ffffff
    2.9. list-item "Substantial Neotropical ba ..."  [s4-side-r6] rectangle 216x28 · fill #ffffff
    2.10. list-item "Techno-economic and enviro ..."  [s4-side-r7] rectangle 216x28 · fill #efece5
    2.11. list-item "> Deep learning classics 10"  [s4-side-r8] rectangle 244x34 · fill #ffffff
    2.12. list-item "> Demo corpus 18"  [s4-side-r9] rectangle 244x34 · fill #ffffff
    2.13. list-item "> Retrieval 8"  [s4-side-r10] rectangle 244x34 · fill #ffffff
  3. text "Library > 2026 papers > Techno-economic and env…"  [s4-crumbs] text 777x16 · 13px
  4. button "About"  [s4-nav0] rectangle 57x26 · fill #ffffff
  5. button "What indexing found"  [s4-nav1] rectangle 155x26 · fill #ffffff
  6. button "Connections"  [s4-nav2] rectangle 99x26 · fill #ffffff
  7. button "Chunks"  [s4-nav3] rectangle 64x26 · fill #ffffff
  8. button "Figures"  [s4-nav4] rectangle 71x26 · fill #ffffff
  9. button "References"  [s4-nav5] rectangle 92x26 · fill #ffffff
  10. button "Source"  [s4-source] rectangle 88x30 · fill #ffffff
  11. text "References 76"  [s4-refs-h] text 116x20 · 16px
  12. button "As printed"  [s4-printed] rectangle 108x30 · fill #ffffff
  13. button "Edit v"  [s4-edit] rectangle 78x30 · fill #efece5
  14. text "From the place you marked, pages 12 to 14, 29 D…"  [s4-src] text 343x15 · 12px
  15. list-item "6 Sachs, J. D. et al. Six Transformations to ac…"  [s4-ref6] rectangle 700x34 · fill #ffffff
  16. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [s4-ref7] rectangle 700x34 · fill #ffffff
  17. list-item "8 Gerten, D. & Kummu, M. Feeding the world in a…"  [s4-ref8] rectangle 700x34 · fill #ffffff
  18. card  [s4-menu] rectangle 262x122 · fill #ffffff
    18.1. button "Mark it again..."  [s4-change] rectangle 246x30 · fill #ffffff
    18.2. button "Re-run..."  [s4-rerun] rectangle 246x30 · fill #ffffff
    18.3. button "Use the app's own list"  [s4-own] rectangle 246x30 · fill #ffffff
  19. list-item "9 Fischer, K. et al. Progress towards sustainab…"  [s4-ref9] rectangle 700x34 · fill #ffffff
  20. list-item "10 You, L. et al. Optimized agricultural manage…"  [s4-ref10] rectangle 700x34 · fill #ffffff
  21. list-item "11 El Jarroudi, M. et al. Leveraging edge artif…"  [s4-ref11] rectangle 700x34 · fill #ffffff
  22. card  [s4-lost] rectangle 982x118 · fill #ffffff
    22.1. text "The reference list you marked is not at its pla…"  [s4-lost-h] text 483x20 · 16px
    22.2. text "This PDF was replaced by another version. The a…"  [s4-lost-t] text 629x16 · 13px
    22.3. button "Mark it again..."  [s4-lost-mark] rectangle 140x30 · fill #ffffff
    22.4. button "It's fine"  [s4-lost-ok] rectangle 84x30 · fill #ffffff
  23. footer "52 documents"  [s4-status] rectangle 1280x34 · fill #f8f7f3
  24. text "Proposed (ADR-077, points 4 and 5): the section…"  [s4-why] text 872x49 · 13px

### Navigation (8)
  button "Mark the list..." [s1-mark] → screen "S2 - Marking: press the first e…" [s2]   (arrow [f1])
  image "the entry you press" [s2-p-last] → screen "S3 - Before saving: what was re…" [s3]   (arrow [f2])
  button "Use this list" [s3-use] → screen "S4 - After: the list, and the w…" [s4]   (arrow [f3])
  button "Mark it again" [s3-back] → screen "S2 - Marking: press the first e…" [s2]   (arrow [f4])
  button "Cancel" [s2-cancel] → screen "S1 - References: the way in" [s1]   (arrow [f5])
  button "Cancel" [s3-cancel] → screen "S1 - References: the way in" [s1]   (arrow [f6])
  button "Mark it again..." [s4-change] → screen "S2 - Marking: press the first e…" [s2]   (arrow [f7])
  button "Use the app's own list" [s4-own] → screen "S1 - References: the way in" [s1]   (arrow [f8])
```
