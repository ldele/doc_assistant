<!-- status: active · updated: 2027-01-01 (built); 2027-01-01 (first drawing; ADR-080 accepted) · class: living -->

# Wireframe: similar papers, a list of their own (ROADMAP 134)

The scene is `similar-papers.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/similar-papers.excalidraw`, mark it up, and export it back over the same
file. Built 2027-01-01. The choices are in
[ADR-080](../decisions/ADR-080-similar-papers-are-those-that-stand-out.md), accepted.

1. **A paper with close ones** (`[p1]`)
2. **After pressing one of them** (`[p2]`)
3. **A paper nothing stands out for** (`[p3]`)
4. **Make a folder** (`[p4]`), from *+ Folder...*

## What the drawing proposes

- **One block at the foot of the sidebar,** in a colour nothing else has. The folders above scroll on their own and do not move.
- **Closest first, no number.** *cited* means that one of the two papers cites the other; the hover text says which.
- **The list stays while you go through it,** and says whose it is.
- **Up to six rows, then it scrolls.** It folds, and stays as you left it.
- **No block** with no paper open, or with one document in the library. While the app is still working it out, it says so.

The papers, the order and the citations are real, from the public papers. The folder is not. The signs for a paper or a book stand before each
title, as in the folders; they are not drawn. Each screen's `-why` text explains the proposal and is not part of the screen.

## Revisions

- **1, 2027-01-01.** First drawing. No markup on it; accepted. The owner had compared two versions on real results and chosen this one over marks in the folder list, where
  most similar papers were out of view.
- **2, 2027-01-01.** As built, in the app: the *to:* line is always there, under the heading, and *List this paper's* stands at its end, in
  place of *List those of the open paper* at the foot. Both used to come and go, and the rows moved under the pointer. The scene is unchanged.

## The reading

`screens 4 · fallbacks 0 · inferred 0 · unnamedScreens 0 · orphans 0`, read from the canvas as exported.

```text
## Wireframe reading
4 screens, 167 components, 2 connections, 0 annotations.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (17 elements), the key to the markup colours rather than part of the design.

### Drawing quality
  ⚠️  [p2-sim-line] is 9px outside [p2-side]: it reads beside it, not inside. Move it fully inside.  (containment-near-miss)
  `wireframe --lint` lists every finding, house style included.

### Screen 1 "1 A paper with close ones"  [p1] frame 1280x760
  1. header  [p1-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [p1-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [p1-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [p1-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [p1-side] rectangle 260x702 · fill #ffffff
    2.1. input "Search this paper and others..."  [p1-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [p1-side0] rectangle 244x33 · fill #ffffff
    2.3. list-item "Needs a look 1"  [p1-side1] rectangle 244x33 · fill #ffffff
    2.4. text "Folders"  [p1-fh] text 51x15 · 12px
    2.5. button "Manage..."  [p1-manage] rectangle 74x26 · fill #ffffff
    2.6. list-item "v Demo corpus 18"  [p1-folder] rectangle 244x33 · fill #ffffff
    2.7. list-item "Attention Is All You Need"  [p1-f0] rectangle 226x29 · fill #ffffff
    2.8. list-item "Deep Residual Learning for Im..."  [p1-f1] rectangle 226x29 · fill #efece5
    2.9. list-item "Identity Mappings in Deep Res..."  [p1-f2] rectangle 226x29 · fill #ffffff
    2.10. list-item "Neural Turing Machines"  [p1-f3] rectangle 226x29 · fill #ffffff
    2.11. list-item "Pointer Networks"  [p1-f4] rectangle 226x29 · fill #ffffff
    2.12. card  [p1-sim] rectangle 258x146 · fill #e3f2f2
      2.12.1. button "v Similar papers 2"  [p1-sim-fold] rectangle 146x28 · fill #e3f2f2
      2.12.2. button "+ Folder..."  [p1-sim-make] rectangle 94x28 · fill #e3f2f2
      2.12.3. list-item "Identity Mappings in Dee..."  [p1-s0] rectangle 240x29 · fill #e3f2f2
        2.12.3.1. text "cited"  [p1-s0-tag] rectangle 44x19 · fill #e3f2f2
      2.12.4. list-item "MULTI-SCALE CONTEXT AGGR..."  [p1-s1] rectangle 240x29 · fill #e3f2f2
      2.12.5. button "> Show the nearest others"  [p1-sim-more] rectangle 240x27 · fill #e3f2f2
  3. text "Library > Deep Residual Learning for Image Reco…"  [p1-crumbs] text 412x16 · 13px
  4. button "About"  [p1-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [p1-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [p1-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [p1-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [p1-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [p1-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [p1-source] rectangle 90x30 · fill #ffffff
  11. heading "Deep Residual Learning for Image Recognition"  [p1-h-title] text 497x25 · 20px
  12. button "Re-run..."  [p1-rerun] rectangle 90x30 · fill #ffffff
  13. text "Connections"  [p1-conn-h] text 103x20 · 16px
  14. text "Cited by (in your library)"  [p1-conn-l] text 193x16 · 13px
  15. button "Attention Is All You Need"  [p1-conn0] rectangle 210x26 · fill #ffffff
  16. button "Identity Mappings in Deep Residual Networks"  [p1-conn1] rectangle 341x26 · fill #ffffff
  17. text "Today: ten related papers on the page, under Co…"  [p1-why] text 1111x80 · 13px

### Screen 2 "2 After pressing one of them"  [p2] frame 1280x760
  1. header  [p2-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [p2-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [p2-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [p2-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [p2-side] rectangle 260x702 · fill #ffffff
    2.1. input "Search this paper and others..."  [p2-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [p2-side0] rectangle 244x33 · fill #ffffff
    2.3. list-item "Needs a look 1"  [p2-side1] rectangle 244x33 · fill #ffffff
    2.4. text "Folders"  [p2-fh] text 51x15 · 12px
    2.5. button "Manage..."  [p2-manage] rectangle 74x26 · fill #ffffff
    2.6. list-item "v Demo corpus 18"  [p2-folder] rectangle 244x33 · fill #ffffff
    2.7. list-item "Attention Is All You Need"  [p2-f0] rectangle 226x29 · fill #ffffff
    2.8. list-item "Deep Residual Learning for Im..."  [p2-f1] rectangle 226x29 · fill #ffffff
    2.9. list-item "Identity Mappings in Deep Res..."  [p2-f2] rectangle 226x29 · fill #efece5
    2.10. list-item "Neural Turing Machines"  [p2-f3] rectangle 226x29 · fill #ffffff
    2.11. list-item "Pointer Networks"  [p2-f4] rectangle 226x29 · fill #ffffff
    2.12. card  [p2-sim] rectangle 258x199 · fill #e3f2f2
      2.12.1. button "v Similar papers 2"  [p2-sim-fold] rectangle 146x28 · fill #e3f2f2
      2.12.2. button "+ Folder..."  [p2-sim-make] rectangle 94x28 · fill #e3f2f2
      2.12.3. list-item "Identity Mappings in Dee..."  [p2-s0] rectangle 240x29 · fill #efece5
        2.12.3.1. text "cited"  [p2-s0-tag] rectangle 44x19 · fill #e3f2f2
      2.12.4. list-item "MULTI-SCALE CONTEXT AGGR..."  [p2-s1] rectangle 240x29 · fill #e3f2f2
      2.12.5. button "List those of the open paper"  [p2-sim-again] rectangle 240x28 · fill #e3f2f2
      2.12.6. button "> Show the nearest others"  [p2-sim-more] rectangle 240x27 · fill #e3f2f2
  3. text "Library > Identity Mappings in Deep Residual Ne…"  [p2-crumbs] text 404x16 · 13px
  4. button "About"  [p2-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [p2-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [p2-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [p2-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [p2-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [p2-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [p2-source] rectangle 90x30 · fill #ffffff
  11. heading "Identity Mappings in Deep Residual Networks"  [p2-h-title] text 486x25 · 20px
  12. button "Re-run..."  [p2-rerun] rectangle 90x30 · fill #ffffff
  13. text "Connections"  [p2-conn-h] text 103x20 · 16px
  14. text "Cited by (in your library)"  [p2-conn-l] text 193x16 · 13px
  15. button "GPipe: Easy Scaling with Micro-Batch Pipeline P…"  [p2-conn0] rectangle 443x26 · fill #ffffff
  16. button "VARIATIONAL LOSSY AUTOENCODER"  [p2-conn1] rectangle 325x26 · fill #ffffff
  17. text "Proposed: the paper opens and its row is marked…"  [p2-why] text 827x48 · 13px
  18. text "to: Deep Residual Learning for Ima..."  [p2-sim-line] text 253x15 · 12px

### Screen 3 "3 A paper nothing stands out for"  [p3] frame 1280x760
  1. header  [p3-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [p3-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [p3-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [p3-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [p3-side] rectangle 260x702 · fill #ffffff
    2.1. input "Search this paper and others..."  [p3-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [p3-side0] rectangle 244x33 · fill #ffffff
    2.3. list-item "Needs a look 1"  [p3-side1] rectangle 244x33 · fill #ffffff
    2.4. text "Folders"  [p3-fh] text 51x15 · 12px
    2.5. button "Manage..."  [p3-manage] rectangle 74x26 · fill #ffffff
    2.6. list-item "v Demo corpus 18"  [p3-folder] rectangle 244x33 · fill #ffffff
    2.7. list-item "Attention Is All You Need"  [p3-f0] rectangle 226x29 · fill #efece5
    2.8. list-item "Deep Residual Learning for Im..."  [p3-f1] rectangle 226x29 · fill #ffffff
    2.9. list-item "Identity Mappings in Deep Res..."  [p3-f2] rectangle 226x29 · fill #ffffff
    2.10. list-item "Neural Turing Machines"  [p3-f3] rectangle 226x29 · fill #ffffff
    2.11. list-item "Pointer Networks"  [p3-f4] rectangle 226x29 · fill #ffffff
    2.12. card  [p3-sim] rectangle 258x162 · fill #e3f2f2
      2.12.1. button "v Similar papers"  [p3-sim-fold] rectangle 146x28 · fill #e3f2f2
      2.12.2. text "None stands out. The nearest:"  [p3-sim-line] text 199x15 · 12px
      2.12.3. list-item "RECURRENT NEURAL NETWORK..."  [p3-s0] rectangle 240x29 · fill #e3f2f2
      2.12.4. list-item "Deep Speech 2: End-to-End Speec..."  [p3-s1] rectangle 240x29 · fill #e3f2f2
      2.12.5. list-item "NEURAL MACHINE TRAN..."  [p3-s2] rectangle 240x29 · fill #e3f2f2
        2.12.5.1. text "cited"  [p3-s2-tag] rectangle 44x19 · fill #e3f2f2
  3. text "Library > Attention Is All You Need"  [p3-crumbs] text 273x16 · 13px
  4. button "About"  [p3-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [p3-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [p3-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [p3-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [p3-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [p3-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [p3-source] rectangle 90x30 · fill #ffffff
  11. heading "Attention Is All You Need"  [p3-h-title] text 284x25 · 20px
  12. button "Re-run..."  [p3-rerun] rectangle 90x30 · fill #ffffff
  13. text "Connections"  [p3-conn-h] text 103x20 · 16px
  14. text "Cited by (in your library)"  [p3-conn-l] text 193x16 · 13px
  15. button "GPipe: Easy Scaling with Micro-Batch Pipeline P…"  [p3-conn0] rectangle 443x26 · fill #ffffff
  16. button "Relational recurrent neural networks"  [p3-conn1] rectangle 290x26 · fill #ffffff
  17. button "Scaling Laws for Neural Language Models"  [p3-conn2] rectangle 312x26 · fill #ffffff
  18. text "Proposed: three names, in grey, and no claim th…"  [p3-why] text 783x32 · 13px

### Screen 4 "4 Make a folder"  [p4] frame 1280x760
  1. header  [p4-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [p4-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [p4-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [p4-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [p4-side] rectangle 260x702 · fill #ffffff
    2.1. input "Search this paper and others..."  [p4-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [p4-side0] rectangle 244x33 · fill #ffffff
    2.3. list-item "Needs a look 1"  [p4-side1] rectangle 244x33 · fill #ffffff
    2.4. text "Folders"  [p4-fh] text 51x15 · 12px
    2.5. button "Manage..."  [p4-manage] rectangle 74x26 · fill #ffffff
    2.6. list-item "v Demo corpus 18"  [p4-folder] rectangle 244x33 · fill #ffffff
    2.7. list-item "Attention Is All You Need"  [p4-f0] rectangle 226x29 · fill #ffffff
    2.8. list-item "Deep Residual Learning for Im..."  [p4-f1] rectangle 226x29 · fill #efece5
    2.9. list-item "Identity Mappings in Deep Res..."  [p4-f2] rectangle 226x29 · fill #ffffff
    2.10. list-item "Neural Turing Machines"  [p4-f3] rectangle 226x29 · fill #ffffff
    2.11. list-item "Pointer Networks"  [p4-f4] rectangle 226x29 · fill #ffffff
    2.12. card  [p4-sim] rectangle 258x146 · fill #e3f2f2
      2.12.1. button "v Similar papers 2"  [p4-sim-fold] rectangle 146x28 · fill #e3f2f2
      2.12.2. button "+ Folder..."  [p4-sim-make] rectangle 94x28 · fill #e3f2f2
      2.12.3. list-item "Identity Mappings in Dee..."  [p4-s0] rectangle 240x29 · fill #e3f2f2
        2.12.3.1. text "cited"  [p4-s0-tag] rectangle 44x19 · fill #e3f2f2
      2.12.4. list-item "MULTI-SCALE CONTEXT AGGR..."  [p4-s1] rectangle 240x29 · fill #e3f2f2
      2.12.5. button "> Show the nearest others"  [p4-sim-more] rectangle 240x27 · fill #e3f2f2
  3. text "Library > Deep Residual Learning for Image Reco…"  [p4-crumbs] text 412x16 · 13px
  4. button "About"  [p4-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [p4-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [p4-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [p4-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [p4-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [p4-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [p4-source] rectangle 90x30 · fill #ffffff
  11. heading "Deep Residual Learning for Image Recognition"  [p4-h-title] text 497x25 · 20px
  12. text "Proposed: you name it, and untick what does not…"  [p4-why] text 244x80 · 13px
  13. button "Re-run..."  [p4-rerun] rectangle 90x30 · fill #ffffff
  14. text "The documents stay where they are. A document c…"  [p4-dlg-n] text 488x15 · 12px
  15. dialog "Make a folder"  [p4-dlg] rectangle 500x400 · fill #ffffff · over [p4], centre
    15.1. heading "Make a folder"  [p4-dlg-h] text 150x25 · 20px
    15.2. button "x"  [p4-dlg-x] rectangle 32x30 · fill #ffffff
    15.3. text "Name"  [p4-dlg-l] text 33x16 · 13px
    15.4. input "Folder name"  [p4-dlg-name] rectangle 452x34 · fill #ffffff
    15.5. text "Documents"  [p4-dlg-l2] text 70x16 · 13px
    15.6. checkbox "[x] Deep Residual Learning for Image Recognition"  [p4-d0] rectangle 452x34 · fill #ffffff
    15.7. checkbox "[x] Identity Mappings in Deep Residual Networks"  [p4-d1] rectangle 452x34 · fill #ffffff
    15.8. checkbox "[x] MULTI-SCALE CONTEXT AGGREGATION BY DILATE..."  [p4-d2] rectangle 452x34 · fill #ffffff
    15.9. button "Cancel"  [p4-dlg-cancel] rectangle 80x34 · fill #ffffff
    15.10. button "Make the folder"  [p4-dlg-ok] rectangle 118x34 · fill #4a3fa6

### Navigation (2)
  list-item "Identity Mappings in Dee..." [p1-s0] → screen "2 After pressing one of them" [p2]   (arrow [g1])
  button "+ Folder..." [p1-sim-make] → screen "4 Make a folder" [p4]   (arrow [g2])
```
