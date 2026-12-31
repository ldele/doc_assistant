<!-- status: active · updated: 2026-12-31 (built; ADR-079 accepted) · class: living -->

# Wireframe: what kind of document it is (ROADMAP 133)

The scene is `document-kind.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/document-kind.excalidraw`, mark it up, and export it back over the same
file. Built 2026-12-31, as drawn. The choices are in
[ADR-079](../decisions/ADR-079-a-person-says-what-a-document-is.md), accepted.

1. **Paper page: what the app shows before you say** (`[n1]`)
2. **Edit metadata: choosing the kind** (`[n2]`)
3. **Sidebar and page: after you said it** (`[n3]`)

## What the drawing proposes

- **A guess is a sign and its reason, never a word.** A long document with no kind set says why it has the book's sign.
- **A short document with no kind set has no *Kind* line:** it would stand on nearly every paper.
- **One new field in *Edit metadata…*,** a dropdown.
- **Three signs:** a page, a filled book, a cap. Four were tried at 14 px, light and dark: a clipboard for a report looks like the page.
- **From Zotero** (not drawn): the line reads *Thesis from Zotero*, and the dropdown *Not set (Zotero says thesis)*, so that saving another
  field does not make Zotero's kind yours.

The thesis and its author are made up. Each screen's `-why` text explains the proposal and is not part of the screen.

## Revisions

- **1, 2026-12-31.** First drawing. No markup on it; accepted and built.

## The reading

`screens 3 · fallbacks 0 · inferred 0 · unnamedScreens 0 · orphans 0`, read from the canvas as exported.

```text
## Wireframe reading
3 screens, 100 components, 2 connections, 0 annotations.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (17 elements), the key to the markup colours rather than part of the design.

### Screen 1 "1 Paper page - what the app shows before you say"  [n1] frame 1280x700
  1. header  [n1-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [n1-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [n1-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [n1-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [n1-side] rectangle 260x694 · fill #ffffff
    2.1. input "Search this paper and others..."  [n1-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [n1-side0] rectangle 244x34 · fill #efece5
    2.3. list-item "Needs a look 1"  [n1-side1] rectangle 244x34 · fill #ffffff
    2.4. list-item "Folder: Attention papers 9"  [n1-side2] rectangle 244x34 · fill #ffffff
  3. text "Library > A Thesis on Recurrent Networks"  [n1-crumbs] text 310x16 · 13px
  4. button "About"  [n1-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [n1-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [n1-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [n1-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [n1-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [n1-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [n1-source] rectangle 90x30 · fill #ffffff
  11. heading "A Thesis on Recurrent Networks"  [n1-h-title] text 340x25 · 20px
  12. button "Re-run..."  [n1-rerun] rectangle 90x30 · fill #ffffff
  13. text "Healthy"  [n1-line] text 51x15 · 12px
  14. card  [n1-meta] rectangle 982x146 · fill #ffffff
    14.1. text "Metadata"  [n1-meta-h] text 76x20 · 16px
    14.2. button "Edit metadata..."  [n1-edit] rectangle 128x30 · fill #ffffff
    14.3. text "Authors: Jane Example Year: 2015 DOI: None foun…"  [n1-meta-t] text 230x48 · 13px
    14.4. text "Kind: Not set. It has the book sign because it …"  [n1-kind] text 441x16 · 13px
  15. text "Today: a document of more than 100 pages gets t…"  [n1-why] text 1074x32 · 13px

### Screen 2 "2 Edit metadata - choosing the kind"  [n2] frame 1280x700
  1. header  [n2-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [n2-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [n2-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [n2-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [n2-side] rectangle 260x694 · fill #ffffff
    2.1. input "Search this paper and others..."  [n2-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [n2-side0] rectangle 244x34 · fill #efece5
    2.3. list-item "Needs a look 1"  [n2-side1] rectangle 244x34 · fill #ffffff
    2.4. list-item "Folder: Attention papers 9"  [n2-side2] rectangle 244x34 · fill #ffffff
  3. text "Library > A Thesis on Recurrent Networks"  [n2-crumbs] text 310x16 · 13px
  4. button "About"  [n2-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [n2-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [n2-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [n2-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [n2-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [n2-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [n2-source] rectangle 90x30 · fill #ffffff
  11. heading "A Thesis on Recurrent Networks"  [n2-h-title] text 340x25 · 20px
  12. button "Re-run..."  [n2-rerun] rectangle 90x30 · fill #ffffff
  13. text "Healthy"  [n2-line] text 51x15 · 12px
  14. text "Proposed: a fourth field, a list to pick from. …"  [n2-why] text 259x112 · 13px
  15. dialog "Edit metadata"  [n2-dlg] rectangle 480x470 · fill #ffffff · over [n2], centre
    15.1. heading "Edit metadata"  [n2-dlg-h] text 150x25 · 20px
    15.2. button "x"  [n2-dlg-x] rectangle 32x30 · fill #ffffff
    15.3. text "Title"  [n2-l0] text 40x16 · 13px
    15.4. input "A Thesis on Recurrent Networks"  [n2-i0] rectangle 432x34 · fill #ffffff
    15.5. text "Authors"  [n2-l1] text 55x16 · 13px
    15.6. input "Jane Example"  [n2-i1] rectangle 432x34 · fill #ffffff
    15.7. text "Year"  [n2-l2] text 33x16 · 13px
    15.8. input "2015"  [n2-i2] rectangle 432x34 · fill #ffffff
    15.9. text "Kind"  [n2-l3] text 33x16 · 13px
    15.10. input "Thesis v"  [n2-kindbox] rectangle 432x34 · fill #ffffff
    15.11. button "Cancel"  [n2-cancel] rectangle 80x34 · fill #ffffff
    15.12. button "Save"  [n2-save] rectangle 88x34 · fill #4a3fa6
    15.13. menu  [n2-menu] rectangle 432x100 · fill #ffffff · over [n2], centre
      15.13.1. list-item "Not set"  [n2-o0] rectangle 138x42 · fill #ffffff
      15.13.2. list-item "Paper"  [n2-o1] rectangle 138x42 · fill #ffffff
      15.13.3. list-item "Book"  [n2-o2] rectangle 138x42 · fill #ffffff
      15.13.4. list-item "Thesis"  [n2-o3] rectangle 138x42 · fill #efece5
      15.13.5. list-item "Report"  [n2-o4] rectangle 138x42 · fill #ffffff
      15.13.6. list-item "Other"  [n2-o5] rectangle 138x42 · fill #ffffff

### Screen 3 "3 Sidebar and page - after you said it"  [n3] frame 1280x700
  1. header  [n3-hdr] rectangle 1280x52 · fill #f8f7f3
    1.1. button "Chat"  [n3-tab0] rectangle 86x32 · fill #f8f7f3
    1.2. button "Library"  [n3-tab1] rectangle 86x32 · fill #efece5
    1.3. button "Graph"  [n3-tab2] rectangle 86x32 · fill #f8f7f3
  2. sidebar  [n3-side] rectangle 260x694 · fill #ffffff
    2.1. input "Search this paper and others..."  [n3-filter] rectangle 232x32 · fill #ffffff
    2.2. list-item "All documents 28"  [n3-side0] rectangle 244x34 · fill #efece5
    2.3. list-item "Needs a look 1"  [n3-side1] rectangle 244x34 · fill #ffffff
    2.4. list-item "Folder: Attention papers 9"  [n3-side2] rectangle 244x34 · fill #ffffff
    2.5. list-item "[page] Attention Is All You Need"  [n3-r0] rectangle 224x32 · fill #ffffff
    2.6. list-item "[cap] A Thesis on Recurrent Networks"  [n3-r1] rectangle 224x32 · fill #efece5
    2.7. list-item "[book] A book of 300 pages"  [n3-r2] rectangle 224x32 · fill #ffffff
    2.8. list-item "[page] Pointer Networks"  [n3-r3] rectangle 224x32 · fill #ffffff
  3. text "Library > A Thesis on Recurrent Networks"  [n3-crumbs] text 310x16 · 13px
  4. button "About"  [n3-nav0] rectangle 64x26 · fill #ffffff
  5. button "Connections"  [n3-nav1] rectangle 108x26 · fill #ffffff
  6. button "Chunks"  [n3-nav2] rectangle 72x26 · fill #ffffff
  7. button "Figures"  [n3-nav3] rectangle 79x26 · fill #ffffff
  8. button "References"  [n3-nav4] rectangle 101x26 · fill #ffffff
  9. button "What indexing found"  [n3-nav5] rectangle 166x26 · fill #ffffff
  10. button "Source"  [n3-source] rectangle 90x30 · fill #ffffff
  11. heading "A Thesis on Recurrent Networks"  [n3-h-title] text 340x25 · 20px
  12. button "Re-run..."  [n3-rerun] rectangle 90x30 · fill #ffffff
  13. text "Healthy"  [n3-line] text 51x15 · 12px
  14. card  [n3-meta] rectangle 982x146 · fill #ffffff
    14.1. text "Metadata"  [n3-meta-h] text 76x20 · 16px
    14.2. button "Edit metadata..."  [n3-edit] rectangle 128x30 · fill #ffffff
    14.3. text "Authors: Jane Example Year: 2015 DOI: None foun…"  [n3-meta-t] text 230x48 · 13px
    14.4. text "Kind: Thesis (written by you)"  [n3-kind] text 237x16 · 13px
  15. text "Signs: a page for a paper, a report, other and …"  [n3-why] text 943x48 · 13px

### Navigation (2)
  button "Edit metadata..." [n1-edit] → screen "2 Edit metadata - choosing the …" [n2]   (arrow [f1])
  button "Save" [n2-save] → screen "3 Sidebar and page - after you …" [n3]   (arrow [f2])
```
