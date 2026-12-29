<!-- status: active · updated: 2026-12-29 (revision 1 drawn, waiting for the owner's markup) · class: living -->

# Wireframe: mark the reference list (ROADMAP 104)

The scene is `mark-the-reference-list.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/mark-the-reference-list.excalidraw`, mark it up, and export it
back over the same file. The decision behind it is
[ADR-077](../decisions/ADR-077-the-reader-marks-the-reference-list.md), proposed. Nothing is built.

**Revision 1, 2026-12-29.** Four screens, with a public paper whose entry 8 the app loses today:

1. **References: the way in** (`[s1]`)
2. **Marking: press the first entry, then the last** (`[s2]`)
3. **Before saving: what was read** (`[s3]`)
4. **After: the list, and the way back** (`[s4]`)

## What the drawing decides

- **One button, *Mark the list…***, in the *References* heading (`[s1-mark]`) and beside a warning about
  the list (`[s1-warn-mark]`).
- **Two presses on the page**, no boxes to draw (`[s2-st1]`, `[s2-st2]`). The entry under the pointer is
  outlined first.
- **The count comes before the save** (`[s3-res-h]`), with what is new, the columns to correct it
  (`[s3-c1]` to `[s3-c3]`) and the area shaded on the page.
- **The list says whose it is** (`[s4-src]`), with *Use the app's own list* as the way back (`[s4-own]`).
- **A mark that no longer fits is said, never applied** (`[s4-lost]`).

## New, and not only for this

- **A numbered list that skips a number says which one** (`[s1-gap]`). No warning covers this today.
  It would be useful without the rest.
- **Moving in *Source*:** first page, last page, a page number to type, and the PDF's own contents
  (`[s2-first]` to `[s2-outline]`), from the 0.9.0 plan. A PDF without contents says so.

## Open, for the markup

- Is *Mark the list…* clear before it has been pressed once?
- When the new list is shorter than the old one, is the count enough, or should it be said in amber?
- On `[s2]`, is one page at a time enough for a list of several pages?

Each screen's last text (`-why`) explains the proposal and is not part of the screen.

## The reading

`screens 4 · fallbacks 0 · inferred 0 · unnamedScreens 0 · orphans 0`, read from the canvas as exported.

```text
## Wireframe reading
4 screens, 105 components, 0 connections, 0 annotations.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (17 elements), the key to the markup colours rather than part of the design.

### Screen 1 "S1 - References: the way in"  [s1] frame 1160x580
  1. header  [s1-hdr] rectangle 1160x40 · fill #f8f7f3
    1.1. button "Chat"  [s1-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s1-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s1-graph] rectangle 90x28 · fill #f8f7f3
  2. heading "Techno-economic and environmental assessment of…"  [s1-title] text 978x25 · 20px
  3. heading "References 75"  [s1-refs-h] text 146x25 · 20px
  4. button "As printed"  [s1-printed] rectangle 116x32 · fill #ffffff
  5. button "Mark the list..."  [s1-mark] rectangle 164x32 · fill #ffffff
  6. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [s1-ref7] rectangle 1096x36 · fill #ffffff
  7. list-item "9 Fischer, K., Vico, G. et al. Progress towards…"  [s1-ref9] rectangle 1096x36 · fill #ffffff
  8. text "Entry 8 is missing from this list: the numbers …"  [s1-gap] text 419x16 · 13px
  9. card  [s1-found] rectangle 1096x104 · fill #ffffff
    9.1. heading "What indexing found"  [s1-found-h] text 198x25 · 20px
    9.2. list-item "No reference list was found. If the paper print…"  [s1-warn] rectangle 900x36 · fill #fbeecb
    9.3. button "Mark the list..."  [s1-warn-mark] rectangle 148x32 · fill #ffffff
  10. text "Today: a wrong list has only Re-run..., which r…"  [s1-why] text 859x81 · 13px

### Screen 2 "S2 - Marking: press the first entry, then the l…"  [s2] frame 1160x920
  1. header  [s2-hdr] rectangle 1160x40 · fill #f8f7f3
    1.1. button "Chat"  [s2-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s2-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s2-graph] rectangle 90x28 · fill #f8f7f3
  2. heading "Techno-economic and environmental assessment of…"  [s2-title] text 978x25 · 20px
  3. card  [s2-steps] rectangle 548x280 · fill #ffffff
    3.1. heading "Mark the reference list"  [s2-steps-h] text 239x25 · 20px
    3.2. list-item "1 First entry, page 12: IPCC. Special Report on…"  [s2-st1] rectangle 516x40 · fill #efece5
    3.3. list-item "2 Now press the last entry of the list"  [s2-st2] rectangle 516x40 · fill #fbeecb
    3.4. text "Go to the page where the list ends and press it…"  [s2-help] text 406x33 · 13px
    3.5. button "Choose the first again"  [s2-again] rectangle 180x32 · fill #ffffff
    3.6. button "Cancel"  [s2-cancel] rectangle 90x32 · fill #ffffff
  4. card  [s2-pane] rectangle 528x720 · fill #f8f7f3
    4.1. text "Source: V07_ncomm_78281.pdf"  [s2-pane-h] text 183x16 · 13px
    4.2. button "Close"  [s2-close] rectangle 60x28 · fill #ffffff
    4.3. image "the picture of page 12, two columns"  [s2-page] rectangle 448x612 · fill #ffffff
      4.3.1. image "1. IPCC. Special Report on Climate Change and L…"  [s2-p-e1] rectangle 196x48 · fill #d9d5f2
      4.3.2. text "... the list goes on in the right column"  [s2-p-r] text 132x28 · 11px
      4.3.3. text "2. Reese, A. A revolution ..."  [s2-p-l0] text 166x14 · 11px
      4.3.4. text "7. van Vuuren, D. P. et al. ..."  [s2-p-l1] text 177x14 · 11px
      4.3.5. text "8. Gerten, D. & Kummu, M. ..."  [s2-p-l2] text 166x14 · 11px
      4.3.6. text "9. Fischer, K., Vico, G. ..."  [s2-p-l3] text 160x14 · 11px
    4.4. button "First"  [s2-first] rectangle 60x32 · fill #ffffff
    4.5. button "<"  [s2-prev] rectangle 36x32 · fill #ffffff
    4.6. input "12"  [s2-pageno] rectangle 56x32 · fill #ffffff
    4.7. text "of 14"  [s2-of] text 34x16 · 13px
    4.8. button ">"  [s2-next] rectangle 36x32 · fill #ffffff
    4.9. button "Last"  [s2-last] rectangle 60x32 · fill #ffffff
    4.10. button "Contents of the PDF"  [s2-outline] rectangle 164x32 · fill #ffffff
  5. text "Today: no way to point at a place on a page. Pr…"  [s2-why] text 831x49 · 13px

### Screen 3 "S3 - Before saving: what was read"  [s3] frame 1160x920
  1. header  [s3-hdr] rectangle 1160x40 · fill #f8f7f3
    1.1. button "Chat"  [s3-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s3-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s3-graph] rectangle 90x28 · fill #f8f7f3
  2. heading "Techno-economic and environmental assessment of…"  [s3-title] text 978x25 · 20px
  3. card  [s3-res] rectangle 548x464 · fill #ffffff
    3.1. heading "76 entries, 1 to 76"  [s3-res-h] text 198x25 · 20px
    3.2. text "The app has 75 now. 1 is new."  [s3-res-sub] text 196x16 · 13px
    3.3. text "Columns on the page"  [s3-cols-l] text 128x16 · 13px
    3.4. button "1"  [s3-c1] rectangle 48x32 · fill #ffffff
    3.5. button "2"  [s3-c2] rectangle 48x32 · fill #4a3fa6
    3.6. button "3"  [s3-c3] rectangle 48x32 · fill #ffffff
    3.7. text "Wrong count? Try another."  [s3-cols-h] text 156x15 · 12px
    3.8. list-item "1 IPCC. Special Report on Climate Change and La…"  [s3-ref1] rectangle 516x36 · fill #ffffff
    3.9. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [s3-ref7] rectangle 516x36 · fill #ffffff
    3.10. list-item "8 Gerten, D. & Kummu, M. Feeding the world in a…"  [s3-ref8] rectangle 516x36 · fill #fbeecb
    3.11. list-item "9 Fischer, K., Vico, G. et al. Progress towards…"  [s3-ref9] rectangle 516x36 · fill #ffffff
    3.12. button "Show all 76"  [s3-all] rectangle 150x32 · fill #ffffff
    3.13. text "Your PDF is not changed. The place is kept, and…"  [s3-keep] text 412x33 · 13px
    3.14. button "Use this list"  [s3-use] rectangle 140x32 · fill #4a3fa6
    3.15. button "Mark it again"  [s3-back] rectangle 130x32 · fill #ffffff
    3.16. button "Cancel"  [s3-cancel] rectangle 90x32 · fill #ffffff
  4. card  [s3-pane] rectangle 528x720 · fill #f8f7f3
    4.1. text "Source: V07_ncomm_78281.pdf"  [s3-pane-h] text 183x16 · 13px
    4.2. button "Close"  [s3-close] rectangle 60x28 · fill #ffffff
    4.3. image "page 12: what will be read is shaded"  [s3-page] rectangle 448x612 · fill #ffffff
      4.3.1. image "read first"  [s3-sh-l] rectangle 196x520 · fill #d9d5f2
      4.3.2. image "read second"  [s3-sh-r] rectangle 196x554 · fill #d9d5f2
    4.4. button "First"  [s3-first] rectangle 60x32 · fill #ffffff
    4.5. button "<"  [s3-prev] rectangle 36x32 · fill #ffffff
    4.6. input "12"  [s3-pageno] rectangle 56x32 · fill #ffffff
    4.7. text "of 14"  [s3-of] text 34x16 · 13px
    4.8. button ">"  [s3-next] rectangle 36x32 · fill #ffffff
    4.9. button "Last"  [s3-last] rectangle 60x32 · fill #ffffff
    4.10. button "Contents of the PDF"  [s3-outline] rectangle 164x32 · fill #ffffff
  5. text "Proposed (ADR-077, point 3): nothing is saved u…"  [s3-why] text 750x49 · 13px

### Screen 4 "S4 - After: the list, and the way back"  [s4] frame 1160x580
  1. header  [s4-hdr] rectangle 1160x40 · fill #f8f7f3
    1.1. button "Chat"  [s4-chat] rectangle 90x28 · fill #f8f7f3
    1.2. button "Library"  [s4-library] rectangle 90x28 · fill #efece5
    1.3. button "Graph"  [s4-graph] rectangle 90x28 · fill #f8f7f3
  2. heading "Techno-economic and environmental assessment of…"  [s4-title] text 978x25 · 20px
  3. heading "References 76"  [s4-refs-h] text 146x25 · 20px
  4. button "As printed"  [s4-printed] rectangle 116x32 · fill #ffffff
  5. button "Mark it again"  [s4-change] rectangle 120x32 · fill #ffffff
  6. button "Use the app's own list"  [s4-own] rectangle 184x32 · fill #ffffff
  7. text "From the place you marked, pages 12 to 14, 29 D…"  [s4-src] text 372x16 · 13px
  8. list-item "7 van Vuuren, D. P. et al. Exploring pathways f…"  [s4-ref7] rectangle 1096x36 · fill #ffffff
  9. list-item "8 Gerten, D. & Kummu, M. Feeding the world in a…"  [s4-ref8] rectangle 1096x36 · fill #ffffff
  10. list-item "9 Fischer, K., Vico, G. et al. Progress towards…"  [s4-ref9] rectangle 1096x36 · fill #ffffff
  11. card  [s4-lost] rectangle 1096x120 · fill #ffffff
    11.1. text "The reference list you marked is not at its pla…"  [s4-lost-h] text 483x20 · 16px
    11.2. text "This PDF was replaced by another version. The a…"  [s4-lost-t] text 629x16 · 13px
    11.3. button "Mark it again"  [s4-lost-mark] rectangle 140x32 · fill #ffffff
    11.4. button "It's fine"  [s4-lost-ok] rectangle 90x32 · fill #ffffff
  12. text "Proposed (ADR-077, points 4 and 5): the block s…"  [s4-why] text 872x49 · 13px
```
