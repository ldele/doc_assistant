<!-- status: active · updated: 2026-12-25 (the line for work not done is gone, not redrawn); 2026-12-24 (a missing file said at the top, not drawn); 2026-12-24 (*References*: one layout, a text sketch); 2026-12-24 (one line above the abstract, *Edit metadata…* always, the health check explained; not drawn); 2026-12-22 (revision 1, accepted by the user in chat, no markup; built) · class: living -->

# Wireframe: the top of the document page (interface review item 13)

The scene is `document-page.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/document-page.excalidraw`, edit it, and export it back
over the same file. It covers the page down to *Connections*. *References* has a text sketch below,
not drawn; the other blocks are unchanged.

**Revision 1, 2026-12-22.** Three screens. The user chose to build them as drawn, without markup or
ticks, so the reading below says `not approved yet`.

1. **Abstract found, wide window** (`[s1]`)
2. **No abstract found** (`[s2]`)
3. **The default window** (`[s3]`)

## What the drawing decides

- **What the document is comes first**: title, authors and year, the abstract, one line of keywords
  (`[s1-kwmore]` shows the rest), then the file (`[s1-file]`). The index calls this block *About*.
- **The first page is beside it when there is room** (`[s1-page]`); pressing it opens *Source*.
  With no abstract it is large enough to read (`[s2-page]`).
- **No abstract is said, never guessed** (`[s2-noabs]`).
- **Work not done is one line with one button** (`[s1-todo]`; gone since ROADMAP 127, not redrawn:
  `needs-a-look.md` says why). A finding or a warning needs the
  reader, so it keeps its own box, and so does a current record (`[s2-found]`).
- **In the default window *Source* shows the page**, as before (`[s3]`).

## What the build settled

- "Room" is 900 px for the page's column, with *Source* closed.
- *Run them…* ticks the text checks, figures and references. Tables are read with *Text & chunks*,
  which takes minutes and replaces the indexed text: the button's hover text says so.
- Authors are cut at 160 characters, never the year; the hover text has them whole.

## Amended 2026-12-24 (ROADMAP 120, 121): a text sketch, not drawn

The canvas and the reading below are revision 1. Three things changed since; this sketch is what is
built, and it was not drawn or marked up.

```text
[About][What indexing found][Connections][Chunks][Figures][References]                  [Source]

AI Usage Cards: Responsibly Reporting AI-generated Content
Jan Philip Wahle, Saif M. Mohammad, ... · 2023  [Edit metadata…]
You wrote the title and the year. A re-run keeps them.          (only when the user wrote some)
Healthy · 23 references · 9 figures · no tables  (!) 1 thing to look at
                                                          [Details] [Report…] [Re-run…]
Abstract
Given AI systems like ChatGPT can generate content ...
keywords · on · one · line  [7 more]
ai_usage_cards_2023.pdf · pdf · 11 pages

+- What indexing found -------------------------------------------------------+
| This document is healthy. The amounts look normal.                          |
| Measured: about 4,248 characters of text per page; 72 passages of about ... |
| An automatic check of amounts: ... It does not read whether the text is     |
| right: garbled text of a normal length passes.                              |
| (then the record, as before: when, the warnings, one line per part)         |
+-----------------------------------------------------------------------------+
```

- ***Edit metadata…* is always there**, not only when a detail is missing.
- **What indexing found is one line above the abstract**; its block stays below, and *Details* goes
  to it. *Re-run…* moved here from the index strip, which keeps *Source*. The health word left the
  file line: this line starts with it, in the warning colour when it is *marginal* or *broken*.
- **The line follows this document's re-run.** Waiting: *Re-run waiting in the indexing list: 2
  items run first.* Running: *Re-running now. You can leave this page.* Both offer *Show the list*
  in place of *Details*. A part that failed, a re-run the list never reached and one the app was
  closed during are each said in the warning colour. *Report…* opens the last one's report.
- **A missing file is said under that line**, in the warning colour (ROADMAP 35): where the library
  expects it, how to bring it back, and that the document can still be read and searched. It goes
  away by itself once the file is back and the window comes to the front.
- **The health check is explained for every document**, before the record: what the word means, the
  reasons for this document, what was measured, and what the check does not read.
## References (2026-12-24, a text sketch, not drawn)

Every entry has the same places, whatever the paper's own style: number, authors and year, title,
where it was published, and the button that looks for it on the web.

```text
References 47 · 5 in your library                                       [As printed]
------------------------------------------------------------------------------------
 4   Alex Graves, Greg Wayne, and Ivo Danihelka · 2014                       arXiv ↗
     Neural Turing Machines · arXiv  [In your library]
------------------------------------------------------------------------------------
 5   Franco Scarselli, Marco Gori, and others · 2009                        Search ↗
     The graph neural network model · IEEE Transactions on Neural Networks
------------------------------------------------------------------------------------
 6   of The 32nd International Conference on Machine Learning, pp. 1530
     Not split into its parts
------------------------------------------------------------------------------------
Read from the document's own list, in its order. 1 entry could not be split …
```

- **The paper's order, and its own number.** A list that prints no numbers shows none, and the
  column goes.
- **A missing part is left out**, with its separator. An entry that could not be split shows its own
  text, and says so.
- **A title in your library is the link** that opens the document, as before.
- **The button says where it goes:** *DOI*, *arXiv*, or *Search* for the title. Nothing leaves the
  computer until it is pressed, and then the browser opens. An entry with nothing to look for has
  no button.
- ***As printed*** shows every entry in the paper's own words, to check the split.
- Authors are cut at 160 characters, never the year; the hover text has them whole. Up to 1,000
  entries are listed, those in the library always among them; only the rows in view are drawn.

## Wireframe

Reading of the canvas as exported: `screens 3 · components 82 · fallbacks 0 · inferred 0 ·
unnamedScreens 0 · orphans 0`. The grey `-why` notes are the reviewer's, never built.

```text
## Wireframe reading
3 screens, 82 components, 0 connections, 0 annotations.
Approved: 0 of 3 screens.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (18 elements), the key to the markup colours rather than part of the design.

### Screen 1 "S1 — Abstract found, wide window"  [s1] frame 1400x900 · not approved yet
  1. header  [s1-hdr] rectangle 1400x40 · fill #f8f7f3
  2. sidebar  [s1-rail] rectangle 220x860 · fill #f8f7f3
    2.1. list-item "All documents · 28"  [s1-all] rectangle 196x32 · fill #efece5
  3. text "← Library › Judging LLM-as-a-Judge with MT-Benc…"  [s1-crumb] text 1120x17 · 13px
  4. button "About"  [s1-pill0] rectangle 60x24 · fill #ffffff
  5. button "What indexing found"  [s1-pill1] rectangle 140x24 · fill #ffffff
  6. button "Connections"  [s1-pill2] rectangle 96x24 · fill #ffffff
  7. button "Chunks"  [s1-pill3] rectangle 70x24 · fill #ffffff
  8. button "Figures"  [s1-pill4] rectangle 70x24 · fill #ffffff
  9. button "References"  [s1-pill5] rectangle 90x24 · fill #ffffff
  10. button "Source"  [s1-source] rectangle 82x28 · fill #ffffff
  11. button "Re-run…"  [s1-rerun] rectangle 88x28 · fill #ffffff
  12. text "Judging LLM-as-a-Judge with MT-Bench and Chatbo…"  [s1-t] text 800x29 · 22px
  13. text "Eric P. Xing Hao Zhang Joseph E. Gonzalez Ion S…"  [s1-by] text 800x18 · 14px
  14. text "Abstract"  [s1-abs-h] text 200x17 · 13px
  15. text "Evaluating large language model (LLM) based cha…"  [s1-abs] text 800x94 · 14px
  16. text "assistant · gpt-4 · judge · mt-bench · judges ·…"  [s1-kw] text 710x16 · 12px
  17. button "6 more"  [s1-kwmore] rectangle 80x24 · fill #ffffff
  18. text "llm_judge_zheng_2023.pdf · pdf · 29 pages · hea…"  [s1-file] text 800x16 · 12px
  19. image "Page 1 of the document (press it to open Source)"  [s1-page] rectangle 300x388 · fill #efece5
  20. card  [s1-todo] rectangle 1130x40 · fill #f8f7f3
    20.1. text "Not done yet for this document: the check for t…"  [s1-todo-t] text 1000x16 · 12px
    20.2. button "Run them…"  [s1-todo-b] rectangle 94x28 · fill #ffffff
  21. text "Connections"  [s1-conn] text 300x20 · 15px
  22. text "1st Retrieval-Augmented Generation for Knowledg…"  [s1-conn1] text 900x16 · 12px
  23. text "2nd Dense Passage Retrieval for Open-Domain Que…"  [s1-conn2] text 900x16 · 12px
  24. text "Today: title, file name, authors, year, 15 keyw…"  [s1-why] text 1100x70 · 13px

### Screen 2 "S2 — No abstract found: the first page is larger"  [s2] frame 1400x900 · not approved yet
  1. header  [s2-hdr] rectangle 1400x40 · fill #f8f7f3
  2. sidebar  [s2-rail] rectangle 220x860 · fill #f8f7f3
    2.1. list-item "All documents · 28"  [s2-all] rectangle 196x32 · fill #efece5
  3. text "← Library › Techno-economic and environmental a…"  [s2-crumb] text 1120x17 · 13px
  4. button "About"  [s2-pill0] rectangle 60x24 · fill #ffffff
  5. button "What indexing found"  [s2-pill1] rectangle 140x24 · fill #ffffff
  6. button "Connections"  [s2-pill2] rectangle 96x24 · fill #ffffff
  7. button "Chunks"  [s2-pill3] rectangle 70x24 · fill #ffffff
  8. button "Figures"  [s2-pill4] rectangle 70x24 · fill #ffffff
  9. button "References"  [s2-pill5] rectangle 90x24 · fill #ffffff
  10. button "Source"  [s2-source] rectangle 82x28 · fill #ffffff
  11. button "Re-run…"  [s2-rerun] rectangle 88x28 · fill #ffffff
  12. text "Techno-economic and environmental assessment of…"  [s2-t] text 620x59 · 22px
  13. text "Simon Schlehuber et al. · 2026"  [s2-by] text 620x18 · 14px
  14. text "No abstract could be read from the text. The fi…"  [s2-noabs] text 620x17 · 13px
  15. text "robots · battery · agriculture · emissions · tr…"  [s2-kw] text 530x16 · 12px
  16. button "9 more"  [s2-kwmore] rectangle 80x24 · fill #ffffff
  17. text "ncomm_78281.pdf · pdf · 14 pages · healthy"  [s2-file] text 620x16 · 12px
  18. card  [s2-found] rectangle 620x210 · fill #f8f7f3
    18.1. text "What indexing found"  [s2-found-h] text 300x20 · 15px
    18.2. text "Read 2026-12-20 Figures 6 found, 5 with a capti…"  [s2-found-t] text 590x70 · 13px
  19. text "Connections"  [s2-conn] text 300x20 · 15px
  20. text "1st Retrieval-Augmented Generation for Knowledg…"  [s2-conn1] text 620x16 · 12px
  21. text "2nd Dense Passage Retrieval for Open-Domain Que…"  [s2-conn2] text 620x16 · 12px
  22. image "Page 1 of the document, large enough to read (p…"  [s2-page] rectangle 480x560 · fill #efece5
  23. text "What indexing found keeps its approved box when…"  [s2-why] text 1100x35 · 13px

### Screen 3 "S3 — The default window"  [s3] frame 1024x768 · not approved yet
  1. header  [s3-hdr] rectangle 1024x40 · fill #f8f7f3
  2. sidebar  [s3-rail] rectangle 200x728 · fill #f8f7f3
    2.1. list-item "All documents · 28"  [s3-all] rectangle 176x32 · fill #efece5
  3. text "← Library › Judging LLM-as-a-Judge with MT-Benc…"  [s3-crumb] text 764x17 · 13px
  4. button "About"  [s3-pill0] rectangle 60x24 · fill #ffffff
  5. button "What indexing found"  [s3-pill1] rectangle 140x24 · fill #ffffff
  6. button "Connections"  [s3-pill2] rectangle 96x24 · fill #ffffff
  7. button "Chunks"  [s3-pill3] rectangle 70x24 · fill #ffffff
  8. button "Figures"  [s3-pill4] rectangle 70x24 · fill #ffffff
  9. button "References"  [s3-pill5] rectangle 90x24 · fill #ffffff
  10. button "Source"  [s3-source] rectangle 82x28 · fill #ffffff
  11. button "Re-run…"  [s3-rerun] rectangle 88x28 · fill #ffffff
  12. text "Judging LLM-as-a-Judge with MT-Bench and Chatbo…"  [s3-t] text 770x27 · 20px
  13. text "Eric P. Xing Hao Zhang Joseph E. Gonzalez Ion S…"  [s3-by] text 770x18 · 14px
  14. text "Abstract"  [s3-abs-h] text 200x17 · 13px
  15. text "Evaluating large language model (LLM) based cha…"  [s3-abs] text 770x94 · 14px
  16. text "assistant · gpt-4 · judge · mt-bench · judges ·…"  [s3-kw] text 680x16 · 12px
  17. button "8 more"  [s3-kwmore] rectangle 80x24 · fill #ffffff
  18. text "llm_judge_zheng_2023.pdf · pdf · 29 pages · hea…"  [s3-file] text 770x16 · 12px
  19. card  [s3-todo] rectangle 770x40 · fill #f8f7f3
    19.1. text "Not done yet: the AI-text check; figures, refer…"  [s3-todo-t] text 640x16 · 12px
    19.2. button "Run them…"  [s3-todo-b] rectangle 94x28 · fill #ffffff
  20. text "Connections"  [s3-conn] text 300x20 · 15px
  21. text "1st Retrieval-Augmented Generation for Knowledg…"  [s3-conn1] text 770x16 · 12px
  22. text "2nd Dense Passage Retrieval for Open-Domain Que…"  [s3-conn2] text 770x16 · 12px
  23. text "No room for the page beside: Source opens it, a…"  [s3-why] text 770x17 · 13px
```
