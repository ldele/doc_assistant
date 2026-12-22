<!-- status: active · updated: 2026-12-21 (revision 1 drawn at rev 258 and accepted by the user in chat, no markup) · class: living -->

# Wireframe: the chat start screen (interface review item 11)

The scene is `start-screen.excalidraw` beside this file. Open it on the canvas with
`excalidraw-canvas import docs/wireframes/start-screen.excalidraw`, edit it, and export it back
over the same file. It changes the start screen drawn as `[s2]` in `chat.md`.

**Revision 1, 2026-12-21.** Three screens at the default window size, 1024 × 768. The user
accepted S1 and S2 as drawn ("Seems okay for me as they are"), without markup or ticks, so the
reading below says `not approved yet` on every screen. S3 records today's layout.

1. **Setup left: the card alone** (`[s1]`)
2. **Setup done: the options beside the box** (`[s2]`)
3. **Setup done: as today** (`[s3]`), kept for comparison only

## What the drawing decides

- **While setup is unfinished, the setup card shows alone** (`[s1-card]`). The start screen
  waits until setup is done, so the window has one heading and one next step. The question box
  stays open, and the line under the card (`[s1-after]`) says a question asked now uses the
  New chat defaults.
- **Once setup is done, the question comes first.** The middle holds the heading and the sample
  questions (`[s2-sample0..2]`).
- **The mode and *Search in* sit on one line on the question box** (`[s2-mode0..1]`,
  `[s2-scope]`, `[s2-make-default]`), where they act. They leave with the first question; the
  line at the top of the chat then shows them, as before. This is not `chat.md`'s revision 1,
  which kept pickers in the composer for the whole chat.
- **The foot line goes.** "Your first question starts the chat with these" moves into the
  hover texts of the chips and *Search in*.

## Wireframe

Reading at canvas rev 258: `screens 3 · components 77 · fallbacks 0 · inferred 0 ·
unnamedScreens 0 · orphans 0`. The grey `-why` notes are the reviewer's, never built.

## Wireframe reading

```text
## Wireframe reading
3 screens, 77 components, 0 connections, 0 annotations.
Approved: 0 of 3 screens.

Roles are inferred from geometry, style and wording — a trailing `?` marks a low-confidence guess. Raw type and size follow each entry, so you can disagree with the reading. Numbering is reading order (top-to-bottom, left-to-right within a row).

Left out: the markup legend [legend] (18 elements), the key to the markup colours rather than part of the design.

### Screen 1 "S1 — Setup left: the card alone"  [s1] frame 1024x768 · not approved yet
  1. header  [s1-hdr] rectangle 1024x40 · fill #f8f7f3
    1.1. button "Chat"  [s1-tab-chat] rectangle 70x28 · fill #4a3fa6
    1.2. button "Library"  [s1-tab-lib] rectangle 70x28 · fill #ffffff
    1.3. button "Graph"  [s1-tab-graph] rectangle 70x28 · fill #ffffff
  2. sidebar  [s1-rail] rectangle 260x706 · fill #f8f7f3
    2.1. button "+ New chat"  [s1-new-chat] rectangle 200x30 · fill #f8f7f3
    2.2. list-item "Earlier chat 1"  [s1-row0] rectangle 236x44 · fill #f8f7f3
    2.3. list-item "Earlier chat 2"  [s1-row1] rectangle 236x44 · fill #f8f7f3
    2.4. list-item "Earlier chat 3"  [s1-row2] rectangle 236x44 · fill #f8f7f3
    2.5. list-item "Earlier chat 4"  [s1-row3] rectangle 236x44 · fill #f8f7f3
    2.6. list-item "Earlier chat 5"  [s1-row4] rectangle 236x44 · fill #f8f7f3
  3. card  [s1-card] rectangle 440x250 · fill #f8f7f3
    3.1. icon  [s1-card-icon] rectangle 46x46 · fill #efece5
    3.2. heading "One step to go"  [s1-card-title] rectangle 440x32
    3.3. text "Model — No Ollama server answering at 127.0.0.1…"  [s1-card-step] text 392x33 · 13px
    3.4. button "Finish setup…"  [s1-finish] rectangle 160x40 · fill #4a3fa6
  4. text "You can ask below now; the question uses your N…"  [s1-after] rectangle 480x20
  5. text "Today: this card, then the whole start screen u…"  [s1-why] text 420x97 · 12px
  6. input "Ask your documents… (Enter to send)"  [s1-ask] rectangle 620x56 · fill #ffffff
  7. button "Send"  [s1-send] rectangle 100x56 · fill #4a3fa6
  8. footer "6,850 chunks · model"  [s1-status] rectangle 1024x22 · fill #f8f7f3

### Screen 2 "S2 — Setup done: the options beside the box"  [s2] frame 1024x768 · not approved yet
  1. header  [s2-hdr] rectangle 1024x40 · fill #f8f7f3
    1.1. button "Chat"  [s2-tab-chat] rectangle 70x28 · fill #4a3fa6
    1.2. button "Library"  [s2-tab-lib] rectangle 70x28 · fill #ffffff
    1.3. button "Graph"  [s2-tab-graph] rectangle 70x28 · fill #ffffff
  2. sidebar  [s2-rail] rectangle 260x706 · fill #f8f7f3
    2.1. button "+ New chat"  [s2-new-chat] rectangle 200x30 · fill #f8f7f3
    2.2. list-item "Earlier chat 1"  [s2-row0] rectangle 236x44 · fill #f8f7f3
    2.3. list-item "Earlier chat 2"  [s2-row1] rectangle 236x44 · fill #f8f7f3
    2.4. list-item "Earlier chat 3"  [s2-row2] rectangle 236x44 · fill #f8f7f3
    2.5. list-item "Earlier chat 4"  [s2-row3] rectangle 236x44 · fill #f8f7f3
    2.6. list-item "Earlier chat 5"  [s2-row4] rectangle 236x44 · fill #f8f7f3
  3. icon  [s2-icon] rectangle 46x46 · fill #efece5
  4. heading "Ask your library a question"  [s2-title] rectangle 480x37
  5. text "Every answer is grounded in your own documents,…"  [s2-sub] rectangle 480x40
  6. button "What are the main themes across my documents?"  [s2-sample0] rectangle 400x36 · fill #ffffff
  7. button "What are the key findings, with citations?"  [s2-sample1] rectangle 400x36 · fill #ffffff
  8. button "Which documents describe their methods in detai…"  [s2-sample2] rectangle 400x36 · fill #ffffff
  9. text "Today: mode chips, Search in, samples, Make thi…"  [s2-why] text 440x129 · 12px
  10. button "Research assistant"  [s2-mode0] rectangle 150x32 · fill #e9e6fa
  11. button "Critical reading"  [s2-mode1] rectangle 120x32 · fill #ffffff
  12. text "Search in"  [s2-searchin-l] text 64x15 · 12px
  13. button "All documents · 28 ▾"  [s2-scope] rectangle 200x32 · fill #ffffff
  14. button "Make this my default"  [s2-make-default] rectangle 166x32 · fill #ffffff
  15. input "Ask your documents… (Enter to send)"  [s2-ask] rectangle 620x56 · fill #ffffff
  16. button "Send"  [s2-send] rectangle 100x56 · fill #4a3fa6
  17. footer "6,850 chunks · model"  [s2-status] rectangle 1024x22 · fill #f8f7f3

### Screen 3 "S3 — Setup done: as today"  [s3] frame 1024x768 · not approved yet
  1. header  [s3-hdr] rectangle 1024x40 · fill #f8f7f3
    1.1. button "Chat"  [s3-tab-chat] rectangle 70x28 · fill #4a3fa6
    1.2. button "Library"  [s3-tab-lib] rectangle 70x28 · fill #ffffff
    1.3. button "Graph"  [s3-tab-graph] rectangle 70x28 · fill #ffffff
  2. sidebar  [s3-rail] rectangle 260x706 · fill #f8f7f3
    2.1. button "+ New chat"  [s3-new-chat] rectangle 200x30 · fill #f8f7f3
    2.2. list-item "Earlier chat 1"  [s3-row0] rectangle 236x44 · fill #f8f7f3
    2.3. list-item "Earlier chat 2"  [s3-row1] rectangle 236x44 · fill #f8f7f3
    2.4. list-item "Earlier chat 3"  [s3-row2] rectangle 236x44 · fill #f8f7f3
    2.5. list-item "Earlier chat 4"  [s3-row3] rectangle 236x44 · fill #f8f7f3
    2.6. list-item "Earlier chat 5"  [s3-row4] rectangle 236x44 · fill #f8f7f3
  3. icon  [s3-icon] rectangle 46x46 · fill #efece5
  4. heading "Ask your library a question"  [s3-title] rectangle 480x37
  5. text "Every answer is grounded in your own documents,…"  [s3-sub] rectangle 480x40
  6. button "Research assistant"  [s3-mode0] rectangle 150x32 · fill #e9e6fa
  7. button "Critical reading"  [s3-mode1] rectangle 130x32 · fill #ffffff
  8. text "Search in"  [s3-searchin-l] text 70x15 · 12px
  9. button "All documents · 28 ▾"  [s3-scope] rectangle 250x32 · fill #ffffff
  10. button "What are the main themes across my documents?"  [s3-sample0] rectangle 400x36 · fill #ffffff
  11. button "What are the key findings, with citations?"  [s3-sample1] rectangle 400x36 · fill #ffffff
  12. button "Which documents describe their methods in detai…"  [s3-sample2] rectangle 400x36 · fill #ffffff
  13. button "Make this my default"  [s3-make-default] rectangle 180x30 · fill #ffffff
  14. text "Your first question starts the chat with these;…"  [s3-foot] rectangle 480x34
  15. text "Today, kept if you strike S2: fits at 1024 × 76…"  [s3-why] text 440x32 · 12px
  16. input "Ask your documents… (Enter to send)"  [s3-ask] rectangle 620x56 · fill #ffffff
  17. button "Send"  [s3-send] rectangle 100x56 · fill #4a3fa6
  18. footer "6,850 chunks · model"  [s3-status] rectangle 1024x22 · fill #f8f7f3
```
