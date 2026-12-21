<!-- status: active · updated: 2026-12-21 · class: append-only -->

# DEVLOG — doc_assistant

Real-time development log. One entry per logical change.
Append only — never edit past entries.

Format: What changed | Why | Rejected alternatives | What it opens

> **This file keeps at most 20 entries** (`devlog_max_entries = 20` in `scripts/conventions.toml`,
> cpc rule 13b, user standard 2026-09-10; `tests/unit/test_doc_sizes.py` pins the same number).
> Past 20, one batch cuts it to the newest 10 (`devlog_rotate_to`, cpc 1.12.0, since 2026-09-29).
> Rotate with `python tools/conventions/rungate.py rotate --root . --file devlog --write` (the shim —
> calling `tools/conventions/cpc/rotate.py` directly fails under `.venv`; corrected 2026-09-16) — it moves the
> oldest entries **verbatim** into the highest-numbered archive, or starts the next one when that is
> past `archive_max_tokens`, and verifies the bytes; then update the range below by hand (cpc ticket
> T-003), and check a new archive's title (cpc 1.12.0 titles every new one "archive 001"). A day may
> be split across two files at the cut. Every archived heading is listed in
> [`docs/archive/DEVLOG-INDEX.md`](archive/DEVLOG-INDEX.md). Older entries, newest-first, unedited:
> **2026-12-04 (7) → 2026-12-19** in [`docs/archive/DEVLOG-archive-012.md`](archive/DEVLOG-archive-012.md)
> (last rotated 2026-12-20: 11 entries) ·
> **2026-11-20 (3) → 2026-12-04 (6)** in [`docs/archive/DEVLOG-archive-011.md`](archive/DEVLOG-archive-011.md)
> (rotated 2026-11-27: 12 entries, 2026-11-30: 12 more, 2026-12-04: 11 more, and 2026-12-07: 11 more) ·
> **2026-11-05 (3) → 2026-11-20 (2)** in [`docs/archive/DEVLOG-archive-010.md`](archive/DEVLOG-archive-010.md)
> (rotated 2026-11-09: 11 entries, 2026-11-12: 11 more, 2026-11-16: 11 more, 2026-11-20: 11 more, and 2026-11-23: 11 more) ·
> **2026-10-24 → 2026-11-05 (2)** in [`docs/archive/DEVLOG-archive-009.md`](archive/DEVLOG-archive-009.md)
> (rotated 2026-10-31: 11 entries, 2026-11-02: 11 more, 2026-11-05: 11 more, and 2026-11-06: 11 more) ·
> **2026-09-30 (3) → 2026-10-22** in [`docs/archive/DEVLOG-archive-008.md`](archive/DEVLOG-archive-008.md)
> (rotated 2026-10-17: 11 entries, 2026-10-21: 11 more, and 2026-10-27: 11 more) ·
> **2026-09-07 → 2026-09-30 (2)** in [`docs/archive/DEVLOG-archive-007.md`](archive/DEVLOG-archive-007.md)
> (rotated 2026-09-30, the first batch: 11 entries, and 2026-10-09: 11 more) ·
> **2026-08-12 (1) → 2026-09-04 (2)** (the first 2026-09-02 and 2026-09-04 entries are unnumbered) in [`docs/archive/DEVLOG-archive-006.md`](archive/DEVLOG-archive-006.md)
> (rotated 2026-09-04, 2026-09-10, four times on 2026-09-16, on 2026-09-17, 2026-09-18, 2026-09-20, twice on 2026-09-21, twice on 2026-09-22 and on 2026-09-29) ·
> **2026-08-08 (1) → 2026-08-11 (4)** in [`docs/archive/DEVLOG-archive-005.md`](archive/DEVLOG-archive-005.md)
> (rotated 2026-08-30) ·
> **2026-08-05 → 2026-08-07** in [`docs/archive/DEVLOG-archive-004.md`](archive/DEVLOG-archive-004.md)
> (rotated 2026-08-28) · **2026-08-02 → 2026-08-03** in
> [`docs/archive/DEVLOG-archive-003.md`](archive/DEVLOG-archive-003.md) (rotated 2026-08-26 — this
> row was missing until 2026-08-28) · **2026-07-15 → 2026-08-01** in
> [`docs/archive/DEVLOG-archive-002.md`](archive/DEVLOG-archive-002.md)
> (rotated 2026-08-15) · **2026-05-21 → 2026-07-14** in
> [`docs/archive/DEVLOG-archive-001.md`](archive/DEVLOG-archive-001.md) (rotated 2026-07-21).
>
> **The 4,000-line cap in `tests/unit/test_doc_sizes.py` stays as the backstop** (an entry cap cannot
> see an entry that is itself an ADR in disguise). When either trips, rotate — **do not raise
> the cap.** The cap exists because this log reached 8,244 lines before anyone noticed: every entry
> is individually small and correct, so unbounded growth is invisible per commit.

---

## 2026-12-21 (5) — The keyboard does the common jobs

**What changed:** the question box takes the focus at launch (it took 29 Tabs) and after Ctrl+1
or Ctrl+N. New keys, mapped in `lib/shell/keys.ts` (tested): Ctrl+1/2/3 the tabs, Ctrl+N a new
chat, Alt+←/→ the history, Esc off a document. None fires while typing (bar the Ctrl ones) or
under a window or menu. Each is in its button's hover text and in *Keyboard shortcuts*. In the
Library the arrows move between documents (`gridStep`, tested; the windowed grid draws the next
one first), Ctrl+2 focuses the first in view, and Shift+F10 opens a tile's ⋯. A document's ⋯ and
a chat's pin and ⋯ show on keyboard focus; the six menus share `use:menuKeys` (first item
focused, arrows, Tab and Esc close, focus back on the button). Controls under 24 px (ADR-063)
were raised: switches, the status bar's buttons, fold headings, the keyword rows' icons, list
link-buttons; copied rules 116 → 114.

**Why:** interface review 2026-12-20, item 10; the keyboard part of KI-79 (ROADMAP 105 keeps
the rest of the Library pass).

**Rejected:** `:focus-within` for the row actions (a click kept them up: DEVLOG archive 001); `display: none` until focus, which Tab skipped for a moment between title and pin, so they
are clipped or transparent instead. A size test now: measuring needs a browser driver, which
item 18 brings; the sweep is kept in `local/uiprobe/small-targets.js` until then (owner's call).

**Opens:** with a hover text up, the first Esc in a menu closes the text and the second the menu
(the tooltip rule). Ctrl+N inside the installed window is not yet tried.

## 2026-12-21 (4) — Eight visible slips fixed

**What changed:** the document page's Back takes the quiet icon role; it had no border or background
of its own, so the browser drew its grey box. Taxonomy's two doors (the Graph rail's row, a
concept's *Place*) show only once the engine says fields exist (`checkTaxonomyFields`), so a new
library no longer reaches a page that names a script. The keyword row says `keyword in 0 docs`
beside the Graph's `19 docs`. Every count names `en-US` (25 calls; `counts.test.ts` fails a bare
`toLocaleString()`), so the status bar's 6'850 is 6,850 like the Summary. Meta lines are joined in
code (`metaLine`, the chat row's `rowMeta`): Svelte 5 drops the space that opens an `{#if}`, which
wrote `pdf· 2017`. Settings' backdrop covers the top bar like every window's. Manage files has one
primary, and *Ingest selected* is *Index selected*. The empty Graph promises no time, and with no
documents says why there is nothing to build, the rail too. `ui-rules.test.ts` fails a `<button>`
that no class or container styles; it flags HEAD's Back.

**Why:** interface review 2026-12-20, item 9. The user chose to hide the Taxonomy doors (a load
button is a later piece, it needs the seed in the engine), English counts, and, once told the
window buttons were ADR-065 choice 6, to keep that choice: Settings now follows it.

**Rejected:** doors shown until the check answers: they flashed and vanished on every new library.
A shared count helper: plain modules cannot import a sibling at run time here.

**Opens:** loading the research fields from the app (seed into `src/`, a route, the data file in
the installer).

## 2026-12-21 (3) — Colour marks what needs attention

**What changed:** a cited sentence in an answer reads plain and turns lilac under the pointer, on
keyboard focus and while its passage is open; a weak one stays amber. A claim crossing bold text or
a citation is several spans, so a delegated `pointerover` lights them as one sentence
(`Markdown.svelte`). Keyword tags are grey (`--fg-2` on `--surface-2`), the active filter's tag
keeps the accent. The group names in the side lists (Pinned, Recent, Folders, Types, Added) are
plain text: one rule in `shared.css` where two components wrote the same lavender tab, so the
copied-rule ratchet falls 117 → 116. `--lavender` had no other use and is gone.
`theme-contrast.test.ts` now pins `--fg-2` at 4.5:1 or more on `--bg`, `--surface` and
`--surface-2` in all four theme blocks.

**Why:** interface review 2026-12-20, item 8. In a well-cited answer nearly every sentence was
lilac, so the colour singled nothing out; the tags out-drew the titles and read 3.9:1 in the light
theme, the labels 4.1:1, under ADR-063's 4.5. G4 of the chat-interface-pass spec is amended by the
user's choice today (cited = plain until pointed at); what each colour means is unchanged. A sweep
of every visible text element (Chat with a past answer, Library grid, both side lists, light and
dark, 1400 px) found none under 4.5:1.

**Rejected:** CSS `:hover` alone: it lights one piece of a split sentence. A lighter lilac kept on
every sentence: still colour on all of them.

**Opens:** the three-answer before/after comparison the review asks of the user.

## 2026-12-21 (2) — The Library holds at 10,000 documents

**What changed:** the engine's `list_documents` reads columns and three grouped link queries through
the connection, not 10,000 ORM objects with their collections: **7.2 s → 0.5 s** at 10,000
documents, 1.47 → 0.07 s at 2,000, the same output on four test libraries (HEAD's module against
the new one, every filter). The list no longer carries the file path (a fifth of its bytes); the
delete dialog asks `/source`, which resolves the file the way the delete does. The grid and the
list draw only the tiles near the view (`virtual.ts`): every tile is one height, so the scroll
position says which. Going back reveals the tile by index. The list is held in a raw signal: through
`$state`'s proxies the search, facet and sort passes took 196 ms instead of 57.

**Why:** interface review 2026-12-20, item 7. Measured at 10,000 (2,000): opening the Library
**1,988 → 20 ms** (366 → 20), back from a document 1,914 → 18, clearing the search 1,982 → 49,
scrolling 20 long tasks → 0. The one task over 50 ms left is the list's first arrival, 64 ms once a
window, at 10,000.

**Rejected:** paging the list from the engine: the facets, counts and sorts read the whole list, so
each would need a route. Keeping the path and fetching only keywords later: the facets need them.

**Opens:** the list's first arrival is 6 MB at 10,000; dropping keywords from it needs the facets
counted by the engine.

## 2026-12-21 (1) — The known-issues file holds open issues only

**What changed:** `docs/KNOWN_ISSUES.md` went from 1,331 lines to 755. The resolved index moved to
`docs/archive/KNOWN_ISSUES-INDEX.md`. Eighteen entries were cut to about 25 lines (what happens,
cause, workaround, real fix, do not undo), their text at `b4e390c` moved word for word to the new
`docs/archive/KNOWN_ISSUES-history-001.md`. Headings that said FIXED or CLOSED beside an open part
now name only that part (KI-43, 45, 58, 87, 99). KI-26 is resolved, what it left open being the
floor it describes, and moved verbatim to archive 002. KI-54 and KI-89 now name the extraction
report's flags (`6dbcd39`). Two tests in `tests/unit/repo/test_known_issues.py` hold the shape (an
entry within 30 lines, no heading the digest reads as closed); both fail on the old file. The size
cap drops from 1,800 to 1,100.

**Why:** the owner found the file too big and asked that resolved issues leave it. The digest
counted six open issues closed because of one word in their headings, so KI-45's open half was in
no session's start-up reading. cpc's card asks for ~250 tokens an entry; nothing checked it.

**Rejected:** running `cpc-rotate --file known-issues --write`, which writes its index rows into
the live file and would move a "PART 1 FIXED …" entry whole; closed issues are moved by hand until
cpc answers. Deleting the history: it is still the evidence behind each entry.

**Opens:** four reports for cpc, for the owner to file: status words in headings, the length
check, the index's place, and each open issue named on the roadmap or deferred (27 of 39 were not).
`.claude/KNOWN_ISSUES-private.md` keeps the old shape.

## 2026-12-20 (11) — The window notices an engine that stops (KI-79, first item)

**What changed:** `App.svelte`'s readiness loop is `watchEngine(hadAnswered)`, which can run again. A
`checkEngine` asks `/api/health` every `HEARTBEAT_MS` (15 s) while the window is in view, when it comes
to the front, and after a failed turn; an engine that does not answer, or is opening its library again,
is lost: status `down`, phase `lost` (`silentPhase`, `lib/shell/startup.ts`, tested), and the loop
watches until it is back, then re-reads the lists. The status bar says *the engine stopped answering —
retrying*, and (10)'s hold keeps a question sent meanwhile.

**Why:** the window polled health only until the first answer, so a stopped engine left the bar green
and every action failing (KI-79, the 0.7.0 walkthrough). Driven: the engine stopped at ready was noticed
in 14.6 s; a question sent then was held with the *not answering* note; on restart the bar went through
the library's opening and the question was sent and answered.

**Rejected:** watching only on failure: the question that discovers the loss fails first. A shorter
heartbeat: 15 s already beats a person noticing, and costs one local count.

**Opens:** a panel opened while the engine is lost still shows *Failed to fetch* (KI-79's polish).

## 2026-12-20 (10) — A question sent while the library opens waits for it

**What changed:** `send` keeps the question in the box when the engine is not ready (`chat.waiting`),
and the box says so (`waitingNote`, `lib/chat/waiting.ts`, tested). An effect in `App.svelte` sends it
once the status is ready (`sendsNow`); emptying the box withdraws it. A refused turn now shows the
engine's reason (`errorDetail`), not *chat failed: 503*.

**Why:** since the engine answers before the library is open (2026-12-19 (2)), nothing stopped a question
in that window, and it failed with a status code (seen while testing (9)). Driven on a restarted engine:
held with the note, sent 19.8 s later as one `POST /api/chat`, answered; a withdrawn one sent nothing.

**Rejected:** refusing Send until ready: the question is already written, and the user would have to
watch for the moment (inform, don't block). Sending it again on the 503: the engine says when it is
ready, so the window waits for that instead of retrying blind.

**Opens:** an engine that stops after it was ready is not noticed by the window: a question then fails
with the status code the test server gives (500 here).

## 2026-12-20 (9) — A source opens beside the answer, and its passage ends on a sentence

**What changed:** on a window 1,100 px wide or more, `SourcePanel` (`docked`) is a column in the chat's
viewport, not a dialog: nothing dimmed, the answer narrows, another [n] swaps the column, *Esc* or x
closes it and focus goes back to the citation. Below 1,100 px it is the side dialog as before. ADR-063
is amended for it. `Passage.svelte` draws the passage through `Markdown.svelte` as `plain`, so the app
keeps its one `{@html}` (S-3, guarded by a test): stricter sanitizing (links and pictures dropped), no
citation buttons. It shows the text as stored when it holds text addressed to an AI, so formatting
cannot hide it. The engine
cuts passages with `passage_excerpt`: at a sentence's or paragraph's end, else a whole word and *…*;
400 characters kept with the answer and exported (was 300), 800 shown (was 800 and a broken word).

**Why:** interface review, 2026-12-20, suggestion 6: the panel covered the sentence being checked, and
a passage showed `## **7 Conclusion**` and stopped mid-word. At 1400 px, [3] then [1] without closing:
the column swapped, the sentence stayed in view, the heading read as a heading. Driven at 1024 and 375
px, light and dark, by keyboard, with Settings open above the column.

**Rejected:** keeping the dialog and only removing the dimming: a citation behind it still could not be
clicked. Cutting in the window only: a long first sentence left nothing.

**Opens:** a question sent while the engine is still opening the library fails with "chat failed: 503"
(seen while testing this, not caused by it).

## 2026-12-20 (8) — The reranker scores 8 passages at a time on the processor

**What changed:** on the processor, `retrieve_with_scores` passes `batch_size=RERANK_CPU_BATCH` (8,
`config.py`) to the cross-encoder; on a graphics card it keeps the library's 32. `_on_processor` reads
the model's `device`, so the tests' fakes, which have none, are called as before. One test per device.

**Why:** each group is padded to its longest passage, so one long passage slowed its whole group (the
tail of (7)). Through the whole search, 12 questions, 3 passes a size, interleaved: 1.22 s at the
median against 1.42 s, a pass in 14.8 s against 18.9 s. Same passages, same order, in every pass;
scores within 3e-7 (`docs/performance.md`, per turn).

**Rejected:** 8 on the graphics card too: one run favoured it (0.32 s against 0.44 s), but the card was
busy with another program. 4 at a time: no faster than 8 (0.91 s against 0.89 s for the scoring).
Sorting the passages by length before scoring would cut the padding too: not tried, 8 needs no reorder.

**Opens:** a clean graphics card run decides whether 8 goes there as well.

## 2026-12-20 (7) — The search model loads while the question is typed

**What changed:** when the question box goes from empty to not empty, the window sends
`POST /api/chat/prepare` (`useSearchReady`), and `ChatController.prepare_search` starts loading the
reranker on a thread. The route answers at once. The pipeline loads it under a lock, so a question sent
before the load ends waits for that load instead of starting a second one. It is asked once a question
and the engine decides: nothing is loaded for an empty library, or when it is in memory. That also covers
the load after an indexing, which builds a new pipeline. A load that fails is logged, and the question
tries again and reports it.

**Why:** the reranker was left out of launch to save 4.4 s, so the first question paid for it (interface
review, 2026-12-20). In fresh engines on the processor, from sent to found: 8.96 s before, 5.82 s when
typing took 6 s (median of 8 each), no gain when it took 1 s. Launch is unchanged and the passages and
scores are identical. In the window, one load for the first question and none for the second.

**Rejected:** loading after launch, in the background: every launch would pay 506 MB and some seconds of
processor for a session that may only read the library. Loading when the box is focused: the app
focuses it itself, as on *New chat*, with no question in view.

**Opens:** the rest of the wait is scoring, slowed by padding (`docs/performance.md`, per turn). Smaller
batches gain about a fifth with the same order, and change the recorded scores in the seventh decimal.

## 2026-12-20 (6) — An answer can be stopped, and the question box stays open

**What changed:** *Send* becomes *Stop* while an answer is written. `POST /api/chat/stop` sets the turn's
`StopSignal`; `stream_answer(stop=…)` then reads the model's stream as an async task
(`answer/stopping.py`) and the stop cancels it, which closes the connection. Without a signal (the eval
harness, the scripts) the stream is read as before. The words written by then are recorded with their
sources, `answer_records.stopped` set, tokens unknown, claims and reviewer skipped; the chat, a reopened
chat, exports and the read surface say *stopped*. Before the first word nothing is recorded. In the
window, `lib/chat/turn.ts` holds a turn's rules, the box is never disabled, and `App.svelte` keeps the
running turn so that the next question waits for a stopped one to end in the engine.

**Why:** from Enter to the end of the check the box was locked, 16.1 s for a 260-word answer at the
scripted pace (interface review, 2026-12-20), and an answer going the wrong way could not be stopped.
What a stopped answer keeps is the user's decision, in `docs/specs/chat-interface-pass.md` § Stop.
With a scripted engine the turn ends on screen 2 to 4 ms after the press, with no further word, and a key
typed during an answer takes 1.0 ms at most. With `llama3.1:8b` on the 28 public papers, the model server logged the
call cancelled 57 ms after a stop at word 50, and 0.8 s after one before the first word. The same prompt
gives the same text with and without a signal. Checked at 1400 px light and 375 px dark.

**Rejected:** a flag read between two words, which leaves a local model working through its passages until
its first word. Closing the stream on the window's side only: the engine ran on, and billed. Queueing a
question sent during an answer: it may no longer be the right one once the answer is read.

**Opens:** a compatible server (ADR-060) stops at its next word, not before its first one. A rewrite or a
search under way ends before the engine takes the next question.

## 2026-12-20 (5) — A turn says what it is doing

**What changed:** `Step` carries a `phase` (`reading`, `searching`, `found`, `checking`), the number of
documents in the chat's folders, and, for `found`, the documents the passages come from, sent once the
passages that do not fit the model's window are gone, so the list matches the sources. `reading` is now
sent before a follow-up's rewrite, not after it. `checking` is new: it goes out after the last word,
before the claims are checked and the reviewer may run. The wire model is `StepPayload`; the words are
`lib/chat/steps.ts`'s, and `TurnProgress.svelte` shows them under the question with the documents found,
until the first word and again after the last one. The composer's turning ring moved to `shared.css`.

**Why:** the engine sent "Found N relevant passages" and the window ignored it, so the longest wait in
the app showed a blinking cursor (interface review, 2026-12-20). Nothing arrives sooner. One run on the
28 public papers with a local model (`llama3.1:8b`, not yet loaded): the first word came at 36.0 s and
the documents found at 6.6 s. With a scripted engine the line changed within 10 ms of each step being
sent. Checked at 1400 and 375 px, light and dark, plus a failed turn, a records answer, nothing found and
a step without a phase, at 640 px.

**Rejected:** showing the engine's own `status` text, which puts the reader's words in the backend and
cannot name the documents as the Library does. A progress bar: no step knows how long it will take.

## 2026-12-20 (4) — The Library and the chats keep the reader's place

**What changed:** `lib/shell/places.ts` remembers, for the session, how far each list was scrolled: one
Library folder in one layout and order, or one chat. `use:keepPlace` puts a list back there, and waits
for content that arrives late (the Summary). On the way back from a document, `Library.svelte` moves the
focus to the tile it was opened from and marks it for 1.6 s; the focus stays put when the reader pressed
the top bar or the folder list. A past chat opens at its latest question, or at the very top when it has
one. The live chat still follows a streaming answer, and no longer scrolls a past chat that is on screen
meanwhile. The start screen is read from its top: the old autoscroll opened it part-way down in a small
window.

**Why:** a tab change takes the whole screen down, so every list came back at its top, with the focus on
nothing (interface review, 2026-12-20). Checked in the built app with a script, over the demo library
(28 public papers) and 2,000 made-up documents, at 1400, 640 and 375 px, light and dark: each list came
back to the pixel (571 px in the grid, 131 px in a chat; both were 0 before).

**Rejected:** keeping all three screens mounted and hiding two, which keeps every place for free but
leaves their effects and, on a large library, thousands of tiles alive. Saving places across launches: a
fresh start begins at the top, as with the open Chunks block.

**Opens:** a document's own page still opens at its top. ROADMAP 105 can take it.

## 2026-12-20 (3) — Every press answers at once (ADR-063, note of the day)

**What changed:** one rule in `app.css` tints every button while it is held (`--pressed`), so tabs, tiles
and rows have it too; a sixth check in `ui-rules.test.ts` keeps components from drawing their own. A past
chat's row is marked on the press. A line appears when the chat takes over 150 ms, and a failure is
shown with *Try again*; it used to reach only the developer console. When two chats are pressed in a
row, the last one wins: the slower answer used to (`lib/chat/opener.ts`). Dialogs close at once.

**Why:** four of five controls looked the same held as hovered, a slow chat showed nothing until it was
loaded, and closing Settings took 164 ms. Now all the controls tried differ while held (9 kinds, both
themes), the row is marked within 7 ms with 300 ms added to the request, and Settings is gone in 1 to
4 ms.

**Rejected:** a pressed look per role (`.btn-primary:active` and so on): most rows and tiles are plain
buttons with no role, and each would need its own rule.

**Opens:** nothing.

## 2026-12-20 (2) — Eight closed issues move to the archive (ADR-074 point 5)

**What changed:** KI-57, 65, 91, 92, 93, 105, 106 and 112 leave `docs/KNOWN_ISSUES.md` for
`docs/archive/KNOWN_ISSUES-resolved-002.md`, word for word. Each leaves a row in the index with the trap,
the fix that must stay and the test that guards it.

**Why:** the public file should show what is still open. All eight fixes are committed.

**Rejected:** moving KI-99 with them: its fix shipped, but an error at start still blanks the window.

**Opens:** KI-65 and KI-106 each keep one unfinished point, named in their rows.

## 2026-12-20 — The known issues are public (ADR-074)

**What changed:** `docs/KNOWN_ISSUES.md` is tracked again, at the same path, rewritten for a reader who
has only the repository. A private library's size, document names and subjects, local paths and one
network address are out; the original text of each changed section is kept locally. Entries that still
said "uncommitted" name their commit and release. `tests/unit/repo/test_known_issues.py` fails when a
tracked file names a `KI-nn` with no entry, or when the file holds a personal path.

**Why:** 372 tracked files name a known issue, and 61 of the 111 issues they name had no full account in
a clone. Closed issues were already public, and each one risked carrying a private detail when it moved
to the archive.

**Rejected:** keeping it local; moving the issues to GitHub (the code says `KI-nn`, and a session reads
the file offline); a generated short list beside a private full file.

**Opens:** eight closed entries still in full move to archive 002 in a separate change. The test cannot
recognise a document name in a sentence, so a new entry is read before its commit. Older specs and
baselines still name the file's old place in `.claude/`.

## 2026-12-19 (5) — A text file is read in the encoding it was saved in

**What changed:** the HTML, Markdown, plain-text and RTF readers decode through
`extractors._decode_text`: byte order mark, then valid UTF-8, then the declared encoding, then
UTF-8 without stray bytes when most of it is valid, then Windows-1252. No new dependency.

**Why:** all four read UTF-8 and dropped every byte that was not. A Windows-1252 page lost its
accents, dashes and curly quotes with no warning, even when it declared its encoding; a UTF-16
file came out as garbage. The cleaning plan named it on 2026-12-05 and it was never measured,
because the 32 public files are all UTF-8.

**Measured:** the 32 files and the fixtures read the same, byte for byte. Eleven made-up files (UTF-8 with and
without a byte order mark, UTF-16, Windows-1252, Shift JIS) read right, where ten did not. The PDF, EPUB, DOCX and ODT fingerprints are unchanged.
HTML, Markdown, text and RTF documents are read again at the next indexing, which repairs the ones
already stored.

**Rejected:** a detection library (statistical guesses on short files, and a dependency).

**Opens:** a guessed encoding is not shown to the user; a warning in the extraction record would.

## 2026-12-19 (4) — The backend's modules live in packages (ADR-067)

**What changed:** 44 modules left the top of `src/doc_assistant/` for a package: the new `answer/`,
`integrity/`, `providers/`, `services/` and `checks/`, and the existing `ingest/`, `library/` and
`read_surface/`. The top keeps `config`, `logging_config`, `app_settings` and `chroma_read`. No old
path is kept alive. The tests follow in `tests/<tier>/<package>/`, with `api/` for the HTTP layer
and `repo/` for checks on the repository. Two guards hold it: `test_package_layout.py` and
`test_patch_targets.py`.

**Why:** a new module had no obvious place, and the next ingestion work adds several. The owner
accepted the ADR's eight choices today.

**Proved as a move only:** with docstrings and import paths set aside, the syntax tree of 520 Python
files is the same before and after, except the planned fingerprint fix and folder depths in tests.
All ten extraction fingerprints are unchanged, so no library re-reads a document. The packaged engine,
frozen from this tree, starts and indexes a PDF; the installer was not built.

**What went wrong on the way:** the rewrite also rewrote the fingerprint's fixed name, which would
have re-read every PDF, and it wrapped a string in a JSON fixture. The digest comparison and the
suite caught them. The fingerprint test now pins the name in a form no rename can touch.

**Rejected:** shims at the old paths, and exports from the new packages (ADR-067, choices 3 and 4).

**Opens:** the document on the extraction passes, and splitting the large `ingest/` modules (the
0.9.0 plan).

## 2026-12-19 (3) — A document's own statements fill its metadata, and check it

**What changed:** `src/doc_assistant/self_statements.py` reads what a document prints about itself
outside its title block: the DOI at the foot of the first page or on half the pages, the
version-of-record date, and the year and names in its citation or running line.
`metadata_extractor` uses them when the title block gives nothing or is overruled. Extraction record
version 8 keeps them, and three warnings (`year_disagrees`, `authors_disagree`, `doi_disagrees`)
name a stored value that differs, on the document page and in the Library summary. A value the user
typed is not checked, and nothing is changed by a warning.

**Measured** (52 public papers, one fresh index each side, same truth and scorer): first author
50 → 51, year 44 → 48, DOI 13 → 20, none wrong; titles and the other warnings unchanged. The three
warnings: no false alarm; every planted wrong value named on the papers that state the field (18, 11
and 9 of 52). On a larger private library every changed field was right and nothing else moved.

**Why a warning as well as a better reader:** indexing fills blanks and never replaces a value, so a
wrong value stored by an older version stays until *Re-run… > Metadata*.

**Rejected:** the year inside the DOI and a copyright line alone as evidence against a year (false
alarms: a DOI registered a year before the paper, arXiv version years, a template's line); a file-name check (the
52 files are named from the truth, so it cannot be scored); correcting a value by itself (the plan:
no source here outranks another).

**Found on the way:** the first version crashed on a text with no page markers (HTML, DOCX), which
neither PDF set could show; the unit tests did. The scorer could match no hyphenated family name.

**Opens:** 32 of the 52 have no DOI; the lookup by title needs its own ADR (the plan, the owner's).

## 2026-12-19 (2) — The engine answers first, and opens the library behind it

**What changed:** the port opens on `apps/api/start.py`, a small app that serves health, provider
setup, updates and the library check. One thread then loads the search stack, migrates the database
and opens the index, after which every request goes to `apps.api.main`. Health is a 503 that says
`starting` with its stage, or `repair` with the reason. A library that cannot be opened no longer
ends the engine. `guards.py` holds the host guard, CORS and launch token for both apps, and
`compatible_chat.py` keeps LangChain out of the provider setup's imports. The window shows the
stage and fills each page in when the library is open.

**Why:** choosing a model needs a settings file; searching needs torch and the vector store. Served
together, the quick part waited for the slow one (ADR-062, choice 8; ROADMAP 100).

**Measured:** first answer 2.1–4.7 s instead of 21–35 s, provider setup 4.7–7.5 s; the library opens
no sooner (`docs/performance.md`). Development engine, not the installed build.

**Rejected:** a 200 while opening (the release harness, the container check and the latency script
read a 200 as *ready to answer*); a second process (two ports and two tokens for one window).

**Opens:** the rest of ADR-062 (the shell's own screen and log, fault kinds, safe start, Repair),
and a run of the installed build.
