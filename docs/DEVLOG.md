<!-- status: active · updated: 2026-12-22 · class: append-only -->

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
> **2026-12-04 (7) → 2026-12-20 (7)** in [`docs/archive/DEVLOG-archive-012.md`](archive/DEVLOG-archive-012.md)
> (last rotated 2026-12-21: 11 entries) ·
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

## 2026-12-22 (6) — Six fixes from the walk through the interface

**What changed:** six points the user raised while trying the branch. *Hover text:* the next button's
text waits 250 ms (it had no wait) and the last one has faded out by then; both fades take 100 ms,
none under reduced motion. *Scrolling:* the wheel works over the page's sides. `main` takes the whole
width and gives its sides as `--page-side` (`lib/shell/column.ts`); the chat, the Library list and the
document page reach across them (`.edge-scroll`). *Tabs:* Chat, Library and Graph sit in the middle
of the top bar. *Settings:* *AI programs* is *MCP*. *Chat list:* a title is cut after a word, and the
hover text says it whole. *Modes:* one line says what the chosen mode does.

**Why:** at 2,400 px wide, about 320 px on each side of a page did not scroll. The app never said what
*Critical reading* does differently.

**Rejected:** passing the wheel on from the sides by script: it loses the system's smooth scrolling.
Fading the text across from one button to the next: it slides over what the reader is aiming at.

**Opens:** the rest of the walk's feedback: text size and zoom, contrast of controls, what *healthy*
means, a plain answer when the library has little on a question.

## 2026-12-22 (5) — Fourteen small interface gaps closed

**What changed:** fourteen of the 20 gaps in the interface's rules. A wide table or code block in an
answer scrolls in its own box (it made the whole chat scroll sideways). `public/boot.js` puts the
chosen theme on the start screen. Doors to a window that asks end in "…"; the app menu has three
groups; *Export transcript* and *Rebuild* are greyed with a reason, not hidden; the waiting files'
*Clear* is *Don't add*; the retrieval comparison names its number relevance. `--font-mono` and
`--radius-sm` exist, `--shadow-side` is gone, the light warning colour is amber (above 5.3:1 on
every ground), and three more animations have a still version.

**Why:** the user asked for these before item 16, which touches every screen. The new test that every
used token exists found six more that did not (`--line`, `--bg-2`, `--warn`, ...): two search boxes in
*Manage keywords* had no outline and three buttons no hover shade.

**Rejected:** an inline script for the theme: the window's CSP admits only the app's own files, and
loosening it for one line is a poor trade.

**Opens:** six gaps: text sizes (item 16), the window's place and last view (item 17), and three that
are the user's to choose: dialog widths, one shared menu, a menu named after the app.

## 2026-12-22 (4) — The interface's rules have a file

**What changed:** `docs/ui-conventions.md` lists the rules the interface follows: where each lives in
the code, what checks it, and whether the app follows it yet. It is gitignored, listed in
`docs/local-only.md`, and named in `apps/desktop/CLAUDE.md`, so it is read before a screen changes.

**Why:** the rules were spread over ADR-063, the glossary, `ui-rules.test.ts` and past feedback, and
nothing said which departures were on purpose. Item 16 of the interface review touches every screen.

**Rejected:** tracking it: it cites a private ledger of rules shared with other projects. What a
reader needs is already public in ADR-063 and the glossary.

**Opens:** 20 rules the app does not fully follow, each a `gap` row with its place in the code.

## 2026-12-22 (3) — The status bar says what is loaded and where text goes

**What changed:** *6,850 chunks · ollama/llama3.1:8b · bge-base* is now *28 documents · llama3.1 on
this computer*, or *… · claude-haiku-5-5 · your text goes to api.anthropic.com*. The rule is
`lib/shell/statusline.ts` (tested); hovering gives the full model name and the sentence Provider &
model shows. `/api/health` serves the document count and the route. The chunk count stays in
Settings' *Storage*, beside a new row, *Search model*; Retrieval and About use that name too.

**Why:** interface review 2026-12-20, item 15. The bar answered nothing a person asks. GLOSSARY U-010
changes with it. The route comes from the engine, per model (ADR-060): an Ollama cloud model answers
from localhost and leaves the computer. A reviewer pinned by `REVIEWER_PROVIDER` to a cloud model
receives flagged answers, so it counts too (`providers.answer_route`).

**Also fixed:** the chat list's hidden row buttons stretched the page past the window, so a long
list gave the whole window a scrollbar (since item 10, 2026-12-21).

**Rejected:** working the place out from the provider's name in the window (wrong for Ollama's cloud
models); naming a model nobody has set up (the bar says *no model to answer yet*).

**Opens:** Provider & model's *stay on this computer* line does not count a pinned reviewer. Only a
developer's `.env` can pin one.

## 2026-12-22 (2) — The Graph tab opens on a graph

**What changed:** the tab opens on the last concept picked, or on the best connected one at a first
visit or when the last is gone (another library, a rebuild). When the app chose, one line says so.
The rule is `lib/graph/opening.ts` (tested), applied by `useGraphOpening`; the last pick is kept in
the window's storage beside the zoom. The rail scrolls to the row shown.

**Why:** interface review 2026-12-20, item 14 (ROADMAP 75): the tab opened on *Select a concept…*.
Measured on the production build, 18 concepts on 28 public papers, from the press to the painted
graph: 29 to 54 ms on four first visits, 15 to 30 ms on three returns after a restart; the target
was 200 ms.

**Two things opening by itself would have broken:** the Back history (the filled-in concept
replaces the empty stop, and a term read off the graph is now kept in its stop, or Back could never
pass either), and a launch before the engine answers (the Definition card waits and loads when it
does; it asked once and kept the error).

**Rejected:** a picture of the whole graph (spec B3: one neighbourhood at a time); remembering a
concept the app chose (after a rebuild the best connected one may be another).

**Opens:** nothing.

## 2026-12-22 — The document page opens on what the document says

**What changed:** the page starts with title, authors and year, the abstract, one line of keywords
and the file, with the first page beside it when its column is 900 px or wider (large when there is
no abstract). *Not checked yet*, *not looked for yet* and *out of date* are one line with *Run
them…* (`NotDoneYet.svelte`, `documentpage.ts`, tested); findings, warnings and a current record
keep their boxes. The index's *Metadata* is *About*. The abstract is read from the extracted text
on request (`library/abstract.py`, `GET …/abstract`): nothing is stored, under 1 ms a document.
Drawn first: `docs/wireframes/document-page.md`, accepted without markup.

**Why:** interface review 2026-12-20, item 13. The first screen showed how a document was indexed,
not what it is about. The rule must give the abstract or nothing. On the 52 public papers it finds
42 and gives none for 10: nine print no *Abstract* label, one has its text garbled. Scored against
the publisher's own text for the ten it finds that have one: 89 to 100% of the abstract's words, and 97 to 100% of
the words shown are the abstract's. The other 32 were checked by their first and last words only.
On the 28 public papers of the demo library the whole abstract is on the first screen at 1400 × 900
and at 1024 × 768.

**Rejected:** the first paragraph when no label is printed (it would pass off a licence box or an
affiliation as the abstract); completing a sentence across a page break when a publisher's box is
open there too (it is marked `[…]`); a stored column (a second copy to keep current); ticking
*Text & chunks* for the tables (minutes, and it replaces the indexed text).

**Opens:** papers that print no *Abstract* label show the first page instead. A stored *authors* value can be a whole citation; the page cuts it, the data stays.

## 2026-12-21 (7) — A document tile leads with its title

**What changed:** a Library tile holds the title (three lines), author and year, and one line of
keywords. The file type shows only when it is not PDF (`tileFormat`), the date added only when the
Library is sorted by it. Pages, passages and the date stay in the list view and on the document
page. The ⋯ button and the tick box moved to the bottom corner, off the title. A long author is cut
short, never the year. Drawn first: `docs/wireframes/library-tile.md`, accepted without markup.

**Why:** interface review 2026-12-20, item 12. Measured on the 28 public papers at 1400 × 900, title
sort:

| | Before | After |
|---|---|---|
| Tile height | 202 px | 129 px (152 px sorted by date) |
| Whole tiles on screen | 15 | 25 (20 sorted by date) |
| Uncut titles among them | 5 | 22 (19 sorted by date) |
| Uncut titles, whole library | 11 of 28 | 25 of 28 |

Every tile must stay one height, since the list draws only the rows near the view (item 7). The
file type's box made its tile 1.7 px taller, so the author line has a set height. At 10,000
documents the drawn part follows the scroll and the arrow keys.

**Rejected:** a `+N` count of the hidden keywords (it was itself cut off on many tiles, and takes a
keyword's room: owner's call); the page count after the year (it cuts more author names).

**Opens:** nothing. The rest of ROADMAP 105 is untouched.

## 2026-12-21 (6) — The start screen shows one thing

**What changed:** while setup is unfinished, the chat pane shows the setup card alone, with a line
saying a question asked now uses the New chat defaults (and, under it, the defaults' notice and a
`/mode` reply). Once setup is done, the middle holds the heading and the sample questions, and the
mode chips, *Search in* and *Make this my default* sit on one line on the question box
(`StartOptions.svelte`) until the first question. The folder list opens upward; the foot line went
into the chips' hover texts. Drawn first: `docs/wireframes/start-screen.md`, accepted without
markup. The A8 spec's 0-document hard constraint was amended to match (owner's call).

**Why:** interface review 2026-12-20, item 11. At 1024 × 768 the card and the whole start screen
were stacked, so the samples and *Search in* fell below the edge, and two headings competed. Now
both states fit with nothing scrolled, and the options take one line.

**Rejected:** keeping the start screen under the card at 0 documents (two headings again); the
options inside the composer's `<footer>` (the A8 drawing's revision 1, which stayed for the whole
chat: the guard test now forbids `StartOptions` there too); a mode menu button instead of chips.

**Opens:** while the engine opens, setup cannot be read, so a setup-left install shows the start
screen for those seconds and then the card. A third mode would wrap the line at 1024 px.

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
