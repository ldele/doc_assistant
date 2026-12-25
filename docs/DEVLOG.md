<!-- status: active · updated: 2026-12-24 · class: append-only -->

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
> **2026-12-20 (3) → 2026-12-21 (6)** in [`docs/archive/DEVLOG-archive-013.md`](archive/DEVLOG-archive-013.md)
> (rotated 2026-12-22: 18 entries, when this branch met `main`. Both had numbered their entries of
> 2026-12-20 to 2026-12-22, so a few numbers appear twice: the title tells them apart) ·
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

## 2026-12-24 — Going back in a long list lands where it was

**What.** Back from a document, the Library shows the list where the reader left it, also far down. *Search
in* and the Library's side list write 10,000, not 10000; *Manage…* sits on the line of *Folders*.
**Why.** Found at 10,000 documents while preparing the walk: past the first screens, the opened tile came
back at the window's bottom edge, 720 px from its place. `keepPlace` had already scrolled the list, but
`reveal` measured from the position before it, its scroll event being still to come, found the tile out of
view and moved the list. It now reads the position first.
**Checked** live at seven depths from 0 to 340,000 px. No unit test: the fault is in the order of two
components' events, which `node:test` cannot run.

## 2026-12-23 (5) — An Ollama model is picked, not typed; a help page on the list

**What.** On *Provider & model*, Ollama's model is a list of the installed ones, with no box to type
in; while Ollama is not running it holds the model in use, greyed. The other providers keep the
typed name, and *Back to the list* leaves it. ROADMAP row 119: a help page the app's texts link to.
**Why.** The owner's walk. Ollama answers only with a model it has, so a typed name could only fail; a
cloud provider's names change, and its list can be missing. Other apps do the same: the server's
list first, a typed name for what it leaves out.
**Rejected.** Pasting the long notes elsewhere now: where help opens and what moves there is drawn first.
**Checked** in the preview with Ollama stopped, and with made-up replies for a running one and Claude.
**Opens.** ADR-060 has the amendment to choice 8.

## 2026-12-23 (4) — *Provider & model*: the model in use, then one list

**What.** The page has two parts. On top, *Answering with*: the model in a list you can change there,
its provider, its status, where the text goes and who bills. Below, the other providers as plain rows
under *On this computer*, *Cloud, with your own key* and *Your own server*: name, who bills, status
and one button for the next step (*Use*, *Add key*, *Replace key*, *Set up*, *Choose model*). A row
opens in place, one at a time. Fields have an outline of 3:1 or more in both themes
(`--field-border`), on every Settings page that uses the shared field.
**How.** The state and the requests moved from the form into `lib/settings/providers.svelte.ts`: a
provider moves from the list to the card when it is chosen, and its result line and typed text go
with it. `ModelChoice` is new; `rowAction`, `rowFact` and `listsModel` are plain functions with tests.
Every function of the old page is kept. Copied style rules fell from 114 to 111.
**Why.** The owner's walk, twice: the page looked bad. It showed the active provider three times (the
card, a boxed row, the form) and squeezed the form into half the width.
**Rejected.** A tab per provider (the statuses could not be compared); hiding providers without a key
(nobody would find them).
**Checked** in the preview with made-up replies: a refused and an accepted key, a switch, an own
server, Ollama not running, a model Ollama runs elsewhere, a name not in the list; at 1400 and 375 px,
dark and light. Not tried: a real key, a real own server, the installed app.
**Opens.** Buttons still have a faint outline (1.1 to 1.5 to 1); batch 2 of the walk's feedback.

## 2026-12-23 (3) — Trial settings say they are on; tables use the page

**What changed:** while *Settings › Retrieval* holds a changed value, a line above the question box says
what it is, with *Compare with defaults* (it was *Test override*, beside *Send*) and *Back to defaults*
(`lib/chat/trial.ts`, `TrialSettings.svelte`). A control put back at its default is no longer an override.
The comparison is one list, what the settings change first, instead of two columns that repeated the
same passages (`lib/chat/compare.ts`); passages show formatted, end at a sentence, and it opens at its
top. It says when the search found fewer passages than asked for. Tables in answers take the whole
column, wrap, and below 34rem turn each row into a card when there are four columns or more
(`lib/chat/tables.ts`). Text lines go from 68ch to 80ch: 86
characters on average, from 73. That is past the 80 WCAG 2.2 suggests at AAA, above the level the app holds.

**Why:** the owner's walk: the comparison button "seems random", there was no way back to the defaults
where the change is felt, and tables scrolled while a third of the column stood empty.

**Rejected:** a confirm button on each setting: the change is free to undo and now says it is on. Tables
drawn as pictures: their text could not be copied, searched, enlarged or cited. More than 20 passages:
20 is all the search brings back (`CANDIDATE_K`), a locked setting (ROADMAP 114).

**Opens:** ROADMAP 116 to 118: a passage's place in its document, rating or hiding one, and two sources
behind one claim.

## 2026-12-23 (2) — A question sent during an answer is queued

**What changed:** Enter while an answer is written puts the question in a queue above the question box
(`lib/chat/queue.ts`, `QueuedQuestions.svelte`). It goes by itself, in order, when the answer ends or is
stopped; each can be edited or removed. After a failed question the queue waits for *Send now*. Under
the last question stand *Resend* and *Edit question* (`TurnActions.svelte`): one that left nothing
behind is replaced, a recorded answer stays above the new one. A stopped answer shows its words and its
note, without its sources, their evaluation and *How this answer was made*; the note says when a paid
provider may still bill. The page also stays at its end when a stop or the queue changes its height.

**Why:** the owner's walk. The question was kept in the box and never sent, which reads as a fault, and
what stood under a stopped answer described an answer that was never finished.

**Rejected:** sending the queue on after a failure: with the model closed, every question in it would
fail in turn. Removing a recorded stopped answer when it is asked again: it would come back when the
chat is reopened, because the record and the chat's memory keep it.

**Opens:** going back to an earlier question and dropping what follows needs the engine to take a turn
back, from the chat's memory and from its records.

## 2026-12-23 (1) — The library and the model each have a state

**What changed:** the status bar has two halves with a dot each. The library's is what the one dot
was. The model's (`lib/shell/modelstate.ts`) is green on evidence only: a server on this computer
that answered the check, a question it answered, or a key it accepted. It is red when a check, the
last question or the key failed, and an empty circle when nobody has asked: a cloud provider is never
contacted only to be tested. Pressing it opens the model menu (`shell/ModelMenu.svelte`): the state
in words, where the text goes, who bills, *Check now* for a local server, and *Provider & model*. A
chat title is cut by measuring its words (`lib/chat/fitTitle.ts`), again when the row's width
changes. Settings' group names are larger and darker.

**Why:** the owner's walk. With Ollama closed the dot stayed green beside *Ollama is not answering*,
the group names were hard to read, and titles were still cut inside a word.

**Rejected:** a style-only title cut: the browser breaks at a word, then takes letters from it to fit
the "…", and reserving that space moves the fault to other titles. A test call to a cloud provider at
launch: it costs a request and tells it the app is open.

**Opens:** any failed question turns the model red, even when the fault was elsewhere (the search,
say); the chat gives the reason. Telling them apart needs the engine to send the cause.

## 2026-12-22 (8) — Two advisories reviewed: pillow and transformers

**What changed:** `pip-audit-ignore.toml` gains CVE-2026-137940 (pillow, a crash in `ImageMath`) and
CVE-2026-145808 (transformers, its `transformers serve` model server). Neither part is used or
loaded here; each entry says what would change that.

**Why:** both are new, and the audit failed CI on a branch that touched no dependency.

**Rejected:** upgrading transformers now. The fixed 5.25.0 needs huggingface-hub 2 and Python 3.11
(the project declares 3.10), and it runs both search models: retrieval has to be measured before and
after.

**Opens:** that upgrade, as its own change with an eval run.

## 2026-12-22 (7) — A test no longer watches other runs' directories

**What changed:** `test_a_run_whose_config_was_imported_first_is_refused` checks that a refused run
leaves no data directory behind. It now looks only at that run's own, by process id.

**Why:** it compared every directory in `.pytest-data/` before and after. With `-n`, another worker
that finished in between removed its own, and the test failed: three runs of `tests/unit/repo` out of
three with 8 workers. CI runs the suite with `-n auto`, so it could fail there too.

**Rejected:** running it alone in a worker group: a second test run on the same checkout would still
break it.

**Opens:** nothing.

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

## 2026-12-22 — Bold headings survive one styled heading; an EPUB is parsed as XML

**What changed:** in `ingest/extractors.py`, for DOCX and ODT, bold short lines are read as headings
when the document's styles give it at most one (`STYLED_HEADINGS_TOO_FEW`), where a single styled
heading used to turn that rule off. A caption or a whole paragraph set in a heading style no longer
counts as a styled heading, and *Table SPM.1* is known as a caption. An EPUB chapter is parsed as
XML (ROADMAP row 85).

**Why:** next step 4 of `evals/ingestion/text-formats.md`: three files of the 32 lost most of their
headings to one styled line.

**Measured:** DOCX headings 0.84 → 0.97, precision 0.91 → 0.98; ODT headings 0.89 → 1.00. The other
29 outputs, the six EPUBs included, are the same byte for byte. PDFs, web pages and plain text keep
their fingerprint, so none is read again for this.

**Rejected:** comparing the count of bold lines with the count of styled headings: it needs a second
number, and a document full of bold labels would flip. Silencing the EPUB warning: read as HTML, a
formula with prefixed tags (`m:math`) came out as a line per symbol.

**Opens:** the rule was written after reading the three files it helps; a new document is the real
test. A changed string inside a reader is invisible to the extraction fingerprint, which hashes
bytecode: the parser's name is a constant for that reason, and other literals are still exposed.

## 2026-12-22 — Only the reference list is cut; what follows it is read

**What changed:** `knowledge/reference_section.py` finds a document's reference list section by
section: the list and its back matter go, an appendix or a late conclusion stays, and a run of
entries left under a later heading goes too. The keyword extractor, the definition scan and the
written-form vote all read through it. `definitions.body_pieces` maps the kept parts onto the
chunks, so *Where it occurs* no longer files an appendix mention under *references*.

**Why:** KI-59, the first half of ROADMAP row 95. The old cut dropped everything after the heading,
and missed every list whose heading came before the halfway mark.

**Measured** (`tests/eval/baselines/reference_cut_2026-12-22.md`): 52 public papers, 756,253 → 566,753
characters removed, references left in the text 383 → 165, no body text lost against the publishers'
XML of 18. Definition candidates: none lost.

**Rejected:** ending the cut at the next heading, the fix KI-59 proposed: a page read out of order
leaves most of a list under *Conclusion*. Importing the reference parser: its package loads the
embedding stack, so the entry rule is a copy that a test holds to the parser.

**Opens:** the second half, presence on body text. An appendix of sample output now feeds the
keywords: one paper's are French words from its translations.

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
