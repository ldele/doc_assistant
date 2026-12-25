<!-- status: archived · updated: 2026-12-22 · class: append-only -->

# DEVLOG — archive 013 (2026-12-20 (3) → 2026-12-21 (6))

Rotated DEVLOG entries — moved here from `docs/DEVLOG.md` once it held more than 20, **verbatim** per cpc ADR-023 rule 13b and cpc ADR-053. Newest entry on top. Append-only; never edited.

## 2026-12-21 (6) — arXiv's own stamp beats a year in the file's name

**What changed:** `metadata_extractor._has_authoritative_year` counts arXiv's stamp
(`arXiv:1706.03762v7 [cs.CL]`) printed above the abstract as the paper stating its date, so a year in
the file's name no longer replaces it. Three guard cases in two tests.

**Why:** the comment above that code said a file name never overrides an arXiv number, and it did
(found while writing `docs/extraction-passes.md`).

**Measured:** old code against new on the 314 distinct extracted texts of the public papers. Under
their own names: no change. Renamed `name_1999`: the 3 pages saved from arXiv go from 1999 to their
right year, nothing else moves. In all 33 public PDFs that carry the stamp, it is printed up the
margin and never reaches the text, so this helps HTML only; the page says so.

**Rejected:** counting any arXiv number near the top: a cited paper's would then beat a right file
name, the KI-26 fault again.

**Opens:** with no year in the file's name, a cited number in the head can still date a paper; not
seen in the public texts. Reading the stamp from a PDF's margin would fix the PDF case.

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

## 2026-12-21 (5) — The extraction passes are written down

**What changed:** a new page, `docs/extraction-passes.md`: the eleven passes a file goes through when
it is indexed, each with what goes in, what comes out, its constants and its known limits, and one
public paper followed through them. `tests/unit/repo/test_extraction_passes_doc.py` compares every
constant on the page with the code, and fails when a pass names a number the page does not list.
Linked from `AGENTS.md`, the backend's `CLAUDE.md` and `docs/architecture.md`. Corrected on the way:
the stored record and the health signals in `docs/architecture.md`, a note on
`docs/figures-and-tables.md` that it is design history, the plain-text limit in
`evals/ingestion/text-formats.md`, and two known issues still marked "not committed yet".

**Why:** the 0.9.0 plan asks for it. The rules were only in the code and spread over the log,
and two pages described passes that ADR-070 and ADR-071 replaced.

**Rejected:** generating the page from the code: a constant's purpose and a pass's limits are not in
it. Checking the words as well: nothing can. Repeating the measured scores: they are in
`evals/ingestion/`, and a second copy goes stale.

**Opens:** a year in the file's name replaces an arXiv number printed in the paper, against the rule
stated above that code (`metadata_extractor.extract_metadata`); on the page as a limit, not fixed.
The plan's other half, splitting the large `ingest/` modules by job, waits for the owner's decision.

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

## 2026-12-21 (4) — The security policy links the threat model by its full address

**What changed:** the threat model link in `.github/SECURITY.md` is absolute, on `main`.

**Why:** GitHub shows the file on the repository's policy page (`/security/policy`), where it turned
the relative link into an address with no branch name, a 404. Seen on the live page after the push.

**Rejected:** dropping the link and naming the file in words: a reporter needs the scope.

**Opens:** nothing.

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

## 2026-12-21 (3) — The security policy reports through an issue, not the private form

**What changed:** `.github/SECURITY.md` asks a reporter to open an issue titled *Security report*
with no details and no contact details; the reply there arranges a private way to send the report.
This replaces the link to GitHub's private reporting form that (2) used.

**Why:** private vulnerability reporting is off, and the owner keeps it off for now (2026-12-21), so
the form link led a reporter to a page that does not exist.

**Rejected:** an email address in the file, which would sit on a public page. Asking the reporter
how to reach them in the issue, which would put their contact in public.

**Opens:** turning private reporting on (repository Settings → Code security) lets the reporting
paragraph link the form again.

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

## 2026-12-21 (2) — A security policy for reporters, in `.github/SECURITY.md`

**What changed:** `.github/SECURITY.md` says how to report a vulnerability (GitHub's private
reporting form, not a public issue), what a report should give, that only the latest release is
fixed, and links the threat model in `docs/security.md` for scope. `docs/security.md` points at it.

**Why:** with no policy file, GitHub showed `docs/security.md` as the repository's policy: the whole
working record, open findings included, and no way to report. GitHub reads `.github/` first. Found by
the same claude-skills `security-guide` replay as S26.

**Rejected:** renaming or moving `docs/security.md`, which 67 tracked files outside the archives cite, code comments and the release runbook among them.
An email address in the file: the private form needs none and keeps the address off a public page.
A response time in days: one maintainer, so the file promises a reply, not a deadline.

**Opens:** the form works only once private vulnerability reporting is on (repository Settings →
Code security); it was off on 2026-12-21.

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

## 2026-12-21 — A chat's id names a file only if it is a plain token (S26)

**What changed:** `services/export.py` checks a session id against letters, digits, `-` and `_`
(1 to 128) before it goes into a file name (`check_session_id`), and writes only a plain file name
that resolves inside the exports folder (`_target`); both raise `UnsafeExportName`, a `ValueError`.
`ChatController.export_conversation` checks the id before reading the transcript, `POST /api/export`
answers the refusal with a 400, and the session log, already a sidecar that never breaks a turn, is
skipped. `docs/security.md` gains the control in §2 and S26 in §8.

**Why:** the id comes from the client (`/api/chat` and `/api/export` take it from the body), and
`<id>-<flavour>.md` and `session-<id>.jsonl` were joined onto the exports folder unchecked, so an id
like `../x` wrote outside it. Found by the claude-skills `security-guide` replay of 2026-12 (its T-049).

**Rejected:** replacing the unsafe characters, which gives two chats one file and hides the refusal.
A pattern on the API models: the library is where the name is built, and a script or the MCP path
calls it too. Checking only the resolved path: on Linux `a\b` and `C:x` are ordinary names, so the
allow-list is what makes the rule the same on every OS.

**Measured:** every id stored in the working library (about 230 chats in `answer_records` and
`conversation_meta`) fits the pattern, so no existing chat loses its export.

**Opens:** `sessions.get_or_create` still keeps an in-memory session for a refused id until the
engine restarts; nothing is written for it.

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

## 2026-12-20 (5) — Each file keeps its own cached text; a sentence is not an author list (KI-116, KI-115)

**What changed:** the extraction cache names every file but a PDF by its full name (`paper.html.md`),
so `paper.html` and `paper.txt` no longer share an entry. The four readers that rebuilt the path share
`cache.locate_cache`, and a re-read clears only the file's own entry. An author line with a sentence mark
(a colon before a lowercase word, a stop after a lowercase word of four letters or more) reads as
prose. A web page, Markdown, text or RTF document's title or authors stored as the reader before
2026-12-19 damaged them ("Mller") is replaced by what its text now gives.

**Why:** the installed-build walk of 2026-12-19 gave an HTML file the authors of the text file beside
it, stored a sentence as the authors, and kept "Mller" after the encoding fix re-read the file.

**Rejected:** the two fixes KI-116 named. A new path for every file re-reads every PDF; a longer path only
for a shared stem makes a path depend on its neighbours. A word list for sentence marks (`et al.`
aside): the length rule needs none. Replacing any stored value the new text does not give: a
catalogue's spelling differs from the text without being wrong.

**Measured:** no field changes on the 52 public papers, the 32 public format files, the demo set or a copy
of the owner's library, and every stored cache path there comes out the same, so no PDF is re-read.

**Opens:** each non-PDF file is read once more on updating, as KI-112 and the encoding fix already
ask; the old shared entry stays on disk unused. A UTF-16 file's old values are not repaired this way.

## 2026-12-20 (4) — ADR-059's acceptance reaches `main`

Written 2026-12-08 on a branch (`8600c63`, `5cffaef`) that was never merged, so `main` still
called ADR-059 proposed. The two ADR files come over as written, and the index rows by hand.
ADR-059 gains a dated note, and the index and ROADMAP row 106 say what is built: layers (a)
and (b), since 2026-12-09, behind a switch. The account of 2026-12-08, as written then:

**What.** ADR-059 (every mention of a concept found in all its forms) is accepted, with the
knowledge-layer grill's changes in a dated *Acceptance* section. Inflections and extraction damage
(layers a and b) are built first. A paper's own short forms (layer c) wait for the paper glossary.
The meaning verdict is one per document by default, uses no model, and can be undone. The view is
named *Mentions*. ADR-058 stays proposed and held, with a dated note on choice 6. The note gives a
trial in which five public papers got the same input, the same prompt (`kwscan-v1`) and the same
checks from six readers: TF-IDF, Opus 5.5, Sonnet 5.5 and Haiku (both as Claude Code subagents),
`qwen2.5:7b` and `llama3.1:8b`. The decisions index is updated.

**Why.** The owner's direction is that a keyword they choose finds its mentions, and every later
count rests on that finder. The trial showed that the chosen-keyword path needs no model, and that
a model only proposes. In the trial, TF-IDF missed a main topic and filled one list with
reference-list debris. The two local models gave vague terms or none, and llama hit its output cap
on one paper. Haiku and Sonnet 5.5 read close to Opus.

**Rejected.** Amending ADR-058's choice 6 to a paid model now: five papers is a development set, the
agreement was measured against Opus's list rather than the owner's labels, and no paid call has
run. A model for the meaning verdict: the grill chose the document's own keywords and concepts.

**Opens.** Session 1 of the knowledge-layer plan: layer (a) in `concept_skeleton.form_matcher`,
scored first on the synthetic measuring set (baseline recall 0.63, precision 0.75). Then the
three-arm measurement for ADR-058 (TF-IDF, Haiku 5.5 through the API, `qwen2.5:7b`) on the 15
seeded documents, once the owner's labels exist. *Mentions* goes into the GLOSSARY before session 4.

## 2026-12-20 (3) — The release preflight reads CI

**What changed:** `scripts/release_preflight.py` has a `ci` check, written 2026-12-11 on a branch (`0f11516`)
and applied now. It asks `gh` for the runs on the commit being released and takes the newest of each
workflow. A red run fails the preflight. A run still going, cancelled or skipped, an unpushed commit, a
`gh` that is missing, signed out or hung, or an answer it cannot read, warns. Added while applying it: a
green run that skipped jobs warns too, and names the command that runs them all.

**Why:** CI went red at `f1340b9` before 0.8.1 and stayed red for three pushes nobody read; the bug reached
the release build, where every PDF failed to index on a clean machine. The second half is because CI has run
only the jobs a push's paths need since 2026-12-18: a docs-only commit on top of a red one is green. `680626a`
is such a commit, green with no Python, Docker or frontend job run.

**Rejected:** a warning on a red run, since nobody acted on the red run either. Reading the workflow `CI` by
name only: a second workflow would not be seen. Walking back to the last commit that ran each job: more code
than one manual run on the release commit, which also audits the dependencies on the day.

**Opens:** a warning still lets the release go on; the runbook says to wait for green.
