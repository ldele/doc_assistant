<!-- status: active · updated: 2027-01-01 (U-019, U-020); 2026-12-31 (U-018: a document's kind); 2026-12-30 (U-017, C-002: a person's keywords); 2026-12-29 (U-015); 2026-12-25 (U-014); 2026-12-24 (U-004: Settings has eight pages, *Letter spacing* is part of *Documents*); 2026-12-24 (U-013: *In your library?* and its outcomes); 2026-12-24 (U-004: the *search window*); 2026-12-24 (U-012: engine, repair, set aside); 2026-12-24 (U-011: the health words, the *Re-run report*); 2026-12-23 (U-008: *queued question*, *Resend*); 2026-12-23 (U-004: the *model menu*); 2026-12-22 (U-004: the *MCP* page); 2026-12-22 (U-010: the status bar counts documents; the search model's name); 2026-12-22 (U-009: the line for work not done; the document page's *About*); 2026-12-21 (U-007: StartOptions holds the start options, item 11); 2026-12-21 (U-008: a cited claim is plain until pointed at, G4 amended); 2026-12-20 (U-008: Stop, and a stopped answer); 2026-12-19 (U-004: Settings is a window with pages); 2026-12-16 (C-003: `tag` forbidden in one sense only; When it applies, for the digest catalog); 2026-12-12 (U-010: passage, and the block and chunk it is not, KI-111); 2026-11-27 (U-009: the extraction record, What indexing found); 2026-11-20 (U-008: claim colours, How this answer was made, A8b); 2026-11-20 (U-007: a chat's setup and its controls, A8a); 2026-11-20 (U-006: chat mode vs synthesis mode) · class: living -->

# GLOSSARY — doc_assistant

The pinned vocabulary for this project: one canonical term per concept, the synonyms that are
forbidden, and where each concept is owned. Use the canonical form in code, docs, prompts, and UI.
Enforced (opt-in, on-call) by the `cpc-glossary` gate and `cpc-dod-lint` rule N001 — cpc
CONVENTIONS §14. Entries are grouped by prefix: **C-** the knowledge layer's vocabulary, **U-**
the app's screens and controls, **D-** the project's identity. What changed when: `git log -p
GLOSSARY.md`.

**Owner:** Lucas

## When it applies

Before naming anything: a file, a setting, a command, a term in a document or in the app. For one
word, `cpc-glossary --find <word>` prints its entry.

---

## C-001 — concept (a meaning the user has taken on)

**Canonical:** `concept`
**Definition:** A text-bearing vocabulary row the user has taken on: `kind="concept"` with
`graph_include` set (ADR-054). It is one meaning (ADR-052), has a *name* (C-015) and *forms*
(C-016), is on the concept graph, and is what definitions, merge and `is_a` proposals, field
placement and gap detection read. The table and the model are named `Concept` and hold *terms*
(C-014) too: "a `Concept` row" names the storage, "a concept" names a row the user chose. Before
ADR-054 every row was called a curated concept, including 344 that one bulk promotion made and
nobody read.
**Forbidden:** `topic`, `entity`
**Authoritative in:** `docs/decisions/ADR-054-concepts-and-terms-names-and-forms.md` +
`src/doc_assistant/db/models.py::Concept` + `knowledge/concept_skeleton.load_concepts`

## C-002 — Keyword (mined candidate)

**Canonical:** `Keyword`
**Definition:** A per-document mined candidate term (`source="extracted"`); a candidate **only** —
never auto-promoted; the user promotes one into a `Concept` row (`promote_keyword`), which is a
*term* (C-014) until it is taken on. The 2026-07-05 `--promote-all` incident (ADR-018) is why this
boundary is load-bearing. The words a *person* puts on a document are not these rows (U-017): on screen
both are keywords, in code the person's are `Tag` rows.
**Forbidden:** —
**Authoritative in:** `src/doc_assistant/knowledge/keywords.py` + `db/models.py::Keyword`

## C-003 — keyword family

**Canonical:** `keyword family`
**Definition:** A user-facing grouping of `Concept` rows for library filtering (ADR-015); shares
the `Concept` table with the graph and is **deliberately unfiltered** by `graph_include`, so a
concept and a term (ADR-054) are both families.
("tag family" is the historical spec name — do not reintroduce it in new code or UI.)
**Forbidden:** `tag family`, `tag` (one sense: a label that groups documents for filtering)
**Authoritative in:** `src/doc_assistant/knowledge/keyword_families.py` + `library.list_keyword_families`

## C-004 — concept skeleton (the graph artifact)

**Canonical:** `concept skeleton`
**Definition:** The deterministic Node-A graph artifact (nodes = `graph_include` Concepts; edges =
co-occurrence with citation/similarity provenance), persisted as `concept_edges` + `skeleton.json`;
rebuilt, never hand-edited. "Concept graph" names the *feature/UI view* over it, not the artifact.
**Forbidden:** `knowledge graph`
**Authoritative in:** `src/doc_assistant/knowledge/concept_skeleton.py`

## C-005 — Node A / Node B

**Canonical:** `Node A` (deterministic skeleton build) · `Node B` (confined LLM enrichment)
**Definition:** Node A builds the skeleton with zero LLM calls; Node B annotates **existing** edges
with relation/stance and never creates a node or edge. Host rebuild is `--apply --enrich` together
(`--apply` alone wipes Node-B annotations).
**Forbidden:** —
**Authoritative in:** `knowledge/concept_skeleton.py` / `knowledge/concept_skeleton_enrich.py`

## C-006 — gap

**Canonical:** `gap` (a `GapRow`)
**Definition:** A finding over the skeleton. Deterministic kinds are delete-and-replaced on every
rebuild; stochastic kinds (`suggested_*`) are status-preserving upserts — two different write
disciplines (the KI-17 orphan class lives in that difference).
**Forbidden:** —
**Authoritative in:** `src/doc_assistant/knowledge/gaps.py`

## C-007 — epistemics markers

**Canonical:** `epistemics markers` (`contested` / `superseded_trend` / `stable` / `unique`)
**Definition:** Advisory chunk-level chips derived from skeleton node weights; inform-don't-block —
they never change synthesis, ranking, or the answer (byte-identical when absent). **Not a corpus
measurement:** `contested` / `superseded_trend` rest on a Node-B stance pass that never sees the
document text (KI-33); off by default, labelled experimental wherever shown.
**Forbidden:** `confidence score`
**Authoritative in:** `src/doc_assistant/knowledge/epistemics.py`

## C-008 — graph_include

**Canonical:** `graph_include`
**Definition:** The additive **opt-in** flag (ADR-018) scoping which Concept rows the graph loads;
families ignore it by design. Since ADR-054 it is also what makes a row a *concept* (C-001) and
not a *term* (C-014): one flag, so "taken on" and "on the graph" are the same act. The curation
verb is **demote** (`set_graph_include(cid, False)`), never delete — unfamiliar short labels are
usually real specialist vocabulary.
**Forbidden:** —
**Authoritative in:** `db/models.py::Concept.graph_include` + `knowledge/concept_skeleton.load_concepts`

## C-009 — Enrichment-Layer Pattern

**Canonical:** `Enrichment-Layer Pattern`
**Definition:** Derived data ships as a separate module + idempotent CLI runner, sidecar by
default, and never mutates the primary chunk store.
**Forbidden:** —
**Authoritative in:** `.claude/CONTEXT.md` non-negotiable #4

## C-010 — locked setting

**Canonical:** `locked setting`
**Definition:** A `config.py` value changeable only via an eval-harness experiment (`--repeat`,
beat the control beyond variance, record a baseline in `tests/eval/baselines/`).
**Forbidden:** —
**Authoritative in:** `.claude/CONTEXT.md` → Locked settings table

## C-011 — domain / `kind` (taxonomy node kind)

**Canonical:** `domain` (a `Concept` with `kind="domain"`)
**Definition:** An abstract field node (e.g. *machine learning*, *neuroscience*) with zero text presence,
seeded from ANZSRC, sharing the `Concept` table via a `kind` column (`concept` | `domain`) so typed
hierarchy edges can span both (ADR-028 Decision 4, supersedes ADR-019 C1). Presence/gap detectors must
read only `kind="concept"` — via the single canonical `presence_nodes()` accessor, never scattered
`WHERE kind` clauses.
**Forbidden:** `field node`, `category`
**Authoritative in:** `docs/decisions/ADR-028-concept-taxonomy-polyhierarchy-skos.md` +
`db/models.py::Concept.kind` + `knowledge/taxonomy.presence_nodes`

## C-012 — concept hierarchy (curated classification DAG)

**Canonical:** `concept hierarchy`
**Definition:** The user's curated `is_a`/`in_field` edges — a polyhierarchical, acyclic SKOS-shaped DAG
over `Concept` nodes, stored in the `concept_hierarchy` table, which **survives a skeleton rebuild**
(distinct from the derived, rebuilt-every-run `concept_edges`; ADR-028 Decision 5). This is the
*classification* layer; `concept_edges` is the *association* layer. Documents attach to `domain` nodes via
the `document_field` many-to-many (ADR-028 Decision 6).
**Forbidden:** `concept tree` (it is a DAG, not a tree — polyhierarchy per ADR-028), `taxonomy tree`
**Authoritative in:** `docs/decisions/ADR-028-concept-taxonomy-polyhierarchy-skos.md` +
`src/doc_assistant/knowledge/taxonomy.py` (the write seam and its acyclicity check)

## C-013 — written form

**Canonical:** `written form`
**Definition:** How the library's prose spells one of a concept's surface forms, case included
(`dIN` for the label `din`, `Cre` for `cre`) — voted from body text by the skeleton build, stored
**beside** the label and never a rewrite of it (ADR-053 decision 3, ADR-043). A form written with a
capital is matched case-aware; one written in lower case matches in any case. A space, a hyphen or a
dash between two words is the same form (KI-63), so `SSp-bfd` is the written form of `ssp bfd`.
**Forbidden:** `normalized label`, `canonical label` (the label is the curated one; this is derived)
**Authoritative in:** `src/doc_assistant/knowledge/written_forms.py` + `db/models.py::ConceptWrittenForm`

## C-014 — term

**Canonical:** `term`
**Definition:** A text-bearing vocabulary row nobody has taken on (ADR-054): a string the library
uses, or a candidate something proposed — the keyword extractor today, a base vocabulary per field
later (ADR-054, Amendment 2026-10-01). A term keeps its row, stays searchable and works as a keyword
family (C-003). Nothing is stored about its meaning: no definition candidate, no merge or `is_a`
proposal, no field placement. Opening one shows how the library uses it, computed when asked.
Taking it on makes it a concept (C-001), and is the user's act.
**Forbidden:** —
**Authoritative in:** `docs/decisions/ADR-054-concepts-and-terms-names-and-forms.md` +
`knowledge/definitions.require_concept` (the write guard)

## C-015 — name (of a concept)

**Canonical:** `name`
**Definition:** A concept's label (`Concept.label`): free text, the user's, and what every screen
shows for the concept — in its written case (C-013) when the library writes one. It need not occur
in the library, and it always counts as an exact form (C-016). Renaming keeps the previous name
as a form. One server-side helper supplies the shown name to every payload
(`written_forms.shown_labels`), so two screens cannot disagree.
**Forbidden:** —
**Authoritative in:** `db/models.py::Concept.label` + `knowledge/written_forms.shown_labels`

## C-016 — exact form / broad form

**Canonical:** `exact form` · `broad form`
**Definition:** How one matched string of a concept counts (ADR-054). An *exact* form always means
the concept — a spelling, an inflection, an abbreviation, its long form — and its documents are
the concept's presence. A *broad* form also matches other things: its documents are listed
**beside** presence and never added to it, so graph edges and gaps do not see them. A form nobody
has classified reads as exact, so nothing moves until the user marks one. The mark is the user's,
per form, in Manage keywords. "Alias" is the storage word (`ConceptAlias`); the UI and the docs
say *form*.
**Forbidden:** —
**Authoritative in:** `db/models.py::ConceptAlias.breadth` +
`knowledge/concept_skeleton.load_concepts` (exact) / `load_broad_forms` (broad)

## U-001 — Manage keywords (the view), and the rule it stands for

**Canonical:** `Manage keywords`
**Definition:** The one view in which the vocabulary is curated: concepts and their forms, terms
and their member keywords. **A view has one name.** Its heading, every control that opens it —
from the Library's keyword filter, from the Graph tab, from the graph's empty state — and every
sentence that sends the reader to it say *Manage keywords*. A control that acts on one row may
say what it does (*Edit* on a concept) and names the view in its tooltip. The rule is general: a
second name for a screen, a tab or a control reads as a second thing.
**Forbidden:** `Manage concepts`, `Choose the vocabulary` (both were labels on doors to this view
until 2026-10-09)
**Authoritative in:** `apps/desktop/src/screens/manage-keywords/ManageKeywords.svelte` (the view) +
`apps/desktop/src/screens/graph/Graph.svelte` (its doors on the Graph tab)

## U-002 — letter-spacing ignore list, and the views on it

**Canonical:** `letter-spacing ignore list` (*the ignore list* where ADR-056 is the context) ·
`Letter-spacing on this document` (the document page's block) · `Edit spacing` (the dialog) ·
*close* (what extraction does to a letter-spaced run: remove the spaces the page does not show)
**Definition:** The list of letter-spaced runs that extraction leaves as extracted (*Keep spaced*,
or every run of a document) or writes with the spacing the user chose (*Edit spacing*), per PDF by
content hash, in `rejoin_ignore.json` in the data home (ADR-056). The document page's block shows
one document's closed and kept runs; Settings > Documents shows every entry and empties the list.
A change takes effect when that document's text is re-run, and every view says so until then.
**Forbidden:** `rejoin list`, `allow list` (for the list); `rejoin` (for *close* in the UI: it
survives only in code names, `rejoin_ignore.json`)
**Authoritative in:** `docs/decisions/ADR-056-a-space-the-page-does-not-show-is-not-text.md` +
`src/doc_assistant/library/spacing.py` + `apps/desktop/src/screens/document-page/LetterSpacing.svelte` +
`apps/desktop/src/screens/settings/SpacingIgnoreList.svelte`

## U-003 — action roles: ordinary, primary, quiet, danger

**Canonical:** `ordinary` · `primary` · `quiet` · `danger` (a button's *role*; the classes are
`btn`, `btn-primary`, `btn-quiet`, `btn-danger`) · `Done` (ends a mode) · `Select all` /
`Select none` (the selection helper) · `hover text` (what a button says it will do, on hover and
on focus)
**Definition:** What kind of thing a button does, which decides its look on every screen
(ADR-063). *Ordinary* is most buttons. *Primary* is the one action a screen or a mode is for, at
most one per bar; *Done* ends a mode and is that mode's primary, at the trailing end. *Quiet*
changes only what is shown or selected. *Danger* removes something: its label names the act
(*Delete*, *Remove*), it is red, and it always asks first, in a confirm that names what goes and
how many. Every button has *hover text*: it completes "this will …", never repeats the label,
shows on keyboard focus too, and holds nothing the user must know that is not also on the screen
(ADR-063 choice 6). In the docs it is *hover text*; *tooltip* names the shared component that
shows it. A selection is emptied by *Select none*. *Clear* is never the label of anything that
removes or deselects: it stays only for emptying a text field or a filter, which change what is
shown. The ordinary role is not called *secondary*: that reads as "less important", and most
buttons are ordinary. (Not listed under Forbidden: the glossary gate reads only C- and D- entries
and would file these words under the entry above, so every *Clear* in the repo would warn.)
**Forbidden:** —
**Authoritative in:** `docs/decisions/ADR-063-a-buttons-look-says-what-it-does.md` +
`apps/desktop/src/app.css` (the classes) + `apps/desktop/src/lib/shell/selection.ts` (the selection
helper) + `apps/desktop/src/lib/shell/tooltip.ts` (the tooltip) + `apps/desktop/src/ui-rules.test.ts`
(the checks)

## U-004 — the screens, and what each is called

**Canonical:** the tabs `Chat` · `Library` · `Graph`; `document page`; on the Graph tab, `concept
panel` (a concept's side, ADR-053) and `concept index` (its sidebar rail); the views `Manage
keywords` (U-001) · `Taxonomy` · `Settings` (its page `MCP`); the frame, `top bar` · `sidebar` · `status bar` (its `model menu`) · `search window` (its switch *By meaning*, its groups *Inside chats* and *Recent searches*)
**Definition:** A *screen* is a place you go: a tab, the document page, or a view that covers what
is under it and has parts of its own. A *dialog* asks one thing and closes, and is called by its
heading (*Re-run ingestion*, *Edit metadata*). Each screen has one folder under
`apps/desktop/src/screens/`, named as the app names it, with one entry file named for the folder;
the frame is `src/shell/` (ADR-064). *Settings* is a window over the app that moves and resizes,
with eight *pages* in its rail (`lib/settings/sections.ts`). A dialog lives with the screen whose thing it acts on,
whichever screen has the door, so a file is found by the name on the screen.
**Forbidden:** `concept view` (the concept panel; ROADMAP 111's name for it), `AI programs` (the
*MCP* page, renamed 2026-12-22), `browser` / `Library
browser` (the document page), `Sources panel` (the Manage files list), `drawer` / `tab` (Settings
and its pages; a tab is `Chat`, `Library` or `Graph`)
**Authoritative in:** `docs/decisions/ADR-064-the-frontends-folders-follow-the-screens.md` +
`docs/architecture.md` § `apps/desktop/src/` — the screens (every screen and dialog, with its doors)
+ `apps/desktop/src/layout.test.ts` (the folder rules)

## U-005 — text addressed to an AI, and the text check

**Canonical:** `text addressed to an AI` (what is marked) · `text check` (what looks for it) ·
`Text checks` (the *Re-run…* part) · `Text addressed to an AI` (the document page's block)
**Definition:** Text written to an AI assistant rather than to a reader: a request to ignore
instructions, a note to the assistant, a fake system message or chat turn, a request for the prompt,
a demand on the answer. The *text check* reads for it with fixed patterns (`source_checks`, A2): on
each passage an answer cites, and once per document after extraction (A2b), kept as a sidecar. It
marks and changes nothing (ADR-043). A paper about AI that quotes such text is marked too, so a mark
asks the reader to look; it is not a verdict on the document.
**Forbidden:** — (in the UI, not `prompt injection`, `malicious`, `hostile` or `unsafe`: those are
verdicts the check cannot make; *hostile* stays the eval family's name)
**Authoritative in:** `src/doc_assistant/checks/source_checks.py` + `src/doc_assistant/checks/document_checks.py`
+ `apps/desktop/src/screens/document-page/TextCheck.svelte` +
`tests/eval/baselines/a2_prompt_fence_2026-11-16.md`

## U-006 — chat mode, and the synthesis mode it is not

**Canonical:** `chat mode` (`Research assistant`, `Critical reading`, or a person's own) ·
`synthesis mode` (`ai` or `human`, the separate switch whose `human` value is *evidence only*)
**Definition:** A *chat mode* is a name and the persona-and-task text that replaces the answer
prompt's first line (A7). The rest of the prompt is the same in every mode. A conversation keeps
one, set with `/mode`, and each answer records it, with *evaluated* for a built-in mode and
*not evaluated* for a person's own. The *synthesis mode* decides whether an answer is written at
all: `human` returns the evidence only and calls no model, so no chat mode takes part.
**Forbidden:** — (not `skill`: a skill would run steps, and ADR-066 parks it; not `mode` alone where
the two could be confused)
**Authoritative in:** `src/doc_assistant/answer/chat_modes.py` + `docs/specs/chat-modes.md` +
`src/doc_assistant/config.py::SYNTHESIS_MODE`

## U-007 — a chat's setup, and the controls that choose it

**Canonical:** `setup` (a chat's chat mode and its folders, fixed for the chat) · `start screen`
(what *New chat* opens: the mode chips, `Search in`, the sample questions, `Make this my
default`) · `Search in` (the button that opens the folder list; `All documents` set apart, then
one tickbox per folder) · `New chat defaults` (the window the ⚙ beside *New chat* opens, and its
heading) · `chat line` (the line at the top of a chat naming its mode and folders, with
`Continue in a new chat…`) · `Continue in a new chat` (the dialog, and its button) · `Carry this
chat's exchanges` (its tickbox) · `carried exchanges` (what a new chat starts its memory with,
shown folded at its top) · `Continue this chat` (a reopened chat continued, carrying its own
exchanges) · in the rail's sort menu, `Group` (`No groups` · `By mode` · `By folder`) and `Only
chats that cited`
**Definition:** A chat's *setup* is chosen on the *start screen* and stored by its first turn
(A8a, `docs/specs/chat-interface-pass.md`); later turns keep it, and the *chat line* always names
it. Changing it means *Continue in a new chat*, which leaves the old chat as it was. A one-off
`/folder <name>: <question>` scopes its own turn only and leaves the setup alone.
**Forbidden:** `scope picker` · `folder picker` (the composer's select, removed in A8a) · `New
chat settings` (the defaults window is not Settings). In prose: an open chat never changes mode
(G2), so no control offers to change it in place.
**Authoritative in:** `src/doc_assistant/services/chat_setup.py` + `docs/specs/chat-interface-pass.md` +
`apps/desktop/src/screens/chat/StartScreen.svelte` + `apps/desktop/src/screens/chat/StartOptions.svelte` + `apps/desktop/src/screens/chat/ChatLine.svelte`

## U-008 — what a turn shows besides its answer

**Canonical:** `cited claim` (a sentence that cites a passage that ranked well: plain, lilac under
the pointer and while its passage is open; click opens that passage) · `weak claim` (amber: it cites a passage that ranked low for the
question) · `How this answer was made` (the fold under an answer) · `What the answer carried`
(its card: earlier messages, carried exchanges, passages, the window, the mode) · `What it looked
up` (a records answer's card: the lookup, its arguments, its rows) · `Stop` (the button that ends an
answer being written) · `stopped answer` (the part written by then, kept and not checked)
· `queued question` (sent while an answer is written; it goes by itself when that one ends) · `Resend`
(ask the last question again) · `Edit question` (put it back in the question box)
**Definition:** A claim's colour says only what its retrieval marker measures (A8b, G4): whether
the sentence cites a passage and how that passage ranked. It never says the sentence is true or
that a reviewer checked it, and an uncited sentence stays plain. *How this answer was made* holds
the provenance card, the usage line and *What the answer carried*, all read from the record.
**Forbidden:** `Provenance & usage` (the fold's label until A8b) · `verified claim`, `supported
claim` (no check the app runs says so)
**Authoritative in:** `apps/desktop/src/lib/chat/claims.ts` + `apps/desktop/src/lib/chat/turnDetails.ts`
+ `src/doc_assistant/services/turn_details.py` + `docs/specs/chat-interface-pass.md`

## U-009 — the extraction record, and what indexing found

**Canonical:** `extraction record` (what one run found in one document) · `What indexing found`
(the document page's block) · `not looked for yet` (a document no recorded run read for a part)
**Definition:** One sidecar row per document per run, index or *Re-run…*: a state per pass
(references, figures, tables), the counts, and the parser's own reasons. A warning is one predicate
over the newest record, read alike by the document page, the indexing window's finished row and the
Library summary. *Not looked for yet* is not *none found*: it marks a document indexed before
indexing read these parts; the Library offers to read them all again. The page's first block, what the document is, is *About*,
not *Metadata*: that word is the *Re-run…* part and the editor's.
**Forbidden:** `ingestion report` (the record is not a report; `extraction_report` is the
read-only diagnostic runner of session 2) · `none` for a part never looked for
**Authoritative in:** `src/doc_assistant/ingest/record.py` + `docs/specs/ingestion-record.md`

## U-012 — engine, repair, and what is set aside

**Canonical:** `engine` (the program behind the window that reads the library) · `Repair` (the block
in Settings › *Storage* for a library that does not open, and its four actions: *Rebuild the search
index*, *Rebuild the library from its documents*, *Start a new library*, *Reset settings*) ·
`set aside` (what a repair does to a damaged part: it is renamed, never deleted)
**Definition:** *The engine* alone always means this app's own program, as in *starting the engine…*
and *The engine stopped*. What writes the answers is the *model* or, before one is chosen, the
*provider*; a sentence that needs both says *answer engine* for the second. A library that is *not
open* has one of three reasons on screen: the engine is still opening it, the engine could not open
it (*Repair* is offered), or no engine answers (*What can I do?* in the status bar).
**Forbidden:** `backend`, `sidecar` and `safe mode` on a screen · `delete`, `remove` or `erase` for
what a repair does · `restart the app` as advice: the window starts the engine again itself
**Authoritative in:** `src/doc_assistant/services/library_repair.py` +
`apps/desktop/src/lib/shell/engine.ts`

## U-014 — needs a look, and papers read by an older version

**Canonical:** `Needs a look` (the list of papers where something may be wrong and only a person can
say; its row in the sidebar, the Summary's first tile) · `It's fine` (the reader's answer to one
finding) · `Read them again` (the re-run of every paper an older version of the app read) · `Mark it again…` (when a marked reference
list is not at its place any more, U-015)
**Definition:** A *finding* on the list says what is wrong, what it changes in an answer, and has one
button that settles it. *It's fine* is kept with the finding: it comes back only when what was found
changes. A paper an older version read has nothing wrong with it, so it is never on the list; the
Library offers once, for all of them, to read them again.
**Forbidden:** `Need attention` (the tile's old name; it added up files and documents) · `Not done
yet` · `outdated` or `out of date` for a paper an older version read
**Authoritative in:** `src/doc_assistant/library/needs_a_look.py` +
`apps/desktop/src/lib/library/needsALook.ts`

## U-015 — a marked reference list

**Canonical:** `Mark the list…` (show the app the first and the last entry of a reference list) · `Mark it
again…` · `Use this list` · `Use the app's own list` (the way back)
**Definition:** A *mark* is the place a person pressed, never the entries: the app reads the list
there, on the page, now and at every re-run. A mark that no longer fits its page is *lost*: it is said,
and not used.
**Forbidden:** `span`, `selection` or `zone` for a marked place on screen · `override` for a marked list
**Authoritative in:** `docs/decisions/ADR-077-the-reader-marks-the-reference-list.md` +
`src/doc_assistant/library/reference_marks.py`

## U-016 — Metadata, and Metadata to check

**Canonical:** `Metadata` (the block on a document's page: title when it is to check, authors, year, DOI, kind) ·
`Metadata to check` (the Library's list) · `Edit metadata…` · `It's fine`
**Definition:** A field is *to check* when it is missing, or when what is stored does not read like what
the field holds. It is a question, not a verdict: the app changes nothing, and never asks about a value a
person wrote. *Needs a look* is the other list: what can make an answer wrong.
**Forbidden:** `Details` for the metadata · `invalid` or `wrong` for a field to check
**Authoritative in:** `src/doc_assistant/library/needs_a_look.py` (`metadata_checks`) +
`src/doc_assistant/library/metadata_doubts.py`

## U-017 — Keywords, yours and found by the app

**Canonical:** `Keywords` (the block on a document's page) · `Yours` · `Found by the app` · `Edit keywords…` ·
`Add keyword…` (the select bar) · `Removed` · `Put back`
**Definition:** *Yours* are the words a person put on a document: never changed by the app, and one spelling
in the whole library. *Found by the app* are the mined ones (C-002) less those the person removed. A
removal is for one document. Pressing a word filters the Library by it.
**Forbidden:** `tag` or `label` on screen · `Found at indexing` (indexing finds none, ROADMAP 109)
**Authoritative in:** `docs/decisions/ADR-078-a-readers-keywords-are-kept-apart.md` +
`src/doc_assistant/library/keyword_edits.py`

## U-018 — Kind, what a document is

**Canonical:** `Kind` (the field in *Edit metadata…* and the line on the page) · its values `Paper` · `Book` ·
`Thesis` · `Report` · `Other` · `Not set`
**Definition:** What a document is, as a person set it, else as Zotero says it. With neither it is *Not set*, and the
book's sign on a long document is a sign with its reason, never a kind (ADR-079).
**Forbidden:** `type` for this: a document's type is its file's, PDF or EPUB.
**Authoritative in:** `src/doc_assistant/library/kinds.py` + `apps/desktop/src/lib/library/library.ts` (`KIND_NAMES`)

## U-011 — healthy, marginal, broken, and the re-run report

**Canonical:** `healthy` · `marginal` · `broken` (the automatic check's three words) · `flagged`
(marginal or broken) · `Re-run report` (what each part of a document's last re-run did)
**Definition:** The three words come from amounts alone: text per page, passage length, whether
pages and headings were found. None of them says the text is right, and every screen that uses one
says so or leads to where it is said. A document a person has looked at has no word yet. The
*Re-run report* is one per document, the last, opened with *Report…* from the document page or
from the re-run's row on the indexing screen; the extraction record (U-009) is what was found, the
report is what the re-run did.
**Forbidden:** `verified`, `checked` or `correct` for *healthy*
**Authoritative in:** `src/doc_assistant/ingest/health.py` +
`src/doc_assistant/library/rerun_reports.py`

## U-010 — passage, and the block and chunk it is not

**Canonical:** `passage` (a stretch of a document's text as a person reads it and an answer cites
it) · `block` and `chunk` (the units the search index stores: a block of text and the smaller
chunks cut from it)
**Definition:** A document's passage count is recorded when it is indexed and belongs to the
document: the indexing window, the Library summary and an answer from the library's records give
it, and their totals add up across documents. The chunk count is the size of the search index in
use, which stores more entries than there are passages: Settings' *Storage* and *About Provenote*
give it. The status bar gives neither: it counts documents. The two numbers differ for the same library and neither is wrong. A sentence for a person
about how much text a document or the library holds says *passages*; *chunks* is for the index
and for the document page's *Chunks* block, which lists what was stored.
**Also:** the model that finds passages is the *search model* on every screen (`embedding model` in
code and docs), apart from the model that answers.
**Forbidden:** none as a bare word: both words are in use. What is ruled out is the chunk word
for a document's or the library's passage count (KI-111), and one count shown under both words
on one screen.
**Authoritative in:** `src/doc_assistant/ingest/run.py` (`DocumentResult.passages`) +
`src/doc_assistant/answer/pipeline.py` (`chunk_count`). In code the stored column keeps its name,
`Document.chunk_count`.

## U-013 — In your library?, and what it answers

**Canonical:** `In your library?` (the search window's row) · its answers `Yes` · `Not sure` · `It
does not seem so` · in code and for MCP `found` · `little` · `not_found`
**Definition:** Whether the library covers what was asked, worked out by rule from one search and the
keyword index, with the nearest documents and passages. `little` means the check *cannot tell*, not
that there is little: no screen shows that word for it. The line above an answer, *Your library has
little on this.*, is shown for `not_found` alone. An absence is never stated as certain.
**Forbidden:** none as a bare word; ruled out is a flat *not in your library*.
**Authoritative in:** `src/doc_assistant/read_surface/in_library.py` +
`apps/desktop/src/lib/shell/inLibrary.ts` + `apps/desktop/src/lib/chat/nearest.ts`

## U-019 — Mentions

**Canonical:** `Mentions` (the view, opened by *Mentions…* on the concept panel) · a *mention* (one
place in a document's text) · in code `counts` · `proposes` · `apart`
**Definition:** Every place the library mentions one concept, by document, each with how it was
found. A mention *counts* when it is a form of the concept, its plural or possessive, a form the
extraction broke, or a short form that paper spells out as the concept. A *possible* mention is shown
and not counted, and so is a title in a reference list. A place read as something else is *set apart*
with its reason.
**Forbidden:** `occurrences` and `hits` for a mention; `presence` on a screen (the graph's count of
documents, made of the mentions that count)
**Authoritative in:** `src/doc_assistant/knowledge/mentions.py` +
`apps/desktop/src/lib/graph/mentions.ts`

## U-020 — Suggested concepts

**Canonical:** `Suggested concepts` (the first part of *Manage keywords*) · `Look for concepts` ·
`Take on` · `Not a concept`
**Definition:** Names the library's papers use for what they are about, found without a model and
offered with their sentences. Taking one on makes it a concept (C-001); nothing is taken on by itself.
An answer is kept when the list is made again, and can be taken back.
**Forbidden:** `candidate` on a screen (a *definition candidate* is ADR-053's); `proposal` (what
*Detect* offers for a family)
**Authoritative in:** `docs/decisions/ADR-080-concepts-are-suggested-from-the-papers-own-words.md` +
`src/doc_assistant/knowledge/concept_suggestions.py`

## D-001 — Provenote vs doc_assistant

**Canonical:** `Provenote` (product) · `doc_assistant` (code)
**Definition:** Provenote is the product/installer identity (wordmark, window title, bundle id);
`doc_assistant` is the code identity (Python package, commands, npm name, sidecar binary). The
split is intentional (ADR-012) — never "finish" the rename into code.
**Forbidden:** `provenote` (as a code identifier)
**Authoritative in:** `docs/decisions/ADR-012-provenote-installer-identity.md`
