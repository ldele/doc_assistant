<!-- status: active · updated: 2026-12-29 (FEATURE-028); 2026-12-24 (*Letter spacing* is part of *Documents*); 2026-12-24 (the *Re-run report*); 2026-12-23 (a section for what the app does with no page); 2026-12-16 (index by page; coverage of the screens table) · class: living · tags: features -->

# Features — index by page

One file per thing a person sets out to do (template: `FEATURE-000-template.md`). **A page is
where; a feature is what for.** Each file is listed once, under its *home page*, the page its
main door is on; the coverage table below shows every other page it reaches. A file's `tags:`
still carries its roadmap area (`docs/ROADMAP.md` § Features), the second way to group them.
`docs_check` rule 24b holds this list complete (`[features] linked_from`).

The pages are the bold rows of the screens table in `docs/architecture.md` § Repository layout
(the frame and the seven folders under `apps/desktop/src/screens/`, ADR-064), named as the app
names them (GLOSSARY U-004).

## Frame (top bar, sidebar, status bar)

- [FEATURE-011 — Follow an indexing run and read what it found](FEATURE-011-follow-and-stop-indexing.md) · shipped
- [FEATURE-022 — Search chats and documents from anywhere](FEATURE-022-search-chats-and-documents.md) · shipped

## Chat tab

- [FEATURE-004 — Ask the library and get cited answers](FEATURE-004-ask-and-get-cited-answers.md) · shipped
- [FEATURE-005 — See how an answer was made, and judge its claims](FEATURE-005-check-how-an-answer-was-made.md) · shipped
- [FEATURE-006 — Choose how a chat answers and where it looks](FEATURE-006-set-a-chats-mode-and-folders.md) · shipped
- [FEATURE-007 — Find, reopen and export past chats](FEATURE-007-find-and-manage-past-chats.md) · shipped
- [FEATURE-008 — Compare an answer under other retrieval settings](FEATURE-008-compare-answers-under-other-settings.md) · shipped
- [FEATURE-009 — Ask about the library itself](FEATURE-009-ask-about-the-library-itself.md) · shipped
- [FEATURE-002 — Open a cited passage in its document](FEATURE-002-open-a-cited-source.md) · shipped

## Library tab

- [FEATURE-010 — Add documents to the library](FEATURE-010-add-documents.md) · shipped
- [FEATURE-003 — Import a Zotero library](FEATURE-003-import-a-zotero-library.md) · shipped
- [FEATURE-015 — Browse, sort into folders, correct and delete documents](FEATURE-015-sort-correct-and-delete-documents.md) · shipped
- [FEATURE-016 — See what the library holds and what is missing](FEATURE-016-see-what-the-library-lacks.md) · shipped

## Document page

- [FEATURE-017 — Read a document's page: connections, figures, references](FEATURE-017-read-a-documents-page.md) · shipped
- [FEATURE-028 — Show the app where a paper's reference list is](FEATURE-028-mark-a-reference-list.md) · building
- [FEATURE-012 — Re-run one part of a document's reading](FEATURE-012-re-run-one-part-of-a-document.md) · shipped
- [FEATURE-013 — Close letter-spaced words, and keep the ones meant to be spaced](FEATURE-013-fix-letter-spaced-words.md) · shipped
- [FEATURE-014 — Mark text in a document that is addressed to an AI](FEATURE-014-flag-text-aimed-at-an-ai.md) · shipped

## Graph tab

- [FEATURE-018 — See the concepts the library covers, and its gaps](FEATURE-018-map-concepts-and-find-gaps.md) · shipped
- [FEATURE-019 — Choose a concept's definition from the library's own sentences](FEATURE-019-choose-a-concept-definition.md) · shipped

## Manage keywords

- [FEATURE-020 — Filter by keyword and group keywords into families](FEATURE-020-filter-and-group-keywords.md) · shipped

## Taxonomy

- [FEATURE-021 — Place concepts and documents in fields of research](FEATURE-021-place-concepts-in-fields.md) · shipped

## Settings

- [FEATURE-001 — Choose the model that writes the answers](FEATURE-001-choose-the-answering-model.md) · shipped
- [FEATURE-023 — Let another AI program read the library](FEATURE-023-let-ai-programs-read-the-library.md) · shipped
- [FEATURE-024 — Hear that a new version exists](FEATURE-024-hear-of-new-versions.md) · shipped
- [FEATURE-025 — Open another library, and repair one that will not open](FEATURE-025-open-or-repair-a-library.md) · shipped
- [FEATURE-026 — Read the library's size and rebuild its keyword index](FEATURE-026-see-library-size-and-reindex.md) · shipped

## No page: what indexing reads

- [FEATURE-027 — Get a document's title, authors, year and DOI from its file](FEATURE-027-get-a-documents-metadata-from-its-file.md) · shipped

## Coverage: every region of every page

One row per row of the screens table. A region is *claimed* when a feature file's Surface
describes what a person does there. **Home** marks the page a feature is listed under; a number
without it is a feature reaching that page from its home elsewhere. A region no file claims is
either a missing feature or listed under *Left out*.

| Page | Region (screens table row) | Feature |
|---|---|---|
| Frame | top bar, sidebar, status bar and its indexing chip | 011 (home) |
| Frame | *Search chats and documents* | 022 (home) |
| Frame | *Keyboard shortcuts* · *About Provenote* | left out |
| Frame | Indexing (a run's progress) | 011 (home) |
| Frame | The library switch failed | 025 |
| Frame | confirms, icons, the dialog frame | left out |
| Chat tab | the tab | 004 (home) |
| Chat tab | Chat history | 007 (home) |
| Chat tab | the start screen and its folder list | 006 (home) |
| Chat tab | the chat line | 006 |
| Chat tab | *New chat defaults* · *Continue in a new chat* | 006 |
| Chat tab | an answer and its parts | 004, 005 (home), 009 (home: *What it looked up*) |
| Chat tab | the comparison | 008 (home) |
| Chat tab | a citation's source | 002 (home) |
| Library tab | the tab, header bar, select bar, grid or list | 015 (home), 012 (the select bar's *Re-run…*) |
| Library tab | the keyword filter strip | 020 |
| Library tab | the library summary | 016 (home), 014 (its marks) |
| Library tab | Library navigation (the sidebar rail) | 015 |
| Library tab | *Filter by keyword* | 020 |
| Library tab | *Manage folders* · *Edit metadata* · *Delete this document?* | 015 |
| Library tab | *Add documents* and its review sheet | 010 (home), 003 (home) |
| Document page | the page, its index, its header, the Chunks block | 017 (home) |
| Document page | Connections · Figures · References | 017 · 028 |
| Document page | the figure viewer · the source viewer | 017 · 002 · 028 |
| Document page | *Letter-spacing on this document* · *Edit spacing* | 013 (home) |
| Document page | *Text addressed to an AI* | 014 (home) |
| Document page | *Re-run ingestion* · *Re-run report* | 012 (home) |
| Document page | *What indexing found* (extraction record) | 011 |
| Graph tab | the tab, its empty states, the graph bar, the concept panel | 018 (home) |
| Graph tab | *Definition* | 019 (home) |
| Graph tab | the concept index · the gap list | 018 |
| Manage keywords | the whole screen and its dialogs | 020 (home) |
| Taxonomy | the field forest · a field's detail and proposals | 021 (home) |
| Settings | *Getting started* · *Provider & model* and the providers | 001 (home) |
| Settings | *Documents*: *Manage files*, *Re-index this folder?* | 011 |
| Settings | *Documents*: *Letter spacing*, the ignore list | 013 |
| Settings | *Storage*: *Open this library?* | 025 (home) |
| Settings | *Retrieval*: the weights in force · *Storage*: the library's size, *Rebuild keyword index* | 026 (home) |
| Settings | *Updates* | 024 (home) |
| Settings | *MCP* | 023 (home) |

Read on 2026-12-16 from the screens table as committed; every region is claimed or left out.

## Naming

`FEATURE-NNN-<verb>-<object>[-<qualifier>]`, the title saying the same in a sentence: the verb is
what the user does (ask, add, open, choose, re-run, filter, place), the object a `GLOSSARY.md`
noun, about six words at most, no internal words (*engine*, *runs*, *records*). Numbers are IDs:
a rename keeps the number.

## Choosing what gets a file

1. **What the app does with no page.** Work a person relies on but never opens a screen for,
   such as what indexing reads from a file, is a feature too, listed under *No page* above.
   A file says what the app does; fixes, commits and judgments stay in the DEVLOG and CHANGELOG.
2. **Pages and regions.** Walk the screens table in `docs/architecture.md`: each bold row is a
   page, each row under it a region. Add the API route groups no page reaches (none today: the
   MCP endpoint's door is *MCP* in Settings).
3. **Goals.** Group the regions by the goal a person has there; one goal is one feature, when
   *What it does* fits in two sentences around one verb. A goal may cross pages: list it under
   the page its main door is on.
4. **Size.** 3 to 8 Surface rows. More, split it; fewer, fold it into a neighbour.
5. **Coverage, twice.** Every region in the table above is claimed or left out; and every module
   a user-facing concept of the concept map owns is reached by a feature, or is internal (say so).
6. **Drawings.** A page or region with a wireframe in `docs/wireframes/` is linked from the
   feature's Links as *Drawn in*.
7. Record what is left out, and why, below.

## Left out

- The frame's parts that serve every page and no goal: confirms, icons, the dialog frame;
  *Keyboard shortcuts* and *About Provenote*, which only show.
- Reached only by a `scripts/` runner: the wiki, BibTeX export, the demo corpus, the gap and
  `is_a` proposers.
- No person uses it in the app: the eval harness, the CLI (a renderer), `query_router` (internal).
- Folded into a neighbour: OCR (ADR-039, proposed) into FEATURE-011.
