<!-- status: active · updated: 2027-01-01 (similar papers); 2026-12-31 (a document's kind); 2026-12-30 (a person's keywords); 2026-12-29 (a marked reference list, the metadata block and *Metadata to check*); 2026-12-25 (what needs a look, the open paper searched); 2026-12-24 (the cited passage marked on its page); 2026-12-24 (how the graph build reads a large library); 2026-12-24 (a cached text knows which file it was read from; moved files, rebuilds); 2026-12-24 (text size, zoom, the letter-spacing list under *Documents*); 2026-12-24 (`ingest.reread`, `library.missing_files`); 2026-12-24 (CI on Windows, the coverage floor); 2026-12-24 (*In your library?*, `read_surface/in_library.py`); 2026-12-24 (search inside chats and by meaning, movable dialogs); 2026-12-24 (references read again and linked after the run); 2026-12-24 (an engine that cannot open the library, and none at all, ADR-062); 2026-12-24 (the indexing line, the re-run report, the health reasons); 2026-12-24 (reference lists apart from presence, the paged review list); 2026-12-23 (*Provider & model*); 2026-12-23 (the queued questions, *Resend*); 2026-12-23 (the model menu in the frame row); 2026-12-22 (the abstract route; the document page's top, item 13); 2026-12-21 (the start screen's options line, StartOptions, interface review item 11); 2026-12-21 (the extraction passes have their own page; the stored record and the health signals as they are); 2026-12-20 (the extraction cache names a file other than a PDF by its full name, KI-116); 2026-12-19 (the backend's modules in packages, ADR-067); 2026-12-19 (the Settings window and its nine pages; opening the library); 2026-12-08 (mermaid charts: short lines and column layouts, so GitHub's renderer neither re-wraps nor shrinks them); 2026-12-07 (High-level flow: what the SQLite store holds; chunks live only in Chroma); 2026-12-07 (High-level flow: the eight formats the reader takes); 2026-12-07 (the mermaid charts redrawn against the code and restyled: the reading, table, figure and reference passes, the extraction record, row groups; tables are no longer called atomic); 2026-11-23 (A8″a: indexing and re-runs as one list); 2026-11-20 (A8b: the claim colours and the two cards); 2026-11-20 (A8a: the start screen, the chat line, two dialogs); 2026-11-20 (the background work section; A7b: ScopeChip); 2026-11-17 (A4: the MCP route and the AI programs section); 2026-11-16 (A2b: the text-check route and block); 2026-11-10 (the frame: WindowControls, the top bar as the window's title bar, ADR-065; the screens table lists each screen's parts, ADR-064 pass 2a; 2026-11-05: the screens: components move to screen folders, ADR-064; 2026-11-01: Getting started and Provider & model; the letter-spacing domain, ADR-056; 2026-10-17: the concept panel's term signals route; 2026-10-01: CI's secret scan blocks — security S-13) · class: living -->

# Architecture

## High-level flow

```
Documents (PDF/EPUB/HTML/DOCX/ODT/MD/TXT/RTF)
↓
Extractors → Markdown cache (data/cache/)
↓
Chunker (markdown-aware, parent-child)
↓
Embeddings (BGE-base) → Chroma vector store (data/chroma/)
             ↕
         SQLite library store (folders ↔ documents, figures, citations, records; no chunks)
↓
Hybrid retrieval (keyword arm = on-disk SQLite/FTS5 index `sparse_index.py`, ADR-036/038 · vector arm = Chroma; `BM25_WEIGHT` 0.4/0.6 is inert post-rerank, measured 2026-07-03) → CANDIDATE_K (default 20) candidates per retriever
↓
Cross-encoder reranker → TOP_K (default 10) parents (parent context returned)
↓
LLM (Claude or local Ollama) → streamed answer with citations
```

### Full pipeline (Mermaid)

Indexing (each document, then the passes run on what the run added), the optional
enrichment runners, the stores, and the answer path:

```mermaid
flowchart LR
    subgraph ING["Indexing · ingest/"]
        direction TB
        SRC["Source file<br/>8 formats"] --> EXT["extractors.py<br/>to markdown"]
        EXT --> RD["reading.py<br/>PDF text order<br/>ADR-068"]
        RD --> TBL["tables.py<br/>PDF tables<br/>ADR-071"]
        TBL --> CH["chunking.py<br/>parent, child<br/>ADR-072"]
        CH --> EMB["embeddings.py<br/>BGE-base, local"]
    end

    subgraph AFT["After the run"]
        direction TB
        MET["metadata_enrich.py<br/>catalogue, then<br/>fill blanks"] --> CHK["document_checks.py<br/>text aimed at AI"]
        CHK --> FR["reingest.py<br/>figures and<br/>references"]
        FR --> REC["ingest/record.py<br/>record and<br/>warnings"]
        REC --> RL["reference_links.py<br/>references that name<br/>the new papers"]
    end

    subgraph ST["Stores · data/"]
        direction TB
        CACHE[("Markdown<br/>cache")] ~~~ CHROMA[("Chroma<br/>vectors")]
        CHROMA ~~~ FTS[("Keyword index<br/>SQLite FTS5")]
        FTS ~~~ SQL[("library.db<br/>documents,<br/>records")]
    end

    subgraph QRY["Answering · chat_controller/"]
        direction TB
        Q["Question"] --> RT["query_router.py"]
        RT -->|library| LIB["Answer from<br/>records"]
        RT -->|content| RET["pipeline.py<br/>two arms<br/>20 each"]
        RET --> RR["Rerank<br/>top 10"]
        RR --> GEN["llm.py<br/>any provider"]
        GEN --> SYN["synthesis.py<br/>provenance.py"]
        SYN -.->|flagged| REV["reviewer.py"]
    end

    subgraph ENR["Optional · scripts/"]
        direction TB
        DV["doc_vectors.py<br/>similarity"] ~~~ FD["figure<br/>descriptions<br/>vision, paid"]
        FD ~~~ KN["knowledge/<br/>graph, gaps,<br/>wiki"]
    end

    ING --> AFT
    ING --> ST
    AFT --> ST
    ENR <-.-> ST
    ST --> QRY

    classDef step fill:#dbe8f7,stroke:#4a74a8,color:#10243d
    classDef store fill:#f3e6c9,stroke:#a07a2c,color:#3a2a08
    classDef model fill:#e7def5,stroke:#7656a3,color:#2a1a45
    classDef check fill:#d9eedd,stroke:#3f8550,color:#0e2c16
    classDef optional fill:#eceff2,stroke:#6e7781,color:#1f2328,stroke-dasharray:4 3
    class SRC,EXT,RD,TBL,CH,EMB,MET,FR,Q,RT,RET,RR step
    class CACHE,CHROMA,FTS,SQL store
    class GEN,FD model
    class CHK,REC,LIB,SYN,REV check
    class DV,KN optional
    style ING fill:none,stroke:#8b949e,stroke-dasharray:4 3
    style AFT fill:none,stroke:#8b949e,stroke-dasharray:4 3
    style ST fill:none,stroke:#8b949e,stroke-dasharray:4 3
    style ENR fill:none,stroke:#8b949e,stroke-dasharray:4 3
    style QRY fill:none,stroke:#8b949e,stroke-dasharray:4 3
```

## Module responsibilities

| Module | Role | Public contract |
|---|---|---|
| `doc_assistant.config` | Paths, env vars, feature flags | Read-only after init; no side effects |
| `doc_assistant.ingest.extractors` | Convert any supported format → markdown | Returns `str`; raises `ExtractionError` on failure |
| `doc_assistant.ingest` (package — pipeline: `cache` · `chunking` · `store` · `cleanup` · `reread` (a text re-run keeps the old text until the new one is stored) · `registry` (S1 `SourceFile` source registry + selection-scoped ingest) + `__init__` orchestration / `__main__` CLI; document-feature extraction: `citations` · `reference_entry` · `tables` · `tables_marker` · `figures` · `regions`) | Extract, chunk, embed, store; orphan cleanup + partial-write self-heal; source scan/select (`--files`/`--dry-run`, exclude flags); table/figure/citation extraction (sidecar) | Idempotent per content hash; per-document failures isolated; selection never bypasses the locked six-stage ingest |
| `doc_assistant.answer.pipeline` | RAG runtime: retrieve, rerank, generate | Returns `Answer` with citations; raises `PipelineError` |
| `doc_assistant.chat_controller` (package — `session` · `views` · `events` · `helpers` · `controller`; direction is strictly session/views → events/helpers → controller) | UI-agnostic turn orchestration | Yields `TurnEvent`s → `TurnResult`; no UI-framework import (PR-M0) |
| `doc_assistant.ingest.health` | Document health scoring and classification | Pure function; no I/O; returns `HealthResult` |
| `doc_assistant.library` (package — `models` · `documents` · `pins` · `folders` · `keywords` · `keyword_edits` · `kinds` · `chunks` · `citations` · `reference_links` · `reference_marks` · `averages` · `similarity` · `source_view` · `page_marks` · `missing_files` · `spacing` · `abstract`; sub-domain names match `apps/api/routers/library/`) | Document store queries (browse, filter, tag) + the Library's write paths: `DocumentMeta` overrides (ADR-013) and `delete_document` (ADR-014 — trash-first source-file recycle, then row/meta/chunks/figures/cache) | Queries + two explicit, ADR-recorded write paths; UI-framework-agnostic |
| `doc_assistant.knowledge` (package — `keywords` · `keyword_families` · `concept_skeleton` (Node A) · `concept_skeleton_enrich` (Node B) · `concept_curation` · `concept_semantics` · `concept_graph_view` · `wiki` · `gaps` · `gap_suggest` · `epistemics`) | The Phase-7 knowledge layer: mined vocabulary, curated concept skeleton, wiki notes, gap detection, chunk epistemics — all derived *from* the corpus (ADR-023) | Enrichment-Layer Pattern throughout: additive sidecars, idempotent `scripts/` runners, never writes the chunk store; the answer path reads it but never depends on it |
| `doc_assistant.answer.prompts` | Prompt templates | Pure string interpolation; no I/O |
| `doc_assistant.providers.tracking` | Token usage tracking and cost estimation | Append-only; never raises |
| `apps/cli.py` | Terminal renderer | Renders `TurnResult`; no business logic |
| `apps/api/` | Desktop HTTP renderer (PR-M2) | FastAPI over `127.0.0.1`; `TurnEvent` → SSE, requests → controller calls; no business logic |
| `apps/desktop/` | Tauri desktop frontend (PR-M3) | Svelte 5 + Vite UI in a Tauri 2 shell; renders the API's `TurnResult`; no business logic |
| `scripts/` | One-off maintenance scripts | Not part of the importable package |

This table is non-exhaustive — it covers the core ingest/runtime modules. The research-integrity layer (`query_router`, `synthesis`, `provenance`, `reviewer`, `metadata_extractor`, `metadata_enrich` (deterministic backfill runner, L5), `doc_vectors`, `embeddings`, `bibtex`, `commands`, `llm`) is shown in the Mermaid diagram above. The document-feature extractors (`citations`, `tables`, `tables_marker`, `figures`, `regions`) live inside the `doc_assistant.ingest` package. The cross-document knowledge layer lives inside `doc_assistant.knowledge` (ADR-023, imported as `doc_assistant.knowledge.<name>`): `concept_skeleton` is a deterministic, zero-LLM enrichment sidecar over the curated `Concept`/`ConceptAlias` vocabulary + `Citation`/`DocSimilarity` (producers `scripts/seed_concepts.py` + `scripts/build_concept_skeleton.py`), `concept_skeleton_enrich` is the confined Node-B LLM pass, and `epistemics`/`wiki`/`gaps` read the skeleton directly. The superseded open-vocabulary `concept_graph.py` was **deleted 2026-07-07** (G1, KI-7 resolved).

**Boundary rule:** `apps/` contains no business logic. All logic lives in `src/doc_assistant/`. The UI layer calls the library layer; never the reverse.

## Concept map
<!-- organizing principle: by domain concept. Drafted 2026-11-10 from the import graph of
     `src/doc_assistant/` (one row per group of its then 44 top-level modules) for cpc's rule 19.
     The owned paths follow ADR-067's packages since 2026-12-19; the groups are still by concept,
     so a package can be split between two rows.
     May-import records what each group imports TODAY, not a target: several edges run upward
     (storage imports ingest through `app_settings`; Retrieval and Knowledge import each other
     through `sparse_index`). The Renderers row is from the boundary rule above, not measured.
     Not linted: cpc-dod-lint is not wired in this project. Correct the grouping before wiring it. -->
| Concept | Responsibility | Owned paths | May-import |
|---------|----------------|-------------|------------|
| Configuration and storage | settings, paths, credentials, the SQLite store and logging | `src/doc_assistant/config.py`, `src/doc_assistant/app_settings.py`, `src/doc_assistant/providers/credentials.py`, `src/doc_assistant/db/`, `src/doc_assistant/logging_config.py`, `src/doc_assistant/ingest/fsutil.py`, `src/doc_assistant/checks/stored_paths.py`, `src/doc_assistant/services/library_home.py`, `src/doc_assistant/services/update_check.py`, `src/doc_assistant/services/readiness.py` | Model access, Extraction and ingest |
| Model access | the LLM and embedding providers, prompt templates and usage tracking | `src/doc_assistant/providers/llm.py`, `src/doc_assistant/providers/providers.py`, `src/doc_assistant/providers/compatible.py`, `src/doc_assistant/providers/compatible_chat.py`, `src/doc_assistant/providers/embeddings.py`, `src/doc_assistant/answer/prompts.py`, `src/doc_assistant/providers/tracking.py` | — |
| Extraction and ingest | any supported format to markdown, then chunks, vectors and the source registry | `src/doc_assistant/ingest/extractors.py`, `src/doc_assistant/adapters/`, `src/doc_assistant/ingest/`, `src/doc_assistant/library/reingest.py`, `src/doc_assistant/ingest/sources_manifest.py`, `src/doc_assistant/ingest/metadata_extractor.py`, `src/doc_assistant/ingest/self_statements.py`, `src/doc_assistant/ingest/metadata_enrich.py`, `src/doc_assistant/library/bibtex.py`, `src/doc_assistant/ingest/health.py`, `src/doc_assistant/library/demo_corpus.py` | Configuration and storage, Model access, Retrieval, Library, Knowledge |
| Retrieval | the RAG runtime: retrieve, rerank, generate, and the indexes it reads | `src/doc_assistant/answer/pipeline.py`, `src/doc_assistant/chroma_read.py`, `src/doc_assistant/answer/sparse_index.py`, `src/doc_assistant/ingest/doc_vectors.py`, `src/doc_assistant/services/corpus_stats.py`, `src/doc_assistant/answer/query_router.py` | Configuration and storage, Model access, Library, Knowledge |
| Library | documents, folders, pins, citations, conversations and export | `src/doc_assistant/library/`, `src/doc_assistant/services/conversations.py`, `src/doc_assistant/services/export.py` | Configuration and storage, Extraction and ingest, Knowledge |
| Knowledge | concepts, the concept graph, gaps, the wiki and synthesis | `src/doc_assistant/knowledge/`, `src/doc_assistant/integrity/synthesis.py`, `src/doc_assistant/answer/compare.py` | Configuration and storage, Model access, Retrieval, Integrity |
| Integrity | provenance per answer and the rubric reviewer | `src/doc_assistant/integrity/provenance.py`, `src/doc_assistant/integrity/reviewer.py`, `src/doc_assistant/integrity/reviewer_aggregate.py` | Configuration and storage, Model access, Knowledge |
| Chat | UI-agnostic turn orchestration and its commands | `src/doc_assistant/chat_controller/`, `src/doc_assistant/answer/commands.py` | Configuration and storage, Model access, Extraction and ingest, Retrieval, Library, Knowledge, Integrity |
| Evaluation | the eval harness | `src/doc_assistant/eval/` | Model access, Retrieval |
| Renderers | the terminal, the HTTP API and the desktop shell: no business logic | `apps/cli.py`, `apps/api/`, `apps/desktop/` | Chat, Library, Knowledge, Configuration and storage |

## Repository layout

```
src/doc_assistant/    # core library — its top holds only config, logging, settings and chroma_read (ADR-067)
  answer/             #   what a turn retrieves and sends: pipeline, keyword index, prompts, modes, commands
  chat_controller/    #   one chat turn, start to end
  integrity/          #   provenance, synthesis mode and the reviewer
  providers/          #   the models the app calls, their keys, token counts
  services/           #   chats, exports, readiness, updates, a library's faults and repairs
  checks/             #   the checks docs/security.md names
  library/            #   documents, folders, citations and what acts on them
  read_surface/       #   what another program may read (MCP); `in_library.py`: is it in the library?
  adapters/           #   what reads another program's library
  db/                 #   SQLAlchemy models + additive migrations
  ingest/             #   extract → markdown → chunk → embed → store (+ tables/figures/citations)
  knowledge/          #   corpus-derived layer: keywords, concept skeleton, wiki, gaps, epistemics
  eval/               #   the eval harness (runner, scorers, result store)
apps/                 # UIs — thin shells, no business logic (FastAPI/SSE · Tauri/Svelte · CLI)
scripts/              # idempotent enrichment/eval runners + build tooling
tests/                # unit, integration, eval harness cases + committed baselines
evals/                # benchmark results — the write-ups + how to reproduce each number
docs/                 # architecture, ADRs (docs/decisions/), specs, roadmap, the demo GIF
data/                 # runtime data (sources, caches, vector stores, SQLite) — not committed
```

### `apps/` — the domain spine

Both shells are organised on **one axis: the domain**, and the domain words are the same on
both sides of the wire. To review a feature end to end, read one row. On the desktop the domain
axis holds the logic: each domain's rune modules and tested `.ts` are `lib/<domain>/`, and its
wire client and types are `lib/core/api|types/<domain>.ts`. The components are on the other axis,
the screens (next section, ADR-064), and the last column says where a domain is shown.

| Domain | Wire model | Route | Shown in (`apps/desktop/src/`) |
|---|---|---|---|
| chat | `models/chat.py` | `routers/chat.py` | `screens/chat/` (Turn, SourcePanel, ClaimReview…) |
| compare | `models/compare.py` | `routers/chat.py` (`/api/compare`) | `screens/chat/CompareCard.svelte` |
| conversations | `models/conversations.py` | `routers/conversations.py` | `screens/chat/ChatHistory.svelte` |
| library | `models/library.py` | `routers/library/documents.py` | `screens/library/`, `screens/document-page/` |
| summary | `models/summary.py` | `routers/library/summary.py` | `screens/library/Summary.svelte` |
| what needs a look, metadata to check, older papers, find in a paper | `models/needs_a_look.py` | `routers/library/needs_a_look.py` | `screens/library/NeedsALook.svelte` · `MetadataToCheck.svelte` · `ReadAgain.svelte` · `SearchResults.svelte` |
| a marked reference list | `models/reference_list.py` | `routers/library/reference_list.py` | `screens/document-page/MarkList.svelte` · `PageEntries.svelte` |
| connections (cited by) | `models/connections.py` | `routers/library/documents.py` | `screens/document-page/Connections.svelte` |
| similar papers (ADR-080) | `models/similar.py` | `routers/library/documents.py` | `shell/SimilarPapers.svelte` · `screens/library/MakeFolder.svelte` |
| folders | `models/folders.py` | `routers/library/folders.py` | `screens/library/ManageFolders.svelte` |
| keywords | `models/keywords.py` | `routers/library/keywords.py` | `screens/manage-keywords/ManageKeywords.svelte` |
| a person's keywords | `models/keyword_edits.py` | `routers/library/keyword_edits.py` | `screens/document-page/KeywordsBlock.svelte` · `screens/library/AddKeyword.svelte` |
| spacing | `models/spacing.py` | `routers/library/spacing.py` | `screens/document-page/LetterSpacing.svelte`, `screens/settings/SpacingIgnoreList.svelte` |
| abstract | `models/abstract.py` | `routers/library/abstract.py` | `screens/document-page/DocumentHeader.svelte` |
| what *healthy* means, and why | `models/document_health.py` | `routers/library/document_health.py` | `screens/document-page/HealthCheck.svelte`, `screens/library/HealthWords.svelte` |
| text checks | `models/text_checks.py` | `routers/library/text_checks.py` | `screens/document-page/TextCheck.svelte` |
| concepts / graph | `models/concepts.py` | `routers/concepts.py` | `screens/graph/` (Graph, ConceptIndex, GapList) |
| taxonomy | `models/taxonomy.py` | `routers/taxonomy.py` | `screens/taxonomy/Taxonomy.svelte` |
| definitions | `models/definitions.py` | `routers/definitions.py` | `screens/graph/Definition.svelte` (in the concept panel) |
| settings | `models/settings.py` | `routers/settings.py` | `screens/settings/Settings.svelte` |
| mcp | `models/mcp.py` | `routers/mcp.py` (`POST /mcp` and `/api/mcp*`; the bridge is `mcp_bridge.py`) | `screens/settings/Mcp.svelte` |
| setup (first run) | `models/setup.py` | `routers/setup.py` | `screens/settings/GettingStarted.svelte` · `ProviderSetup.svelte` |
| sources (ingestion) | `models/sources.py` | `routers/sources.py` | `screens/settings/ManageFiles.svelte` (*Manage files*) |
| health | — | `routers/health.py` | `shell/StatusBar.svelte` |

Two frontend folders have no API counterpart, by design:

- `src/shell/` — the frame around every screen (top bar, sidebar, status bar), the windows it opens
  (search, keyboard shortcuts, about, indexing), and the three components every screen uses,
  `Icon.svelte`, `Dialog.svelte` (the one dialog frame: backdrop, Esc, focus; ADR-063 choice 8)
  and `ConfirmDialog.svelte`. Its state and tested logic are `lib/shell/`. The centred column is
  `lib/shell/column.ts`: what scrolls in a page reaches the window's edges (`.edge-scroll`).
  The zoom level (Ctrl +, - and 0, in the installed app only) is `lib/shell/zoom.ts`.
- `lib/core/` — the wire boundary itself, split by the same domain names: `api/<domain>.ts`
  (thin fetch clients, shared base + error unwrapper in `_base.ts`) and `types/<domain>.ts`
  (mirrors `apps/api/models/<domain>.py`), plus `theme.ts`, `textsize.ts` and `fonts.css`. Both carry an
  `index.ts` barrel, so `from '../core/api'` still resolves; prefer the domain module.

**Sizes.** Every text size is one of the seven `--text-*` tokens in `app.css`, in `rem`, so the root
size sets the whole app: 17 px, or 19 and 21 px for *Medium* and *Large* (*Settings*, *General*,
*Text size*; `data-text` on the root, set by `public/boot.js` before the first paint). Buttons take
their outline from `--control-border` and fields from `--field-border`, both at least 3:1 against
what is around them; `--border` is for cards, rows and dividers. `theme-contrast.test.ts` and
`ui-rules.test.ts` hold these, with the exceptions listed in `ui-rules.allow.ts`.

One naming trap this table exists to prevent:

- **`library` is three sub-domains.** Documents, folders and keyword families all live under
  `/api/library/*` and are split one module per sub-domain on both sides.

### `apps/desktop/src/` — the screens

A person who sees a screen or a dialog finds its code by its name (ADR-064). A **screen** is a
place you go: a tab, the document page, or a view that covers what is under it and has parts of
its own. Each has one folder under `screens/`, named as the app names it (GLOSSARY U-004), with one
entry file named for the folder, the screen's parts, and the dialogs it opens. A **dialog** asks
one thing and closes, is named for its heading, and lives with the screen whose thing it acts on,
whichever screen has the door. `App.svelte` is the shell: navigation, the readiness gate, mode
switching, global keys, and every overlay's mount.

Imports point one way, and `src/layout.test.ts` holds it: `screens/` and `shell/` hold only
components; `lib/` holds none and imports none; `shell/` and `lib/` never import `screens/`; a
screen takes only `Icon`, `Dialog` and `ConfirmDialog` from `shell/`.

| What the app shows | Its doors | File (`apps/desktop/src/`) |
|---|---|---|
| **Frame** | | `shell/` |
| Top bar, the window's title bar on Windows (ADR-065) · Sidebar (collapse, resize, the tab's rail) · Status bar, its model menu, its indexing chip | always | `Topbar.svelte`, `WindowControls.svelte` · `Sidebar.svelte` · `StatusBar.svelte`, `ModelMenu.svelte`, `IngestChip.svelte` |
| *Search chats and documents* (titles; inside chats; documents by meaning; recent searches) and its row *In your library?* | top bar, Ctrl/⌘ K | `GlobalSearch.svelte` (state: `lib/shell/searchWindow.svelte.ts`; the engine's two parts: `services/chat_search.py`, `library/by_meaning.py`), `InYourLibrary.svelte`, `Door.svelte` (`POST /api/library/in-library`, `services/library_check.py`, `lib/shell/inLibrary.ts`) |
| *Keyboard shortcuts* · *About Provenote* | app menu | `KeyboardShortcuts.svelte` · `About.svelte` |
| Indexing (a run's progress) | the status bar's chip, *View indexing* in Settings | `Indexing.svelte` |
| The library switch failed | start-up | `LibrarySwitchFailed.svelte` |
| No engine answers: why, its last lines, what can be tried | by itself · *What can I do?* in the status bar | `EngineTrouble.svelte` |
| The window could not be drawn | an error while it is built (`Root.svelte`'s boundary; `public/boot.js` before that) | `WindowFailed.svelte` |
| A confirm (delete chats, stop indexing, switch library) · icons | several · every screen | `ConfirmDialog.svelte` · `Icon.svelte` |
| The frame of every dialog (backdrop, Esc, focus, Tab kept inside; moved by its title row) | every dialog | `Dialog.svelte` (its list of open dialogs: `lib/shell/dialogs.ts`; where it may be moved: `lib/shell/windowFrame.ts`) |
| **Chat tab** | top bar | `screens/chat/` |
| the tab | *Chat* | `Chat.svelte` |
| Chat history (the sidebar rail: filter, select mode, sort with *Group* and *Only chats that cited*, a row's ⋯ menu) | sidebar, Chat | `ChatHistory.svelte` (App hands it to the sidebar frame) |
| the start screen (heading, sample questions) and its options line on the question box (mode chips, *Search in*, *Make this my default*), with the folder list; the setup card alone while setup is left | *New chat* | `StartScreen.svelte` · `StartOptions.svelte` · `FolderTicks.svelte` |
| the chat line (mode and folders, continued-from, the carried exchanges) | the top of a chat | `ChatLine.svelte` |
| *New chat defaults* · *Continue in a new chat* (both with *Answer as*) | the ⚙ beside *New chat* · *Continue in a new chat…*, `/mode <name>` | `NewChatDefaults.svelte` · `ContinueInANewChat.svelte` · `ModeChoice.svelte` |
| an answer and its parts (claims coloured in `Markdown`; *How this answer was made*; *What the answer carried*; *What it looked up*) | | `Turn`, `ReadonlyTurn`, `ScopeChip`, `Markdown`, `Provenance`, `CarriedCard`, `RecordsCard`, `ClaimReview`, `SourceEvaluation` |
| the questions queued while an answer is written, above the question box; *Resend* and *Edit question* under the last answer | *Enter* during an answer | `QueuedQuestions.svelte` · `TurnActions.svelte` |
| the trial settings in force, above the question box · the comparison with the defaults | a changed value in *Settings › Retrieval* · *Compare with defaults* | `TrialSettings.svelte` · `CompareCard.svelte` |
| a citation's source: a column beside the answer from 1,100 px, a side panel below (ADR-063, amended 2026-12-20); its passage as formatted text | an answer's [n] | `SourcePanel`, `SourceCard`, `Passage`, `ChunkContextView` |
| **Library tab** | top bar | `screens/library/` |
| the tab, the empty Library · the header bar and the select bar · the grid or list · the keyword filter strip · the library summary | *Library* · *Select* · · · the layout toggle's *Summary* | `Library.svelte` · `HeaderBar.svelte` · `DocumentGrid.svelte` · `FilterStrip.svelte` · `Summary.svelte` |
| Library navigation (the sidebar rail; its folders unfold to their documents, `folderTree.ts`, `FolderPapers.svelte`) | sidebar, Library | inside `shell/Sidebar.svelte`: its styles are the frame's tree rows and filter (ADR-064 choice 6) |
| *Similar papers* · *Make a folder* | the Library's sidebar, with a paper open · its *Folder…* | `shell/SimilarPapers.svelte` · `MakeFolder.svelte` |
| what the search box finds with a paper open · *Needs a look* · the offer to read older papers again | the sidebar's box, *Ctrl+F* · the sidebar's row, the Summary's first tile · above the documents, the Summary | `SearchResults.svelte` · `NeedsALook.svelte` · `ReadAgain.svelte` |
| *Metadata to check* | the filter strip, over the library or a folder | `MetadataToCheck.svelte` |
| *Filter by keyword* | the filter strip | `FilterByKeyword.svelte` |
| *Add a keyword* | *Add keyword…* in the select bar | `AddKeyword.svelte` · `KeywordInput.svelte` (also on the document page) |
| *Manage folders* | the rail's *Manage…*, a tile's *Add to folder*, the select bar's *Add to folder…* | `ManageFolders.svelte` |
| *Edit metadata* · *Delete this document?* | a tile's ⋯ menu; *Edit metadata…* also on the document page | `EditMetadata.svelte` · `DeleteDocument.svelte` |
| *Add documents*, first step · its review sheet | app menu, the empty Library, a drop · the staged-files bar's *Review* | `AddDocumentsChooser.svelte` · `AddDocumentsReview.svelte` |
| **Document page** | a document in the Library, Search, a graph concept | `screens/document-page/` |
| the page · its index (*About* … *References*, *Source*) · its header, with *Re-run…* · the metadata, with *Edit metadata…* · the keywords, with *Edit keywords…* · the indexing line (*Report…*) · the first page beside it · the Chunks block | | `DocumentPage.svelte` · `PageIndex.svelte` · `DocumentHeader.svelte` · `MetadataBlock.svelte` · `KeywordsBlock.svelte` · `IndexingLine.svelte` · `FirstPage.svelte` · `Chunks.svelte` |
| the box for what needs a look · *What indexing found* | the page, when a person has to look · the page's index | `LookHere.svelte` · `WhatIndexingFound.svelte` (with `HealthCheck.svelte`) |
| Connections · Figures · References | the page's index | `Connections.svelte` · `Figures.svelte` · `References.svelte` |
| the figure viewer · the source viewer | a figure · *Source* | `FigureViewer.svelte` · `SourceViewer.svelte` (the cited passage on the page: `PageMarks.svelte`) |
| *Letter-spacing on this document* · *Edit spacing* | the page · a run's *Edit spacing* | `LetterSpacing.svelte` · `EditSpacing.svelte` |
| *Text addressed to an AI* (A2b) | the page, for a marked document | `TextCheck.svelte` |
| *Re-run ingestion* | *Re-run…*, *Re-run text now…* (page and Settings), the Library's select bar | `RerunIngestion.svelte` |
| *Re-run report* | *Report…* on the page's indexing line, and on a re-run's row of the indexing screen | `RerunReport.svelte` |
| **Graph tab** | top bar | `screens/graph/` |
| the tab, its empty states, the graph bar · the concept panel | *Graph* · a concept | `Graph.svelte` · `ConceptPanel.svelte` |
| *Definition* · the concept index (the sidebar rail) · the gap list | the concept panel · sidebar, Graph · the rail's *Gaps* | `Definition.svelte` · `ConceptIndex.svelte` · `GapList.svelte` |
| ***Manage keywords*** | *Manage keywords…* in *Filter by keyword*; on the Graph tab, *Manage keywords…* (the graph bar and the empty state) and a concept's *Edit…* | `screens/manage-keywords/ManageKeywords.svelte` |
| *Detect proposals* · *New family* · *Concepts* · *Terms* · one family's row | | `DetectProposals.svelte` · `NewFamily.svelte` · `Concepts.svelte` · `Terms.svelte` · `FamilyRow.svelte` |
| ***Taxonomy*** | the concept index's footer, *Place* on a concept | `screens/taxonomy/Taxonomy.svelte` |
| the field forest · a field's detail and *Proposed placements* | | `FieldForest.svelte` · `FieldDetail.svelte` |
| ***Settings*** | top bar, app menu, *Finish setup…* on the Chat tab, the letter-spacing block's link; a window over the app that moves and resizes (`Dialog` with `shape="window"`, `lib/shell/windowFrame.ts`) | `screens/settings/` |
| the window, its rail and search · its pages *Getting started*, *Documents*, *Storage*, *Provider & model*, *MCP*, *Retrieval*, *General*, *Updates* (`lib/settings/sections.ts`) | the rail, or the rail's search | `Settings.svelte` · `GettingStarted.svelte`, `Documents.svelte` (its last part, *Letter spacing*, is `SpacingIgnoreList.svelte`), `Storage.svelte`, `ProviderSetup.svelte`, `Mcp.svelte`, `Retrieval.svelte`, `General.svelte`, `Updates.svelte` |
| the providers: *Answering with* (the one in use) · the list of the others · a provider's settings, opened under its row · its model's list or box | *Provider & model* | `ProviderSetup.svelte` · `AnsweringWith.svelte` · `ProviderList.svelte` · `ProviderForm.svelte` · `ModelChoice.svelte`; state and requests in `lib/settings/providers.svelte.ts` |
| *Manage files* | *Documents* | `ManageFiles.svelte` |
| *Repair* and its question | *Storage*; *Repair* in the status bar | `Repair.svelte` |
| *Re-index this folder?* · *Open this library?* | *Re-index*, in *Documents* · *Open another library…*, in *Storage* | `ReindexFolder.svelte` · `OpenLibrary.svelte` |

## Background work

The engine is one process serving one person. Work that outlasts a request runs on plain daemon
threads inside it, with no task queue, no worker process and no scheduler. This is a desktop
design: a server with several clients would need a queue and `anyio.to_thread`
(`apps/api/CLAUDE.md`).

| Work | How it runs | How the app follows it | What it refuses |
|---|---|---|---|
| Opening the library | The port opens on a small app (`apps/api/start.py`: health, provider setup, updates, libraries), and one `open-library` thread loads the search stack, migrates the database and opens the index; then every request goes to `apps.api.main` (ADR-062, choice 8). Both apps wear the same guards (`apps/api/guards.py`) | `GET /api/health`: a 503 whose body says `starting` with its stage, or `repair` with the reason; a 200 only when questions can be answered | every library route, with a 503 that says why |
| A chat turn | `POST /api/chat`: `handle_message` is a blocking generator, so `routers/chat._event_stream` runs it on a thread per turn and passes its events to the SSE stream through an `asyncio.Queue`. `POST /api/chat/stop` sets the turn's `StopSignal`, which cancels the model's stream (`answer/stopping.py`, one event loop on its own thread) | the stream itself (`token`, `step`, `result`, `error`, `done`) | nothing: turns can overlap each other and any job |
| Getting the search ready | `POST /api/chat/prepare`, sent when a question is begun: `ChatController.prepare_search` loads the reranker on the `prepare-search` thread and answers at once | not followed: a question sent before the load ends waits for it | a second load, and any load for an empty library (`loading: false`) |
| Indexing and re-runs: one list (A8″) | `POST /api/ingest` (a selection, an add's files or the library folder) and `POST /api/library/documents/reingest` (one row per document) put items at the end of the engine's one list and answer `202`; one `ingest` thread runs it in order (`ingest/queue.py`): consecutive files as one batch through `ingest.main`, the folder as its files once it starts, a re-run one document at a time | `GET /api/ingest/status` and `/api/ingest/files`, polled by `lib/core/ingest.svelte.ts`; a finished re-run's row carries its report. `GET /api/library/documents/{id}/rerun` says where one document's re-run stands and what its last one did, from the `rerun_reports` table, so the report outlives the list and the engine; pause and stop act on the whole list between documents (`ingest/run.py`); `DELETE /api/ingest/items/{id}` removes a waiting item | nothing because something else runs; an *Undo all* of files already being read (`409`) |
| The concept-graph rebuild | `POST /api/concepts/graph/rebuild` answers `202` and starts the `graph-rebuild` thread | `GET /api/concepts/graph/rebuild/status`, polled by `lib/graph/graph.svelte.ts` | a second rebuild (`409`) |
| The provider checks | `readiness._all_readiness` probes every local engine at once on a thread pool, under one time budget; a probe that misses it reads as not running and finishes on its own | the readiness route's answer | — |
| The parent watch | `apps/api/parent_watch.watch_parent` waits on the app's process and stops the engine when it ends (KI-71) | — | — |

**The job shape.** Each job is `202` then poll. Its status lives in a dataclass in
`apps/api/services.py` on `app.state`, behind one lock per job that the worker and every reader
take. The worker catches any failure and leaves `state = "error"` with a message, so a job never
dies out of sight. When the indexing list is empty, the controller is rebuilt *before* the status
says `done`, so a client that reads `done` then sees the new corpus; that, and forgetting what the
re-runs replaced, happens once per list, not per item. A chat turn reads the controller
when its request starts, so a turn already running finishes on the old one.

**What is not guarded.** Each job refuses a second copy of itself, and a re-run refuses to start
during indexing; nothing else is checked. Indexing does not check for a running re-run, and the
graph rebuild checks neither, so the rebuild can read a library that is changing under it. Job
status is held in memory: a restart forgets a job, and none resumes. The threads are daemon
threads, so closing the engine stops a job where it is. (`/mcp` also answers `202`, but that is
the empty reply to a JSON-RPC notification, not a job.)

## When the library or the engine cannot open

Two layers answer (ADR-062), so Settings opens in every state and *Check for updates* works in each.

**The engine answers, the library is closed.** `services/library_fault.py` sorts a failed open into
one of five kinds, and `GET /api/health` answers `repair` with the `fault` and one sentence:

| Fault | Found how | Repairs offered |
|---|---|---|
| `missing` | the shell said the library must exist (`DOC_LIBRARY_MUST_EXIST`) and there is no `library.db` | none: nothing is created |
| `in_use` | SQLite's busy and locked codes | none: close the other program |
| `unreadable` | permission and disk errors | none |
| `damaged` | SQLite's not-a-database and corrupt codes, or `quick_check` | rebuild the library · start a new one |
| `index_damaged` | the vector stores fail in a child process of their own (`services/index_probe.py`) | rebuild the search index |
| not sorted | anything else | none: the error is shown as it is |

*Reset settings* is offered whatever the fault. `services/library_repair.py` runs one repair at
start, asked for by `DOC_REPAIR`, before anything opens the library. It checks the damage again, it
refuses a library in use, and it only renames: into `repair/<date-time>/` inside the library, or the
whole folder beside itself. A rename that fails half way is undone. `where-these-were.txt` in each
folder says where each part was. A rebuilt index queues its documents by itself; until they are
read, Storage counts the documents that are not searchable and offers to index them. That needs no
memory of the repair, so an app closed half way loses nothing.

`DOC_SAFE_START` starts the engine without opening the library: it checks the files and reports.

**No engine answers.** The shell (`apps/desktop/src-tauri/src/`) knows why, and tells the window in
the `engine-state` event and the `engine_state` command: `engine.rs` starts the engine, watches it
and, when it dies while opening the library, starts it once more with `DOC_SAFE_START`; `port.rs`
names the program that holds port 8001; `library.rs` checks that the remembered folder is there
before anything is started; `engine_log.rs` keeps `engine.log` and `engine.previous.log` in the
app's log folder, 5 MB each at most; `updates.rs` makes the update check, by the rules of
`services/update_check.py` (one table of version pairs tests both). The shell never reads or
changes what a library holds.

## Two-tier caching

What each pass does between the file and these caches, with its constants and known limits, is in
[`extraction-passes.md`](extraction-passes.md).

1. **Extraction cache** (`data/cache/*.md`): mirrors `data/sources/` structure. A PDF's entry is
   `<stem>.md`, any other file's `<name>.md` (`paper.html.md`), so two files with one stem never
   share an entry (KI-116). Beside it, `<entry>.source.json` holds the size, date and SHA-256 of the file
   that was read. Invalidated when the file's size or date differs from them (either way: a
   replacement may be older), unless its bytes are the same, and by the extractor's fingerprint.
   Skips re-extraction on unchanged files.
2. **Embedding cache** (Chroma `doc_hash` metadata): invalidated by content hash.
   Skips re-embedding when content is unchanged.

Both tiers are independent: changing the chunking strategy invalidates embeddings but not extraction. Rebuild with `python -m doc_assistant.ingest --rebuild`.

Hashing is content-only (SHA-256 of extracted markdown, truncated to 16 hex chars). Documents survive path changes and re-extractions without creating orphan rows: `ingest/moved.py` gives a file that moved its old row, matched by the
recorded bytes, then by the text, never by name. A rebuild (`ingest/rebuild.py`) sets both stores
aside in one step or refuses. Migration from the old path+content scheme: `scripts/archive/migrate_to_content_hash.py`.

## Chunking & retrieval units

The retriever's unit of work is not "the document" — it's a **chunk**. How documents
are split into chunks, and what gets embedded vs. what reaches the LLM, is the
parent–child scheme below. This is the default mode (`USE_PARENT_CHILD=true`); a
flat single-store mode (`baseline`) exists as a fallback.

**Two grain sizes, one link.** A document is split twice:

- **Parents** — 2000 chars, 200 overlap, split on `## `/`### `/paragraph
  boundaries (`PARENT_CHUNK_SIZE`/`_OVERLAP`). A parent is a coherent passage —
  the unit of *context* sent to the LLM.
- **Children** — 400 chars, 50 overlap (`CHILD_CHUNK_SIZE`/`_OVERLAP`). A child is
  a narrow span — the unit of *retrieval* that gets embedded and matched.

The link between them is **not a relational foreign key**. There is no `chunks`
table in SQLite; chunks live only as Chroma vectors, and the parent–child
relationship is carried in each child's Chroma **metadata**: `parent_text`,
`parent_index`, `child_index`. A child retrieves; the pipeline then unpacks that
child's `parent_text` and sends the *parent* to the model. Small unit for
precision, large unit for context.

```mermaid
flowchart TB
    D["Cached markdown<br/>page markers,<br/>tables"]

    P0["Parent<br/>prose"]
    P1["Parent<br/>table and<br/>caption"]
    P2["Parents<br/>long table,<br/>row groups"]
    P3["Parent<br/>figure and<br/>the prose<br/>citing it"]

    C0["Children<br/>prose spans"]
    C1["Children<br/>table pieces,<br/>header in front"]
    C3["One child<br/>figure text"]

    CH[("Chroma<br/>vectors")]
    LLM["Model context<br/>parent_text"]

    D -->|"2,000 / 200"| P0
    D -->|whole| P1
    D -->|by rows| P2
    D -.->|later| P3
    P0 -->|"400 / 50"| C0
    P1 --> C1
    P2 --> C1
    P3 --> C3
    C0 -->|embedded| CH
    C1 --> CH
    C3 --> CH
    CH -->|"a child wins"| LLM

    classDef step fill:#dbe8f7,stroke:#4a74a8,color:#10243d
    classDef store fill:#f3e6c9,stroke:#a07a2c,color:#3a2a08
    classDef model fill:#e7def5,stroke:#7656a3,color:#2a1a45
    classDef optional fill:#eceff2,stroke:#6e7781,color:#1f2328,stroke-dasharray:4 3
    class D,P0,P1,P2,C0,C1 step
    class P3,C3 optional
    class CH store
    class LLM model
```

**What a stored record looks like** (Chroma, not SQL — metadata *is* the schema):

```json
{
  "page_content": "The dense retriever embeds queries and documents…",
  "metadata": {
    "document_id": "550e8400-e29b-41d4-a716-446655440000",
    "doc_hash": "abc123", "filename": "dpr.pdf", "format": "pdf", "health": "healthy",
    "parent_text": "## Method  We use a hybrid retriever…",   // full parent → LLM context
    "parent_index": 0, "child_index": 1,
    "source_original": "…/dpr.pdf", "source_cache": "…/dpr.md",
    "parent_char_start": 5120, "parent_char_end": 7090,       // places in the cached markdown;
    "char_start": 5480, "char_end": 5870                      // left out when unconfirmed
  }
}
```

The page is not stored: it is worked out from `parent_char_start` when the passage is opened
(ADR-050). A figure's child adds `page`, `chunk_type: "figure"`, `figure_id` and `figure_context`.

**Tables and figures.** A table is spliced into the cached markdown and kept with its
caption as one parent (the caption is the retrieval "magnet"). A table longer than a
parent is cut into row groups, each repeating the caption and the header row (ADR-072),
and every child cut from a table carries the caption and header row in front of its own
text, so a piece holding one row still names its columns. A figure becomes a
`chunk_type="figure"` chunk only *after* the VLM description pass: one child,
`(caption + vlm_description)`, whose parent also carries the prose passage that cites
the figure; the PNG image itself is never embedded. See `figures-and-tables.md`.

**Document structure is scaffolded but unused.** The `DocumentPart` table
(`db/models.py`) can hold a chapter/section tree (`kind`, `title`,
`parent_part_id`), but it is not currently populated and chunks do not link to it.
This is the seam the book-oriented redesign builds on (ADR-009): the current scheme
is tuned for short, section-headed papers and degrades on long, chaptered books.

All chunk sizes and retrieval weights are **locked settings** — changed only via an
eval-harness experiment, never edited ad hoc. See `.claude/CONTEXT.md`.

## Concept & knowledge system

The Phase-7 knowledge layer has grown over many increments (ADR-006/008/015/017/018/019/023/028).
This is the canonical map of how its pieces relate; the module list is in *Module responsibilities*
above, and each design choice is in the ADR named beside it.

**One table, four hats.** Everything hangs off a single `Concept` table (`db/models.py::Concept`) —
one id-space by deliberate choice (PR-G1 fixed the KI-15 id/label confusion by making it so). The same
row is read four ways:

1. **Keyword candidate → Concept.** `Keyword` rows are per-document mined terms (`knowledge/keywords.py`,
   ADR-006 contrastive termhood) — *candidates only*, never auto-promoted. The words a person puts on a
   document are kept apart, in `tags` (`library/keyword_edits.py`, ADR-078), and never enter the graph. The user promotes one into a
   curated `Concept` (`promote_keyword`). The 2026-07-05 `--promote-all` flood (ADR-018) is why that
   boundary is load-bearing.
2. **keyword family** — a `Concept` whose `ConceptAlias` rows hold member keyword names, used to collapse
   near-duplicates (`llm`/`llms`) in the Library filter (ADR-015). Families **ignore `graph_include`** by
   design; the graph respects it. Same rows, two consumers — the boundary ADR-015 named and ADR-018 paid for.
3. **concept-skeleton node** — a `Concept` with `graph_include=true` becomes a node in the derived graph.
4. **taxonomy node** *(decided, unbuilt)* — under ADR-028 a `Concept` also carries a `kind`
   (`concept` | `domain`), letting abstract field nodes share the id-space.

> **Orientation:** [`knowledge-layer.md`](knowledge-layer.md) is the one-page map of what this whole
> layer is *for* (corroboration · coverage · navigation), how the pieces connect, and — since
> 2026-08-03 — a **trust table** marking which of its signals are sound. `contested` /
> `superseded_trend` are **not** corpus measurements (KI-33, ADR-040/ADR-041); read that table before
> citing any marker. This section stays the mechanism reference.

**Two graph layers over the same nodes.** These are distinct and must not be conflated:

| Layer | What | Store | Lifecycle | ADR |
|---|---|---|---|---|
| **Derived** (association) | co-occurrence edges + Louvain communities (Node A), optionally LLM relation/stance (Node B) | `concept_edges` + `data/skeleton/skeleton.json` | **dropped & rebuilt** every `build_concept_skeleton` run (~7 s, deterministic) | ADR-008 |
| **Curated** (classification) | the user's `is_a`/`in_field` hierarchy — a polyhierarchical SKOS DAG | `concept_hierarchy` table *(spec'd, unbuilt)* | **survives a rebuild** — lives beside `Concept`, never in `concept_edges` | ADR-019→ADR-028 |

The load-bearing rule: **curated structure must never live in `concept_edges`**, because a routine rebuild
would wipe it (the KI-17/KI-20 class of bug). Node A is zero-LLM; **Node B is a confined LLM pass that
only annotates existing edges** — it never creates a node or edge, and `build_concept_skeleton --apply`
*without* `--enrich` silently wipes its annotations (rebuild with `--apply --enrich` together).

**What presence reads.** The documents' own text: `split_reference_lists` divides the stored passages
where a reference list starts and ends (`reference_section.py`, the cut the keywords and definitions
use), and what the lists name is a count of its own on the node, never in the edges or the gaps
(ROADMAP 95, 2026-12-24).

**How it reads a large library** (KI-18, 2026-12-24). The text is held once
(`knowledge/library_text.py`) and gone over one document at a time; the vector store's rows are let go
page by page. A passage is asked only about the forms that share a word with it
(`knowledge/form_index.py`). The index names candidates and the matcher still decides each, so the
result is the one that trying every form on every passage gives; tests hold the two together. Times
and memory to 10,000 documents: [`performance.md`](performance.md) §3.

**What reads the graph.** `epistemics.py` projects skeleton node weights onto chunks (`chunk_epistemics`)
→ the answer-path markers + E2 source strip; `gaps.py` runs deterministic detectors over the skeleton
(`isolated`/`single_source`/`thin_bridge`/`under_connected`/`unsourced_claim`) → the gap list, with a
`gap_triage` override table that survives rebuilds; `wiki.py` clusters over communities. All are
**read-only over the vocabulary** — the graph UI never edits concepts, it deep-links to Manage-keywords
(ADR-017 A1). The single write surface for the curated hierarchy will be a dedicated taxonomy view (ADR-028).
**One exception, by the user's choice (ADR-053, 2026-09-21):** a concept's *definition* is read and chosen
in the graph's concept panel — `knowledge/definitions.py` keeps every candidate (a verbatim passage with
its page, the user's own words, later a model's text) and choosing is the only write to
`Concept.definition`, recorded and undoable. Beside it, read-only, *how your library uses it*
(`GET /api/concepts/{id}/usage`, 2026-09-22): a plain sentence from each of the few documents that
use the word most, found through the keyword index and never stored. And what the text says about the
name itself (`GET /api/concepts/{id}/signals`, 2026-10-17; `knowledge/term_signals.py`): a short or long
form given beside one of its forms, a name mostly cited as an author, and where a label no sentence uses
occurs — offered, never applied; a form is added in Manage keywords.

**Current build state (2026-09-10).** Node A skeleton, keyword families, gap layer, epistemics projection,
and the read-only graph/gap UI are **built and shipped**. The taxonomy layer is **built** (TX1–TX3, 2026-07):
`kind` column, curated `concept_hierarchy` + `document_field` tables, `knowledge/taxonomy.py` (write seam,
acyclic), `taxonomy_view.py` (read model), `taxonomy_propose.py` (quarantined LLM proposals, ADR-028 D8),
`apps/api/routers/taxonomy.py`, `screens/taxonomy/Taxonomy.svelte`, `scripts/seed_taxonomy.py` (ANZSRC 2020 FoR) and
`scripts/propose_taxonomy.py` — but the taxonomy is **empty of concept placements** (13 of 357 placed, 0 `is_a`;
ADR-045). Node-B stance is **withheld from the UI** (KI-33, ADR-040/041); regeneration is a local-LLM cost
decision (KI-4). The superseded open-vocabulary `concept_graph.py` was deleted 2026-07-07
(KI-7); `data/graph/graph.json` is a stale empty decoy from that era — the live artifact is
`data/skeleton/skeleton.json`.

## Document health model

Each ingested document is scored on its text per page, chunk count, chunks per page, average chunk
length and section detection rate ([the penalties](extraction-passes.md#6-health)).

- Score ≥ 75 → **healthy**
- Score ≥ 40 → **marginal** (retrievable, flagged)
- Score < 40 → **broken** (retrievable, prominently flagged)

Classification is informational, never blocking. Broken documents remain queryable.

Only the word is stored. The reasons are worked out again from the stored passages when a screen
asks (`library/document_health.py`): `GET /api/library/documents/{id}/health` for the document page,
and `GET /api/library/flagged` for the Library's *Summary*, 20 documents at most. The words on both
screens are `ingest/health.py`'s.

## Engineering standards

### Security
- No secrets in code. `.env` is gitignored. `.env.example` committed with placeholders.
- `bandit` SAST runs in CI and pre-commit. HIGH findings block merge.
- `pip-audit` runs in CI on every push and blocks on any advisory not reviewed in
  `pip-audit-ignore.toml` (`scripts/pip_audit_gate.py`, since 2026-09-30).
- `detect-secrets` baseline committed; the hook runs in pre-commit on the staged files, and CI
  scans every tracked file with `scripts/secret_scan_gate.py`, which fails on a secret the
  baseline does not record (since 2026-10-01).

### CI/CD
- GitHub Actions on every push and PR: ruff lint + format-check → mypy → pytest with coverage (fail-under 90) → bandit → pip-audit (blocking, reviewed ignores) → secret scan (blocking, recorded findings in the baseline).
- Merging on red pipeline is never allowed.
- The same tests run on Windows, where the installer ships, and the desktop shell's Rust code is compiled and tested there when it changes.
- Coverage floor: 90% (CI-enforced; `--cov-fail-under=90` in ci.yml), set 2026-12-24 when the unit and integration tests covered 94.6% of `src/`.

### Pre-commit (mandatory)
Hooks: ruff (lint + format), mypy, bandit, detect-secrets, standard file hygiene.

### Logging
Structured JSON logging in staging/production via `structlog`. Development uses pretty console output. No `print()` in `src/`. Log entries include: level, timestamp, module, event, and operation-specific context fields. Secrets and PII are never logged.

### Development log
Maintain `docs/DEVLOG.md` — append one entry per logical change (what / why / rejected / opens). See dev-log skill for format. Append only, never edit past entries.

### Error handling
Exception hierarchy rooted at `DocAssistantError`. Domain errors (ExtractionError, IngestError, PipelineError) are typed and documented. Infrastructure errors (StorageError, ExternalServiceError) propagate with context via `raise X from e`. User-facing errors are translated at the UI boundary; internal traces go to logs only.

### Testing
```
tests/
├── fixtures/             # shared fixtures (synthetic_corpus.py)
├── unit/                 # fast, no I/O, no LLM; one folder per package, plus api/ and repo/
│   └── <package>/test_<module>.py
├── integration/          # cross-module, may use temp files, mocked LLM
│   └── <package>/test_<flow>.py
└── eval/                 # RAG evaluation harness (not part of standard CI run)
    ├── cases.yaml / cases.public.yaml   # consumed by scripts/run_eval.py
    ├── TESTING.md        # what each tier and scorer measures
    └── baselines/        # recorded eval baselines
```

Unit tests run on every commit (pre-commit). Full suite (unit + integration) runs in CI — free, no API calls. Eval harness runs manually at phase checkpoints and costs money (Anthropic API for the LLM judge).

The testing strategy — what each tier and each eval scorer measures, why, and the reproducible public-corpus benchmark — is documented in [`tests/eval/TESTING.md`](../tests/eval/TESTING.md). The benchmark *results* write-ups (headline numbers, sweeps, reproduction) live in the top-level [`evals/`](../evals/README.md) folder (ADR-024); the underlying run data stays in `tests/eval/baselines/`.

Run commands:
- `uv run pytest tests/unit/ tests/integration/` — free, fast, CI default
- `uv run python -m scripts.run_eval` — manual, costs API tokens (the canonical harness; reads `tests/eval/cases.yaml`, persists to `data/eval.duckdb`)
- `uv run pytest -m api` — any future tests marked with `@pytest.mark.api`
