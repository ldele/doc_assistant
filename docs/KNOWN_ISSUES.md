<!-- status: active · updated: 2026-12-24 · class: living -->

# KNOWN ISSUES

Open weaknesses, recurring failures and their workarounds: what a `KI-nn` in the code, a test or a
document points to. To report a problem, open a GitHub issue.

**Shape:** open issues only, the newest at the top, each about 25 lines: what happens, the cause,
the workaround, the real fix or the ADR that holds it, and what must not be undone. An entry's dated
story goes word for word to [history 001](archive/KNOWN_ISSUES-history-001.md); the fix's story is
the DEVLOG's. When an issue closes, its entry moves word for word to a resolved archive
([001](archive/KNOWN_ISSUES-resolved-001.md), [002](archive/KNOWN_ISSUES-resolved-002.md),
[003](archive/KNOWN_ISSUES-resolved-003.md)) and one
row, the trap and the fix that must not be undone, goes to the
[resolved index](archive/KNOWN_ISSUES-INDEX.md). A heading names only what is still open: the digest
reads *fixed*, *resolved* or *closed* anywhere in it as a closed issue. Numbers are global and never
reused. Move a closed entry by hand for now: `cpc-rotate --file known-issues` writes its index rows
into this file.

**This file is public (ADR-074).** Write every entry for a reader who has only the repository: no
size, document name or subject of a private library, no personal path, no account or machine name.
"Measured on a private library" means the figures are kept locally. A measurement of the app that a
file in `tests/eval/baselines/` already publishes may be quoted, with its path. An unfixed security
hole is not described here until its fix is released.

## KI-117 — the token estimate is low on tables and digits, so a prompt can pass the model's window — OPEN (filed 2026-12-24)

**What happens.** `context.estimate_tokens` counts characters. Against the real count of `llama3.1:8b` it
is 18 to 60% high on ordinary answer prompts, which only wastes room, and 30 to 51% low on tables and
digits. Ten table passages: 6,616 estimated, 9,797 measured, window 8,192. The local server then drops
the start of the prompt and says nothing.

**Impact.** Rare: an answer written mostly from tables can lose its instructions or its first passages.
**Workaround.** A larger `OLLAMA_CONTEXT_TOKENS`.

**The real fix.** Count by kind of character. It changes which passages an answer reads, so it goes
through the eval harness first.

## KI-118 — two letters printed as one glyph named like `Q_u` keep only the first — OPEN, low (filed 2026-12-24)

**What happens.** Some fonts print two letters as one glyph and name it by joining them with `_`. MuPDF
keeps the first, so the stored text has *Qery*, *Atention*, *Te*. Of 28 public papers one is affected
(`colbert_khattab_2020.pdf`): 107 of its 9,343 words. Common pairs (*fi*, *ffi*) are read whole. Not
KI-64, which was about table cells.

**Impact.** A search for the right word misses those places. The picture of the page is right.
**Workaround.** None.

**The real fix.** Give such a glyph all of its letters when the page's text is built. It changes the PDF
fingerprint, so every library reads its PDFs again: do it with the next change that already does.

## KI-119 — a table on a page saved turned is not found — OPEN (filed 2026-12-24)

**What happens.** A landscape table on a page stored with a turn (`/Rotate 90`) is missed whole. The same
table on an upright page is found.

**Impact.** The table's words are read as running text, without rows or columns. **Workaround.** None tested.

**The real fix.** Turn the words and rules by the page's own matrix in `table_rules._read`. It changes the
PDF fingerprint too, so it belongs with KI-118.

## KI-120 — `[CLS]` and formulas between `\[` and `\]` are counted as unreadable citations — OPEN, low (filed 2026-12-24)

**What happens.** The check for citations nobody can read (`integrity/synthesis.py`) takes any bracket that
looks like one: a token's name from a paper, or a displayed formula. In 1 of 8 answers judged *unreadable or
out of range* a formula was the only cause. `[Table VI(a)]` is the same fault (KI-79).

**Impact.** A release check on citations could fail on a good answer. The answer itself is shown as written.
**Workaround.** Read the answers a failed check names.

**The real fix.** Leave out formulas and known tokens before counting. It moves RG-012's verdict, so it is
measured on the stored answers first.

## KI-113 — the concept map no longer matches the code: 19 layer breaks, 16 unowned modules, 9 import cycles — OPEN (filed 2026-12-16)

**What happens.** `docs/architecture.md`'s `## Concept map` (drafted 2026-11-10) names each module
group's paths and the groups it may import. Checked against the import graph with a local lint:
- **19 layer breaks (G004).** 17 are `apps/api` importing ingest or model-access modules directly
  (`services.py`, `routers/sources.py`, `routers/library/documents.py`, `routers/chat.py`,
  `routers/health.py`, `models/sources.py`, `routers/library/extraction_record.py`), which the
  Renderers row does not allow; plus `pipeline` → `ingest/cache` and `eval/adapters` → `synthesis`
  and `chat_controller/events`.
- **16 modules no concept owns (G006),** all newer than the map: `read_surface/` (5 files),
  `mcp_server`, `source_checks`, `document_checks`, `record_lookups`, `retrieval_scope`,
  `turn_details`, `chat_modes`, `chat_setup`, `context` and two package `__init__`s.
- **9 import cycles (G001),** among them `provenance` ↔ `synthesis`, `chat_setup` ↔
  `conversations`, `ingest/record` ↔ `library/documents` ↔ `library/summary`, `ingest/tables` ↔
  `tables_marker`, `library/chunks` ↔ `library/source_view`, `knowledge/gap_suggest` ↔ `gaps`.

**Why it matters.** Sessions find where code belongs through the map, and the feature files'
coverage step reads it. A layer break means the thin-shell rule for `apps/` (AGENTS.md) is not
what the code does.

**Not decided.** Each break is a fix in the code or a map row that should allow it; which, per
break, is the owner's call. Functions with no caller, which the same check lists (mostly FastAPI
route handlers), are not part of this issue.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-113.

## KI-104 — a document's main keywords move when other documents are added, and a third to a half are wrong — OPEN (filed 2026-12-08)

**What happens.** The main keywords stored for each document (`knowledge/keywords.py`
`tf_idf_keywords`) are a TF-IDF ranking whose IDF is computed over the whole library
(`idf = ln((N + 1)/(df + 1)) + 1`). Adding or removing any document changes `N` and the document
frequencies, so an unchanged document's keywords and their order shift after a rebuild: the same
paper read in two libraries gets two keyword lists. They are also unreliable: on 15 seeded documents,
after the junk filters, **64% [50, 77]** of a document's keywords are real terms under the agreed
rule, and **48% [37, 60]** on the owner's own labels only (`tests/eval/baselines/keyword_cleanup_2026-10-23.md`,
ROADMAP 99, session 5c). The filters did not move either figure.

**Why it matters.** Anything built on a document's keywords (the Library keyword chip, the concept
graph's co-occurrence, gap grades) inherits both faults, and a user cannot tell a keyword that
moved because the library grew from one that moved because the document changed.

**Decided (2026-12-08).** Ingestion stores facts only (text, structure, references, and a
per-paper glossary of short forms and their spelled-out forms to come). Main keywords, presence and
the graph become judgements: derived afterwards, versioned, and rebuilt on request. Main keywords
stop being an ingestion step.

**Workaround.** None in the app. Read a document's keywords as a suggestion of the moment, never as
a stored property of the document; the keywords the user chooses (ROADMAP row 106) do not have
this fault.

## KI-97 — after a records answer, a small model repeats its note in the next answer — OPEN (filed 2026-11-24)

**What happens.** In one chat, "How many documents are in folder X?" was answered from the records
(A6); the next question, `/folder X: …`, got an answer saying "the library's records indicate no
passage was read and no model was asked" and giving the library's counts, neither of which applied.
The scope line and the refusal were right. `llama3.1:8b`, 0.8.0 walkthrough, 2026-11-24.

**Cause.** A records turn joins the session's history (`docs/specs/chat-record-lookups.md`); the rewrite of
the next question carries it, and the model echoes the note's words.

**Who meets it.** Someone who mixes records questions and content questions in one chat on a small
local model.

**Measured 2026-12-24** (`tests/eval/baselines/rewrite_step_2026-12-24.md`): leaving out the answer's text
removes ids and counts but not the subject, which the question itself carries; leaving the whole turn
out would break follow-ups on it.

**Not decided.** Goes with ROADMAP 124. Leave records turns out of the history the rewrite reads, or carry only their
question; either is A6's history rule, and needs the conversation family's cases to show it.

## KI-94 — a local Ollama reached through the OpenAI-compatible adapter cuts the answer prompt and the answer cites nothing — OPEN (filed 2026-11-15)

**What happens.** The same `qwen2.5:7b` cites through the Ollama adapter and cites nothing through
the OpenAI-compatible adapter pointed at Ollama's `/v1`: coverage 0.417 against 0.000 on four smoke
cases (H4's `qwen-7b-v1` column, `docs/specs/eval-harness-chat.md`). On one question over the 28
public papers, an 18,271-character prompt reads as 5,354 tokens through `/api/chat` with the app's
`num_ctx` of 8,192, and as 2,050 through `/v1`: the start, which asks for citations, is cut, and the
call succeeds.

**Cause.** KI-66's cut through ADR-060's adapter. The Ollama adapter asks for
`OLLAMA_CONTEXT_TOKENS`; the OpenAI-compatible request carries only `model`, `messages` and `stream`
(ADR-060's choice), so Ollama keeps its default window. Fitting each turn to a known window
(2026-11-17, `docs/specs/context-handling.md`) does not reach it, since the request still sets none.

**Who meets it.** Anyone who adds their own Ollama as an OpenAI-compatible server in Settings.
`providers.prompt_cut_note` warns of a cut only when the server reports usage, and local streaming
reported none in H4's run: whether the warning shows is not checked.

**Workaround.** Choose the Ollama provider for a local Ollama, or set `OLLAMA_CONTEXT_LENGTH` in
Ollama's own environment.

**Not decided — each changes ADR-060's surface:** say so for an Ollama address, warn when a
compatible server's window is unknown (KI-66's rule), or route an Ollama address to the Ollama
adapter.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-94.

## KI-89 — the author scan stores a sentence of body text as a document's authors — OPEN (filed 2026-11-05; the guard landed in `9f5ee8c`, rows stored before it need a hand)

**What happens.** `metadata_extractor._extract_authors` takes the first line under the title that
`_looks_like_author_line` accepts, and a sentence can pass every test it applies. Public case:
`pointer_networks_vinyals_2015.pdf`, whose authors became *"Nonetheless, these methods still
require the size of the output dictionary…"*. Since `1123b3d` the index run fills blank metadata
from `extract_metadata`, so this reaches every newly indexed document.

**The guard — do not undo** (`_reads_as_prose`, `9f5ee8c`). In a name list lowercase words are
particles or connectives and come in runs of at most three (*and van der*). A candidate with a run of
four or more loses when it also has more lowercase than capitalised words, or opens like a sentence.
No word list. Tests: the KI-89 block in `tests/unit/ingest/test_metadata_extractor.py` (the prose
cases fail without it; long name lists, particles, a consortium credit and journal names pass).
Measured on a private library: no correct author list lost. Since `6dbcd39` (2026-11-27) the
read-only extraction report also flags an author line that reads as prose.

**Still open.**
- Rows stored before the guard stay wrong after a re-run: neither `reingest._rerun_metadata` nor
  `metadata_enrich` writes None over a value. **Workaround:** the metadata editor (an ADR-013
  override). Open question: should a metadata re-run clear a field the extractor no longer finds?
- Other wrong shapes that are not prose: an ACM reference line (`colbert_khattab_2020.pdf`, cut at
  its `. YYYY.` would fix it), an affiliation, a lecture header, an all-caps heading, an editor's
  line, a footnote. Short sentences: KI-115.

The case analysis and the measurement in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-89.

## KI-88 — two `library.db` files whose paths read alike share one search index — OPEN (filed 2026-11-05)

**What happens.** When the data folder's path holds a non-ASCII character, the vector stores move to
`%PROGRAMDATA%\doc_assistant\chroma\<sha1 of the path>` (KI-11, `config.chroma_base_for`). The hash
is of the path's text, and nothing checks that a store belongs to the `library.db` beside it, so two
different `library.db` files that answer to the same path open one store. Driven on a copy: an engine
started from inside a packaged (MSIX) Windows program sees a private copy of `%LOCALAPPDATA%` but
the real `%PROGRAMDATA%`; it opened an empty `library.db` beside the real library's store, showed
the real chunk count, an empty Library, and passages of documents the Library does not list.

**Why it matters.** Writes are shared too (read from the code, not driven): such an engine adds
chunks to the real store, and a full command-line ingest there sweeps the real chunks as orphans.
Any second `library.db` at an accented path shares the same way: a recreated folder (KI-86), or
ADR-062's *Start a new library*.

**Workaround.** Start the engine from an ordinary terminal or the installed app, never from inside
a packaged program.

**Fix direction.** The store records which library it belongs to: an id in `library.db` and beside
the store, written at the first index and compared at start-up. A mismatch is a state (ADR-062
choice 4's *search index* fault) and the store is not served. Hashing the resolved path separates
the MSIX case but not a recreated folder, and may orphan existing stores. Test: two data homes that
hash alike.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-88.

## KI-58 — CI on `main` goes red and nobody sees it: six times, the longest for five days and seven pushes including a release — OPEN (filed 2026-09-10)

**What happens.** Every local gate passes on the Windows development machine while `main` fails on
Linux CI, for hours or days, until someone opens Actions. The six: a stale `uv.lock` (2026-08); the
Docker image with no job (2026-08-01 → 09-04); tests that passed only because a real library
existed, seven red runs with the v0.6.0 tag (2026-09-02 → 09-07); a secret scan that skipped 47
files on Windows (KI-61, 2026-10-01); audit advisories published between two pushes (2026-10-09);
a new file under `apps/` failing `test_every_tracked_app_file_is_shipped_or_named_as_not` for five
days and seven pushes, the 0.7.3 release among them (2026-11-11). On 2026-10-17 a run hung for three
hours instead: a fork deadlock, fixed by spawning on every OS; the pytest step now has
`timeout-minutes: 20`, so a hang turns red.

**Cause.** Nothing in the session protocol reads CI, and the only development machine is a
platform CI does not run on.

**In place — do not undo.** The session-start keypoint runs `gh run list --branch main --limit 1`;
offline it fails, which is the honest state. Tests run over a data directory of the suite's own
(`tests/conftest.py`, KI-60), so none passes because a real library exists.

**Workaround.** When the keypoint prints a red or an old run, run it again and compare the run's
commit with `git rev-parse origin/main` (it printed a stale run once, 2026-10-01, cause not
established). A control that runs only in CI gets one run on Linux (WSL) before it is called done.

**Still open.** A Windows test job and a Rust job are written (ROADMAP 76, 2026-12-24) and have not run on GitHub yet. Something that audits between pushes (alerts or a
scheduled run), so a push does not pay for advisories published since the last one: not decided.

Each instance in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-58.

## KI-54 — the title picker chooses a bare journal name over the paper's own title — OPEN (filed 2026-08-30; rare, not systemic)

**What happens.** A per-part re-run (ADR-048) stored a journal's name as a document's title, with
the right authors and year. `_JOURNAL_HEADER` skips a *dated* journal line
(`J. Physiol. (1952) 117, 500-544`); a bare name with no year or volume matches nothing. The grid,
the breadcrumb and the search index then show a plausible wrong title, which is worse than the
filename a blank title falls back to.

**Seen since 2026-11-27 (`6dbcd39`).** The read-only extraction report flags a stored or extracted
title that is also a line repeated at the pages' edges (`title_is_running_line`), which is how a
journal's name usually appears.

**Workaround.** The metadata editor: the user's title is an ADR-013 override and survives re-runs.

**Do not fix it by listing journal names** (corpus-tuning, against the robustness contract). The
structural fix: a bare periodical name above the author block loses to the candidate below it.
Measured on a private library on 2026-08-30: one title was this bug, so the fix was not yet worth
its risk to every other row. "Short, title-case, no verb" does not discriminate: it describes
ordinary titles (`Pointer Networks`).

**Do not undo.** `_clean_markdown` strips `~` (`test_clean_markdown_strips_strikethrough`), and
`_is_skippable_heading` rejects a candidate ending in `:` as a lead-in, while a mid-title colon
stays (`test_a_candidate_ending_in_a_colon_is_a_lead_in_not_a_title`).

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-54.

## KI-47 — scanned-PDF extraction silently depends on Tesseract being on PATH, an undeclared optional dependency — OPEN (filed 2026-08-19)

**What happens.** The same code, dependencies and PDF gave 0 characters on 2026-08-08 and 34,600
eleven days later: PyMuPDF4LLM finds a `tesseract` binary on `PATH` and OCRs pages with no text
layer, and that binary had reached the machine's `PATH` in between.

**Why it is a defect.**
- The extraction cache cannot see it: `ingest/cache.py::extraction_fingerprint` (KI-40) hashes the
  source, the extractor's code and config, and the dependency versions, not an outside binary, so a
  stale near-empty extraction stays "fresh" until its cache entry is deleted by hand.
- Two installs of the same version build different libraries from the same PDF.
- The installer almost certainly has no OCR: nothing in `doc_assistant_api.spec`, `README.md` or
  `docs/setup.md` names Tesseract, so a scanned PDF gives the 0-character result there.
- Recovered text enters as ordinary prose; retrieval and citation cannot tell it from a text layer.

**Workaround.** Extraction of a scanned PDF is reproducible only on a machine whose `PATH` you know;
delete its cache entry to re-extract after Tesseract arrives or leaves.

**The real fix is a decision.** ADR-039 (OCR sidecar, proposed) makes recovery opt-in and marked
as OCR-derived. Options: declare the dependency and fingerprint its presence, bundle it, or suppress
the implicit path and let ADR-039 own recovery. The OCR's quality is measured in
`tests/eval/baselines/ocr_quality_middleton_2026-08-08.md`; this entry is about the trigger.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-47.

## KI-44 — a sidecar-only enrichment can only reach retrieval through a **global `--rebuild`**, so the figure pass is O(corpus) to publish — OPEN (filed 2026-08-09)

**What happens.** After `describe_figures`, an `ingest` run is a silent no-op: every document reads
as unchanged and the store holds no figure chunks. Figure chunks are built inside
`process_one_document`, after a gate that skips a document whose extracted-text hash is already
indexed, and a figure description changes the `Figure` sidecar, not the text.

**Consequence.** The only way through is `ingest --rebuild`, a wipe and re-embed of every chunk:
minutes at about a hundred documents, about 3.6 h of embedding at 10,000 (`docs/performance.md`),
to publish data that changed no text. A rebuild is also where ids are re-derived (KI-43).

**Workaround.** `ingest --rebuild`, with the id and sidecar counts taken before and after by hand.

**The real fix, not built.** The skip gate's freshness signal covers the sidecars a document's
chunks are built from, such as a figure-state fingerprint (count and latest description time per
document), the shape `sparse_index` already uses for its own index. Scope it with ADR-042 (KI-43).

**The rule it earns:** the only writer of the chunk store needs a freshness test that covers every
input it reads.

The original account in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-44.

**Measured 2026-12-24:** 2.4 s a document for a rebuild with the text already read; about 0.2 s in each
store to replace one document's figure passages.

## KI-43 — a file that moves and reads differently in the same run becomes a new document, and its id-keyed sidecars are orphaned — OPEN (filed 2026-08-08; narrowed by ADR-047 on 2026-08-25)

**What happens.** A re-ingest keeps a document's id through `ingest/store.py::_existing_document_id`:
the hash of its extracted text first, its source path second (ADR-047). A file moved to another
folder whose extracted text also changed in the same run (an extractor fix, a PDF-library upgrade,
a table splice) matches neither, gets a new id, and every id-keyed sidecar (`figures`,
`chunk_epistemics`, `concept_presence`) is cut loose. Nothing warns.

**Narrower since 2026-12-24.** `ingest/moved.py` follows a file by its bytes, then its text, also when papers are
renumbered or a whole library moved. Left: a text cached before its file's bytes were recorded. The old
document then stays beside the new one if somebody worked on it.

**Workaround.** After moving files and changing extraction together, re-run the enrichment chain:
`extract_figures --apply` at minimum. It is idempotent and cheap.

**The real fix.** Identity from the source file's bytes (ADR-042, proposed): a `source_hash` for
identity beside `doc_hash` for the cache. RG-027 owns proving that its backfill keeps every link.
Worth having either way: a rebuild that counts id-keyed rows before and after and fails loudly on a
loss.

**Do not undo.** The path fallback: before it, one extractor change would have orphaned 4,123 rows
of the library measured, 19 of them typed by the user. Its trade, by design: a different document
written to the same path inherits the previous one's id and sidecars.

**The rule it earns:** an id that derived data is keyed on must be as stable as the thing it
describes.

The original account (content-keyed identity, before ADR-047) in full:
[history 001](archive/KNOWN_ISSUES-history-001.md), § KI-43.

## KI-36 — `qwen2.5:7b` cites less than the other models: 70% of sentences, against 89% for `llama3.1:8b` and 83.5% for Haiku — OPEN (filed 2026-08-05; narrowed to qwen 2026-11-15)

**What happens.** Same 27 cases, three runs, Ollama logging `truncated = 0` on every call:
`qwen2.5:7b` cites 70.0% of sentences, `llama3.1:8b` 89.3% pooled; answers citing nothing, 1 of 81
and 0 of 81 (`tests/eval/baselines/h4_retrieval_and_citation_2026-11-15.md`). Haiku cited 83.5%
(`citation_coverage_2026-08-07.md`). The lower local rates measured before 2026-10-26 were taken
while Ollama cut the prompt to its last ~2,050 tokens (KI-66) and do not describe the models.

**Cause.** Not established beyond the model: all three get the same prompt and the same passages.

**What the user is told.** *What to expect from a local model* on *Provider & model*
(`ProviderForm.svelte`) states the gap where the provider is chosen; nothing is gated. Re-measure before editing its numbers.

**Do not undo.** Source headers in the context carry no square brackets
(`Source 3 — paper.pdf, page 4`), so a model cannot copy one as a citation
(`test_source_headers_carry_no_square_brackets`). The citation parser is not widened to accept
malformed forms: a widened parser hides model drift (KI-35).

**Still open.**
- The qwen gap. Closing it (few-shot examples for local providers, a citation-attachment pass) is
  an eval-harness experiment with a control, not a prompt edit.
- A false alarm: a bracketed phrase followed at once by a resolvable citation
  (*"[a model …][7]"*) counts as a malformed citation, so a fully cited answer shows a warning
  (1 of 27 Haiku answers, 2026-08-05). The audit should not warn on it.

The 2026-08 measurements, the citation forms seen and the header fix, in full:
[history 001](archive/KNOWN_ISSUES-history-001.md), § KI-36.

**2026-12-24:** reading more written forms of a citation does not help: 97% of its uncited sentences name no
source in any form (`tests/eval/baselines/written_citations_2026-12-24.md`).

## KI-33 — Node-B stance is judged without the document, and its verdict moves with list position — OPEN (filed 2026-08-03; contained in v0.4.1)

**What happens.** The 65 Node-B stance annotations behind the `contested` marker do not measure the
corpus: 30.8% are opposing, 14 of 19 annotated edges carry more than one stance, and in a controlled
replay (one document, the same 17 pairs, temperature 0) moving only a pair's index in the list gave
four different verdicts across the supporting/opposing line
(`tests/eval/baselines/node_b_stance_validity_2026-08-02.md`, `llama3.1:8b`).

**Cause.** Two facts in the code. `concept_skeleton_enrich.build_messages` gives the model concept
labels and a pair list, never the document. `POLARITIES` (`supports | refines | contradicts |
supersedes`) has no neutral value, so every pair must take a side. The position half may be KI-66's
prompt cut (the study ran before that fix): re-run `scripts/validate_node_b_stance.py --positions`
on the fixed build ($0) before KL3 is designed (RG-035).

**Contained — do not undo without the rebuild.** `config.EPISTEMICS_MARKERS_ENABLED` defaults to
false (`test_markers_disabled_by_default`; `test_markers_still_available_when_explicitly_enabled`
keeps the opt-in). `SourceEvaluation.svelte` has the coverage and `superseded` chips commented out,
the reason at the line; all three coverage values are withheld, since they share the stances.

**Do not "fix" it by** swapping the model (both facts are structural), raising `max_tokens`, or
tuning the `contested` threshold (measured inert, `contested_density_2026-08-02.md`).

**The real fix.** A Node-B redesign with its own ADR: pass the passages where the two concepts
co-occur, add a neutral value, annotate one pair per call, and score it against a hand-labelled set
as RG-015 did for taxonomy placement. Until then no stance-derived output is shown as an epistemic
signal. Repro: `uv run --no-sync python -m scripts.validate_node_b_stance --replay --positions`.

The measurements and the containment in full: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-33.

## KI-2 — Python-3.12 runtime pin — STILL OPEN (cause renamed after PR-M5: native deps, not Chainlit)
- **Original cause (gone):** Chainlit's anyio stack broke on 3.14. **Chainlit was removed in PR-M5
  (2026-06-25)** — so that cause no longer exists, but the runtime pin does **not** lift.
- **M5 ADR-2 verification (2026-06-25):** with Chainlit gone, `uv sync --python 3.14 --extra cpu --extra dev`
  resolves + installs cleanly (torch `2.12.0+cpu` has a cp314 wheel; chainlit absent), and ruff /
  `mypy --strict src` / bandit all pass on 3.14 — **but the full pytest suite hard-crashes the interpreter**
  (no Python traceback; the process dies at ~47–54%, first surfacing in `tests/unit/providers/test_llm.py` under
  full-suite load). It does **not** reproduce unit-only or for that test in isolation (load/order-dependent).
  327+ tests pass before the crash; Python 3.12 runs all **602** clean.
- **Cause:** a native/compiled dependency in the LLM-client import path (anthropic / langchain /
  `pydantic-core` / `tokenizers` — Python 3.14 is new and several C/Rust wheels aren't yet cp314-stable).
- **Workaround:** **run + test on Python 3.12** (the pinned runtime). CLI / FastAPI / Tauri all work on 3.12.
- **Real fix:** revisit when the native deps ship stable cp314 wheels — re-run the M5 ADR-2 check
  (`uv sync --python 3.14 …` + full gate) and lift the pin only when 602 pass on 3.14. Do **not** add
  3.13/3.14 trove classifiers until then.
- **Note:** the literal `--python 3.12` pin (the old `just chat`/`chainlit` recipe) is **deleted** (M5); the
  only thing now holding the runtime at 3.12 is this native-dependency stability gate.

`pyproject.toml` states it since 2026-12-24: `>=3.12,<3.13`.

## KI-4 — Anthropic-default credit leak on "local" enrichment runs — OPEN (workaround known)
- **Symptom:** Enrichment / self-eval runs intended to be local (Ollama) silently bill the Anthropic API.
- **Cause:** `.env` defaults are all-Anthropic; every generator/reviewer/judge inherits the default
  provider unless overridden.
- **Workaround:** **Force `--provider ollama`** (and reviewer/judge provider flags) on every
  enrichment / self-eval run. Cost-guards exist but the default is the trap.
- **Real fix:** A local-first default profile, or a hard guard that refuses paid calls outside an
  explicit `--allow-paid`. Contract: `docs/specs/llm-provider-isolation.md`.

## KI-5 — Sandbox cannot write runtime data; enrichment runners must run on the host — OPEN
- **Symptom:** Metadata backfill / citation extraction / other enrichment CLI passes appear to no-op
  or fail to persist when invoked from a sandboxed context.
- **Cause:** `data/` (SQLite + Chroma) is host-local and gitignored; the sandbox/host filesystem
  isn't synced for writes.
- **Workaround:** Run the idempotent enrichment runners (`scripts/extract_*`, `compute_doc_vectors`,
  etc.) **on the host**, not the sandbox. They're idempotent, so re-running is safe.
- **Real fix:** N/A — environmental; document and run on host.

## KI-6 — SSL crash on a `uv`-managed Python (Windows) — OPEN (per-machine; documented workaround)
- **Symptom:** App dies instantly with no traceback (`OPENSSL_Uplink(...): no OPENSSL_Applink`) on the
  first HTTPS call (Claude API, Ollama, any networked test).
- **Cause:** OpenSSL in uv's bundled (python-build-standalone) interpreter; an official CPython is unaffected.
- **Status:** a persistent per-machine environmental quirk; the fix is **deliberately not pinned in-repo**
  (`docs/decisions.md`) — kept as a documented remedy, revisited only if more boxes hit it.
- **Workaround:** Rebuild the venv on an official python.org 3.12 (`py install 3.12` →
  `uv venv --clear --python …` → `uv sync --all-extras`). Behind a TLS-inspecting proxy, prefix uv
  commands with `UV_NATIVE_TLS=1`. Offline work (ingest/embeddings/retrieval) is unaffected either way.

## KI-18 — knowledge layer: a few passes still cost too much well before 10,000 documents — OPEN (filed 2026-07-19)

**What happens.** Measured to 10,000 made-up documents on 2026-12-24 (`performance.md` §3), and the
worst fixed with identical results. What is left:
- a graph rebuild reads every document again whatever changed: 229 s at 10,000, plus the store read
  (about a minute, projected);
- the keyword extractor keeps every document's phrases in memory, 4 to 8 GB at 10,000 (projected;
  script only, `knowledge/keywords.py`);
- wiki synthesis writes unchanged topics again (`knowledge/wiki.py`);
- *Look in my library* reads every document that has the word (`apps/api/routers/definitions.py`).

**Impact.** Waiting, and model calls for the wiki. Nothing is wrong in the results.
**Workaround:** none needed under about 1,000 documents.

**The real fix.** Keep each document's counts and add them up; a second pass instead of one memory
for the keywords; a fingerprint per wiki topic. Bounding *Look in my library* is not a one-line
`top_docs`: `find_passages` stores "N of the M documents" from what it is given, so the true count
must be passed beside the capped chunks.

The dated reviews and the original account: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-18.

## KI-19 — knowledge layer: corpus-tuned constants, and LLM passes without a budget — OPEN (filed 2026-07-19)

**What happens.** Each constant was measured at 10 to 10,000 documents on 2026-12-24
(`performance.md` §3). Two deserve an experiment:
- `_DEFAULT_MIN_DEGREE=3` (`scripts/build_gaps.py`) and the app's rebuild (the library's first
  quartile) disagree at every size (RG-016);
- `DEFAULT_EMBEDDING_THRESHOLD=0.86` (`knowledge/keyword_families.py`) needs labelled pairs, and at a
  lower value families chain together as keywords grow (RG-017).

`CONCEPT_SKELETON_MIN_COOCCURRENCE=2` filters only below about 100 documents. `contested` and the
wiki's 0.90 were settled apart (KI-33 and ADR-040, RG-018).
Three LLM passes grow with the library: Node B one call per document, `gap_suggest` one per thin
concept, the wiki one per topic. They say the number before the first call; none has a limit.

**Impact.** Hour-long enrichment runs, costly when a paid provider is forced (KI-4).
**Workaround.** Read the printed number of calls before going on.

**The real fix — measurement-gated only, never hand-tuned.** RG-016, RG-017, and one ADR for an
LLM-budget policy shared by the three passes.

The dated reviews and the original account: [history 001](archive/KNOWN_ISSUES-history-001.md), § KI-19.

## KI-79 — what the 0.7.0 walkthrough left for after the tag — OPEN (2026-10-30; shortened 2026-12-24)

Each was driven on the installed `d8a6b3c` build. None loses data. The entry as it was filed, with
what has been fixed since, is in [history 001](archive/KNOWN_ISSUES-history-001.md).

- `[Table VI(a)]` in an answer is counted as a malformed citation.
- An image an answer names is removed for safety, and leaves a broken-image icon.
- The estimate says *about 25 min* for 60 small notes.
- A deleted concept shows its id in the gap list until a rebuild, while the side list still shows its
  name.
- **To be driven on an installed build:** the engine lost while the window is open, port 8001 taken at
  launch (ADR-062), and the keyboard reach of a document's ⋯ and a chat's pin.
