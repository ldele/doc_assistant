<!-- status: active · updated: 2026-12-08 · class: append-only -->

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

## 2026-12-08 (1) — cpc re-vendored, 1.26.1 to 1.28.0

**What.** 2026-12-08 — re-vendored cpc 1.26.1 -> 1.28.0 (tools/conventions/cpc/, 89 modules), from a
worktree of the `v1.28.0` tag, on Lucas's "update cpc"; nothing laid. `cpc-verdict-diff --base
v1.26.1` shows +0 and -0. The cpc gates, `init_check`, `docs_check --strict` and
`integrity_check` pass. CONTEXT.md and the `conventions.toml` header name 1.28.0.

**Why.** Two releases behind. Neither migration note asks anything of this project: no
`version_files` pattern, no rc tags, no test imports cpc, no `docs/wireframes/`.

**Rejected.** The new opt-in pieces (`--add ui`, `[gates] slow`, `python -m cpc.workers`,
`[release] migrations`): nothing here needs them yet. `docs/performance.md` already exists by hand.

**Opens.** `cpc-drift` still names one heading, `## Resolved index` in `docs/KNOWN_ISSUES.md`
(the deny rules open on 2026-11-26 are no longer reported); on Lucas's yes.

## 2026-12-07 (14) — Ingestion reports closed

**What.** The close of the ingestion-reports plan. Every relative link in `evals/`, the README
and `docs/architecture.md` resolves (100 links, anchors included). The measure tests pass with an
empty corpus folder, so a clone or CI without the documents runs them (29 tests). One stale path
fixed: `test_extractors_structure.py` named the old local format scorer.

**Where things stand.** Seven categories, each a report in `evals/ingestion/` with a re-run
command: text formats, PDF tables and PDF figures run on the documents alone; references,
metadata and warnings, passages and PDF text on a scratch home built by `index-home`.

**Why.** Session 6 of the plan.

**Rejected.** Adding `evals/` to CI's ruff step: the commit hook already lints it, and CI was to
stay unchanged.

**Opens.** No truth yet for the arXiv papers' text, for authors, or for markdown and plain text.

## 2026-12-07 (13) — PDF text and reading order measured

**What.**
- `measure/pdf_text.py`, `pdf-text HOME`: the stored markdown of the 18 journal papers against
  their publishers' XML (JATS). Body recall over 6-word runs, paragraphs out of the XML's order
  (longest in-order sequence), and added words in the body's span sorted by rule (repeated,
  joined, garbled, numbers, other), with those inside a paragraph counted apart.
- The truth is the abstract and the body's own sections: Europe PMC keeps back matter (funding,
  declarations, footnotes, even the reference list) inside `<body>` in its own order, and a
  supplementary note inside the abstract, so those are left out by section type and title.
- `pdf-text.md` written in seven sections; index tables; 3 tests.

**Measured** at `73a9e41` (the passages home): body recall 0.979; 7 of 1,006 paragraphs out of
place; 2.6% of the body's words added, most of them tables the finder did not frame (U08, V07),
formulas and page-1 matter; 116 words joined where a line-end hyphen was dropped.

**Why.** Session 5 of the ingestion-reports plan, which had planned hand truth per page on the
quick subset; the publishers' XML is blind, already fetched and gives paragraph order directly.

**Rejected.** Hand truth per page (running lines, body start and end) on the quick subset: slower,
smaller, and mine. Sequence alignment over a whole paper (`difflib`): quadratic on 10,000-word
papers, where runs score all 18 in a second.

**Opens.** The 34 arXiv papers have no truth (their LaTeX sources would give it). Five
out-of-place paragraphs not traced. The hyphen rule misses compounds a paper never writes inside
a line.

## 2026-12-07 (12) — Passages measured from the repo

**What.**
- `measure/passages.py`, `passages HOME`: each case through the app's own retrieval
  (`RAGPipeline.retrieve`, top `TOP_K`, query expansion off, no answer model) in a child process
  with `DOC_DATA_DIR=HOME`; scores value in the prompt, rank of the first passage holding it all,
  source found, and the longest passage made and returned.
- `truth/passages/long-tables.yaml`: the 9 ADR-072 long-table cases moved in; the 18 public
  cases and the table case are the control.
- `index-home --wide-docx` adds the NPOS and FAIR DOCX; `index-home` now puts the checkout's
  `src` first on the path, so a worktree at another commit indexes with its own chunker.
- `passages.md` rebuilt in seven sections; index tables; 3 tests.

**Measured** on a fresh index at `73a9e41` (52 PDFs and 2 DOCX, about 19 minutes): long-table
values in the prompt 7 of 9, 4 at rank 1; control 17 of 19, 12 at rank 1; longest passage
returned 2,849. ADR-072's last row exactly. Its *longest passage* was the longest returned to a
case; the longest made is 3,335, a FAIR row kept whole (point 2), and all 11 passages over 2,000
are FAIR rows.

**Why.** Session 4 of the ingestion-reports plan.

**Rejected.** Running the probe in the runner's own process: `doc_assistant.config` fixes the data
folder on first import, so a process that had imported it could search the repository's `data/`.
A chunks-only rebuild to make an arm cheap: not built yet, listed as a next step.

**Opens.** No cases about prose cuts; over-long table rows (FAIR) still run to 3,335 characters.

## 2026-12-07 (11) — References, metadata and warnings measured from the repo

**What.**
- `measure/home.py`, `index-home HOME [--quick]`: copies the PDF set into a new scratch data home
  and runs the app's own indexer there (`python -m doc_assistant.ingest`, `DOC_DATA_DIR=HOME`,
  `LLM_PROVIDER=ollama`, the Anthropic key blanked). Refuses the repository's `data/` and any
  non-ASCII path.
- `measure/references.py`: the parser's entry counts on the home's cached markdown against
  `truth/references/counts.yaml` (50 papers); `--citations FILE` for a before and after.
- `measure/metadata_warnings.py`: the local `warnings_measure.py` moved in, scoring unchanged,
  truth from `truth/metadata/titles-years.yaml` (OpenAlex, CC0), the reference counts, the table
  truth and the publishers' XML.
- `references.md` written; `metadata-and-warnings.md` rebuilt in seven sections; index tables.
- Tests: 6 more (the home's guards, paper keys, the tolerance rule, title kinds, truth coverage).

**Measured** on a fresh index at `ac1715f` (52 PDFs, about 14 minutes): references 48 of 50 within
tolerance, 2,611 of 2,616 entries, the 2026-12-03 figures exactly; every warning row the same as
the second 2026-12-05 run. New in the report: titles right on 48 of 52, years on 40 of 52, and 22
papers stored with no authors.

**Why.** Session 3 of the ingestion-reports plan.

**Rejected.** Rebuilding the record outside indexing to skip the index run: the record is written
with a database session inside indexing, so a copy of its passes would score something the app
does not store. Running the parser through `cache.load_or_extract` as the old script did: without
a home it writes a cache into the repository's `data/`.

**Opens.** No author truth yet, and 22 papers without authors. The reference and title warnings
stay untested here: the set has almost no faults for them.

## 2026-12-07 (10) — The High-level flow says what the SQLite store holds

**What.** `docs/architecture.md`, the plain-text High-level flow: "SQLite document store (Folder →
Document → Part → Chunk)" becomes "SQLite library store (folders ↔ documents, figures,
citations, records; no chunks)". Chunks live only in Chroma, `document_parts` is never filled,
and a document can sit in several nested folders (`document_folders`).

**Where it landed.** In `ac1715f` (*docs: add PDF table and figure reports*), not a commit of its
own: two sessions share this checkout's index, and that commit took the staged line with it.
Left there rather than rewriting a pushed commit.

**Why.** The old line contradicted the parent-child section of the same document.

## 2026-12-07 (9) — PDF tables and figures measured from the repo

**What.**
- `evals/ingestion/corpus/pdf-unseen.yaml`: the 24 unseen PDFs with DOI, licence (all CC BY),
  SHA-256 and, for the 18 journal papers, the Europe PMC id and hash of their JATS XML.
  `fetch pdf` takes these plus the 28 arXiv papers of `tests/eval/corpus_manifest.yaml`;
  `fetch jats` the 18 XML files. The nine Springer Nature papers are listed to save by hand.
- `measure/pdf_tables.py`: the finder as indexing runs it, scored for pieces (hand counts,
  `truth/pdf-tables/unseen.yaml`), cells in the right column (the 15 grids of
  `tests/fixtures/tables/grids.json`, the unit test's own definition) and cells against the
  XML; `eval-pages.yaml` (not blind) apart. `measure/pdf_figures.py`: figure labels and caption
  words against the XML, from `detect_figure_regions` directly (no data home, no model).
  `measure/jats.py`: the XML reader both share. `--quick` subsets chosen by failure kind.
- Reports `evals/ingestion/pdf-tables.md` and `pdf-figures.md`; index tables updated.
- Tests: 8 more in `tests/unit/test_eval_ingestion_measure.py` (scorers on small inputs, the
  fetch lists, truth names files of the manifest, licences).

**Measured** at `5ef6ae4`: pieces 128 of 130, cells 387 of 391, XML tables 98 of 102 (cell recall
0.92); figures 86 of 86 by label, 78 of 86 captions at word recall 0.9 or more. The figure port
reproduces the 2026-12-03 figures exactly (mean recall 0.965, precision 0.991). 39 papers in
about 30 s for tables, 18 in about 25 s for figures.

**Why.** Session 2 of the ingestion-reports plan.

**Rejected.** Keeping the grids in `unseen.yaml` too: they duplicate the committed fixture, so
the measure reads the fixture. Scoring figures from an indexed data home, as the old script did:
the rows are the finder's regions one for one, and a home costs an indexing run.

**Opens.** The XML shows what the piece count hides: U09's Table 1 is boxed as its header rows
only. The unseen sets are fitted now (fixes of 2026-11-30 to 12-04 read them); a blind number
needs a third set. Long captions continued below their first block are cut (8 of 86).

## 2026-12-07 (8) — The High-level flow names the eight formats

**What.** `docs/architecture.md`, the plain-text High-level flow: PDF/EPUB/HTML/DOCX/MD becomes
PDF/EPUB/HTML/DOCX/ODT/MD/TXT/RTF, the reader's own list (`extractors.SUPPORTED_EXTENSIONS`).

**Why.** Closes what entry (7) left open.

## 2026-12-07 (7) — The mermaid charts redrawn against the code

**What.**
- `README.md`: indexing, stores and answering as three bands. It now shows all eight formats,
  the reading and table passes, row groups (ADR-072), the figure, reference and metadata passes
  with the extraction record, and providers other than Claude and Ollama (ADR-060).
- `docs/architecture.md`, full pipeline: the passes run after the loop on what the run added
  (`_read_whole_documents`, `ingest/record.py`), the record lookups that need no model, the
  rerank with running lines (ADR-069), the FTS5 keyword index as a store, and the runners as
  optional. Parent-child chart: row groups, table pieces with the caption and header in front,
  and a figure's parent carrying its citing prose. The paragraph beneath it no longer calls a
  table "atomic" or "parent==child": the chunker cuts children from a table's parent too.
- `docs/how-answers-work.md`: questions about the library itself are answered from its records.
- `docs/knowledge-layer.md`: derived and curated groups; the wiki fed by document similarity.
- One look everywhere: four `classDef` colours (steps, stores, model, checks) with their own
  text colour, and dashed transparent frames, so a chart reads the same in GitHub's light and
  dark themes.

**Checked.** Every chart rendered with mermaid 11.17.2 in the `default` and `dark` themes
(headless Chrome), re-extracted from the edited files; no parse errors.

**Why.** The README chart still showed five formats and an ingest that stopped at embedding.

**Rejected.** Subgraph frames on the parent-child chart: their centred titles sat under the
edges, so each tier's sizes went into its node labels. Node-level edges across frames in the
two pipeline charts: mermaid then ignores a frame's direction and stacks its chain.

**Opens.** The plain-text "High-level flow" in `docs/architecture.md` still lists five formats.

## 2026-12-07 (6) — The evals split by kind; the text-format measure moves into the repo

**What.**
- `evals/README.md` is now an index of three kinds: ingestion, retrieval and answers, cost. The
  answer benchmarks moved verbatim to `evals/retrieval-and-answers.md`; the two extraction
  sections to `evals/ingestion/metadata-and-warnings.md` and `passages.md`, to be rebuilt.
- `evals/ingestion/`: one report per category in seven sections (how it is read, measured,
  results, limitations, improvements, next steps, re-run). The first is `text-formats.md`.
- The text-format scorer, its note drafter, the 32-file manifest and 29 notes moved in from the
  local EDA folder; `python -m evals.ingestion.measure` runs `list`, `fetch <set>` and
  `text-formats [--quick]`. Documents stay out of git, fetched by manifest and SHA-256.
- Tests: `tests/unit/test_eval_ingestion_measure.py` (10), guards on licences included.

**Measured.** The moved scorer gives identical results to the old one on all 32 files at
`46fc674`; a redraft reproduces all 32 notes byte for byte. Full set 11 s, quick set 3 s.

**Why.** The owner asked for one re-runnable report per ingestion category. The instruments
lived in a gitignored folder with no history and no off-machine copy.

**Rejected.** Notebooks per category (harder to run as a check); committing the three arXiv
HTML notes, which quote a sentence per section of papers under arXiv's default licence (kept
in `<corpus>/truth-local/`, owner to decide).

**Opens.** The other categories' scorers and truth (tables, figures, references, warnings,
passages); the PDF text category has no truth yet.

## 2026-12-07 (5) — Each piece of a table names its table and columns (ADR-072 amended)

**What.**
- `ingest/chunking.py`: an embedded piece lying inside a passage's framed table gets the
  paragraph before the frame (at most 300 characters) and the header row in front, unless it
  holds the header already (`_table_piece_context`, `_table_region`). By position: a piece cut
  from inside a long cell has no cell border and still gets it. Prose pieces get nothing; the
  parent, the offsets and the cached text are unchanged.
- Tests: seven more in `tests/unit/test_chunk_table_groups.py`; the offset test strips the prefix.

**Measured.** Retrieval only, three homes (52 public PDFs, identical text; NPOS, FAIR):
long-table values in the prompt 5/9 whole tables, **1/9** row groups (`2efd80c`), **7/9** with
the prefix (4 at rank 1, from ranks 2 to 8); public and table cases 17/19 in all three. Table in
ADR-072 *Amendment*. Answer level (Ollama `llama3.1:8b`, `--repeat 3`): long-table values
in the answer 0.33 → 0.43, citation coverage 0.61 → 0.86, both intervals touching zero at n = 9;
public cases unmoved.

**Why.** Row groups alone took four row values out of reach: a piece of rows with no caption or
column names stopped matching a question that names the table. The owner amended point 5.

**Rejected.** A cell border at line start as the test for a table piece: it lost FAIR research
(rank 6 → miss), whose cells are paragraphs. The passage's first 300 characters as caption.

**Opens.** U10's notation table and NPOS's glossary miss in every version (how they are read).

## 2026-12-07 (4) — A long table is cut into row groups (ADR-072)

**What.**
- `ingest/chunking.py`: `_table_row_groups` cuts a framed table over `PARENT_CHUNK_SIZE` into
  groups of whole rows, each repeating the caption, the frame's opening lines and the header
  row. A row longer than a passage is a group of its own. Each group carries its span in the
  cache, and a piece inside it is looked up there or gets no offset.
- `extractors._is_docx_grid`: a text-format table of three or more columns is framed whatever
  its cells hold (`WIDE_TABLE_MIN_COLS`); two-column long-celled tables stay text.
- Tests: `tests/unit/test_chunk_table_groups.py`; the DOCX long-table test asserts groups.

**Measured.** Table passages over 2,000 characters on the public set: PDF 26 → 0, DOCX
15 → 11 (rows over a passage, up to 3,335), ODT 2 → 0, HTML 4 → 0. Reader grids: DOCX
0.87 → 0.89, U10's HTML symbol table 0.67 → 1.00; nothing else moved. Table in ADR-072
*As built*. Retrieval is not yet measured.

**Why.** A framed table was one passage whatever its length: one row of V10's Table 1 cost the
answer prompt 9,711 characters. The owner judged wide tables worth their own change and took
all six ADR-072 points as recommended.

**Rejected.** Labelled cells for long rows (a second form of a table); a larger passage for
tables (a locked setting).

**Opens.** The retrieval measure before ADR-072 is accepted as built; the header on each
embedded piece (point 5), a retrieval experiment of its own.

## 2026-12-07 (3) — `filelock` 4.3.3, `serde_json` 1.0.157: both audits red on new advisories

**What.** `uv.lock`: `filelock` 4.2.4 → 4.3.3 (`uv lock --upgrade-package filelock`); the
4.1.0 branch, for Python < 3.11 only, is unchanged. `apps/desktop/src-tauri/Cargo.lock`:
`serde_json` 1.0.150 → 1.0.157 (`cargo update -p serde_json`, nothing else moved).
**Found by:** the pre-commit audit run for the ODT change: 30 `filelock` advisories (29 fixed in
4.3.0, one in 4.2.12) and RUSTSEC-2026-0649/-0650 (`RawValue` validation skip, stack overflow).

**Why.** CI runs both gates as blocking, so every push went red, whatever it touched. Nothing
here imports `filelock` (huggingface_hub, torch and virtualenv do); the advisories need another
local account writing to a shared lock directory. Checked: both gates pass (pip-audit on a
`uv export` of CI's three extras: 0 unreviewed; 4.2.4 flagged, 4.3.3 clean on the same command);
on 4.3.3 via a `--target` overlay, a lock-contention probe (8 threads + 4 processes, 600/600)
and the embedding, retrieval and reranker tests (44 passed). Not compiled: the Rust tree.

**Rejected.** Reviewed ignores: a fixed release resolves for both packages.

**Opens.** Nothing new.

## 2026-12-07 (2) — DOCX, HTML and EPUB keep their structure

**What.** `extractors.py`, each change answering a miss the truth notes show:
- HTML: `_html_main` reads the one `main` (or outermost `article`) holding over half the words,
  plus the title block and notes outside it; ARIA landmarks, `hidden` parts and non-note asides
  are dropped; a heading stays on one line.
- HTML, EPUB and ODT tables become framed grids like DOCX (`TEXT_TABLE_MARKER`, was
  `DOCX_TABLE_MARKER`); a LaTeXML equation layout is not a table. `ingest/record.py` counts
  them (`TEXT_TABLE_FORMATS`).
- MathML is written once, as its TeX. EPUB reads in spine order, numbers tables across
  documents and adds its title only when no heading says it.
- DOCX: notes as `[^n]`, tracked insertions in and deletions out, text boxes once, content
  controls read, the contents page not; Title and outline levels are headings.
- A heading-styled paragraph over 50 words or starting *Table N* stays text
  (`STYLED_HEADING_MAX_WORDS`, structural: true headings top out at 35 words of 2,709). With no
  styled heading at all, one-line bold paragraphs of at most 14 words become headings.

**Measured.** 26 public files, HEAD → working tree: HTML furniture 0.46 → 0.10, grids 0 → 0.92;
EPUB headings 0.73 → 1.00; DOCX furniture 0.23 → 0.04, headings 0.58 → 0.78, notes 0.20 → 1.00.
Body text unchanged. Full table: `evals/README.md`. PDF's fingerprint is unchanged.

**Why.** Cleaning per format (plan 2026-12-05), session 2.

**Rejected.** Dropping Gutenberg's licence pages (a rule for a source, not a format); bold
lines as headings in styled documents (there they are emphasis); lifting the 500-character
cell limit the PDF finder shares.

**Opens.** EPUB furniture stays 0.80; GffTchad's italic headings (24%, 4 false); the quick
subset has no DOCX contents page.

## 2026-12-07 — The ODT reader reads the whole document (KI-103); the text formats get a scorer

**What.**
- `extract_odt` is rewritten as `_OdtReader`: document order over `office:text`, whole inline
  text (spans, links, spaces, tabs, line breaks), headings by outline level or style, lists,
  framed grid tables, notes as `[^n]`, text boxes. Tracked deletions, comments and the table
  of contents are skipped. Tests: `tests/unit/test_extractors_structure.py`.
- `local/public-corpus/eda/formats_measure.py` (local, like the other EDA scripts) scores every
  reader on the 32-file public format set against the truth notes: body sentences, furniture,
  headings found and their precision and order, grids, table text, notes, references, encoding.
  `--quick` runs a 14-file subset; `--compare` prints the deltas against a saved run.

**Measured.** ODT, 6 public files: body sentences 0.28 → 0.98, headings 0 → 0.89 (precision
0.97), notes 0.05 → 1.00, grids 0 → 0.70. Furniture reads 0.01 → 0.34, one artifact: a
repeated hashtag that is also body text.

**Why.** KI-103: a styled run of text was silently dropped, mid-sentence. The scorer is the
before-and-after the plan asked for, and a check any later reader change can re-run.

**Rejected.**
- `odf.teletype.extractText` on each paragraph: whole text, but no notes, boxes or tables, and
  it reads deleted text.
- Scoring with a greedy order walk: one moved heading scored a document 0.01; the scorer uses
  the longest common subsequence.

**Opens.** The 10 files of the format set not yet given truth notes.

## 2026-12-05 (2) — Two warnings stop naming what is not there

**What.**
- `ingest/extraction_report.py` `table_mentions`: a page *names a table* when a line of it
  passes the table finder's caption test (`table_rules.TABLE_CAPTION_PATTERN`), after taking off
  markdown's emphasis and heading marks. The record's own pattern, any line starting *Table N*,
  is gone.
- `ingest/regions.py` `image_area_on_page`: the page classifier counts only image area on the
  page. An inverted box counts nothing, and a box running off the page counts its overlap.
- `ingest/figures.py` `detect_figure_regions` keeps no region that has neither a box nor a
  caption.
- Tests for each; the record spec's `tables_missed` row and `docs/figures-and-tables.md` say
  the new rules.

**Measured.** A second fresh index of the 52 public papers (`C:/Projects/pv-warn2`, working
tree on `bfa34b6`), scored with `warnings_measure.py`. The evals section has both runs.
- `tables_missed`: right on 2 of 2 pages, was 2 of 8. Its two misses are unchanged and out of a
  caption check's reach.
- `figures_uncaptioned`: 0 raised, was 3 wrong of 3.
- On the 52 cached texts the new mention rule drops exactly the six false pages and adds 33 that
  hold a table: eLife's *Appendix 1—table N* and the upper-case *TABLE 1* were missed before.
- Four empty figure rows dropped: the three Frontiers first pages and a table of photographs in
  relation_networks.
- Nothing else moved. All 52 cached texts are identical between the runs, every other figure
  row and table count is the same, and so are the other warnings.

**Why.** The first measure (entry below) found both warnings wrong more often than right, each
for one cause. The owner chose fixing the causes over rewording them as hints.

**Rejected.**
- Excluding *Table N* followed by a verb with a word list: the finder already has a caption
  definition (one since `754014f`), and two definitions drift.
- Only the empty-row guard in the figure pass: the classifier would still read an off-page
  image as a page of photo, and a photo page is never a table candidate.
- Only clipping the box to the page: an inverted box clipped still covered 13% of page 1.

**Opens.**
- `regions` is in the table fingerprint, so every PDF re-reads its tables at the next indexing.
  0.9.0 already does that, since the 2026-12-04 `table_rules` fixes.
- The roman-numeral caption needs punctuation after the number (*Table IV.*), as in the finder,
  so *Table IV Means* no longer counts. One unit test changed for that.

## 2026-12-05 — The extraction warnings, scored against the public set's truth

**What.** `evals/README.md` gains *Extraction warnings, checked against truth*: for each warning
the extraction record raises, how often it was raised, right, wrong, the faults it missed, and its
false alarms, on the 52 public papers (one fresh index at `fb8d4cf`, data home
`C:/Projects/pv-warn`). The scorer is `public-corpus/eda/warnings_measure.py`, outside the repo
like the `ext_*` scripts. It reads every warning through `ingest.record.as_dict`, so it scores
what the app shows. Two pieces of truth were added by eye on 2026-12-05: the five eval-set pages
`tables_missed` named (`truth/eval_tables.py` `WARNED_PAGES`, all without a table), and two
printed titles (gpipe's pinned version was retitled; OpenAlex adds "(HyDE)").

Result:
- `tables_missed` is right on 2 of 8 pages. All six wrong pages open a line of running text with
  *Table N shows…*, which `_TABLE_MENTION` takes for a caption.
- `figures_uncaptioned` is wrong on 3 of 3, all one empty `caption_only` row on page 1 of three
  Frontiers papers.
- `year_before_references` is right on 1 of 1. It missed 4 of the 5 years that are too early;
  all four are within its one-year slack.
- The reference and title warnings never fired. They had 0 false alarms on 48 and on 50
  documents with no fault, and nearly nothing to find: 2 lists short by 1 and 2, no wrong title.

**Why.** First item of the 0.9.0 plan's reliability stack. A warning nobody has measured is a
guess shown as a fact. The plan's rule: a warning that is wrong more often than right gets its
cause fixed, or it is reworded as a hint.

**Rejected.**
- Scoring the records already in `pv-071-cost`: they predate the 2026-12-04 table fixes.
- Counting a later stored year as a fault the year warning missed: it can only see a year that
  is too early, and on the arXiv papers a later year is the venue's.
- Calling a blank title a miss of the title warnings: blanks are `metadata_missing`'s.

**Opens.**
- The owner's choice for the two failing warnings: fix the cause or reword. The fixes are a
  caption-shaped `_TABLE_MENTION` (`ingest/extraction_report.py:50`) and no row for a figure
  page that found neither a region nor a caption (`ingest/figures.py:183`). Either way, re-run
  the scorer afterwards.
- The lonely-caption fact (`captions_without_table`, not a warning, not shown anywhere) is right
  on 2 of 18. Seven of the wrong ones are eLife's *Continued on next page* lines.

## 2026-12-04 (9) — CI runs the suite on every runner core; the suite's cost is on record

**What.** `.github/workflows/ci.yml`: the pytest step gains `-n auto` (one process per runner
core, coverage combined across them). `docs/performance.md` §1 gets *The test suite*: before and
after times, where the time went, and what a performance review re-measures; §2 a ledger row for
(7) and (8); §7 the commands.

CI's command run here on 4 processes: 3,959 passed, 3 skipped, coverage 94.39% (CI's last serial
run: 94.36%), 3 min 27 s. CI's own time is the first run after the push; serial it was 6 min 35 s
and 8 min 56 s on two runs.

**Why.** The owner: test benchmarks belong in performance reviews, beside the app's own costs.
CI's runner has 4 cores and 16 GB; four processes of up to ~2 GB fit.

**Rejected.** A fixed `-n 4`: `auto` follows the runner if it changes. A separate file for the
suite's cost: `docs/performance.md` is the one home for what things cost.

**Opens.** Read CI's time on the next push and fill the §1 row.

## 2026-12-04 (8) — `just test-parallel`: the suite on several processes

**What.** `pytest-xdist` 3.8 joins the `dev` extra (lock: it and `execnet`, nothing else moved).
`just test-parallel` runs `tests/unit tests/integration` on `DOC_TEST_WORKERS` processes, 6 by
default; `just test` stays serial. One test made robust: the preset-key test in
`test_api_setup.py` asserts what the setup state reads after a 2 s probe, and under ten processes
the probe of its in-process fake server came late; it now gives the probe 30 s. Forcing the probe
timeout near zero gave the same failure, so it was load, not the tests sharing state.

Measured here, same counts as serial (3,959 passed, 3 skipped): 6 processes 2 min 40 s and
4 min 11 s on two runs (other work on the machine), 10 processes 2 min 22 s with free memory down
to 4.5 GB; serial 7 min 09 s.

**Why.** Each test process already has its own data home (`tests/conftest.py`), so the suite was
ready to split; after (7) the schema no longer dominates, and the rest divides by process.

**Rejected.** `-n auto`: 28 processes here at up to ~2 GB each. Making `just test` parallel: the
serial run stays the one CI's command matches.

**Opens.** CI on `-n auto` (four cores there); affected-only runs and a `slow` mark.

## 2026-12-04 (7) — the suite copies its database schema instead of building it 1,400 times

**What.** `tests/conftest.py` `_create_all_from_template`: when `Base.metadata.create_all` runs on
an empty SQLite file, the suite copies in a schema built once per process (SQLite's backup API)
instead of building it from nothing. Another metadata, a subset of tables, an in-memory database
or one already holding tables (the migration tests) gets the real call;
`DOC_TESTS_REAL_CREATE_ALL=1` turns the copy off. `tests/unit/test_suite_schema_template.py`
compares the copy with a real build, row by row of `sqlite_master`, and checks that an older
schema keeps its rows.

Measured on this machine, same counts before and after (3,957 passed + the 2 new, 3 skipped):
serial 16 min 56 s → 7 min 09 s; on six `pytest-xdist` workers 7 min 05 s → 2 min 40 s. A probe
around `create_all` counted 1,410 real builds a run (36 tables, ~0.53 s each, ~2,000 s across the
six workers); 238 remain, 14 s in all.

**Why.** Three quarters of the suite's time was this one fixture step, repeated by 31 copies of a
`temp_db` fixture and by the app's own `init_db()` on each test client.

**Rejected.** One shared fixture replacing the 31 copies: 95 call sites in 87 files, and
`init_db()` inside the app would still build from nothing. An in-memory database: the tests and
the app open the file by path.

**Opens.** `pytest-xdist` as a dev dependency and a parallel recipe; then affected-only runs
(`pytest-testmon`) and a `slow` mark for the dozen ingest tests of 10–32 s.
