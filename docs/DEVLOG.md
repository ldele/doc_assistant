<!-- status: active · updated: 2026-12-09 · class: append-only -->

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
> **2026-12-04 (7) → 2026-12-07 (6)** in [`docs/archive/DEVLOG-archive-012.md`](archive/DEVLOG-archive-012.md)
> (rotated 2026-12-08: 11 entries) ·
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

## 2026-12-09 (3) — The concept panel counts only documents the library holds (KI-82)

**What.** `definitions._read_index`, under `chunks_mentioning` and `parents_mentioning`, reads the
library's documents first and counts, ranks and reads only the index hashes the library holds. One
query now returns each matching document with its count of matching blocks; the ranking (most
blocks, then hash) and `top_docs` are applied after the library filter, in Python. Two tests: a
leftover index at 0 documents matches nothing; a deleted document neither counts in
`documents_matched` nor takes a `top_docs` slot. Both fail on the old code.

**Why.** KI-82: the index file outlives deletes (KI-78 forgets in memory only, the pipeline leaves
the file at 0 documents, a `text` re-run changes a hash), so the panel said *"Read in the 0
documents that mention it most, of N"* and deleted documents took the usage examples' slots.
ADR-059 choice 5 puts the fix inside the finder, which reads through this function.

**Rejected.** Reading through the open `SparseIndex` instead: the panel's path runs without the
pipeline loaded, and the library table is the truth about what exists either way. Passing the
library's hashes into the SQL: a 10,000-document library would pass 10,000 parameters.

**Opens.** Documents shown a page at a time (ADR-059 choice 5), next in session 1.

## 2026-12-09 (2) — The concept finder can read extraction damage, behind a switch (ADR-059 layer b)

**What.** `form_matcher(..., damage=True)` (and `concept_matchers`, `match_presence`) also finds a
form as an extraction leaves it: a hyphen inside a word with at most one line break after it
(`retrie-` over `val`, `re-ranker`, a soft hyphen); the joiner between words lost
(`denseretrieval`); a ligature whole, as its character, as its first letter (KI-64) or dropped
(`classication`); the form letter-spaced (`N E U R O N`). Guards, structural: damage inside a word
only in words of six letters or more, letter-spacing only from four letters. A cased form keys with
the damage taken out and must keep every letter. Combines with layer (a). Off by default; no caller
passes it. 21 tests.

**Measured.** Synthetic set: layer (b) alone recall 0.63 -> 0.71, precision 0.75 -> 0.77
(`broken_text` 8 of 8, no new wrong hit); (a) + (b) 0.79 / 0.75. Gate still fails: 11 misses,
mostly layer (c) short forms. On the 28 stored public papers it adds 8 mentions, all real by my
reading, not the owner's labels (`local/probes/kl_damage_spans.py`). No substring prefilter is
possible, so every text is scanned: 0.28 s against 0.07 s for 1.7 M characters and 13 concepts
(`local/probes/kl_damage_perf.py`); ADR-059 runs it on request, on documents another form picked
(not wired yet). Records: `local/knowledge-proving/baselines/synthetic-*damage.json`.

**Why.** Session 1 of `docs/plans/PLAN_knowledge-layer-next.md` §5; ADR-059 choice 1.

**Rejected.** Accents: no ADR-057 file and no synthetic case. Repairing the stored text: ADR-043
keeps received content verbatim. A plain line break inside a word: it would join any two lines.

**Opens.** KI-82 inside the finder, paging, and each mention naming its layer (ADR-059 choices 5
and 1); then RG-009 with the owner's labels before presence switches over.

## 2026-12-09 — The concept finder can read plurals and possessives, behind a switch (ADR-059 layer a)

**What.** `concept_skeleton.form_matcher(..., inflect=True)` also finds the plural and the
possessive of a form's last word (`neurons`, `neuron's`, `neurons'`, `queries`, `keys`,
`language models`, `Cre's` for a form written `Cre`). The regex only proposes; a match counts when
`keyword_families.stem_candidates` (made public, was `_stem_candidates`) accepts it, so the finder
and the family detector share one rule about plurals. A cased form keeps its case on the word's
base. A new `concept_matchers` builds one concept's matchers for `match_presence` and the scorer,
and with the switch on it drops a form another form already covers (`neurons` beside `neuron`), so
a mention counts once. `match_presence(..., inflect=False)` is the default, and no caller passes
it, so the app does not change. 24 tests are in `tests/unit/test_concept_skeleton.py`.

**Measured** on the synthetic set (`local/public-corpus/eda/kl_score.py synthetic --inflect`, now
using the app's own `concept_matchers` and `FormMatcher.finditer` instead of copying them):
recall 0.63 -> 0.71, precision 0.75 -> 0.73; `plural_possessive` 1.00/1.00; *neuron*, *query* and
*language model* all found. The two new wrong hits are artificial `neurons` under the biological
*neuron* (`homograph_neuron`), as ADR-059's walk-through predicts: telling them apart is decision 3
(the meaning check), not inflection. The gate (all found, none wrong) still fails: 15 misses, mostly
layer (b) damage and layer (c) short forms. Run record:
`local/knowledge-proving/baselines/synthetic-inflect.json`.

**Why.** Session 1 of `docs/plans/PLAN_knowledge-layer-next.md` §5 (ADR-059, accepted 2026-12-08
on `agent/keywords-work-report-000d68`, not yet merged): layer (a) takes *neuron* from 484 to
1,763 mentions on the library (regex counts, indicative), with no word list and no model.

**Rejected.** A stemmer (ADR-059's option): it strips derived words (`neuronal`), which the ADR
counts as a related concept, not a form. Writing every plural form out: `-es` is ambiguous without a
lexicon, which `stem_candidates` already handles. Irregular plurals (`analyses`, `corpora`): left
out by the shared rule; they would need a word list.

**Opens.** Layer (b), extraction damage (`broken_text`: 4 misses), the next step of session 1. The
switch flips in the app only on the owner's yes, after RG-009's labels on *neuron*, *RAG* and *Cre*.
`match_broad_presence`, `definitions`, `epistemics` and `term_signals` still call the plain matcher.

## 2026-12-08 (9) — Haiku 5.5 by default for figures, chat and the reviewer

**What.** `FIGURE_VLM_MODEL`, the Anthropic chat default (`LLM_MODEL`), `REVIEWER_MODEL` and the
desktop's `DEFAULT_CLAUDE_MODEL` default to `claude-haiku-5-5` (was `claude-haiku-4-5`);
`JUDGE_MODEL` stays on Haiku 4.5. `.env.example`, `docs/figures-and-tables.md` and
`docs/performance.md` §1 follow. §1 also gains the keyword hybrid
routes (script narrows, model chooses), priced and scored against Opus on the five trial papers
with a local model. The Docker image was rebuilt from `ba60b37` as a check: it builds
(`uv sync --locked --extra cpu`, 501 s, 3 GB), reports healthy after 43 s and carries torch
2.14.1+cpu, so the torch upgrade did not break it.

**Why.** Haiku 5.5 costs about a tenth of Haiku 4.5 per figure ($7.70 against $82 per 10,000
documents, estimated), accepts the forced `tool_choice` the describer sends and skips thinking on
that call (its migration notes).

Chat and the reviewer move on the owner's choice; the adapters already send no `temperature` and
leave thinking room on newer models (`llm.is_older_claude`).

**Rejected.** Moving the judge too: it is a pinned instrument, and moving it breaks comparison with
every recorded run.
Caching the describer's prefix now: worth a quarter of each call, but it belongs with the first real
run.

**Opens.** No real figure has been described on Haiku 5.5 yet (no paid call): the first run should
read `vlm_call_skipped_reason` on five figures. The reviewer now samples at the default
temperature (Haiku 5.5 refuses one), so its verdicts are less repeatable; chat thinks at effort
`medium` by default, which costs output tokens and first-token time. Neither is measured yet.

---

## 2026-12-08 (8) — LLM tokens per document, by route, in the cost record

**What.** `docs/performance.md` §1 gains *LLM tokens per document*: which indexing and enrichment
steps call a model (only the enrichment runners; all but `describe_figures` default to Ollama),
tokens per document for each, and what the keyword and figure routes cost per document and at
1,000 and 10,000 documents, standard and through the Batches API. §6 records that no Claude
tokenizer count exists yet. Figures are marked measured or estimated: figure crops and their image
tokens measured on the 54 public papers; Node B and the taxonomy proposer measured with Ollama;
Claude-side counts estimated, because no paid call was made (rule 12).

**Why.** Token cost is now a deciding factor between a script and a model for keywords
(ADR-058), and the record held time and disk but no tokens.

**Rejected.** Calling `count_tokens` for exact Claude counts: it is an outbound call carrying
paper text, made without the owner's yes; the estimate is enough to rank routes an order of
magnitude apart. Pricing the subagent route as billed: it runs on a Claude Code plan, so it is
priced as Haiku 5.5 input, an upper figure.

**Opens.** `FIGURE_VLM_MODEL` still defaults to Haiku 4.5, about 10x Haiku 5.5's cost per figure;
a switch needs a check of the forced tool call. Node B's 2,048-token output cap is reached near
14 concepts in one document. The measuring run (`scan_trial.py haiku`, about $0.01) waits on
credit and a yes.

---

## 2026-12-08 (7) — Authors read from the block under the title; years stated past the head

**What.** `metadata_extractor._author_block` reads every name between the title and the abstract:
bold rows with footnote marks, one author per line beside an affiliation and an e-mail, names in
front of their university, capitals with the affiliation after them, a received date before the
names. Marks, ORCID signs, e-mails and code spans separate names; an organisation word ends a
line's names; what follows a line's last e-mail is an affiliation; when any line is bold, roman
lines are affiliations. The block ends at the abstract (or keywords, an editorial block), at a
line of running text, at a plain heading at the title's level after the names, and at a one-word
line before any name. When it finds nothing, the old one-line scan runs as before. A new year tier,
`_YEAR_STATED`, reads a copyright line (*© The Author(s) 2025*) or a full publication date
(*Published online: 12 April 2022*) anywhere in the text when the head states no year, before the
head's loose number. Author truth from the cached OpenAlex records
(`evals/ingestion/truth/metadata/authors.yaml`) and an author and year tally in
`metadata-and-warnings`.

**Why.** Authors were blank on 22 of the 52 public papers and wrong on 4 (a date line, an
affiliation, a citation line, a third row of names): the extractor tried one line near the title
and the names spread over several in shapes it did not take. A fresh index now gives the first
author right on 50 of 52 (2 blank) and the year on 44 (was 40); titles and every other year are
unchanged; `metadata_missing` fires on 4 documents (was 25). Proved first offline, HEAD's module
against the working tree on the cached text of three homes and the 32 text-format files.

**Rejected.** A word list of organisations or countries to tell names from places: the separators
the page prints (marks, e-mails, commas, bold) carry the decision, and the organisation words kept
are the vocabulary of institution names. Reading the stated year ahead of the head's own keyword:
the head's *Published* line is about the document, a later copyright can be a reprint's.
Collecting one-word names outside bold: it lets *London, UK* in.

**Opens.** Space-separated rows stay one entry; *X University of Y* with no separator keeps X with
the name; ACM capitals lines keep the names before the first affiliation; years one year early,
where the head prints both a published and an earlier date, are untouched. Values already stored
are kept: *Re-run… > Metadata* re-reads a document.

---

## 2026-12-08 (6) — Mermaid charts that survive GitHub's renderer

**What.** The five charts (README, `docs/architecture.md` x2, `docs/how-answers-work.md`,
`docs/knowledge-layer.md`) redrawn with lines of at most about 14 characters, one ADR per line,
edge labels of a word or two, and columns (`flowchart LR` over `direction TB` subgraphs) instead
of six-box rows. Same colours and frames as 2026-12-07. Checked in GitHub's own viewer
(`viewscreen.githubusercontent.com`, fed through its message protocol from a github.com page), dark
and light, at the README's 567 px column and at 880 px: no line re-wrapped, nothing shrunk.

**Why.** On GitHub the 2026-12-07 charts lost text. GitHub's mermaid build wraps a label near 14
characters where the local mermaid 11.17.2 does not (*ADR- / 018*, *Write the / answer / ... /
provider*), so boxes grow, the wide charts shrink to fit the column (text about 6 px), the viewer's
zoom buttons cover the last box, and an LR edge label loses its first letter (*f flagged*). The
local render with GitHub's config and page CSS does not show it.

**Rejected.** Keeping the long labels with a mermaid `config` block: GitHub's build is not the
local one, so a setting proven locally proves nothing there. Static SVG images: they would go stale
against the code, which is what the 2026-12-07 redraw was for.

**Opens.** Detail the charts dropped (formats list, CANDIDATE_K, human mode) stays in each
document's prose. A new chart should be checked in GitHub's viewer, not a local render.

## 2026-12-08 (5) — DOCX italic subsections under bold sections

**What.** `extract_docx`: in a document with no heading style, a whole italic short line (the
bold-line shape, `_is_bold_line`) is a `###` subsection when the document has bold-line sections
and the next body paragraph is plain (not a heading, not all bold or all italic, not a table).
`_docx_all_bold` takes `attr="italic"`. Two tests. Text-format measure, all 32 files: DOCX
headings 0.78 -> 0.84, precision 0.89 -> 0.91, every other column of every format unchanged; one
file moved (GffTchad 0.24 -> 0.97, 61 of 63; precision 0.79 -> 0.94).

**Why.** 0.8.1's fast track; the cleaning plan's next 3.

**Rejected.** Every italic short line: nine of the HardwareX template's italic instructions became
headings (its precision 0.96 -> 0.69); each runs into a heading or more italics, which the
follow-on test uses. Italic lines as headings with no bold sections: as likely emphasis.

**Opens.** The four false headings left are R comments starting with `# `, not bold lines (the
report had it wrong): a body line read as a markdown heading by the chunker, every format; the
fix is the owner's call (`\#` would show in passages). Appendix 1 and 4 (16, 24 words) are over
`BOLD_HEADING_MAX_WORDS`. The ODT reader has no italic rule (no ODT in the set needs it).

## 2026-12-08 (4) — EPUB contents pages are not body text

**What.** `extractors._drop_contents_pages`: in an EPUB document, an outermost block with at least
`CONTENTS_MIN_LINKS` (3) links into the book whose words are mostly link text is left out before
the HTML reader runs. Four tests. Text-format measure, all 32 files: EPUB furniture 0.80 -> 0.64,
every other column of every format unchanged. Against the old reader only the five contents
lists go (Opticks prints none), nothing added.

**Why.** 0.8.1's fast track; the cleaning plan's next 1, the contents pages in all six books.

**Rejected.** The same rule for HTML: a *See also* list of relative links reads as navigation, and
"into the page" cannot be checked as exactly as "into the book". A minimum of 2 links: the same
five blocks here, but *see Chapter 2 and Chapter 5* would go.

**Opens.** A chapter's own section list, one link per paragraph (Pressbooks), is still read.

## 2026-12-08 (3) — Hyphens kept from the document's own words, built

**What.** ADR-068's amendment, accepted as recommended and built: `reading.document_words`, the
`by` field on each kept hyphen (`spelled`/`words`), `READING_VERSION` 2, `hyphens_from_words` to
the API and *What indexing found* ("12 hyphens kept (5 inferred)"), 7 tests. The first build
showed two matching faults the probe had hidden by normalising: ligatures in the text layer and
a soft hyphen after the drawn one; both fixed. Fresh homes before (`73a9e41`) and after: joined
116 -> 47, recall 0.979 -> 0.983, no paper worse; passages measure unchanged.

**Why.** 0.9.0's fast-track fixes; the PDF text report's first *Next step*.

**Rejected.** Normalising ligatures in every use of the layer (the page read again keeps them):
only the hyphen pass needs it. Matching a bare soft hyphen: it marks a typesetting break.

**Opens.** A label for TeX-set papers (*frame-work*). Scratch homes `eval-r1-hyphens` (the first
build) and `eval-r1b-hyphens` (this one) kept until the owner says.

## 2026-12-08 (2) — ADR-068 amendment proposed: hyphens from the document's own words

**What.** An amendment to ADR-068's point 1, proposed, not built: a line-end hyphen the page draws
is also kept when both halves occur as words elsewhere in the document and the closed form never
does. Measured on every line-end break of the 18 journal papers, labelled by their XML: real
hyphens kept 140 -> 185 of 221, breaks hyphenated 0 of 552 either way. On the 34 arXiv papers
(no labels) about 14 of its 86 additions are closed words TeX split (*frame-work*), read by eye.

**Why.** The PDF text report's first *Next step*: most of its 116 joined words are hyphens point 1
had no evidence for.

**Rejected.** The closed form absent alone (114 wrong of 552). A veto from other documents'
spelling: it cuts the arXiv slips but makes a reading depend on the library; kept as the seam.

**Opens.** The owner's four points in the amendment; then the build, `READING_VERSION` 2, and the
PDF text and passages measures before and after on a fresh scratch home.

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
