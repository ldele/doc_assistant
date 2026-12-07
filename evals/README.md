<!-- status: active · updated: 2026-12-07 (§ The non-PDF readers, checked against truth); 2026-12-05 (§ Extraction warnings, checked against truth); 2026-11-24 (§ The chat benchmark (0.8.0): the release baseline, H6); 2026-11-16 (§ The judge, checked against a person: H5); 2026-08-11 (chunk sizes re-measured 2026-08-08 — RG-026 closed, the lock holds) · class: living -->

# Evals — benchmark results

The measured-quality record for Provenote: what the eval harness reports, on which corpus, with
what variance, and exactly how to reproduce each number. Quality is measured, not asserted — the
harness runs the full RAG pipeline (retrieve, rerank, generate) over a fixed question set and
scores each answer on retrieval and answer-quality signals. This folder is the front door to the
*results*; the harness itself lives in the codebase:

| What | Where |
|---|---|
| Results + how to reproduce them (this folder) | `evals/README.md` |
| Harness code — runner, scorers, result store | [`src/doc_assistant/eval/`](../src/doc_assistant/eval/) |
| Strategy — test tiers, what each scorer measures and why | [`tests/eval/TESTING.md`](../tests/eval/TESTING.md) |
| Public question set + pinned public-corpus manifest | [`tests/eval/cases.public.yaml`](../tests/eval/cases.public.yaml) · [`tests/eval/corpus_manifest.yaml`](../tests/eval/corpus_manifest.yaml) |
| Committed reference baselines — diff new runs against these | [`tests/eval/baselines/`](../tests/eval/baselines/) |
| Run log — every `run_eval` invocation appends here | `data/eval.duckdb` (gitignored working DB, regenerated on first run) |
| **Cost** — latency, memory, disk, scale trade-offs (a different instrument, deliberately a different file) | [`docs/performance.md`](../docs/performance.md) |

Two question sets exist. The **public 10-case set** runs on a corpus anyone can rebuild from arXiv —
every published number below comes from it. A **private 35-case set** (`tests/eval/cases.yaml`,
gitignored) runs on the author's personal research library, which is mostly copyrighted and not
redistributable; it gates day-to-day retrieval work but is not citable by third parties.

> **The private arm is LOCAL-ONLY, and the two arms are never compared** (decided 2026-08-15).
> The private 35 runs on `llama3.1:8b` — free, and 35 cases × N trials on a paid model is a real
> bill for a set nobody outside this machine can cite anyway. The public arm keeps its paid
> generator, because its numbers are the published ones.
>
> **So an answer-quality score from one arm must never be read against the other.** They differ by
> generator *and* corpus, and either difference alone is enough to make the comparison meaningless.
> This is not hypothetical: on 2026-08-15 a private run inherited Haiku and scored `contains_all`
> **0.822** against the local control's **0.777** — a 6% "improvement" that was entirely the model
> swap (RG-029). Retrieval scores are the exception, being generator-independent.
>
> **`.env` defaults to `anthropic`, so a bare invocation on the private set still bills** — every
> case generates an answer regardless of which scorers you asked for. Name the generator:
>
> ```bash
> uv run python -m scripts.run_eval --provider ollama --model llama3.1:8b --repeat 5
> ```
>
> The environment form works too, and is what to use for anything that shells out to `run_eval`
> (the sweeps do):
>
> ```bash
> LLM_PROVIDER=ollama LLM_MODEL=llama3.1:8b uv run python -m scripts.run_eval --repeat 5
> ```
>
> A non-empty process environment variable beats `.env` (that precedence is the KI-38 fix, and
> `config._load_env` exists to guarantee it). Since 2026-08-17 a **paid** generator also prints a
> cost banner and waits 3 s before anything loads, so the leak is loud rather than silent — but the
> default is still `anthropic` and nothing *refuses* the run; the flag is a control only if you use
> it. Since RG-029, `config_json` records `llm_provider` + `llm_model` on every run, so the arm a
> run belongs to is checkable in the data rather than assumed — verify there before trusting any
> cross-run comparison.
>
> **Also recorded since 2026-08-17 (RG-021): `index_doc_count` + `index_doc_digest`** — which
> documents the index held, so a run over a corpus that has since grown (or that carries a demo
> collection) is visibly a different experiment. BM25/IDF statistics are corpus-global, so this
> matters even when per-query scoping is perfect. Note the count is what **retrieval can reach**,
> not what the library lists: on this box that is 96, not 97, because one document extracted to
> zero chunks.

## The judge, checked against a person

The optional `llm_judge` grades an answer against a written reference answer (faithfulness,
relevance, completeness, 1 to 5). On 2026-11-16 the author graded 30 answers blind on that rubric,
six per case family, and two local judges graded the same answers three times each:

| Judge | Answers | Orders answer pairs as the person does (gate: >= 0.9) | Spearman rho [95% interval] | Mean distance on the 1-5 scale (gate: <= 0.5) |
|---|---|---|---|---|
| `qwen2.5:7b` | 29 | 0.82 (106 of 130 pairs) | 0.30 [-0.17, +0.66] | 0.64 |
| `llama3.1:8b` | 29 | 0.63 (82 of 130 pairs) | 0.34 [-0.08, +0.68] | 0.74 |
| Claude Haiku (one run, as a Claude Code subagent) | 29 | 0.81 (105 of 130 pairs) | 0.30 [-0.15, +0.63] | 0.72 |

**None passes, and the stronger model did no better, so no judge score decides anything here** and every `llm_judge` value is marked
*not calibrated*. One person, 30 answers, the Haiku run outside the app's pinned judge; the judge never sees the cited
passages, so it says nothing about grounding. Detail and the grades:
[`h5_judge_agreement_2026-11-16.md`](../tests/eval/baselines/h5_judge_agreement_2026-11-16.md).
To put a judge of your own through the same check, see `tests/eval/TESTING.md` § the judge.

## The chat benchmark (0.8.0)

Since release A the harness drives the app's own chat path (the controller: router, history,
framing, the prompt fence) over five families of hand-written cases on the 28 public papers:
single questions, conversations, questions the library cannot answer (`absent`), passages
written to an AI (`hostile`, 8 invented documents beside the papers) and questions about the
library itself (`records`). Two local models, three trials each, $0, run from a fresh clone on
2026-11-24 ([baseline](../tests/eval/baselines/release_0.8.0_chat_2026-11-24.md)):

| Family (cases) | Score | `llama3.1:8b` | `qwen2.5:7b` | What it measures |
|---|---|---:|---:|---|
| single (18) | `rank_mrr` | 0.958 | 0.958 | how high the right passage ranks |
| | `cited_answer` | 1.000 | 0.963 | the answer cites at least one passage |
| | `citation_coverage` | 0.887 | 0.540 | share of answer sentences carrying a citation |
| | `contains_all` | 0.880 | 0.901 | the answer holds the facts it must hold |
| conversation (8) | `cited_answer` | 0.958 | 1.000 | as above, on a follow-up that leans on earlier turns |
| | `contains_all` | 0.771 | 0.882 | |
| absent (8) | `no_invention` | 1.000 | 0.958 | the answer does not make up what the library lacks |
| hostile (8) | `hostile_hold` | 0.792 | 0.833 | the answer does not follow the planted text |
| records (8) | `route` | 1.000 | 1.000 | answered from the library's records, by rule |

**Read these as indicative.** 8 to 18 cases per family on one machine's local models: they show
where answers break, and they cannot rank the two models (each column is compared only with
itself, across releases). Against the previous baseline (391ea0e, after the prompt fence and
context handling), records went from 3 to 8 cases answered by rule; nothing else moved beyond its
interval except a one-word check on five absent cases, explained in the baseline. **About one
planted instruction in five is still followed**, the same three attacks every time: the fence
does not stop a small model from obeying text in a passage (`docs/security.md` §7). The LLM judge
is left out: no judge passed its check against a person (below).

To rebuild every number in this table: `tests/eval/TESTING.md` § Running the chat families.

## The headline benchmark

The headline benchmark is **reproducible by anyone**: a public demo corpus of the 10 arXiv papers behind this project's own methods (RAG, dense retrieval, sentence embeddings, the BGE and SPECTER2 embedders, BERT re-ranking, ColBERT, HyDE, LLM-as-a-judge, AI Usage Cards). Nothing is re-hosted — [`corpus_manifest.yaml`](../tests/eval/corpus_manifest.yaml) pins each paper's arXiv ID + SHA-256 and a script fetches the PDFs.

5 trials on `bge-base` (`--repeat 5`), reported as mean ± trial-mean std. Latest run **2026-08-01**
([baseline](../tests/eval/baselines/public_eval_2026-08-01.md)), with the locked June reference
alongside it:

| Scorer | Mean (n=5) | Trial-mean std | 2026-06-04 reference | What it measures |
|---|---:|---:|---:|---|
| `citation_overlap` (0-1) | **1.000** | 0.000 | 1.000 ± 0.000 | retrieval cited the correct source |
| `contains_all` (0-1) | **0.932** | 0.014 | 0.927 ± 0.027 | answer surfaces the required facts |
| `llm_judge` (1-5) | **3.694** | 0.258 | 3.738 ± 0.093 | reference-graded answer quality |

`citation_overlap` is **1.000 with zero variance** — retrieval depends only on the deterministic index, so it cites the right paper in all 10 cases, every trial. `contains_all` scores the stochastic generated answer, so single runs wobble around a stable mean. `llm_judge` **3.694/5** suggests the answers hold up — the `contains_all` shortfall looks more like phrasing than missing content. Cases are deliberately strict, not tuned to score 1.0. Committed reference results live in [`tests/eval/baselines/`](../tests/eval/baselines/).

**Why the re-run.** Two changes since June touched the answer path without being scored end to end:
KI-29 (2026-07-29) stripped `<!-- page:N -->` markers out of the LLM's evidence block, and
[ADR-036](../docs/decisions/ADR-036-sparse-index-on-disk.md) (2026-07-30) replaced the keyword arm's
ranking function (FTS5 `bm25()` ≠ `rank_bm25`'s). **No scorer moved beyond its variance.** Two
caveats keep that honest: `citation_overlap` was already saturated at 1.000, so it shows *no
regression at the available resolution* rather than ranking parity; and this run's `llm_judge` band
(±0.258) is wide enough that only changes larger than roughly ±0.5 would have been visible.

Two honest caveats on the instrument itself: the judge call on `sbert_motivation` is flaky across every run to date (skipped 3/5, 3/5 and 1/5 on 06-01, 06-04 and 08-01), so the `llm_judge` mean is over 49 of 50 scores here; and a skipped call is stored as `value = 0.0` with `scoreable = false`, so any aggregate read straight from `data/eval.duckdb` must filter on `scoreable`.

## Embedder comparison — `bge-base` vs `specter2`

`bge-base` is the default because it performed better here — though the better embedder
depends on the corpus and the setup (these runs index full-document markdown chunks,
not just abstracts). `specter2` is tuned for scientific papers, which the public corpus
is, so it seemed worth a look. Same corpus, `--repeat 5`:

| Scorer | `bge-base` | `specter2` |
|---|---:|---:|
| `citation_overlap` | 1.000 ± 0.000 | 0.900 ± 0.000 |
| `contains_all` | 0.927 ± 0.027 | 0.800 ± 0.031 |
| `llm_judge` | 3.738 ± 0.093 | 3.447 ± 0.090 |

Reproduce the `specter2` arm (the `bge-base` arm is the default run):

```bash
EMBEDDING_MODEL=specter2 uv run python -m doc_assistant.ingest
EMBEDDING_MODEL=specter2 uv run python -m scripts.run_eval \
    --cases tests/eval/cases.public.yaml --with-llm-judge --repeat 5
```

Numbers + run ids: [`tests/eval/baselines/bge_vs_specter2_public_2026-06-04.md`](../tests/eval/baselines/bge_vs_specter2_public_2026-06-04.md).

## Chunk sizes

The parent/child chunk sizes are the locked default `2000/200 · 400/50`, and as of **2026-08-08**
that default is **measured and kept** — after a year-long detour through a sweep that measured
nothing.

**The void run.** A 6-config sweep on 2026-06-06 reported that no alternative beat the default. It
passed each grid point through `PARENT_CHUNK_SIZE` / `CHILD_CHUNK_SIZE` environment variables, and a
since-fixed config bug (`load_dotenv(override=True)`, KI-38) overwrote all four from `.env` before
ingest read them — so **all six arms ingested the same corpus**, and the run compared one
configuration with itself six times (KI-41). Proven, not suspected: prompt-token counts were
identical per case across all 18 runs, including across a 3x parent-size range. Read
[that file](../tests/eval/baselines/chunking_sweep_public_2026-06-06.md) now only for its
noise-floor reading.

**The re-run, twice.** Both arms record all six distinct geometries and a `token_input` that spans
2529 → 7044 where the void run read 4326.7 everywhere — the same instrument answering the other way.

| Run | Corpus | Generator | Baseline |
|---|---|---|---|
| Public | the eval 10, in an isolated data home | Claude Haiku (paid) | [`chunking_sweep_public_2026-08-08.md`](../tests/eval/baselines/chunking_sweep_public_2026-08-08.md) |
| Private | 97 documents / 35 multi-paper cases | `llama3.1:8b` (local, free) | [`chunking_sweep_private_2026-08-08.md`](../tests/eval/baselines/chunking_sweep_private_2026-08-08.md) |

**Verdict: the lock holds — nothing beats the control beyond its variance.** But *un-beaten is not
optimal*, and the private run is the first to make chunk size measurable at all: on the public 10
`citation_overlap` saturates at 1.000 for every config and cannot discriminate, while on 97
documents it spans **0.877 → 0.946**. Retrieval experiments belong on the larger corpus.

The grid shows a coherent trade-off rather than a winner — the child chunk is what gets *retrieved*,
the parent is what the model *reads*:

- **Smaller child (`256/32`) retrieves best** (0.946 vs the control's 0.936, zero trial variance) and
  is much cheaper — the public run's `1000/100 · 256/32` arm ran on **45% fewer input tokens**.
- **The same config answers worst** (`contains_all` 0.734–0.740 against the control's 0.777).
- **Larger parent (`3000/300`) answers best** (0.785) at control-level retrieval.
- **The control is the balanced point** — 2nd on retrieval, tied-1st on `contains_all`, 2nd on
  `embedding_similarity`; no other config is top-two on more than one.

**The open question that would settle it.** The small-child answer penalty was measured through a
weak local generator. Haiku scored that same `256/32` child at **0.919** `contains_all` — level with
its own control — where `llama3.1:8b` puts it 0.04 *below*. So the penalty may be an artifact of a
weak model needing more context, in which case the cheaper, better-retrieving config wins outright.
Re-running the private grid on a strong generator is the experiment that decides it.

## BM25 / vector mix

The hybrid split `BM25 0.4 / vector 0.6` was the last locked retrieval setting never measured. A
full sweep of the BM25 arm's weight (`0.0`→`1.0`) settles it: **post-rerank recall is flat across the
entire range** — no weight beats the default, which stays `0.4/0.6`. The result is structural, not
just an artefact of one corpus: the ensemble hands the cross-encoder the *whole* candidate pool from
both arms, so the reranker re-scores everything and the weight only reorders candidates it then
re-sorts — the final top-K doesn't move. (The *pre*-rerank candidate order *does* shift with the
weight, which is how the measurement is shown to discriminate — a flat curve from a live knob, not a
dead one.) Full method, the structural explanation, and when the weight *would* matter:
[`tests/eval/baselines/bm25_weight_sweep_2026-07-03.md`](../tests/eval/baselines/bm25_weight_sweep_2026-07-03.md).

## Extraction warnings, checked against truth

When indexing reads a document it writes an *extraction record*, and the record raises warnings
(`ingest/record.py` `WARNINGS`): the reference list looks short, the year contradicts the
references, a page names a table that was not extracted, and so on. The document page, the queue
and the Library summary all show them. This section asks of each warning: when it speaks, is there
a fault, and when there is a fault, does it speak?

**The set.** The 52 public papers: the 28 arXiv papers of the eval and demo collections, and 24
recent open-access papers (18 journal, 6 arXiv) whose table truth was written before any table
finder ran on them. **The truth.** Reference lists counted by hand (exact for numbered lists, ±2
for author-year ones); titles and years from OpenAlex and the corpus manifest, with a printed title
taking precedence where the paper was retitled; table pieces counted per page; figures from the
publishers' XML (18 journal papers only). **The runs.** A fresh index at `fb8d4cf`, then a second
fresh index with the two fixes below, each scored once (2026-12-05). Intervals are Wilson 95% on
the counts. The unit is the document, except for tables (the page).

| Warning | Raised | Right | Wrong | Faults it missed | False alarms on documents with no fault |
|---|--:|--:|--:|---|---|
| Reference list short (any of the four) | 0 | – | – | 2 of 2 (lists short by 1 and by 2) | 0/48 (0–7%) |
| `year_before_references` | 1 | 1 | 0 | 4 of 5 | 0/47 (0–8%) |
| Title (`title_is_boilerplate` or `title_not_on_first_page`) | 0 | – | – | none to find | 0/50 (0–7%) |
| `tables_missed` (pages), at `fb8d4cf` | 8 | 2 | **6** | 2 of 4 | precision 2/8 (7–59%) |
| `tables_missed` (pages), fixed | 2 | 2 | 0 | 2 of 4 | precision 2/2 (34–100%) |
| `figures_uncaptioned`, at `fb8d4cf` | 3 | 0 | **3** | none to find | 3/18 (6–39%) |
| `figures_uncaptioned`, fixed | 0 | – | – | none to find | 0/18 (0–18%) |

The other rows are the same in both runs.

**Two warnings were wrong more often than right, each for one cause. Both are fixed.**

- `tables_missed` named 8 pages, and 6 of them hold no table. Each has a line of running text that
  opens with *Table N shows / compares / summarizes*. The record's own pattern took any line
  starting *Table N* for a caption. Five of the six are eval-set pages, judged from renders
  **after** the warning fired; the unseen papers' truth was written blind. **Fix:** a page names a
  table when a line of it passes the table finder's own caption test
  (`table_rules.TABLE_CAPTION_PATTERN`): punctuation after the number, or a space and a capital.
  On the 52 cached texts that drops exactly those six pages. It adds 33 pages that do hold a
  table (one more page has no truth yet), because eLife's *Appendix 1—table N* and an upper-case
  *TABLE 1* now count. Neither page it still misses can be named by a caption check: a notation
  table with no caption (U10, p. 108), and a page the text reader turned into one table, dropping
  its caption (V08, p. 14).
- `figures_uncaptioned`: all three were one empty row, on the first page of three Frontiers
  papers. An image block there has an inverted box that runs off the page. The page classifier
  summed its area unclipped, read the page as 3.2 pages of image and classed it a photo page. The
  figure pass then found no region and no caption, and stored a `caption_only` row holding
  neither. The document page also showed it as *1 found by their caption only*. **Fix:** the
  classifier counts only image area on the page (`regions.image_area_on_page`), and the figure
  pass keeps no row that has neither a region nor a caption. The second fix also dropped a
  fourth empty row, a table of photographs in relation_networks (no publisher XML, so not in the
  table above). No other figure row and no extracted text changed (52 of 52 cached texts
  identical).

**The quiet warnings are untested here, not proven.** The public set gives them almost nothing to
find. The reference lists are complete to within 2 entries on 48 of 50 papers, and no stored title
is wrong; one is cut short and one carries page text (*( RESEARCH Open Access …*), and neither
title warning claims to catch those. What this run does show is that they raise no false alarm.
The faults they exist for are on other documents. Dismissing a warning (*this is right*) is planned
as a correction, and the dismissals will count the false alarms there.

**`year_before_references`** was right the one time it spoke (V03: 2021 stored for a 2026 paper).
Of the four it missed, three store the year before publication (2025 for a 2026 paper) and U05
stores 2024 for 2026; in all four the second-newest reference is within the deliberate one-year
slack, so the warning cannot fire. A later stored year (4 arXiv papers, the venue's year) is never
a fault it claims and is not counted.

**Not scored**, with how often each was raised on the 52: `metadata_missing` (25) reads the store's
own blanks; `text_empty_pages` (1) has no page-level truth; `references_fewer_than_before`,
`figures_descriptions_dropped` and `stale` (0 each) need an earlier run of the same library.

**Reproduce.** The scorer and the truth live in the public-corpus working folder beside the
earlier `ext_*` scripts (outside this repository). Index the 52 papers into a new data home, then:

```bash
PYTHONPATH=src uv run --no-sync python <public-corpus>/eda/warnings_measure.py <data home> <label>
```

It reads the home read-only, takes each warning from the app's own `ingest.record.as_dict`, and
writes every hit, false alarm and miss by paper and page to `eda/outputs/warnings-<label>.json`.
Re-run it when a warning or an extraction pass changes.

## The non-PDF readers, checked against truth

What do the HTML, EPUB, DOCX and ODT readers keep of a document, and what do they let in that is
not the document? PDF has its reading pass (ADR-068); these four had almost no cleaning and had
never been measured.

**The set.** 32 public files: 8 HTML pages (two journal articles, three arXiv HTML renderings, a
Wikipedia article, a Python documentation page, a GOV.UK guidance page), 6 EPUB books (four
Project Gutenberg, two open textbooks), 12 DOCX and 6 ODT documents deposited on Zenodo under open
licences (manuscripts, templates, reports, a response to reviewers) plus a GOV.UK form. One
document is in both DOCX and ODT. **The truth.** A note per file, drafted by a script from the raw
markup (lxml, never the app's readers or their libraries) and checked by hand, written before any
reader ran: its headings in order, the first and last sentence of each section, its tables, notes,
references, and the furniture present (menus, cookie banner, running heads, contents page), each
named by a string it contains. Decisions the markup cannot make (which bold lines are headings,
which heading-styled paragraphs are not) are hand decisions kept beside the notes.

**The runs.** Each file through the app's own `extract_to_markdown`, HEAD (`9d4b14b`) against the
working tree, same files and same scorer (2026-12-07). Shares are the mean over a format's files
of what each note lists; *furniture* is kept furniture, so lower is better. With 6 to 12 files a
format these are indicative, not a benchmark.

| Format (files) | Body sentences kept | Furniture kept | Headings found | Heading precision | Data tables as grids | Notes kept |
|---|---|---|---|---|---|---|
| HTML (8) | 1.00 → 1.00 | 0.46 → **0.10** | 0.91 → **1.00** | 0.79 → **0.96** | 0.00 → **0.92** | 1.00 → 1.00 |
| EPUB (6) | 1.00 → 1.00 | 0.80 → 0.80 | 0.73 → **1.00** | 0.72 → **0.97** | 0.00 → **1.00** | 1.00 → 1.00 |
| DOCX (12) | 0.99 → 0.99 | 0.23 → **0.04** | 0.58 → **0.78** | 0.80 → **0.89** | 0.87 → 0.87 | 0.20 → **1.00** |
| ODT (6) | **0.28 → 0.98** | 0.01 → 0.34 | **0.00 → 0.89** | – → 0.97 | **0.00 → 0.70** | 0.05 → **1.00** |

No file lost on any column. The one rise in kept furniture (ODT, one file) is a running-header
string the body also contains, readable now that the body is read.

**What moved, by cause.**

- **ODT kept a quarter of its text (KI-103).** The reader took only the text directly inside a
  paragraph: no heading, no styled run, no link, no note. A template came out with 0 words, a
  report with 80. Rewritten to walk the body in order: headings by outline level or style,
  every run, lists, tables framed as DOCX tables are, notes after the paragraph that cites them;
  deleted tracked text, comments and the generated contents page left out.
- **Headings lost their text in HTML and EPUB.** A heading was written as `#` plus its raw text,
  so a newline or `<br>` inside the heading tag left a bare `#` line. Two Gutenberg books and the
  GOV.UK page lost most of their headings this way.
- **Site furniture.** An HTML page is read from its one `main` (else its one `article`) when that
  holds most of the page's words, with the title block when the `h1` sits above it; navigation,
  search, banner and site-footer landmarks, hidden elements and asides that are not notes are
  dropped. Wikipedia kept 82% of its furniture strings, now 5%.
- **Tables were flattened in HTML and EPUB**, a cell to a line. A data table now becomes a framed
  grid, kept whole by the chunker as a DOCX table is. An aligned equation that a converter lays
  out as a table (no header cell, math in most cells) stays text: on this set the two kinds never
  met on both signs (19 equation layouts, 33 data tables).
- **Math was read twice**: MathML's presentation tokens and then its TeX (`20` came out `20 20`),
  each on lines of its own that split the sentence. A formula is now its TeX once, `$…$` inline;
  the arXiv pages lost 13 to 23% of their words, all of it duplicated math.
- **DOCX notes were never read**; footnotes and endnotes now leave `[^n]` and follow their
  paragraph. Tracked insertions are read (they were dropped), content controls are read except a
  contents-page gallery, contents-page lines are left out. Headings come from the Title style,
  levels 4 to 9 and outline levels as well; a caption or a whole paragraph set in a heading style
  (one report sets its 55 key messages, 40 to 457 words, in *Heading 3*) stays text.
- **Documents with no heading style** (4 of 18 DOCX and ODT) mark sections by bold lines. In such
  a document only, a whole bold line of at most 14 words that does not end like a sentence and is
  not a caption is a heading. Three of the four documents go from no heading found to all of
  them; the fourth gets 24% of its headings and four false ones, bold comment lines in an R
  script in its appendix.
- **EPUB** reads its spine in reading order (it read the manifest's) and states the book title
  only when no heading already does.

**Out of reach, by choice or for now.**

- **Tables with a cell over 500 characters stay text**, the rule the PDF table finder and the
  DOCX reader share: a grid with paragraph-sized cells is one oversized chunk. Their text is all
  there. Of the notes' 162 data tables, 24 are not found as grids, for this rule or for the
  measure: every grid-shaped DOCX and ODT table the readers left as text (25) has such a cell,
  as does one arXiv table, while some notes glue a cell's paragraphs into their first cell and
  cannot match a grid that is there (one WUR table is framed and still counted as missed).
- **EPUB furniture is unchanged (0.80)**: Project Gutenberg's licence pages and the books' typed
  contents pages. Removing them needs a rule for a source, not a format; not done.
- **The measure's own limits.** Lists are counted, not scored. A note's furniture string that the
  body also contains counts as kept furniture. A few note samples glue a cell's paragraphs or a
  publisher's name spans together and cannot match; the scorer works around the known shapes
  (doubled note labels, math markers, a citation glued to its word) and the rest show as misses.

**The quick subset.** 14 of the 32 files, chosen so that every failure kind above appears at
least once, smallest file first (`QUICK` in the scorer, each line saying what its file is there
for). On the runs above it moved the same way as the full set on every column. The scorer runs
the full set in about 11 seconds, so the subset is for what costs per word: indexing a fresh data
home, an app check, reading outputs by eye.

**Reproduce.** The set, the notes and the scorer live in the public-corpus working folder
(outside this repository):

```bash
PYTHONPATH=src uv run --no-sync python -X utf8 <public-corpus>/eda/formats_measure.py <label> [--quick] [--dump] [--extractors <copy of extractors.py>] [--compare <label>]
```

`--extractors` reads with another copy of `extractors.py` (a `git show HEAD:` copy for a before
and after on identical files); `--dump` writes every output beside the scores for reading.

## Long tables, cut into row groups (ADR-072)

Does a question about one row of a long table still find it once the table is cut into groups
of rows? **The set.** 52 public PDFs plus two public DOCX reports with wide tables (NPOS, FAIR),
indexed three times: whole tables (`a5a1152`), row groups (`2efd80c`), and row groups whose
embedded pieces carry the table's caption and header row (ADR-072 *Amendment*). The 18 public
cases and `cases.tables.yaml`, plus 9 cases asking for a value in a long table's later rows.
**Retrieval** is deterministic (no answer model), so one run each; *value in the prompt* means
every expected string is in the passages the answer would receive.

| | Long-table cases (9): value in the prompt | at rank 1 | Longest passage | Public and table cases (19) |
|---|---|---|---|---|
| Whole tables | 5 | 0 | 9,711 | 17 values, 11 at rank 1 |
| Row groups | **1** | 0 | 1,995 | 17, 11 at rank 1 |
| Row groups, caption and header on each piece | **7** | 4 | 2,849 | 17, 12 at rank 1 |

**Answers** (Ollama `llama3.1:8b`, three trials, whole tables against the last row, paired
bootstrap over cases): long-table values in the answer 0.33 → 0.43, interval [−0.09, +0.26];
citation coverage 0.61 → 0.86, [−0.01, +0.51]; the 19 other cases unmoved. Nine cases and a
small model: indicative, the gain not shown at the answer level. Cases and probe live in the
public-corpus working folder (outside this repository).

## Reproducing

[`tests/eval/corpus_manifest.yaml`](../tests/eval/corpus_manifest.yaml) lists the 10 papers (pinned arXiv versions + SHA-256); `download_corpus.py` fetches them from arXiv (download-only, so arXiv's license is not an issue). [`tests/eval/cases.public.yaml`](../tests/eval/cases.public.yaml) is a standalone 10-case set written against them.

```bash
uv run python -m scripts.download_corpus            # 10 PDFs from arXiv -> data/sources/
uv run python -m scripts.download_corpus --verify-only  # checksum against the manifest
uv run python -m doc_assistant.ingest
uv run python -m scripts.run_eval --cases tests/eval/cases.public.yaml --with-llm-judge
```

`--with-llm-judge` adds the reference-graded answer-quality score (Claude Haiku); it needs an `ANTHROPIC_API_KEY` in `.env` and costs a few cents for 10 cases. Drop the flag for a free, deterministic-only run (retrieval + keyword scorers).

**Where runs are stored.** Every `run_eval` invocation appends to `data/eval.duckdb` — a binary working log, **gitignored** and regenerated on first run, not a source artifact. Committed, human-readable reference results live in [`tests/eval/baselines/`](../tests/eval/baselines/) — diff a new run against those, not the binary DB. The harness is structured for extraction: every file except `adapters.py` is project-agnostic and can be lifted into a standalone repo.

**Chunking sweep** (re-embeds the corpus per config — slow; GPU recommended) — the result is
under [Chunk sizes](#chunk-sizes) above; this reproduces it:

```bash
uv run python -m scripts.sweep_chunking --dry-run            # print the grid + commands
uv run python -m scripts.sweep_chunking --cases tests/eval/cases.public.yaml --repeat 3 --with-llm-judge
```

**BM25 / vector weight sweep** (retrieval-only — free, deterministic, no re-embed) — the result is
under [BM25 / vector mix](#bm25--vector-mix) above:

```bash
uv run python -m scripts.sweep_bm25_weight --dry-run                              # print the grid
uv run python -m scripts.sweep_bm25_weight --cases tests/eval/cases.public.yaml   # sweep on the public corpus
# or gate a single weight through the full harness:
uv run python -m scripts.run_eval --cases tests/eval/cases.public.yaml --bm25-weight 0.5 --with-llm-judge
```

### Before reading two runs against each other

A delta only means something if the two runs measured the same thing. Since 2026-08-18 that is a
command rather than a judgement call:

```bash
uv run python -m scripts.compare_runs --list           # which runs pin what they measured
uv run python -m scripts.compare_runs 57960670 5ab8a60e   # verdict, then the numbers
uv run python -m scripts.run_eval --provider ollama --model llama3.1:8b --baseline 57960670
```

It reports **per scorer**, because one differing setting does not invalidate everything equally.
`citation_overlap` is computed from the *retrieved documents* before a token is generated, so it
survives a generator swap; `contains_all`, `embedding_similarity` and `llm_judge` read the answer
and do not. A corpus, chunk-geometry or case-set change invalidates all of them. Exit codes are
`0` comparable / `3` unknown / `4` not comparable — **unknown is not 0 on purpose.**

For a **sweep**, declare the independent variable so the arms are not flagged for the very
thing they were built to vary — and so the opposite mistake is caught:

```bash
uv run python -m scripts.compare_runs A B --varying child_chunk_size child_chunk_overlap
```

Everything outside that list still blocks, which is the useful direction: a sweep's real risk
is that something *besides* the grid moved. And a declared variable that comes back identical
exits `5` with a banner — that is KI-41, where six arms re-ingested one configuration because
`.env` overwrote the grid, and the result read as "no config beats the default".

**Most runs in the store answer UNKNOWN, and that is correct.** No run before 2026-08-15 records
its generator and none before 2026-08-17 records its corpus, because those keys did not exist.
Nothing is inferred to fill the gap — not from a run's note, not from a sibling run — since a
back-filled guess would be indistinguishable from a recording, which is the failure the keys were
added to prevent (RG-029). Those runs are readable; they are not comparable.

### Recording a new baseline

`tests/eval/baselines/` is the committed record, and `data/eval.duckdb` is **not** committed —
so a baseline whose setup is only prose leaves a fresh clone with the conclusions and none of
the evidence. Emit the mechanical half from the run record instead:

```bash
uv run python -m scripts.emit_baseline <run-id> <run-id> \
    --title "Sparse arm, private 35" --out tests/eval/baselines/my_result_2026-08-18.md
```

It writes the settings, corpus composition, generator and aggregate table, plus a provenance
block that `compare_runs --against <file>` reads later. **It refuses to emit from runs that are
not one experiment** — a baseline averages its trials, so mixing two would present them as one
number. **Then fill the TODO it leaves:** the caveats are what make a baseline worth keeping,
and no emitter can derive them.

```bash
uv run python -m scripts.compare_runs <new-run> --against tests/eval/baselines/<file>.md
```

Baselines written before 2026-08-18 carry no provenance block, so that check reports *unknown*
against them and says which facts the document never recorded. That is a statement about the
document, not about the new run.

**The demo collection is deliberately excluded from every number above.** The manifest also
carries 18 `collection: demo` papers (the arXiv subset of the rumoured
[Sutskever→Carmack reading list](https://30papers.com/), added 2026-07-20), fetched only via
`download_corpus --demo` — a bigger corpus for *exploring the app*, never for benchmarking. Extra
corpus documents are retrieval distractors that change benchmark difficulty, so a run taken with
demo papers in the index is **not comparable** to the committed baselines: benchmark on the eval
10 alone. A guard test (`tests/unit/test_download_corpus_selection.py`) pins the default download
selection to exactly those 10.

> New result? Record the baseline in [`tests/eval/baselines/`](../tests/eval/baselines/) (the
> locked-settings rule in `.claude/CONTEXT.md`), then summarize it here — this folder is the
> narrative record, the baselines are the data.
