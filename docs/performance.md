<!-- status: active · updated: 2027-01-01 (the graph counts every form, now measured at 10,000 documents; *Mentions* and the concept search sped up); 2026-12-27 (what one PDF reader takes of the machine, and the thread cap); 2026-12-25 (*Needs a look* at 10,000 documents); 2026-12-24 (the knowledge layer measured to 10,000 documents, KI-18 and KI-19); 2026-12-24 (charts of many separate marks); 2026-12-24 (one embedding model for asking and indexing, KI-84; the missing-files check); 2026-12-24 (one runner renamed in a row); 2026-12-24 (§1: search inside chats, and documents by meaning); 2026-12-24 (references matched through a word index); 2026-12-21 (the Library list drawn near the view); 2026-12-20 (the reranker scores 8 passages at a time on the processor); 2026-12-20 (the reranker loads while a question is typed, and where the rest of a search goes); 2026-12-20 (the known issues are public, ADR-074); 2026-12-19 (the engine answers before the library is open); 2026-12-08 (§1: the figure default moves to Haiku 5.5; keyword hybrids priced and scored; LLM tokens per document, by route, with the cost at 1,000 and 10,000 documents; §6: no Claude token count yet); 2026-12-04 (§1 and §2: the test suite, timed and sped up; CI's parallel time read back); 2026-12-03 (§2: the finder's speed pass gets its ledger row); 2026-12-02 (ADR-071's table splice on the installed build, 52 public papers, then the finder halved); 2026-11-28 (the 0.9.0 indexing passes on the installed build; 2026-11-05: the library summary and the document list at 10,000 documents, measured on an invented library; 2026-11-01: ADR-056 moves every format's fingerprint once; 2026-09-10: scale-review path moved to docs/archive/local/, ADR-051) · class: living -->

# Performance, cost and scale — the measured record

**What this file is.** One home for what the app *costs* to run: launch time, per-turn latency,
ingest throughput, memory, disk, and the trade each optimisation made to get there. It also carries
the knob inventory — what a user can change today, and what changing it would cost.

**What it is not.** It is not the *quality* record. Retrieval and answer quality live in
[`evals/README.md`](../evals/README.md) and are measured by a different instrument (the eval harness
over a fixed question set). The split is deliberate: one home per number, so nothing drifts between
two copies. Quality answers "is the answer right"; this file answers "what did it cost, and what
happens at 10x".

| Looking for | Go to |
|---|---|
| Retrieval / answer quality, scorers, the public benchmark | [`evals/README.md`](../evals/README.md) |
| Raw dated measurement runs (append-only, never edited) | [`tests/eval/baselines/`](../tests/eval/baselines/) |
| The enrichment layer's scale audit (hot paths, tuned constants) | [`archive/local/REVIEW_2026-07-19_scale-robustness.md`](archive/local/REVIEW_2026-07-19_scale-robustness.md) |
| Why a given design was chosen | [`decisions.md`](decisions.md) (ADR index) |
| Open weaknesses and measurement debt | [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md) · `.claude/RIGOR_TODO.md` (local-only) |

**Three rules for every number below.**

1. **Every figure carries its corpus and its device.** The current corpus is **97 documents /
   33,105 parent-child chunks** on an **RTX 4070 (`cu130` wheel)**, Windows 11, Python 3.12.3.
   A CPU box is a different machine with different numbers, and so is a 1,000-document corpus.
2. **Quote ratios, not absolutes, for anything I/O-bound.** The same whole-store read measured
   **1.06 s** and **5.39 s** on the same unchanged store hours apart: the OS file cache dominates
   (ADR-035). Interleaved A/B ratios survive that; single absolutes do not.
3. **Projections are labelled as projections.** Everything past 97 documents in this file is a
   linear extrapolation from one corpus on one box. No scale run has ever been performed.

---

## 1. What it costs today

Sources: [`stage_profile_2026-07-28.md`](../tests/eval/baselines/stage_profile_2026-07-28.md) (CPU),
[`stage_profile_2026-07-29.md`](../tests/eval/baselines/stage_profile_2026-07-29.md) (same box, GPU),
[`memory_and_lazy_reranker_2026-07-30.md`](../tests/eval/baselines/memory_and_lazy_reranker_2026-07-30.md),
[`sparse_index_2026-07-30.md`](../tests/eval/baselines/sparse_index_2026-07-30.md) (the on-disk arm).

### Launch (paid once per backend start)

| | Cost | Scales with |
|---|---:|---|
| Python imports (torch, langchain, sentence-transformers) | ~6.8 s | nothing |
| Embedder weights | ~2.4 s | nothing |
| Chroma open | ~10 ms | nothing |
| Sparse arm: scan chunk ids + open the on-disk index | **~0.2 s + ~0** (ADR-036) | the id scan does |
| ⇒ what it replaced: whole-store read + tokenise + build | 1.67 s live · ~0.7 s from the snapshot ¹ | the corpus |
| Reranker weights | **not at launch any more** (lazy) | nothing |
| **Cold launch, fresh process** | **12.10 s** (GPU) · 11.7 s (CPU) · 16.1 s before the lazy reranker | now essentially all constants |

**The engine answers before the library is open** (ADR-062 choice 8, 2026-12-19). Seconds from
start, four alternating pairs on a busy machine over the same small scratch library, development
engine:

| | Before | After |
|---|---|---|
| First answer on the port | 30.3 · 21.0 · 35.1 · 21.4 (when the library opened) | **4.7 · 2.7 · 2.7 · 2.1** |
| Provider setup answers | with the library | **7.5 · 5.5 · 5.3 · 4.7** |
| Library open | 30.3 · 21.0 · 35.1 · 21.4 | 29.8 · 24.6 · 22.0 · 21.3 |

The library opens no sooner; the wait no longer covers the parts that do not need it. Not measured
in the installed build.

Pipeline construction alone (the part after imports) measured **4.53 s → 2.79 s** when the sparse
arm moved on disk.

¹ The snapshot figure is **derived**, not measured as one number: the chunk-id read that fingerprints
the cache (0.221 s) plus the cached load (~0.50 s), both measured in ADR-035's option table. What was
measured end to end is the **ratio**, cache off vs on, interleaved over 4 rounds: **2.7x**.

The first launch after a boot can cost roughly double: the first `get_embeddings()` of a session has
measured ~35 s against ~2.4 s warm. That is the file cache, not the code.

### Per turn (retrieval only; generation is provider-bound and measured separately)

| Stage | GPU | CPU |
|---|---:|---:|
| Embed the question | 5.8 ms | 16.5 ms |
| Vector search (k=20) | 135 ms | 179 ms |
| Sparse search (k=20) | **27.4 ms** on disk · 66.6 ms in RAM | 28 ms (in RAM) |
| Ensemble (both arms + fusion) | 162 ms | 228 ms |
| **`retrieve_with_scores` (retrieve + rerank + parent expand)** | **279 ms** on disk · 336 ms in RAM | 907 ms (in RAM) |
| ⇒ cross-encoder rerank + expand, by difference | ~134 ms (45%) | ~680 ms (75%) |
| **First question of a session pays, on top** (nothing since 2026-12-20, if it took a few seconds to type) | **~5.0-5.3 s** | ~3.7 s |

**The reranker loads while the question is typed, measured 2026-12-20.** Seconds from the question
being sent to the passages found, each in a fresh engine (development, CPU only), the same question
on the 28 public papers, eight runs an arm, the arms interleaved:

| | Median | Range |
|---|---:|---|
| Loaded by the question, as before | 8.96 | 8.34-12.09 |
| Loading began 6 s before | **5.82** | 5.20-8.83 |
| Loading began 1 s before | 8.92 | 7.84-22.08 |

So a question typed in a second gains nothing that shows. The engine was ready after 18 s in every
arm, and the passages and scores of four questions are identical to the code before. Once loaded, the
first question costs what the next ones do (2.8, 2.8 and 2.4 s in one engine). The machine was in use
for other work, so the absolute times move by up to a factor of two between runs.

**Where the rest goes (CPU).** Of that question's 4.4 s after the load, 4.2 s is the reranker's
scoring and 0.2 s both searches. Scoring is slowed by padding: passages are scored 32 at a time, each
padded to the longest of its batch, and one passage of 280 tokens among passages of about 100 doubles
the time. Scoring 8 at a time takes 0.89 s instead of 1.13 s at the median (12 questions, 3 passes
each); the order of the passages was the same in all 36, the scores differing by 7e-7 at most.

**Changed the same day: 8 at a time on the processor** (`RERANK_CPU_BATCH`). Through the whole search
(`retrieve_with_scores`), the same 12 questions, 3 passes a size, interleaved, in one engine: **1.22 s**
at the median against 1.42 s at 32, a pass of the 12 in 14.8 s against 18.9 s. The same passages came
back in the same order in every pass; the recorded scores move by 3e-7 at most. A graphics card keeps
the library's 32: one run there also favoured 8 (0.32 s against 0.44 s for the scoring, same order in
all 36), but the card was busy with another program, so it is not changed on that evidence.

### The search window (2026-12-24)

**Inside chats** (`services/chat_search.py`): no index, every answer is read. On a made-up store of
2,000 chats, 10,000 turns of about 6,000 characters (a 125 MB file), best of repeated runs,
in the service itself:

| Asked for | Time |
|---|---:|
| a word most answers hold | 4 to 10 ms (the walk stops at nine chats) |
| two words together | 155 to 170 ms |
| a word a few answers hold | 190 ms |
| nothing matches | 300 ms |
| a word with an accent | 240 to 450 ms |
| three single letters (the worst found) | 800 to 850 ms |
| the first search of a new process, code and file not yet in memory | 2.5 to 3.4 s |

It grows with the text of the chats, not with the library. The window asks once typing has rested
200 ms and drops the request when the words change.

**Documents by meaning** (`library/by_meaning.py`): one look at the vector store, the same one a
question's vector arm makes. On 28 public papers (6,850 chunks): about 90 ms for 50 passages, 130 ms
for the second look at 400, 745 ms for the first of a process. Not measured on a large library.

### Ingest (per document)

| Stage | Cost | Notes |
|---|---:|---|
| Re-scan an unchanged document | **0.4 ms** | content-cached + hash-deduped; a re-ingest is effectively free |
| Extract PDF → markdown, cold | **14.7 s mean** (5.7-36.7 s) | **not a GPU workload**; the dominant per-document cost |
| Chunk parent-child | ~5-8 ms | |
| Embed | **3.8 ms/chunk** (GPU) · 31.6 ms/chunk (CPU) | ~4.0 child chunks per 1,000 characters |
| ⇒ **embed ≈ 15 ms per 1,000 characters of text** | | file size in MB is the **wrong** predictor; characters is the right one |
| Full re-embed of the corpus | **~2.1 min** (GPU) · ~17 min (CPU) | forced by any change to stored chunk text |
| Indexing's whole-document passes (0.9.0): figures + table splice + references | **0.2-0.7 s** per paper, installed build · 1.5-2 s dev venv | PDF only; see below |
| ADR-071's table splice alone, installed build | **0.28 s median**, 0.45 s mean, 0.07-4.7 s per paper (52 papers) | about 1.2 % of indexing; paid on pages with no table too, see below |
| ADR-071's table splice after the finder reads each page's drawings once (dev venv) | **0.11 s median**, 0.17 s mean, 0.02-1.3 s per paper (52 papers) | was 0.18 s median, 0.35 s mean, up to 4.7 s on the same run; same output on every page |

**The 0.9.0 passes, measured 2026-11-28** (`docs/specs/ingestion-record.md`). The frozen build on
torch 2.14.1+cpu, a new data home, the three public RG-012 papers (5-11 pages): figures 0.03-0.11 s,
the table splice 0.16-0.56 s, references 0.01 s per paper; the whole run of three took 39 s. The
dev venv on three other public papers (2026-11-27): figures 0.35-0.53 s, splice 0.75-1.60 s,
references 0.02-0.06 s. **Six papers, all short**, so this bounds the cost and does not average it.
The splice scales with the pages that name a table, figures with the pages that carry one. At
10,000 papers, 0.2-2 s each adds roughly 0.5-5.5 hours next to the text extraction above (14.7 s
mean, about 41 hours), against session 2's estimate of 5 s per document (about 14 hours). A book
with hundreds of pages was not measured.

**ADR-071's table splice, measured 2026-12-02** on the installed build: the engine frozen from
`6f75916` (torch 2.14.1+cpu), a new data home, the 52 public-corpus papers (1,057 pages, median 15,
longest 115). All 52 indexed, 0 errors, in 1,958 s (about 38 s a paper, CPU embedding included);
the frozen build extracts serially. The splice, from each document's `.tables.json`: median
0.28 s, mean 0.45 s, 0.07-4.7 s, 23.6 s in all, so about 1.2 % of the run. Per page: median
0.018 s, at most 0.26 s. The dev venv gives the same times paper by paper. **The slow papers are
papers full of plots, not papers full of tables:** `relational_rnn_santoro_2018` (18 pages, 2 read
for tables) takes 4.7 s. On a page with no table caption the finder still builds every candidate
box, to see whether a table carries on from the page before, and `_is_chart` re-reads the page's
drawings once per box (29 `get_drawings` calls for 18 pages; 6 of 8.8 s under the profiler). At
10,000 papers the mean gives about 1.25 hours next to about 41 hours of text extraction.

### What each stage costs, as a share — the portable version

**Read this table for the shape, not the seconds.** Absolute times depend on the machine, the
document and whether OCR fires; the *ratios* between stages have held across every measurement so
far and are what should inform a design decision.

The reference unit is **one 30-page digital PDF** — a typical journal article or preprint, which is
what this corpus mostly holds (97 documents, 2,859 pages, ~30 pages each).

| Stage | Share of a first ingest | Order of magnitude | Scales with |
|---|---:|---|---|
| **PDF → markdown** | **~90%** | tens of seconds | **pages** (r=+0.73), not bytes (r=+0.37) |
| Embedding | ~5% | seconds | characters of text (~4 child chunks per 1,000 chars) |
| Figure detection | ~1% | sub-second | pages (renders each at `FIGURE_RENDER_DPI`) |
| Citation extraction | ~1% | sub-second | references per document |
| Epistemics · keywords · doc-vectors · gaps | <1% each | milliseconds | corpus for keywords/doc-vectors (see below) |
| Chunking | ~0% | milliseconds | characters |
| **Metadata** | **~0%** | milliseconds | nothing much — it is the cheapest stage by three orders of magnitude |
| *Figure VLM description* | *separate* | *seconds per figure, and money* | *figures; a paid pass, run on demand* |

**Four things this table is for.**

1. **Extraction is the only stage worth optimising.** Everything else combined is ~3 s against its
   ~34 s. A change that halves metadata cost saves nothing anyone can perceive; a change that
   halves extraction halves ingest.
2. **Estimate with pages, never megabytes.** Measured: a 15.4 MB / 20-page paper took 20.5 s while
   a 4.8 MB / 22-page one took 37.4 s. File size is close to useless as a predictor.
3. **OCR roughly doubles extraction.** A/B on this corpus: 1.4x–2.8x slower for +0% to +8% text —
   on one arXiv preprint, **11 extra seconds for 3 extra characters**. It fires far more than
   expected (87 of 97 documents, 1,128 of 2,859 pages) because `pymupdf4llm` finds a `tesseract`
   binary on PATH (KI-47).
4. **Two passes are corpus-global by construction** — `extract_keywords` and `compute_doc_vectors`
   recompute over the whole library, so adding one document to a 10,000-document corpus still pays
   a whole-corpus pass. That is the scaling problem, and it is not solved by making them faster.

**Indicative absolutes on the reference machine** (Windows, 28 logical cores, RTX + `cu130`, warm
model): a 30-page digital PDF costs **~15 s without OCR, ~35 s with**. A 300-page scanned book is
minutes, dominated entirely by OCR. A `.txt` or `.md` file is milliseconds — it skips extraction
altogether.

**A re-ingest is the worst case and should be rare.** An unchanged document re-scans in ~0.4 ms
because the extraction cache answers first; the per-format fingerprint (KI-48) exists so that an
unrelated change cannot invalidate that cache for every format at once. **ADR-056 is the one
exception so far:** its ignore list reaches extraction through `extract_to_markdown`, which every
format's fingerprint walks, so it re-reads every document once, not only the PDFs. The pass itself
costs about 1 s per PDF (106 s over 104 PDFs). Upgrading a cache in place is that ADR's *Must
revisit*.

#### Parallel extraction — measured, and more modest than it looks

Extraction is per-document and independent, so it is warmed in parallel before the serial loop
(`ingest.workers`). **16 documents, 28 logical cores, cold cache each round:**

| workers | wall | speedup |
|---:|---:|---:|
| 1 (serial) | 367.7 s | 1.00x |
| **2** | 250.1 s | **1.47x** |
| 4 | 218.8 s | 1.68x |
| 7 | 212.1 s | 1.73x |
| 14 | 211.1 s | 1.74x |

Two workers buy 85% of the gain, which is why the default budget is `light`. **This table predates
the thread cap below.** It was read as "2 cores instead of 14", and that was wrong: it counted
processes, and each one took most of the machine. Why it flattens was not established: the slowest
document was 50 s, far under the 211 s floor, and `OMP_THREAD_LIMIT=1` did not help (225 s against
217 s). The curve has not been measured again since; until it is, project a large ingest at **~1.5x**.

#### What one reader takes of the machine (2026-12-27)

PyMuPDF4LLM finds the parts of a page with a small ONNX model. PyMuPDF opens it with no thread limit,
so each process that reads PDFs got a thread per physical core, and those threads spin while they wait
for the next page. Since 2026-12-27 the model has one thread (`ingest.workers.limit_layout_threads`).

Four short public papers (31 pages, OCR on), new cache each time, i7-14700K (20 cores, 28 logical
processors), dev venv, one arm at a time, two runs each. CPU is summed over every process of the run:

| | wall | CPU time | cores used |
|---|---:|---:|---:|
| Serial, before | 28.3 · 26.7 s | 400 · 394 s | **14.1 · 14.7** |
| Serial, after | 32.1 · 22.3 s | 28 · 25 s | **0.9 · 1.1** |
| 2 workers, before | 54.7 · 36.0 s | 456 · 440 s | **8.3 · 12.3** |
| 2 workers, after | 29.3 · 41.5 s | 68 · 70 s | **2.3 · 1.7** |

**About 15 times less processor time for the same text, and no clear change in wall time.** Read the
wall times loosely: other programs were using 8 to 22 logical processors meanwhile, and the slower run
of each pair is the one with more of them. CPU time and cores do not depend on that nearly as much.

**The text is the same on every one of the 1,057 pages of the 52 public papers**, read once each way with OCR on.
That run was held to 7 of the 28 logical processors: 2,445 s without the limit, 1,038 s with it, so on a
small or busy machine the limit also saves time. One run, the unlimited read always first.

On so short a batch two workers are no faster than one reader: starting them costs about 20 s of CPU
each. A longer batch has not been measured with the cap.

**Priority.** A process that does nothing but index (an extraction worker, `python -m
doc_assistant.ingest`) also runs below normal priority. **The app's engine does not, on purpose.**
PyMuPDF keeps Python's lock while it reads, so a low-priority reader that the system does not schedule
also stops the thread that answers a question. Measured on two cores kept busy by other work: that
thread was held up 5.5 s at worst and the reader finished no page, against 0.2 s and 11 pages at normal
priority. The installed app reads PDFs in its engine, so there the thread cap is what bounds it.

**Not covered:** embedding on the processor (the installed build) still uses the threads PyTorch picks.

### Enrichment sidecars (CPU-bound by nature; figures pre-date the GPU wheel)

| Runner | Whole corpus | Scoped to one document |
|---|---:|---:|
| `extract_doc_metadata` (`enrich_metadata` since 2026-12-24) | 0.58 s | per-document by nature |
| `build_gaps` | 0.81 s | no flag (full recompute) |
| `compute_doc_vectors` | 2.88 s | filters the report only |
| `extract_keywords` | 4.14 s | **saves 4%** (corpus TF-IDF is global by construction) |
| `compute_epistemics` | 5.61 s | no flag (full recompute) |
| `extract_citations` | **54.1 s** | **7.4 s** (since KI-30) |

### LLM tokens per document (2026-12-08)

**Indexing itself spends no LLM token.** Extraction, chunking, embedding (bge-base, local), the
reranker (local), figure detection, the table splice, references, metadata (`metadata_enrich`,
heuristic) and TF-IDF keywords are local code or local models. Tokens are spent only by the
enrichment runners, each a separate command, and all but one default to a local Ollama model
(`config.py`: `*_LLM_PROVIDER = "ollama"`). **M** = measured, **E** = estimated; no paid call was
made for this table (CONTEXT rule 12), so no Claude-tokenizer count exists yet.

| Step (runner) | Calls | Default model | Tokens per document | Kind |
|---|---|---|---|---|
| Figure description (`describe_figures`) | 1 per eligible figure | **Claude Haiku 5.5 since 2026-12-08** (was 4.5), paid, Anthropic-only | ~4,100 in / ~720 out on Haiku 5.5 (2.89 eligible figures × ~1,410 in, ~250 out; ~4,600 in on 4.5) | E, built on M inputs |
| ⇒ of which image tokens | | | 474 per figure mean, 304 median, 1,911 max | M (patch rule on the crops) |
| Keyword scan (ADR-058 `kwscan-v1`, trial only, not in the app) | 1 | Haiku 5.5 planned | ~6,000 in / 1,000–3,000 out | E; local tokenizers M: 4,469–6,128 in |
| Relation/stance, Node B (`build_concept_skeleton`) | 1 per document with ≥2 concepts | Ollama llama3.1:8b | 286–571 in (mean 370) / 25–618 out (mean 192); 2.7–11.6 s a call | M (Ollama) |
| Taxonomy placement (`propose_taxonomy`) | 2 per unclassified document | Ollama qwen3.5:9b | ~674 in (stage 1: 336–471, mean 374; stage 2: 227–415, mean 300) / ~33 out; ~6 s for both | M (Ollama) |
| Gap suggestions, concept curation, wiki | per concept / per batch of 25 labels / per topic | Ollama (wiki, gaps); `LLM_PROVIDER` (curation) | not per document: they scale with the vocabulary and the topics | — |

**How each figure was obtained.** *Figures:* the 54 public papers in a scratch home
(`local/homes/eval-r1b-hyphens`): 302 figures, 288 with a crop, **156 eligible** after the gate
(caption under 300 characters, at most 30 per document): 2.89 per document, median 2, max 12.
Image tokens are the vision page's rule, ⌈w/28⌉×⌈h/28⌉ after the tier's resize (1,568 px and
1,568 tokens on Haiku 4.5; 2,576 px and 4,784 on 4.7+ models), on each crop's real size; the two
tiers differ by 2% on these crops (474 vs 484 mean). Text per call is estimated from its
characters: prompt 283 + caption 155 mean (~120 tokens), the tool schema 1,421 (~400) and the
forced-tool system prompt the pricing page lists (588 on Haiku 4.5, 406 on Haiku 5.5). Output is
estimated from the stored descriptions in the dev library (mean 709 characters, ~250 tokens with
the JSON keys). The 2026-08-08 entry's "≈$0.002 per figure" counted the image alone; with the
schema and the system prompt it is ≈$0.0028 on Haiku 4.5. *Keywords:* the five public papers of
the 2026-12-08 trial (`local/keyword-extraction-trial/`, worktree `keywords-work-report-000d68`):
Ollama's `prompt_eval_count` for the same input, qwen2.5:7b 4,653–6,128 and llama3.1:8b 4,469–5,953;
Claude's 4.7+ tokenizer gives about 30% more tokens than its older one (pricing page), hence
~6,000. Output: Claude's answers in the trial are 2,567–3,760 characters of JSON (~1,000 tokens),
and Haiku 5.5 thinks by default (adaptive, effort `medium`), billed as output: 3,000 allows for
it, 16,000 (`max_tokens` in `scan_trial.py`) is the ceiling.

**What each route costs per document** (prices: platform.claude.com pricing page, read
2026-12-08; standard / Batches API, which halves every token, cache reads and writes included):

| Route | Tokens per document | Per document | 1,000 documents | 10,000 documents | Kind |
|---|---|---:|---:|---:|---|
| TF-IDF keywords (`extract_keywords`) | 0 | $0 | $0 (corpus pass 4.14 s at 97 docs) | $0, but a whole-corpus pass on every add | M |
| Keyword scan, Haiku 5.5 direct call | ~6,000 in / 1,000–3,000 out | $0.0011–0.0021 · batch $0.0006–0.0011 | $1.10–2.10 · $0.55–1.05 | **$11–21 · $5.50–10.50** | E |
| ⇒ same, every answer at the 16,000 cap | 6,000 / 16,000 | $0.0086 · $0.0043 | $8.60 · $4.30 | $86 · $43 | E (ceiling) |
| Keyword scan, Sonnet 5.5 | same | $0.022–0.042 · $0.011–0.021 | $22–42 · $11–21 | $220–420 · $110–210 | E |
| Keyword scan, Opus 5.5 | same | $0.044–0.084 · $0.022–0.042 | $44–84 · $22–42 | $440–840 · $220–420 | E |
| Keyword scan through a Claude Code subagent | **92,000–98,000** per paper, 25–46 s | ≤$0.0098 at Haiku 5.5 input rates; no Batches | ≤$9.80 | ≤$98 (0.92–0.98 billion tokens), and ~70–130 hours at 25–46 s each | tokens M (trial), $ E |
| Keyword scan, local Ollama | 0 API tokens (4,469–6,128 prompt) | $0 | $0, ~3.7 h (qwen) | $0, **~37 h qwen2.5:7b** (13.4 s mean) · ~56 h llama3.1:8b (20.3 s) | M (RTX 4070) |
| Keyword hybrid H2, local qwen2.5:7b: the script narrows (front matter + TF-IDF candidates), the model chooses | 0 API tokens (1,518–2,149 prompt, mean 1,799; 284–952 out) | $0 | $0, ~3.2 h | $0, ~32 h (11.5 s mean) | M (RTX 4070) |
| Keyword hybrid H2, Haiku 5.5 | ~2,300 in / 600–2,000 out | $0.0005–0.0012 · $0.0003–0.0006 | $0.53–1.23 · $0.27–0.62 | $5.30–12.30 · $2.70–6.20 | E |
| Figure description, Haiku 4.5 (the default until 2026-12-08) | ~4,600 in / ~720 out | $0.0082 · $0.0041 | $8.20 · $4.10 | **$82 · $41** | E |
| Figure description, Haiku 5.5 | ~4,100 in / ~720 out | $0.0008 · $0.0004 | $0.77 · $0.38 | $7.70 · $3.80 | E |
| Figure description, Sonnet 5.5 | same | $0.015 · $0.0077 | $15 · $7.70 | $154 · $77 | E |

**Prompt caching buys little at ingest, and the reason is structural:** what repeats across
documents is the instructions, not the document. kwscan-v1's fixed part (system + task, ~350
tokens) is under the 512-token minimum on the 5.5 models, so it does not cache at all; the
figure call's tool schema plus system prompt (~800 tokens) does cache on Haiku 5.5 (reads at
0.1×), which saves about a quarter of that call's cost on a run whose calls keep the
entry warm, but not on Haiku 4.5, whose minimum is 4,096. The
Batches API is the lever that applies: every ingest-time call can wait, and it halves the bill.
Neither applies to the subagent route.

**Two findings this pass was not looking for.** (1) `FIGURE_VLM_MODEL` defaulted to
`claude-haiku-4-5` ($1 / $5 per MTok); Haiku 5.5 is $0.10 / $0.50, about **10×** cheaper per
figure at these sizes. **The default is `claude-haiku-5-5` since 2026-12-08**, after reading its
migration notes: it accepts the forced `tool_choice` and skips thinking on that call. Not yet run
on a real figure (no paid call); the 17.5% validation loss of 2026-08-08 was Haiku 4.5's, so the
first run should check `vlm_call_skipped_reason` on five figures. (2) Node B's output grows with the square of the concepts a document carries: about 22
tokens per pair (618 tokens for the 28 pairs of an 8-concept document), so its 2,048-token cap
is reached near 90 pairs, about 14 concepts in one document. Past that the JSON is cut off,
`parse_annotations` returns nothing and the whole document's edges stay unannotated. Today's
13-concept vocabulary is far from it; a base vocabulary per field (ADR-054) is not.

**The Ollama figures**, 2026-12-08, RTX 4070, prompts built by the runners' own builders, data read
read-only: Node B over the 14 dev-library documents holding two or more graph concepts
(llama3.1:8b, `max_tokens` 2,048, every pair of co-present concepts); the taxonomy proposer over
the 54 public papers, both stages, against the vendored ANZSRC divisions and groups (qwen3.5:9b,
thinking off). On Haiku 5.5 either would cost about $0.0001 a document; they spend time, not money.

**Quality is not in this table.** Which route picks the right keywords is the 2026-12-08 trial's
question (the "Keyword finder baseline" report): TF-IDF missed main topics and took reference-list
debris, Haiku kept 71 of 71 with topics close to Opus's, the local 7-8B models were vaguer and
llama3.1:8b failed one paper in five.

**Hybrids, scored against Opus** (2026-12-08, the same five papers, qwen2.5:7b, exact match after
case folding against Opus's 75 keywords and 15 main topics; agreement, not correctness): the full
input shares 26 keywords and 9 topics; **H2** (script narrows, model chooses) 20 and 8 on 1,799
prompt tokens instead of ~5,400; **H3** (script terms, model names 3 topics) 14 and 5 in 4.5 s;
TF-IDF alone 9 and 0, and filtering its debris (H1) 8 and 0. The Haiku subagent shares 44 and 9.
H2 on Haiku 5.5 would cost about half the direct call; its agreement there is unmeasured.

### Memory and disk

| | Measured at 97 documents |
|---|---:|
| **Python heap held by the sparse arm** | **21 MB — no corpus resident** (was 195 MB on the heap before ADR-036, 265 MB before KI-32 step 1) |
| Process working set after construction (reranker not loaded) | ~1.08 GB |
| Process working set, answering (reranker + CUDA loaded) | ~2.0 GB |
| Sparse index (`data/sparse_index.sqlite3`) | 41 MB |
| Parent-child vector store (`data/chroma_pc`, the retrieval default) | 416 MB |
| Baseline vector store (`data/chroma`) | 120 MB |
| Document store (`data/library.db`) | 7.4 MB |
| **⇒ on disk, all in** | **~584 MB ≈ 6.0 MB per document** |

**Both vector stores are always written.** `ingest` writes the baseline store *and* the parent-child
store for every document (`ingest/__init__.py:272`/`:300`), and only the parent-child one serves
retrieval by default. So disk cost carries a second copy of every embedding that the default answer
path never reads. Not a bug (the baseline store is what the flat-mode path and some sidecars use), but
it is 120 MB of the 584 MB here and ~20% of the projected disk at any size.

**One embedding model in memory, not two** (2026-12-24, KI-84). An index run used to load its own
copy beside the one that answers. Private memory of the engine, RTX 4070, bge-base, 28 public
papers, one run each:

| | Two copies | One, shared |
|---|---:|---:|
| Opened | 5.17 GiB | 5.18 GiB |
| After indexing the 28 papers · peak | 7.28 · 7.46 GiB | 6.72 · 6.73 GiB |
| Peak while the library reloads after the run | 8.1 GiB | 6.78 GiB |
| After a run that embeds nothing | 5.88 GiB | 5.69 GiB |
| The same on the processor alone · peak | 5.22 · 5.44 GiB | 4.84 · 5.16 GiB |

All 9,481 vectors of the two stores are the same to the bit. One question
every half second during the run: none of the 548 failed, and the slowest search took 1.28 s,
against 2.74 s before.
The 1.8 GB of KI-84 was measured on the installed 0.7.2 and has not been measured again there.

**Where the memory used to go, and why the answer mattered** (historical since 2026-07-30 — the
sparse arm no longer holds any of this, see §2). The first explanation was wrong and is worth
keeping as a warning: the obvious mechanism (every child chunk carries its parent's full text,
`ingest/chunking.py:194`, so ~5 copies of every parent) predicted that deduplicating it would remove
~70%. Implemented and measured, it removed **26%**. Attributing the heap by allocation site gave the
real picture, and that picture is what made "move the index off the heap" the only fix that reaches
the contract:

| Component | Per chunk | Share |
|---|---:|---:|
| Chroma metadata dicts + their strings | ~1.4 KB | ~28% |
| BM25 token strings, retained by the index's per-document frequency dicts | ~1.4 KB | ~28% |
| `BM25Okapi.doc_freqs`, one dict per chunk | ~0.8 KB | ~17% |
| `Document` (pydantic) object overhead | ~0.6 KB | ~12% |
| **the child chunk text itself** | **~0.4 KB** | **~8%** |
| parent text (deduplicated since 2026-07-30; was ~2.4 KB/chunk) | ~0.4 KB | ~8% |

**The text was 8% of the problem. The sparse index's own structures were ~45%, and generic Python
object overhead another ~40%** — which is why the on-disk index removed effectively all of it rather
than a slice. Method and per-site numbers:
[`memory_and_lazy_reranker_2026-07-30.md`](../tests/eval/baselines/memory_and_lazy_reranker_2026-07-30.md) §3.

### The test suite (what a change costs the person making it)

Not the app's cost, but the price of every change: the full suite runs before each push, and a
slow one gets skipped. Same device as above; counts are `tests/unit tests/integration`.

| Run (2026-12-04) | Before | After | Counts |
|---|---|---|---|
| Serial, `just test` | 16 min 56 s | **7 min 09 s** | 3,959 passed, 3 skipped |
| 6 processes, `just test-parallel` | 7 min 05 s | **2 min 40 s** (4 min 11 s on a busier machine) | same |
| 10 processes | — | 2 min 22 s, free memory down to 4.5 GB of 32 | same |
| CI, ubuntu, 4 cores, with coverage | 6 min 35 s, 8 min 56 s, 8 min 24 s serial (three runs) | **2 min 42 s** on 4 processes (`-n auto`); 4 min 48 s serial with the schema copy alone | 3,956 passed, 6 skipped there; coverage 94.36% both ways |

**Where the time went.** A probe around `MetaData.create_all` counted **1,410 schema builds** a
run, 36 tables at ~0.53 s each: three quarters of the suite. The suite now copies one built
schema per process (`tests/conftest.py` `_create_all_from_template`, guarded by
`tests/unit/repo/test_suite_schema_template.py`); 238 real builds remain, 14 s in all. The slowest
single tests are the ingest integrations, 10–32 s each.

**What to re-measure in a performance review:** serial and parallel wall time with the counts,
the top `--durations=25`, and the probe's count of the costliest fixture step. A per-test setup
cost that grows with the schema or the corpus is invisible test by test, like the DEVLOG once was.

---

## 2. The optimisation ledger — what each change bought and what it cost

Every row is a trade, not a free win. This is the section to read before "improving" any of them.

| Optimisation | Bought | Cost / trade | Shape at scale | Off switch |
|---|---|---|---|---|
| **Lazy reranker** (2026-07-28) | **4.4 s off every launch** | The **first question is ~5.0-5.3 s slower** (re-measured today on `cu130`; the recorded 3.7 s was a CPU figure — loading onto the GPU is slower, scoring is ~5x faster once warm). The +506 MB also arrives at first question, not at launch. **Since 2026-12-20 both come when the question is begun** (`POST /api/chat/prepare`), so a question that takes a few seconds to type no longer waits | Neutral: model weights are a constant | None. Hardcoded property; a knob candidate |
| **CUDA wheel** (`cu130`, 2026-07-29) | Query **3.1x**, embed **8.3x**, re-embed 17 min → 2.1 min | **Launch ~0.4 s worse** (CUDA context buys nothing there). Per-machine venv discipline: the frozen sidecar build needs a **CPU** sync first (KI-3), so **the shipped binary is CPU** and a tester sees the CPU column, not this one | Helps the per-turn constant and the embed slope. **Does nothing for extraction**, the dominant ingest cost | `uv sync --extra cpu` |
| **BM25 snapshot** (ADR-035, 2026-07-29) — **retired 2026-08-01, ADR-038** | Launch BM25 stage **2.7x** (interleaved A/B) | **40 MB on disk** (85 MB before KI-32 step 1) duplicating chunk text already in Chroma; the first launch after an ingest pays the write (~0.3 s); a `pickle` file in the data home | **Lowered the constant, kept the O(corpus) slope.** Deleted with the arm it cached | — (gone) |
| **Scoped-ensemble LRU** (4 entries, RH1) | Alternating between folders stops rebuilding BM25 every turn | Up to 4 subset indexes held in RAM. Scoped BM25 scores against **subset statistics**, so scoped and unscoped scores are not comparable (RG-020) | Each entry is subset-sized, so it inherits the same memory shape | None (structural constant) |
| **Extraction cache + hash dedupe** | A re-ingest of unchanged documents is **0.4 ms/document** | Disk for the markdown cache | **The good news of the ledger:** it is what makes re-running ingest over a large folder survivable | — |
| **Builder-side page-marker strip** (KI-29) | Correct stored text; 49% of parent texts were carrying markers into the LLM's evidence | **A full re-embed** (~2.1 min here). Existing installs keep markers until `ingest --rebuild` | Any change to *stored text* is an O(corpus) re-embed: ~3.6 h projected at 10k documents | — |
| **Shared `--doc` resolver** (KI-30) | `extract_citations` **54 s → 7.4 s** scoped | None | `extract_keywords` / `compute_doc_vectors` stay corpus-global **by construction**, so adding one document to a 10k corpus still triggers whole-corpus passes | — |
| **`RERANK_CANDIDATE_CAP`** (= `CANDIDATE_K*3`, RH1) | Bounds cross-encoder cost under multi-query | Drops the lowest-priority cross-variation tail. Provably inert on the single-query default path | Bounded by construction | `RERANK_CANDIDATE_CAP` env |
| **Deduplicated parent text** (KI-32 step 1, 2026-07-30) | Heap **265 → 195 MB (1.36x)**, snapshot **85 → 40 MB (2.1x)**, retrieval **identical** | A per-turn lookup instead of a carried string, and a second place the parent text can come from (metadata first, then the map). Snapshot payload v2, so an existing snapshot is rebuilt once | Cuts the per-document term ~26%: the wall moves ~3,700 → ~5,000 documents on 16 GB. **Does not change the shape** | None (the map *is* the corpus now) |
| **Sparse arm on disk** (ADR-036 / KI-32 step 2, 2026-07-30; sole arm since ADR-038) | Heap **195 → 21 MB (8.8x, no corpus resident)**, construction **4.53 → 2.79 s**, sparse query **66.6 → 27.4 ms**, per turn **336 → 279 ms** | **Retrieval changes**: FTS5's BM25 (k1=1.2, no IDF floor) is not `rank_bm25`'s. Re-measured on the private 35-case set (2026-08-01): **post-rerank recall identical**, pre-rerank +0.0147 to the on-disk arm — but **9 of 35 queries return a different evidence set**. Plus a 41 MB on-disk artifact | **Changes the shape.** Memory stops scaling with the corpus altogether; launch keeps an O(corpus) id scan | — (no fallback since ADR-038; a failed build is vector-only and reported) |
| **A page's drawings read once** (ADR-071's table finder, 2026-12-02) | The table splice **18.4 → 8.6 s** over the 52 public papers (median **0.18 → 0.11 s** a paper, slowest **4.7 → 1.3 s**), **the same output on every one of 1,057 pages**, gated and ungated | One re-read of every PDF: the finder's bytecode is in the PDF fingerprint (0.9.0 pays it once either way, `6f75916` had moved it). A chart's strokes are counted by MuPDF's rule written out, which two tests pin to PyMuPDF's own | **Lowers the constant per page, keeps the slope:** what is left is `get_drawings` itself, linear in a page's drawings | None: the output is identical, so there is nothing to turn off |
| **The Library list drawn near the view** (2026-12-21, interface review item 7) | Engine list **7.2 → 0.5 s** at 10,000 documents (1.47 → 0.07 s at 2,000), the same output; opening the Library **1,988 → 20 ms**, scrolling with no task over 50 ms | Rows read as columns, not ORM objects: a new field is added in two places. Only tiles near the view exist, so a find-in-page misses the rest and going back reveals a tile by index. The delete dialog makes one request for the path | Drawing is bounded by the window; the list's first arrival still grows with the library (6 MB, 64 ms at 10,000) | — |
| **References matched through a word index** (2026-12-24, KI-45) | 1,200 references against 1,504 documents **238 → 0.68 s**, the same answer on every one. It makes room for a step after every index run that links the stored references to the papers just added: at 10,000 documents and 400,000 references, **3 s** for 1 new paper, 9 s for 20, 15 s for 1,000 | A library whose references an older reader read pays about 23 s more a run until all are read again (25,000 rows a run, 16 runs at that size; a library of 600 papers finishes in one). The document page reads its entries afresh, so it does not wait | Grows with the stored references: every title is looked at once a run | None |
| **One embedding model for asking and indexing** (2026-12-24, KI-84) | Peak private memory of an index run **7.46 → 6.73 GiB**, of the reload after it **8.1 → 6.78 GiB**; vectors the same to the bit | A question and an index run take turns at the tokenizer, for the moment it takes. A model stays loaded for the life of the process | Constant: one copy per model, whatever the library's size | — |
| **A chart of separate marks joined at once** (2026-12-24, ROADMAP 70) | Giving a page's marks to its captions, on a made-up scatter plot of 5,000 marks: **11.4 → 0.1 s**; 0.5 s at 10,000. The same figures on all 52 public papers and on 3,000 random pages | None on ordinary papers: 33 s for the 52 either way | **Changes the shape of that step:** each mark was measured again for every one taken. Joining marks that touch still grows with their square: 1.4 s at 5,000, 6.6 s at 10,000 | — |
| **Which files are missing, asked once** (2026-12-24, ROADMAP 35) | The Library marks missing files at **0.03 s** for 10,000 in one folder, **0.1 s** for a folder each, beside the list and never per tile | The mark can be 30 s old when the window comes back to the front. On a network drive each folder costs a round trip; a folder that is not reachable costs one | Linear in folders, not in files, where files share folders | — |
| **Passages asked only about words they hold** (2026-12-24, KI-18) | Graph rebuild **1,788 → 229 s** at 10,000 documents (55 → 14 s at 1,000), epistemics **61 → 10 s** at 1,000, with the same stored rows; a link between documents is counted instead of walked (1.4 → 0.05 s) | A second place that knows how a form can match (`form_index.py`): a new way of matching must be unfiled there or it is missed. Tests compare it with trying every form on every passage | Still grows with the text; no longer with text times vocabulary | None: the result is identical |
| **The library's text read one document at a time** (2026-12-24, KI-18) | Reading the store for a rebuild holds **0.8 GB at 10,000 documents**; before, it passed 4 GB and was stopped. Epistemics **947 → 80 MB** at 1,000, the same rows | The rebuild still holds one copy of the text (~65 KB a document) | One copy of the text instead of one on every child row; epistemics and document vectors hold one page of the store | None |
| **Keyword families counted in one read, compared at once** (2026-12-24, KI-18) | The family list **298 → 0.7 s** at 10,000 documents (6.0 → 0.03 s at 1,000), *Find families* **147 → 0.6 s** for 2,000 keywords, the same families | All keyword links are read for the list, 150,000 at that size. A pair is judged by the old rule after a fast first look leaves out the far ones | The list grows with the links; the comparison still with the square of the keywords, about 250 times cheaper | None |
| **The page-layout model held to one thread** (2026-12-27) | Reading PDFs takes **394-400 → 25-28 s of CPU** on 31 public pages, **14 → 1 core** a reader, the same text and the same fingerprint, so nothing is read again. Workers and the command line also run below normal priority | Wall time on an idle machine is not measured (held to 7 logical processors, reading was 2.4x faster). Loading the reader moves to the start of a run, also a run with no PDF. It replaces two sessions PyMuPDF holds privately: if an upgrade moves them, a test fails and the app reads as before, with a warning in the log | Per process: a budget of N workers is now about N cores | `LAYOUT_THREADS` in `ingest/workers.py` |
| **The graph counts every form** (2027-01-01, ADR-059) | 22 more concept-document pairs on 52 public papers, none lost: the graph and *Mentions* give the same documents. Made affordable by passing over the concepts a document cannot hold, keeping each concept's patterns and leaving out the proposals: **363 → 39 ms** of processor a document at 200 concepts (108 → 26 at 60, 50 → 22 at 14), the same mentions | The older rule takes 8 ms (7 and 6). At 10,000 made-up documents a rebuild takes **479 s instead of 223 s** with 200 concepts, 322 instead of 149 with 60 (wall, text already read, several jobs at once) | Linear in documents; the concepts add little, since most are not in a given document | `CONCEPT_SKELETON_PRESENCE_MODE=boundary`, then *Rebuild* |
| ***Mentions* reads the page it shows** (2027-01-01) | A concept's first page at 10,000 made-up documents, 60 concepts: slowest **9.0 → 1.9 s**, median 0.62 → 0.46 s, peak memory **1.5 → 0.1 GB**; the same mentions on both public libraries | Documents are ordered by the matching passages the index counts, not by a look at their text | The text read follows the page; counting still follows the word's documents | None |
| **The concept search works out a word once** (2027-01-01) | *Look for concepts* **635 → 428 s** at 10,000 made-up documents (59 → 35 s of processor at 1,000), the same suggestions at 1,000 and on both public libraries | A bounded memory of 65,536 words | Still linear in the text | None |
| **Test schema copied, suite on processes** (2026-12-04) | Serial suite **16 min 56 s → 7 min 09 s**, six processes **2 min 40 s**, the same counts | Test databases come from a per-process template, not a fresh build: a test of `create_all` itself must opt out (`DOC_TESTS_REAL_CREATE_ALL=1`), and six processes hold up to ~12 GB of memory | The copy is constant per test whatever the schema grows to; processes are bounded by memory, not cores | `DOC_TESTS_REAL_CREATE_ALL=1`; `just test` stays serial |

**The meta-trade worth naming.** The first four of these lowered a *constant* on the launch path.
That is real, and it also removed the symptom that would have made the *slope* visible: launch no
longer felt slow, so nothing prompted the question "what does this cost at 3.4M chunks?". Asking it
anyway is what produced KI-32 and, eventually, the only change in this table that altered the shape
rather than the constant. The projections in §3 exist so the question keeps being answered on paper
rather than by a user with 2,000 documents.

---

## 3. Scale: what the pass changed, and what it did not

**Linear projections** from 97 documents / 33,105 chunks (~340 chunks per document on this corpus's
mix of 20-40 page papers). **Not measured.** Superlinear paths are marked.

| | 97 docs (measured) | ~1,000 docs | ~10,000 docs (the contract) |
|---|---:|---:|---:|
| Chunks | 33,105 | ~340k | ~3.4M |
| **Backend RAM** | **~2.0 GB** | **~2.0 GB** | **~2.0 GB** (constants only, since ADR-036) |
| Sparse index on disk | 41 MB | ~0.4 GB | ~4.2 GB |
| Vector stores on disk (both) | 536 MB | ~5.5 GB | ~55 GB |
| Launch: scan chunk ids + open the index | ~0.2 s | ~2 s | ~20 s |
| First ingest: extraction (single-threaded) | ~24 min | ~4.1 h | **~41 h** |
| First ingest: embedding | ~2.1 min | ~22 min | ~3.6 h |
| Any stored-text change ⇒ full re-embed | ~2.1 min | ~22 min | ~3.6 h |
| `extract_citations`, whole corpus | 54 s | ~9 min | ≥1.5 h (superlinear in references) |
| Per-turn retrieval | 279 ms | vector search grows sublinearly (HNSW); sparse is an indexed lookup; rerank is constant | same |

**Memory is no longer what breaks first — that changed on 2026-07-30.** Every component of the
answer path was measured with a working-set probe, stage by stage, and none of them holds the
corpus: opening the sparse index costs **+1 MB**, a sparse query **+0 MB**, and a vector query
**+1 MB** (Chroma keeps its index on disk; an earlier probe that appeared to show +449 MB there was
measuring the CUDA context, which the same call initialises). What remains is constants — embedder
weights ~800 MB, CUDA context ~450 MB, reranker ~500 MB in use — so:

> **backend RAM ≈ 2 GB, flat**, where before ADR-036 it was 2 GB + ~2.0 MB per document

That is why the ceiling table that used to sit here is gone: the practical wall it described (~5,000
documents on a 16 GB machine) was a property of the in-RAM sparse arm, and the arm is on disk now.
**One corpus-linear cost survives at launch**, and it is time rather than memory: the fingerprint
scans every chunk id (~0.2 s at 33k, ~20 s projected at the contract), plus a ~159 MB working-set
high-water mark inside chromadb's paged read. The successor for both is an ingest-side version
stamp, so launch reads one row instead of every id. Not built; recorded in §6.

**How it was fixed, in two steps, and what each actually bought** (KI-32, roadmap PF2a/PF3):

1. **Deduplicate `parent_text` out of the in-RAM corpus** — predicted ~3x, **measured 1.36x** (265 →
   195 MB heap, 85 → 40 MB on disk), retrieval identical. Worth having, not the fix. **The lesson is
   in §1's table:** the prediction came from reasoning about text sizes, and text is 8% of the
   footprint.
2. **Move the sparse arm off the heap** ([ADR-036](decisions/ADR-036-sparse-index-on-disk.md)): an
   SQLite/FTS5 index beside the vector store, `Document` objects built for the returned rows only,
   folder scoping as a `WHERE` clause instead of a subset rebuild. **195 → 21 MB, no corpus
   resident**, and faster on every axis measured. The cost is that **retrieval changes** — FTS5's
   BM25 (k1=1.2, no IDF floor) is not `rank_bm25`'s — so it was gated on a quality A/B rather than
   asserted.
3. **Retire the in-RAM arm** ([ADR-038](decisions/ADR-038-retire-the-in-ram-sparse-arm.md),
   2026-08-01), once that A/B was repeated where the instrument could discriminate: on the private
   35-case set, **post-rerank recall is identical** (0.7010 @5 / 0.7598 @10) and the only movement —
   pre-rerank +0.0147 — favours the on-disk arm. There is now **one** keyword arm; a failed build
   degrades to vector-only and is reported rather than absorbed.

**A note on ADR-035, which ADR-038 supersedes outright.** Persisting the BM25 snapshot made the
launch of a design that could not reach 10k documents faster. It was the right call at the time (it
was where the slope was, the cache was correct and disableable, and it bought a measured 2.7x), but
it lowered a constant while the shape stayed — and it cached a structure that no longer exists.

**So what breaks first now?** On the evidence above, in order: **the first ingest** (~41 h of
single-threaded extraction at 10k documents), then **disk** (~60 GB), then the enrichment layer's own
hot paths (KI-18/KI-19). None of those is a redesign; all three are known work.

**On the first ingest, which is now the binding constraint.** ~41 h of extraction at 10k documents,
single-threaded, and extraction is the one stage a GPU does not touch. It needs parallelism, progress
and resumability before anyone points the app at a big folder. The enrichment layer's own hot paths
and corpus-tuned constants are catalogued separately in
[`archive/local/REVIEW_2026-07-19_scale-robustness.md`](archive/local/REVIEW_2026-07-19_scale-robustness.md) (KI-18/KI-19).

### The library summary and the document list at 10,000 documents (measured 2026-11-05)

**Measured, on an invented library** of 10,000 documents (9,600 PDFs; ~1.9 references and ~2.9
figures per document on average; 533 letter-spacing records; 120 registry files not in the library),
built straight into SQLite at an ASCII scratch path and served by the development API through
`DOC_DATA_DIR`. Warm, over HTTP, on the development machine, six requests each:

| Route | Time | Response |
|---|---:|---:|
| `GET /api/library/summary` (ROADMAP 112) | **0.68–0.69 s** | 1,416 B, the same order at any size |
| `GET /api/library/documents?issue=missing_year` (*Show the N*, ~700 documents) | 0.76 s | 280 KB |
| `GET /api/library/documents?issue=letter_spaced` | 0.98 s | 224 KB |
| `GET /api/library/documents` (the whole list, what the Library pane loads) | **6.5 s** | **4.2 MB** |

In process, the summary's 0.66 s is 0.26 s to load one fact record per document (one grouped query
per related table) and 0.29 s of letter-spacing records, one open attempt per PDF; the rest is
arithmetic. That is inside the spec's 1 s budget (`docs/specs/feature-library-summary.md`), so the
letter-spacing count stays in the one route. **The finding this measurement was not looking for:**
the unfiltered document list, unchanged here, takes 6.5 s and 4.2 MB at the contract's size, and the
Library pane waits for it on opening. Paging that list is not built; recorded in §6.

***Needs a look*, same library, 2026-12-25 (ROADMAP 127):** 1.36 s in process, measured while tests ran
beside it, asked when the list of documents changes and never as tiles are drawn. The spare catalogue is
looked for on disk only when one was imported: that check was half of the first version's time.

**Re-measured 2026-12-21** (interface review item 7), on a copy of a 2,000-document test library
grown to 10,000 (150,000 keyword links), by `local/uiprobe/lib7.mjs` in a headless browser against
a production build. The list route is now 0.76–0.90 s and 6.0 MB over HTTP (0.29 s, 1.2 MB at
2,000). In the window, before → after, ms:

| Action | 2,000 | 10,000 |
|---|---:|---:|
| Library tab, first time | 448 → 45 | 2,309 → 68 |
| Chat → Library | 366 → 20 | 1,988 → 20 |
| Back from a document | 358 → 18 | 1,914 → 18 |
| Clear the search | 300 → 17 | 1,982 → 49 |
| Scroll 20 × 700 px, tasks over 50 ms | 0 → 0 | 20 → 0 |

The one task over 50 ms left is the list's first arrival at 10,000 (64 ms).

### The knowledge layer at 100, 1,000 and 10,000 documents (measured 2026-12-24)

**Measured on made-up libraries** shaped as the 28 public papers: each document is one of them with
half its longer words renamed by field (20 fields) and one in twenty by document, so sizes, sentences
and reference lists are the papers', and the word list grows. The vocabulary is an assumption: 20,
60 and 200 graph concepts among 400, 1,000 and 2,000 terms. Processor seconds, best of three (one run
for the rebuild from 1,000 on), before → after, on a shared computer. Before and after gave the same
bytes wherever both finished, and on the 28 papers for every stored row.

| What a person waits for | 100 | 1,000 | 10,000 |
|---|---:|---:|---:|
| Graph rebuild, the text already read | 2.7 → 1.4 s | 55 → 14 s | 1,788 → 229 s |
| of which the written forms | 2.6 → 0.9 s | 46 → 9 s | 113 s |
| of which presence | 0.3 → 0.2 s | 6.8 → 2.9 s | 67 s |
| Memory held by the store read | 95 → 34 MB | 788 → 112 MB | over 4 GB → 751 MB |
| Gaps, in the same rebuild | 0.01 s | 0.02 s | 0.13 s |
| Epistemics (`compute_epistemics`) | 2.5 → 1.5 s | 61 → 10 s | over 4 GB (projected) → 131 s |
| Keyword family list | 0.8 → 0.02 s | 6.0 → 0.03 s | 298 → 0.7 s |
| *Find families* (400, 1,000, 2,000 keywords) | 7.7 → 0.03 s | 32 → 0.09 s | 147 → 0.6 s |
| One concept looked for in the text (*Look in my library*) | — | 5.1 → 2.2 s | — |
| Similarity between documents, vectors ready | 0 s | 0.4 s | 4 s, 0.5 GB |
| Graph view, engine side | 4 ms | 8 ms | 82 ms |
| Taxonomy view | 7 ms | 14 ms | 39 ms |
| Library summary | 0.01 s | 0.09 s | 0.9 s |
| Document list | 5 ms | 30 ms | 0.6 s |

The store read itself comes on top of the rebuild: 1.5 s for 240 documents in a real store (58,564
rows), before and after alike. A page costs the same at the end of the store as at the start, so
about a minute at 10,000 is a projection. The epistemics row includes making the rows, about 6 s at
1,000 documents and 50 s at 10,000.

**What is still too slow or too large at 10,000.** A rebuild is about five minutes; every document is
read again whatever changed. The keyword extractor keeps every document's phrases: about 0.4 MB a
document after counting and 0.8 MB at the peak, so 4 to 8 GB at 10,000 (projected). It runs from a
script only. The wiki writes every topic again on each run.

### The knowledge layer's constants at each size (KI-19, measured 2026-12-24)

On the same made-up libraries (10 is the first ten documents). A share of pairs depends on how the
words were renamed, so read across a row, not the value alone.

| Constant | 10 | 100 | 1,000 | 10,000 | Reading |
|---|---:|---:|---:|---:|---|
| `CONCEPT_SKELETON_MIN_COOCCURRENCE=2`: edges at 1 → at 2 | 16 → 4 | 52 → 44 | 286 → 282 | 2,558 → 2,517 | A real filter at 10 documents, none from 1,000 on (at 20 it still keeps 96% of the edges at 10,000) |
| `_DEFAULT_MIN_DEGREE=3` (the script): concepts called under-connected | 7 | 5 | 8 | 18 | The library's own first quartile is 1, 2, 4 and 8 |
| The app's rebuild, at that quartile | 0 | 2 | 11 | 41 | The two disagree at every size |
| Model calls, `--enrich` (one a document) | 4 | 71 | 884 | 9,368 | Said before the first call since 2026-12-24 |
| Documents behind an edge (median) | 1.5 | 5.5 | 36 | 358 | If 1 document in 50 disputes an edge, `contested` on one dispute marks 3%, 11%, 52% and all of them (arithmetic) |
| `KEYWORD_CORPUS_TOP_K=60`: documents with at least one | 100% | 100% | 100% | not run | A median document has 33 to 39 of the 60, the contrastive mode 3 to 5 |
| `KEYWORD_MIN_CHARS=3`: short candidates dropped | 200 | 411 | 411 | not run | Mostly single letters, `ai` among them |

Two need real papers, so only the 28 were measured. **`WIKI_MIN_SIMILARITY=0.90`** gives 2 topics,
one of them holding 96% of the papers (0.92: 86%, 0.94: 39% in 9 topics).
**`DEFAULT_EMBEDDING_THRESHOLD=0.86`** proposes 29 families over 407 keywords, 0.82 gives 42 and 0.75
gives 53 with one of 43 keywords; at a fixed threshold more keywords make longer chains (at 0.75 the
largest family is 5, 16 and 43 for 100, 200 and 407).

**Which deserve an experiment.** The degree floor (RG-016: one rule for the script and the app) and
the family threshold (RG-017: needs labelled pairs). `contested` and the wiki's threshold were settled
as not worth tuning (ADR-040, RG-018), and these numbers agree. The co-occurrence floor matters only
for a library under about 100 documents. The two keyword constants are not worth one here.

---

## 4. The knobs — what can be changed, and what it costs

**Output-neutral** means changing it cannot change what an answer says: it trades time, space or
money only. That distinction is what decides whether a knob is safe to expose (§5).

| Knob | Default | Trades | Changeable today | Output-neutral |
|---|---|---|---|---|
| torch extra (`cu130` / `cpu`) | per machine | ~3x query, ~8x embed | install time (`uv sync --extra …`) | yes (numerically near-identical, not bit-identical) |
| `RERANK_CPU_BATCH` | 8 (the processor only; a graphics card keeps 32) | about a fifth of each search on the processor vs nothing found | **not exposed** (constant in `config.py`) | **yes** (same order; scores move in the 7th decimal) |
| reranker laziness | lazy, loaded when a question is begun | 4.4 s launch vs ~5 s for a first question typed at once | **not exposed** (hardcoded) | **yes** |
| `_SCOPED_ENSEMBLE_CACHE_SIZE` | 4 | folder-switch latency vs RAM | **not exposed** (structural constant) | **yes** |
| `MARKER_MAX_WORKERS` | 2 | table-extraction throughput vs CPU/RAM | env var | yes |
| `MAX_VLM_CALLS_PER_DOC` | 30 | figure descriptions vs **API spend** | env var | no (changes derived data) |
| `FIGURE_RENDER_DPI` | 150 | figure fidelity vs time/disk | env var | no |
| `TOP_K` | 10 | evidence breadth vs prompt cost | env + **per-turn sandbox** (ADR-010) | no |
| `USE_MULTI_QUERY` | off | recall vs ~4x rerank input + LLM calls | env + per-turn sandbox | no |
| `SYNTHESIS_MODE` | `ai` | `human` skips the interpretation LLM call | env + per-turn sandbox | no |
| `EPISTEMICS_MARKERS_ENABLED` | on | marker chips on the answer layer | env + **persisted setting** + per-turn | no |
| `REVIEWER_EVIDENCE_CHARS` | 1500 | reviewer accuracy vs judge tokens | env + per-turn sandbox (200-6000) | no |
| LLM provider / model | `.env`, else in-app | quality vs cost vs offline | **in-app Settings** (persisted) | no |
| `CANDIDATE_K` | 20 | recall headroom vs rerank cost | env only, at construction | no — **locked** (verdict unvalidated) |
| `BM25_WEIGHT` | 0.4 | pre-rerank ordering only (measured inert post-rerank) | env only | no — **locked** |
| Chunk sizes (`2000/200`, `400/50`) | locked | precision vs context; **forces a re-embed** | env only | no — **locked** |
| `EMBEDDING_MODEL` | `bge-base` | quality; **new collection + full re-embed** | env only | no — **locked** |

"Locked" means the project rule in `.claude/CONTEXT.md`: change only via an eval-harness experiment
that beats the control beyond its variance.

## 5. Should the cost knobs be user-facing? **Decided 2026-07-30 — no** (ADR-037)

The question was filed as PF2 while the sparse arm still held the corpus in RAM. **ADR-036 dissolved
most of its premise**: of the knobs §4 proposed exposing, the BM25 snapshot became legacy-only, the
scoped-cache size lost the cost it traded against, the ingest knobs turned out to be read only by
`scripts/` (CLI runners with their own flags), and the one new switch — `DOC_SPARSE_INDEX` — was
**not** output-neutral, which was the test that made a knob safe to expose. What remained was a
single minor toggle, while the need behind the request (*will this hold a big library?*) had been
answered in engineering. (ADR-038 has since deleted both env switches outright, so the table above
no longer lists them: the question is now moot rather than merely decided.)

**So the app ships the answer, not the controls**
([ADR-037](decisions/ADR-037-corpus-facts-not-performance-knobs.md)). Settings → **Corpus** reports
documents, chunks, disk total and per document, which keyword-index implementation is serving, its
size and when it was built, and one sentence about memory — plus one bounded action, *Rebuild*, for
the keyword index only. Three sub-decisions worth carrying:

- **No performance presets, and no restart semantics.** Every knob in §4 is decided at pipeline
  construction and there is no live rebuild path, so exposing one would mean either building that
  path or asking users to restart for a second of launch time.
- **The rebuild button is the index, never the corpus.** A keyword-index rebuild is derived data the
  next launch would regenerate anyway (2.8 s here, minutes at 10k documents). A *full* re-index is
  hours at that size with no progress or resumability — a button for it would be the worst reading
  of inform-don't-block.
- **The memory line states the shape, never a live number.** "Memory does not grow with your
  library" is the decision-relevant fact and is now true by construction; a live RSS figure needs a
  new dependency, fluctuates, and is dominated by model weights a user would misread as their
  corpus's cost.

**The knobs in §4 stay exactly where they are:** environment variables, documented here, a developer
rollback surface. ADR-010's per-turn sandbox still owns the *quality* knobs, and the eval-locked
settings stay locked.

## 6. Measurement debt

- **No LLM token count has been measured on a Claude tokenizer** (§1, LLM tokens per document).
  Every Claude figure there is built from local tokenizers (Ollama) and character counts; the
  measuring run is `scan_trial.py haiku` on the five trial papers (about $0.01, blocked
  2026-12-08 by an empty credit balance) plus five figures through `describe_figures`. Thinking
  tokens on Haiku 5.5 are the largest unknown.
- **The Library pane still loads the whole document list once a window: 0.8 s and 6 MB at 10,000
  documents** (re-measured 2026-12-21, §3; it was 6.5 s). Drawing is now bounded by the window.
  Nothing pages the list: the facets, counts and sorts read all of it in the window.
- **Launch was never re-measured end to end after the BM25 snapshot landed**, nor after the on-disk
  arm replaced it. Construction alone is measured (4.53 → 2.79 s); the whole-launch figure of record
  is still 12.10 s from before both.
- **Answer-level equivalence of the two sparse arms was never measured** (the A/B closed the
  retrieval question — post-rerank recall identical on the private 35-case set, 2026-08-01 — but
  **9 of 35 queries returned a different evidence set**, and recall@k does not score the other slots
  the LLM reads). Closing it means `contains_all`/`llm_judge` over those 35 cases: paid, and their
  references are `author_verified: false` in places.
- **Retrieval is not deterministic** — a same-arm re-run disagreed on 1 of 35 cases (~3% case-level
  noise floor), traced to the cross-encoder breaking ties on a case whose target document has 0
  chunks. `sweep_bm25_weight`'s docstring and the ADR-036 baseline both still assert determinism.
- **The launch id scan is still O(corpus)** (~0.2 s at 33k, ~20 s projected at 10k documents), plus
  ~159 MB of working-set high-water inside chromadb's paged read. The fix is an ingest-side version
  stamp; not built.
- **No committed memory runner.** Today's figures came from an ad-hoc `tracemalloc` + working-set
  probe (method recorded in the 2026-07-30 baseline). It belongs in `scripts/profile_stages.py`.
- **No scale run of the answer path or of indexing has happened.** The knowledge layer, the Library
  list and the summary were run at 10,000 made-up documents (§3); every other number past 97
  documents in this file is arithmetic.
- **The knowledge layer was never read from a real vector store past 240 documents** (§3): a store of
  1,000 would be some 3 GB. The read is linear as far as it was measured.
- **Sidecar figures are pre-GPU** (CPU-bound by nature, so unlikely to move, but not re-measured).
- **Extraction parallelism is unmeasured** — the ~41 h projection assumes the current single-threaded
  path.
- `CANDIDATE_K=20` remains an unvalidated verdict (`.claude/CONTEXT.md` open questions).

## 7. Reproduce

```bash
uv run --no-sync python -m scripts.profile_stages -r 3 --ingest --docs 8 --extract
uv run --no-sync python -m scripts.profile_stages -r 1 --sidecars --sidecar-timeout 900
```

The test suite: `just test` and `just test-parallel`, each with `--durations=25` for the slowest
steps (§1, The test suite).

The profiler prints corpus size and torch device in its header; both belong in any quoted figure.
Re-record a new dated file in `tests/eval/baselines/` rather than editing an existing one, then
update the tables here.
