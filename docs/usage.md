<!-- status: active · updated: 2026-12-24 (what a rebuild needs, and files that moved); 2026-12-24 (the `just` commands; `enrich_metadata` is the one runner for missing metadata); 2026-12-24 (`/library` names the ten added last; the commands take a title); 2026-12-19 (the letter-spacing listing, ADR-056; 2026-09-17: ingest limits: 1 GB per file, 50,000 files per add) · class: living -->

# Usage

Day-to-day commands. Install first: see [`setup.md`](setup.md).

## Ingest and launch

```bash
# Drop your documents in data/sources/
mkdir -p data/sources
cp ~/your-papers/*.pdf data/sources/

# Build the index (one-time, then incremental)
uv run python -m doc_assistant.ingest
# A file over 1 GB, or an EPUB/DOCX/ODT that would expand past 1 GB, is refused and logged per
# file (document_error); DOC_MAX_INGEST_BYTES / DOC_MAX_ARCHIVE_BYTES raise the limits.

# Launch the desktop app (Tauri + Svelte over the FastAPI backend), one command:
just app          # starts backend (8001) + dev UI (1420) in their own windows, opens the browser
                  # (no `just`? scripts/launch_app.cmd double-clicks to the same thing)

# ... or manually, in two shells:
uv run --no-sync uvicorn apps.api.start:app --host 127.0.0.1 --port 8001   # backend
cd apps/desktop && npm install && npm run dev    # dev UI (or: npx tauri dev for a native window)

# Or use the CLI
uv run python apps/cli.py
```

To rebuild from scratch (after changing chunking strategy, for example):

```bash
uv run python -m doc_assistant.ingest --rebuild
```

Close the app first: a rebuild empties the search index, and one that is open cannot be emptied. The
command then stops before it changes anything and says so. It stops as well when the library folder
cannot be found, as on an unplugged drive. Documents you added from other folders are rebuilt with
the rest; one whose folder cannot be reached keeps its entry.

A file you moved or renamed keeps its folders, tags and notes: a run over the whole library finds it
by what it holds. The command ends with an error code when it could not start, or when every file
failed.

## Commands with `just`

[`just`](https://github.com/casey/just) is optional: each recipe is a short name for a command you can
run yourself, written in the [`justfile`](../justfile). `just --list` prints them. Arguments go after
the name: `just ingest --rebuild`. On an NVIDIA machine set `DOC_TORCH=cu130` once, so that they pick
the GPU build ([`setup.md`](setup.md)).

| Set up and run | What it does |
|---|---|
| `just` | the torch build this machine uses |
| `just sync` | install or refresh the environment, with the developer tools |
| `just sync-app` | the same without the developer tools |
| `just torch-check` | the torch version, and whether it sees a GPU |
| `just app` | start the backend and the UI, then open the browser |
| `just api` | the backend alone, on `127.0.0.1:8001` |
| `just desktop` | the UI alone; pair it with `just api` |
| `just cli` | the command-line chat |
| `just ingest` | index the documents folder; `just ingest --rebuild` starts over |

| Tests and checks | What it does |
|---|---|
| `just test` | unit and integration tests, one process |
| `just test-parallel` | the same tests on several processes (`DOC_TEST_WORKERS`, default 6) |
| `just typecheck` | mypy, as CI runs it |
| `just typecheck-strict` | mypy with `--strict` on `src`, in its own cache |
| `just audit` | known advisories in the Python dependencies |
| `just audit-rust` | the same for the desktop shell (needs `cargo install cargo-audit --locked`) |
| `just secret-scan` | secrets in the tracked files |

| Measure | What it does |
|---|---|
| `just eval` | run the eval harness |
| `just compare` | compare two eval runs, and say first whether they can be compared |
| `just emit-baseline` | write a baseline document from a run's record |
| `just sweep-bm25` | sweep the keyword/vector weight; retrieval only, free |
| `just sweep-chunking` | sweep the chunk sizes; indexes again for each size, so slow |
| `just profile` | time each stage: startup, question, indexing |

| Build and release | What it does |
|---|---|
| `just sidecar-check` | check what the frozen backend build needs, without building |
| `just sidecar` | build the frozen backend the installer ships |
| `just preflight` | the automatic half of the release checks |
| `just clean` | free Rust build space, keeping the installers (`-DryRun` shows it first) |

`just check`, `just lint` and `just keypoint` run the maintainer's own document checks, which are not
in this repository; they fail on a fresh clone.

## No corpus of your own yet?

```bash
uv run python -m scripts.download_corpus --demo
```

Fetches 28 classic AI papers from arXiv into `data/sources/`: the public eval corpus plus the arXiv
subset of the rumoured [Sutskever→Carmack reading list](https://30papers.com/). Then ingest as
above. Done exploring? `--remove-demo --apply` cleanly removes them again (matched by content hash,
so renames don't fool it; files go to the Recycle Bin and library entries are safe-deleted).

Benchmark numbers always come from the 10-paper eval corpus alone; see [`../evals/`](../evals/README.md).

## Enrichment passes

Derived data ships as idempotent sidecar runners that never mutate the chunk store. Every one is
**dry-run by default**; `--apply` writes.

```bash
# Citation graph + similarity edges
uv run python -m scripts.enrich_metadata --apply         # fill missing title / authors / year / DOI
uv run python -m scripts.extract_citations --apply      # parse References, match to library docs
uv run python -m scripts.compute_doc_vectors --apply    # doc vectors -> top-K cosine similarity edges

# Knowledge layer
uv run python -m scripts.extract_keywords --apply
uv run python -m scripts.build_concept_skeleton --apply --enrich --provider ollama
uv run python -m scripts.build_gaps --apply
uv run python -m scripts.propose_taxonomy --apply
```

`extract_*` accept `--doc <hash-prefix>` to scope; `compute_doc_vectors` accepts `--top-k`,
`--threshold`, and `--force`.

> **Cost guard.** `.env` defaults are Anthropic-wide, and every enrichment runner inherits the
> provider unless told otherwise, so pass `--provider ollama` on enrichment runs to keep them free.
> Paid runs must clear an explicit intent check.

## Library commands

From the chat UI or CLI:

```
/library [filter]         how many documents, and the ten added last (filter: pdf, epub, broken, ...)
/document <title>         one document's record
/cites <title>            papers this document cites (internal + external)
/cited-by <title>         library documents that cite this one
/graph <title>            Mermaid subgraph of internal citation edges
/similar <title>          top-N semantically-similar documents
/bibtex                   render the whole library as BibTeX
```

A title may be part of one, a file name, or the first characters of a document's id; when several
documents match, they are listed. In the window, each title under `/library` opens its document and
*Open the Library* shows the rest.

Also available as CLI utilities:

```bash
uv run python -m scripts.find_duplicates    # byte + content dedup report; never deletes
uv run python -m scripts.list_letter_spacing  # every letter-spaced run extraction closes; read-only
uv run python -m scripts.export_bibtex      # write docs/library.bib
```

## Move your library between machines

`data/sources/` is gitignored (your library is yours), so cloning the repo elsewhere doesn't carry
your documents. Keep a small **sources manifest**, the private analog of the public-corpus
downloader, to reconstitute them:

```bash
uv run python -m scripts.sync_sources               # record data/sources/ -> data/sources_manifest.yaml
# fill in the `url:` for any file not auto-matched, then copy the manifest across out-of-band
uv run python -m scripts.sync_sources --download    # on the other machine: re-fetch into data/sources/
uv run python -m scripts.sync_sources --verify-only # checksum what's on disk against the manifest
```

The manifest pins each file by SHA-256 + size plus the URL it came from; files matching the public
corpus get their URL filled in automatically. It's **gitignored**, so share it out-of-band and never
commit it (the repo is public).

## Tests and evaluation

```bash
# Unit + integration (free, fast)
uv run pytest tests/unit/ tests/integration/

# With coverage
uv run pytest tests/unit/ tests/integration/ --cov=src --cov-report=term-missing

# Evaluation harness, free deterministic scorers
uv run python -m scripts.run_eval

# With LLM judge (Claude Haiku, ~$0.10 for 35 cases)
uv run python -m scripts.run_eval --with-llm-judge

# Public eval: 10 cases on the RAG-literature demo corpus
uv run python -m scripts.download_corpus           # fetches 10 papers from arXiv
uv run python -m doc_assistant.ingest
uv run python -m scripts.run_eval --cases tests/eval/cases.public.yaml --with-llm-judge
```

What each scorer measures and why: [`../tests/eval/TESTING.md`](../tests/eval/TESTING.md).
Committed reference baselines: [`../tests/eval/baselines/`](../tests/eval/baselines/).
