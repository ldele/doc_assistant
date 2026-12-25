<!-- status: active · updated: 2026-12-24 (every step checked against the screens) · class: living -->

# Demo — 60-second walkthrough

What to run, what to ask, and what to look at so a first-time reader sees the point quickly.
(The README's GIF — `docs/assets/provenote-demo.gif` — films the first part of this walkthrough:
a question → streamed cited answer → source panel → *Show the page* → a flagged claim. The
library and concept graph appear as screenshots in the README.)

**Setting it up for real, rather than skimming?** [`QUICKSTART.md`](QUICKSTART.md) is the supported
10-minute path — it picks the answer engine from inside the app, with no file to edit.

## Run it

```bash
git clone <repo> && cd doc_assistant
uv sync --extra cpu --extra dev            # or --extra cu130 on an NVIDIA box
# drop a few PDFs in data/sources/ (any public papers work)
uv run python -m doc_assistant.ingest      # extract -> chunk -> embed -> store (incremental after first run)
```

First run downloads the embedder + reranker (a few hundred MB) and builds the index; subsequent runs are incremental.

The answer engine is chosen **in the app** — **Settings → Provider & model** takes an Anthropic API
key (verified before it is saved) or points at a local Ollama server for a free, fully offline run.
`.env` still works and takes precedence if you prefer to pin it per checkout.

Then pick a UI:

```bash
# Desktop app — one command (backend :8001 + dev UI :1420, opens the browser):
just app          # no `just`? scripts/launch_app.cmd double-clicks to the same thing

# ... or manually, in two shells:
just api                                         # backend on 127.0.0.1:8001
cd apps/desktop && npm install && npm run dev     # dev UI in the browser (or: npx tauri dev for the native window)

# CLI — same cited answers, no GUI
uv run python apps/cli.py
```

## Ask these

Pick questions whose answers live *inside* the documents, not in the model's training:

- "What method did <paper> use to measure <X>, and on what dataset?"
- "Compare how <paper A> and <paper B> approach <shared topic>."
- "What are the stated limitations of <paper>?"
- A deliberately unanswerable one — "What does <paper> say about quantum gravity?" — to see the system decline rather than hallucinate.

## What to look at (the point)

1. **Inline citations.** Every answer cites passages with file, page, and section. Click a number: the source panel opens beside the answer on the exact passage, and **Show the page** draws the original page, so you can check the claim against it.
2. **How this answer was made.** The fold under each answer holds its record: retrieved chunks, model, token cost, confidence signals. A weak answer shows its warnings; a clean one stays quiet. `/export-record <id>` prints the full record as JSON, with the id shown on the fold.
3. **The reviewer.** On a flagged answer a separate-context reviewer re-grades faithfulness / citation density / hedging. Run `/review <id>` on any past answer.
4. **The citation graph.** `/cites <doc-id>`, `/cited-by <doc-id>`, `/similar <doc-id>`: references resolved against your own library, plus the documents closest in content. `/library` lists the ids. Two extra passes make these links (`usage.md`, *Enrichment passes*). The app can read one document's references itself (**Re-run…** → *References* on its page); the similarity pass has only its command.
5. **The Library tab.** Browse the corpus as a filterable grid (edit metadata, delete documents), then **open a document**. Its page has a bar that jumps to each part: *About* (title, authors, year, abstract), *What indexing found*, *Connections* (related papers, nearest first, and the documents in your library that cite this one), *Chunks* (the passages as indexed), *Figures* (extracted images and captions), *References* (the whole bibliography, with links to any copy already in your library). **Source** on the same bar opens the original beside it.
6. **The Graph tab.** The concepts you chose, drawn as a graph; it is empty until you pick some with **Manage keywords…**. Gap labels (*Single source*, *Thin bridge*, *Isolated*) are reading leads, and clicking a concept shows its neighbourhood, its definition and the documents it appears in.

## What this is showing

The interesting part is not the chat box — it's that retrieval quality is **measured** (`uv run python -m scripts.run_eval`, results in `data/eval.duckdb`; see the README benchmark) and that every answer is **auditable**. The design rationale, with rejected alternatives, is in [`decisions.md`](decisions.md).
