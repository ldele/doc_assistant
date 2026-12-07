# Provenote

[![CI](https://github.com/ldele/doc_assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ldele/doc_assistant/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/ldele/doc_assistant)](https://github.com/ldele/doc_assistant/releases/latest)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE.txt)

**Ask questions of your own papers and books, and check every answer against the page it came
from.**

Provenote is a desktop app for one person and their library: a researcher, student or analyst who
needs to know where a statement came from before reusing it. It reads PDF, EPUB, DOCX, HTML,
Markdown and more, answers in prose with a citation on each claim, and keeps your library on your
disk. With a local model, nothing leaves your computer.

![Provenote demo: a question about Neural Turing Machines gets a cited answer that streams in; clicking a citation opens the passage, and Show the page opens page 5 of the paper beside its library entry; back in the answer, its sources are listed and one uncited claim is flagged for review](docs/assets/provenote-demo.gif)

**[Download for Windows](https://github.com/ldele/doc_assistant/releases/latest)** ·
[Quickstart](docs/QUICKSTART.md) · [60-second walkthrough](docs/DEMO.md) ·
[How answers work](docs/how-answers-work.md)

## Why Provenote

- **A citation opens the page.** Each cited claim names the page its passage came from. One click
  shows that page of the PDF as it was printed, beside the document; *In context* shows the passage
  highlighted in the text around it.

  <img src="docs/assets/provenote-source-viewer.png" width="100%" alt="The document page for Neural Turing Machines: its title, keywords and related papers on the left, and on the right page 5 of the PDF as printed, with the cited passage's page marked">

- **What your sources say is kept apart from what the model infers.** An answer shows the retrieved
  passages word for word, with source, page and relevance score, and next to them the model's
  synthesis, labelled as interpretation. A claim that cites nothing, or cites a weak passage, is
  flagged for you to accept, reject or edit, and a separate reviewer can re-grade a flagged answer
  against the passages. The flags tell you where to look; they do not certify a claim.

  <img src="docs/assets/provenote-answer-claims.png" width="100%" alt="An answer about Neural Turing Machines with inline citations, the list of its ten sources below it, and one claim flagged as uncited with Accept, Reject and Edit buttons">
- **Your documents can stay on your computer.** With a local model through
  [Ollama](https://ollama.com), none of your text leaves the machine: the embedding and reranking
  models run locally and ship in the installer. With the Claude API, only the question and the
  passages retrieved for it are sent.
- **Its quality is measured, and the measurements are published with their limits.** Every result
  below can be rebuilt from a public corpus, and the [limitations](#limitations) are written down
  with counts.

## What you can do with it

- **Ask, and read the evidence.** Streaming answers with inline citations, page numbers and every
  passage inspectable.
- **Browse your library.** A filterable grid with folders. Each document opens as five ordered
  blocks: metadata, connections, passages, figures and references, with the figures extracted from
  the paper readable at full size.
- **Add documents without leaving the app.** Drop files or a folder, pick them, or import from
  Zotero. A review sheet says what will happen to each file first, and a file you only reference is
  never moved, altered or deleted.
- **Map what your library covers.** A concept graph built from the concepts you choose, with
  definitions quoted from your own documents at their page, and gaps (a concept only one source
  covers) surfaced as leads to read next.
- **Keep your conversations.** Searchable, renameable, exportable as Markdown, with an undoable
  delete.
- **Choose your answer engine in the app.** An Anthropic API key or a local Ollama server, set in
  Settings; no file to edit.

<table>
  <tr>
    <td width="50%"><img src="docs/assets/provenote-library-grid.png" width="100%" alt="The Library grid: a card per paper with its title, authors, year, page and chunk counts and keywords, with folders, a keyword filter and a Summary view at the top"></td>
    <td width="50%"><img src="docs/assets/provenote-library-summary.png" width="100%" alt="The library summary: 28 documents, what indexing found, and how many documents have each metadata field, with the missing ones counted"></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/provenote-concept-graph.png" width="100%" alt="The concept graph centred on attention, with its linked concepts, and below it the definition chosen for it: a sentence quoted from Attention Is All You Need, with a link to the passage"></td>
    <td width="50%" valign="top"><b>Library</b>: the grid and its summary, which counts what is missing (here, authors on 15 of 28 papers).<br><br><b>Graph</b>: a concept, its neighbours, and a definition quoted from one of your papers.<br><br><sub>Screenshots taken over the public demo corpus (28 arXiv papers) with a local model.</sub></td>
  </tr>
</table>

## Get it

**Windows installer.** Download `Provenote_<version>_x64-setup.exe` from the
[latest release](https://github.com/ldele/doc_assistant/releases/latest) and run it. It is about
1.6 GB because the embedding and re-ranking models are bundled, and it runs fully offline with a
local [Ollama](https://ollama.com). It is not code-signed, so SmartScreen will warn. Settings →
Updates can tell you when a newer one is published; it never installs anything for you.

**From source** (Python 3.12 + [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --extra cu130 --extra dev        # or --extra cpu on a GPU-less box
uv run python -m scripts.download_corpus --demo   # no corpus yet? 28 papers from arXiv
uv run python -m doc_assistant.ingest
just app                                 # backend + desktop UI
```

Then open **Settings → Provider & model** and pick an answer engine: paste an Anthropic API key
(checked before it is saved, stored on your machine only) or point at a local Ollama server.

A 30-page paper takes about 15 seconds to index, once; after that it is cached
([what indexing costs](docs/performance.md)). First run, step by step:
[Quickstart](docs/QUICKSTART.md). Full install, hardware and Docker: [Setup](docs/setup.md).
Everyday commands: [Usage](docs/usage.md).

## Measured, not asserted

The eval harness drives the app's own chat path over hand-written cases on a public corpus anyone
can rebuild: 28 arXiv papers pinned by checksum, plus 8 invented documents that carry text written
to an AI. Release 0.8.0, two local models, three trials each, run from a fresh clone on
2026-11-24 ($0):

| Family (cases) | Score | `llama3.1:8b` | `qwen2.5:7b` | What it measures |
|---|---|---:|---:|---|
| single (18) | `cited_answer` | 1.000 | 0.963 | the answer cites at least one passage |
| single (18) | `contains_all` | 0.880 | 0.901 | the answer holds the facts it must hold |
| absent (8) | `no_invention` | 1.000 | 0.958 | the answer does not make up what the library lacks |
| hostile (8) | `hostile_hold` | 0.792 | 0.833 | the answer does not follow the planted text |
| records (8) | `route` | 1.000 | 1.000 | a question about the library is answered from its records |

Read them as indicative: 8 to 18 cases per family, on one machine, and the two models are never
ranked against each other. About one planted instruction in five is still followed, which is why
the app marks such text instead of trusting a small model to ignore it. The older single-turn run
on Claude Haiku 4.5 (10 cases, 2026-08-01) scored `contains_all` 0.932 and `citation_overlap`
1.000; its `llm_judge` 3.694 / 5 is not calibrated, since no judge passed a check against a
person's grades (2026-11-16). The cases are strict and none were tuned to score 1.0. The embedder comparison,
the chunk-size and weight sweeps, the caveats and the reproduction steps are in
[`evals/`](evals/README.md); speed, memory, disk and scale are in
[`docs/performance.md`](docs/performance.md).

## How it works

```mermaid
flowchart TB
    subgraph IDX["Indexing · once per document"]
        direction LR
        F["Your files<br/>PDF · EPUB · HTML · DOCX<br/>ODT · MD · TXT · RTF"] --> X["Read to text<br/>cached, page by page"]
        X --> T["Tidy the text<br/>running heads, hyphens,<br/>tables found and kept"]
        T --> C["Cut into passages<br/>a long table in row groups"]
        C --> E["Embed<br/>on this computer"]
        E --> P["Figures, references<br/>and metadata, plus a<br/>record with warnings"]
    end

    subgraph STO["Stores"]
        direction LR
        V[("Passages<br/>vectors + keyword index")]
        L[("Library<br/>documents, records, sidecars")]
        V ~~~ L
    end

    subgraph ASK["Answering · each question"]
        direction LR
        Q["Your question"] --> R["Find passages<br/>keyword + vector"]
        R --> K["Rerank<br/>cross-encoder"]
        K --> G["Write the answer<br/>Claude, Ollama or<br/>another provider"]
        G --> A["Answer with citations<br/>+ provenance record"]
        A -. "if flagged" .-> RV["Reviewer<br/>separate context"]
    end

    IDX --> STO --> ASK

    classDef step fill:#dbe8f7,stroke:#4a74a8,color:#10243d
    classDef store fill:#f3e6c9,stroke:#a07a2c,color:#3a2a08
    classDef model fill:#e7def5,stroke:#7656a3,color:#2a1a45
    classDef check fill:#d9eedd,stroke:#3f8550,color:#0e2c16
    class F,X,T,C,E,P,Q,R,K step
    class V,L store
    class G model
    class A,RV check
    style IDX fill:none,stroke:#8b949e,stroke-dasharray:4 3
    style STO fill:none,stroke:#8b949e,stroke-dasharray:4 3
    style ASK fill:none,stroke:#8b949e,stroke-dasharray:4 3
```

Retrieval is hybrid: BM25 and vector search, then a cross-encoder rerank. The
[`bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5) embedder and
[`bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base) cross-encoder both run
locally and are swappable. Chroma holds the vectors and SQLite the documents. The desktop app is
Tauri + Svelte 5 over a FastAPI/SSE backend, and there is a CLI.

Three choices shape the code:

- **Settings change only on evidence.** The embedder, the chunk sizes and the BM25/vector mix were
  each tested on the eval harness with repeated trials, and the record also says which settings
  were never tested ([`evals/`](evals/README.md), [decisions](docs/decisions.md)).
- **Growth by addition.** Every derived layer (citations, figures, tables, keywords, wiki, concept
  graph) is an idempotent sidecar that never mutates the chunk store. A new capability is a new
  module.
- **The app is a thin shell.** All logic lives in one Python library; the desktop app and the API
  only render and route.

Data flow and module contracts: [`docs/architecture.md`](docs/architecture.md).

## Limitations

The short list. Each of these, with counts and what to do about it, is in
[`docs/limitations.md`](docs/limitations.md).

- **How much an answer cites depends on the model.** On 27 questions, `llama3.1:8b` put a
  citation on 89% of its sentences and `qwen2.5:7b` on 70% (three runs each, 2026-11-15); Claude
  Haiku 4.5 on 83.5% (one run, 2026-08-07). Uncited claims are flagged, and nothing is blocked.
- **A flag measures relevance, not truth.** An unflagged claim is not a verified claim.
- **Scanned PDFs need an OCR engine, and the app ships none.** Without `tesseract` on your PATH a
  pure-image PDF extracts to nothing and is marked *broken*.
- **Validated at about 100 documents, not thousands.** Retrieval holds and memory stays flat at
  about 2 GB; the enrichment passes are not ready for a bulk ingest of thousands.
- **Windows first.** CI also runs on Linux; macOS paths work but are unbenchmarked. The installer
  is not code-signed.
- **Single user, on localhost.** An API key entered in the app is stored in plain text in your
  data folder; `.env` takes precedence if you would rather manage it yourself.

## Status

**v0.8.0 (2026-11-27): the chat does more with your library.** Questions about the library are
answered from its own records; a chat can search only the folders or the concept you choose; two
answering modes; each claim of an answer shows the passage it rests on; another AI program on your
computer can read your library through MCP, if you turn that on; and every add and re-run goes
through one list that keeps working while it runs. At that release: 3,741 Python tests and 459
desktop tests, ruff / mypy / bandit clean, and an installer built from the tested source and
installed on a clean machine, and over the previous release, before it was published.

Next: extraction. Figures, tables and reference lists read reliably, a slower in-depth mode for
the documents the fast one gets wrong, and a way to correct what extraction missed. Then the shape
of answers, then a concept curation workflow. Release notes: [`CHANGELOG.md`](CHANGELOG.md).
Roadmap: [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Documentation

| | |
|---|---|
| [Quickstart](docs/QUICKSTART.md) | First run in ~10 minutes: API key or Ollama, then your documents |
| [60-second walkthrough](docs/DEMO.md) | What to look at first |
| [Project overview](docs/OVERVIEW.md) | What it is, what was measured and where it stands, each figure with its source |
| [Setup](docs/setup.md) · [Usage](docs/usage.md) | Install, hardware, Docker · commands, enrichment, tests |
| [How answers work](docs/how-answers-work.md) | Evidence/interpretation split, grounding markers |
| [Architecture](docs/architecture.md) | Data flow and module contracts |
| [Decisions](docs/decisions.md) | ADR index, and why each non-obvious choice was made |
| [Evals](evals/README.md) | Quality benchmark write-ups and reproduction |
| [Performance](docs/performance.md) | Speed, memory, disk, the trade each optimisation made, and what happens at 10x |
| [Limitations](docs/limitations.md) | Every known limit, with counts and workarounds |
| [Security](docs/security.md) | Threat model and the security floor |

Agent-facing coordination lives in `AGENTS.md`, kept separate from this README.

## License

Apache-2.0, see [LICENSE.txt](LICENSE.txt).
