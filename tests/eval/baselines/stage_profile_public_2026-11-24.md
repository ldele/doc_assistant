<!-- status: active · updated: 2026-12-12 (§ 0.8.2 appended); 2026-12-11 (§ 0.8.1 appended); 2026-11-24 (the release benchmark's reference on the public home, H6) · class: append-only -->

# Stage profile on the public home: the release benchmark's reference (2026-11-24)

**What this is for.** `docs/RELEASE.md` § 3 runs `scripts/profile_stages.py` before each release
on the 28 public papers, so a release that makes a launch or a turn slower is seen before the tag.
This file is the reference for one machine. It is not a claim about any other machine: the corpus
size and the torch device change these numbers by an order of magnitude
(`stage_profile_2026-07-28.md`, `stage_profile_2026-07-29.md`).

| | |
|---|---|
| Code | `7d29dd6`, from a fresh clone (the same run as `release_0.8.0_chat_2026-11-24.md`) |
| Corpus | the 28 public papers of `download_corpus --demo`, 6,850 parent-child chunks |
| torch device | `cuda` (NVIDIA GeForce RTX 4070), torch 2.12.0+cu130 |
| Python / OS | 3.12.3 / Windows 11 |
| Command | `DOC_DATA_DIR=<public home> uv run python -m scripts.profile_stages -r 3` |
| Cost | $0; no model is called |

| Stage | Median (3 repeats) | Paid |
|---|---:|---|
| Cold launch, fresh process (`RAGPipeline()`) | 13.02 s | every launch |
| Embedder load, cold | 10.45 s | every launch |
| Read all chunks from Chroma | 255 ms | every launch |
| Build the keyword index | 108 ms | every launch |
| Embed the question | 5.2 ms | every turn |
| Vector search (k=20) | 33.9 ms | every turn |
| Keyword search (k=20) | 3.9 ms | every turn |
| Both arms and fusion | 37.5 ms | every turn |
| Retrieve, rerank and expand (10 sources) | 84.7 ms | every turn |

**How a release reads it.** On the same machine and corpus, a stage more than twice its median
here is a finding to explain before the tag, not a blocker by itself; a different machine records
its own reference first. Answer generation is not in this profile (the model's time dominates a
turn and depends on the model, not on the app).

## 0.8.1, read against this reference (2026-12-11)

`d0f58af` from a fresh clone, the same run as `release_0.8.1_chat_2026-12-11.md`; the same
machine and the same 28 papers, read by 0.8.1 into 6,844 passages; torch 2.14.1+cu130 (was
2.12.0). Same command, with `uv run --no-sync`.

| Stage | 0.8.0 | 0.8.1 | Ratio |
|---|---:|---:|---:|
| Cold launch, fresh process (`RAGPipeline()`) | 13.02 s | 14.03 s | 1.08 |
| Embedder load, cold | 10.45 s | 11.52 s | 1.10 |
| Read all chunks from Chroma | 255 ms | 259 ms | 1.02 |
| Build the keyword index | 108 ms | 106 ms | 0.98 |
| Embed the question | 5.2 ms | 7.6 ms | 1.46 |
| Vector search (k=20) | 33.9 ms | 33.8 ms | 1.00 |
| Keyword search (k=20) | 3.9 ms | 4.6 ms | 1.18 |
| Both arms and fusion | 37.5 ms | 41.7 ms | 1.11 |
| Retrieve, rerank and expand (10 sources) | 84.7 ms | 124.4 ms | 1.47 |

No stage is over twice its reference. The largest rise, the rerank step (+40 ms a turn), is
where 0.8.1 changed the work: the cross-encoder now scores each candidate with its document's
running lines in front (ADR-069), a longer input, and reads those lines once per document from
the library. That cause is the likely one, not a measured one: the profile does not time the two
apart. The question embedding is milliseconds, on a new torch.

## 0.8.2, read against this reference (2026-12-12)

`4bc6074` from a fresh clone, the same run as `release_0.8.2_chat_2026-12-12.md`; the same
machine, the same 28 papers and the same 6,844 passages as 0.8.1; torch 2.14.1+cu130. Same
command, with `uv run --no-sync`.

| Stage | 0.8.0 | 0.8.1 | 0.8.2 | Ratio to 0.8.0 |
|---|---:|---:|---:|---:|
| Cold launch, fresh process (`RAGPipeline()`) | 13.02 s | 14.03 s | 13.56 s | 1.04 |
| Embedder load, cold | 10.45 s | 11.52 s | 13.77 s | 1.32 |
| Read all chunks from Chroma | 255 ms | 259 ms | 267 ms | 1.05 |
| Build the keyword index | 108 ms | 106 ms | 106 ms | 0.98 |
| Embed the question | 5.2 ms | 7.6 ms | 5.9 ms | 1.13 |
| Vector search (k=20) | 33.9 ms | 33.8 ms | 33.9 ms | 1.00 |
| Keyword search (k=20) | 3.9 ms | 4.6 ms | 4.3 ms | 1.10 |
| Both arms and fusion | 37.5 ms | 41.7 ms | 37.4 ms | 1.00 |
| Retrieve, rerank and expand (10 sources) | 84.7 ms | 124.4 ms | 124.7 ms | 1.47 |

No stage is over twice its reference, and the turn stages are where 0.8.1 left them: 0.8.2
changes nothing on the launch or the turn. The embedder's first load is a single timing, not a
median, taken first in a process that has just read the model files from disk; the fresh-process
launch beside it, which holds the same load, is under 0.8.1's.
