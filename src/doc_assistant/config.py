"""Project configuration. All paths and runtime settings live here."""

import os
import sys
from pathlib import Path

from dotenv import dotenv_values, find_dotenv


def _load_env(dotenv_path: str | None = None) -> None:
    """Apply ``.env`` without letting it shadow a real environment variable.

    Precedence: a **non-empty** process environment variable > ``.env`` > the code default.

    The case this exists for: some hosts export an *empty* ``ANTHROPIC_API_KEY`` (the Claude
    Code session env did), and under python-dotenv's default (``override=False``) that empty
    value shadows the real key in ``.env`` and breaks API mode. The obvious cure —
    ``load_dotenv(override=True)``, which this replaces — fixes it by making ``.env`` beat
    **every** environment variable, and that silently disarms every env-var override the repo
    relies on (KI-38):

    * ``LLM_PROVIDER=ollama <cmd>`` runs on Anthropic anyway — *and bills*;
    * ``scripts/sweep_chunking.py`` drives its grid through ``PARENT_CHUNK_SIZE`` /
      ``CHILD_CHUNK_SIZE``, both of which ``.env.example`` ships uncommented, so the sweep
      re-ingests the **same** configuration once per grid row and compares it with itself.

    Neither failure raises, logs, or shows up in a result — which is why the narrow rule is
    the one worth keeping: ``.env`` wins only where the environment has nothing real to say.
    """
    path = find_dotenv() if dotenv_path is None else dotenv_path
    if not path:
        return
    for key, value in dotenv_values(path).items():
        if value is not None and not os.environ.get(key, "").strip():
            os.environ[key] = value


_load_env()


# ============================================================
# Project root resolution
# ============================================================
# This file lives at: <project_root>/src/doc_assistant/config.py
# parents[0] = doc_assistant/
# parents[1] = src/
# parents[2] = <project_root>/

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# Runtime data paths
# ============================================================


def _resolve_data_path() -> Path:
    """Resolve the runtime data dir (corpus, DB, exports, figures, graph).

    Precedence: ``DOC_DATA_DIR`` env override > a stable per-user app-data dir when
    PyInstaller-**frozen** > the in-repo ``./data`` (dev). When frozen, ``__file__`` lives
    in a temp unpack dir, so ``PROJECT_ROOT`` climbs into ``%TEMP%`` and the in-repo path is
    meaningless — the desktop app keeps its data in a per-user location instead (PR-M4).
    Point the override at an existing corpus to reuse it: ``DOC_DATA_DIR=...\\data``.
    """
    override = os.getenv("DOC_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if getattr(sys, "frozen", False):  # running from a PyInstaller bundle
        base = (
            os.getenv("LOCALAPPDATA")
            or os.getenv("XDG_DATA_HOME")
            or str(Path.home() / ".local" / "share")
        )
        return Path(base) / "doc_assistant" / "data"
    return PROJECT_ROOT / "data"


DATA_PATH = _resolve_data_path()

# The desktop shell sets this when it opens a library the person chose earlier (ADR-062 choice 7,
# KI-86): a folder that was moved, or a drive that is not connected, is then said to be missing,
# and no new, empty library is made in its place. Unset for the app's own library (a first run
# makes one) and for a folder a developer names with ``DOC_DATA_DIR``.
LIBRARY_MUST_EXIST = os.getenv("DOC_LIBRARY_MUST_EXIST", "").strip() == "1"


def _chroma_base() -> Path:
    """ASCII-safe base dir for the Chroma vector stores (KI-11).

    chromadb's hnsw writer silently fails to persist the index ``.bin`` segments when the
    persist directory's real location contains non-ASCII characters on Windows (verified on
    chromadb 1.5.9; the 8.3 short path doesn't help — it resolves to the real path). The
    shipped app's per-user data home is ``C:\\Users\\<username>\\...``, so an accented /
    non-Latin Windows username would yield a corpus that cannot reload. Relocate **only** the
    Chroma dirs to a guaranteed-ASCII machine path (``%PROGRAMDATA%``, namespaced by a hash of
    the data path to avoid cross-home collisions); the SQLite store + sources stay at
    ``DATA_PATH`` (SQLite handles non-ASCII paths fine). ASCII data paths (the dev/repo case)
    and non-Windows platforms are unchanged.
    """
    return chroma_base_for(DATA_PATH)


def chroma_base_for(data_path: Path) -> Path:
    """Where the vector stores of the library at ``data_path`` live: the rule above, for any
    library. ``library_home`` asks it of a folder before the app opens it (ADR-061 choice 5)."""
    if sys.platform != "win32" or str(data_path).isascii():
        return data_path
    import hashlib

    digest = hashlib.sha1(str(data_path).encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
    return Path(os.getenv("PROGRAMDATA", "C:\\ProgramData")) / "doc_assistant" / "chroma" / digest


_CHROMA_BASE = _chroma_base()
DOCS_PATH = DATA_PATH / "sources"
CACHE_PATH = DATA_PATH / "cache"
# The letter-spacing ignore list (ADR-056): runs a PDF keeps spaced, keyed by the PDF's sha256 and
# size. The user's own file, filled from a review of the joins; absent means the rule applies
# everywhere. Read by `ingest.cache`, which puts a document's entries into its cache fingerprint.
REJOIN_IGNORE_PATH = DATA_PATH / "rejoin_ignore.json"
# Chroma wants a string, not Path. Base is ASCII-safe (KI-11) — see `_chroma_base`.
CHROMA_PATH = str(_CHROMA_BASE / "chroma")
PC_CHROMA_PATH = str(_CHROMA_BASE / "chroma_pc")  # Parent - Child
#: The on-disk keyword index, beside the vector stores (`answer.sparse_index`, ADR-036).
SPARSE_INDEX_FILENAME = "sparse_index.sqlite3"
SQLITE_PATH = str(DATA_PATH / "library.db")
SQLITE_URL = f"sqlite:///{SQLITE_PATH}"

# Private sources manifest — maps each file in DOCS_PATH to its download URL + a
# sha256/size pin, so the library can be re-downloaded on another machine (a
# private mirror of the public-corpus flow). Gitignored: the library is mostly
# copyrighted, so the manifest is shared out-of-band, never committed. Built by
# `doc_assistant.ingest.sources_manifest` (CLI: `scripts/sync_sources.py`).
SOURCES_MANIFEST = DATA_PATH / "sources_manifest.yaml"

# Conversation + debug exports (markdown transcripts, dev bundles, per-turn JSONL
# logs). Gitignored, regenerable — written by `doc_assistant.services.export`. A user
# downloads a clean transcript; a dev grabs the full bundle (sources + scores +
# figures + reviewer) plus the session log to iterate quickly.
EXPORT_DIR = DATA_PATH / "exports"


# ============================================================
# LLM configuration
# ============================================================

LLM_MODE = os.getenv("LLM_MODE", "api")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# ---- Provider selection (Phase 6 — Feature 1, generation side) ----
# Two call shapes, configured independently:
#   * Analysis / chat (streaming LangChain model) → LLM_PROVIDER / LLM_MODEL
#   * One-shot reviewer + eval judge (normalized LLMClient.complete) →
#     REVIEWER_* / JUDGE_*
# LLM_MODE is kept for back-compat and derives the analysis provider default.
# The generator targets fully local (Ollama, no API key). On Anthropic, chat and the reviewer
# default to Haiku 5.5 (since 2026-12-08: about a tenth of Haiku 4.5's price, docs/performance.md
# §1); the judge stays on a pinned reference model so cross-run numbers stay comparable
# (see tests/eval/TESTING.md → "The judge is a pinned instrument").
_CLAUDE_DEFAULT_MODEL = "claude-haiku-5-5"
_REFERENCE_MODEL = "claude-haiku-4-5-20251001"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic" if LLM_MODE == "api" else "ollama")
# Analysis-model default is provider-dependent so historical behaviour is
# preserved exactly: api → haiku (ChatAnthropic), ollama → llama3 (OllamaLLM).
_DEFAULT_ANALYSIS_MODEL = _CLAUDE_DEFAULT_MODEL if LLM_PROVIDER == "anthropic" else "llama3"
LLM_MODEL = os.getenv("LLM_MODEL", _DEFAULT_ANALYSIS_MODEL)
REVIEWER_PROVIDER = os.getenv("REVIEWER_PROVIDER", LLM_PROVIDER)
REVIEWER_MODEL = os.getenv("REVIEWER_MODEL", _CLAUDE_DEFAULT_MODEL)
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", LLM_PROVIDER)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", _REFERENCE_MODEL)

# ADR-011 (U1c, desktop provider switch): whether REVIEWER_PROVIDER was *explicitly* set in the
# environment, as opposed to inheriting LLM_PROVIDER's value by default. REVIEWER_PROVIDER's own
# resolved value can't tell these apart (an unpinned reviewer on an anthropic install also reads
# "anthropic") — a live provider switch needs the *pinned* distinction to decide whether the
# reviewer should follow the switch (fork C) or stay put.
REVIEWER_PROVIDER_PINNED = os.getenv("REVIEWER_PROVIDER") is not None

# Which providers bill is no longer a list of names here (ADR-060's amendment): it is one test,
# billed or not known, per provider and model — `providers.describe(...).billing.guard_trips` —
# because an Ollama on this computer can serve a cloud model that ollama.com bills, and a server
# of your own bills whoever it forwards to. The CLI cost guard (`llm.assert_provider_intent`)
# reads it.


# ============================================================
# Extraction configuration
# ============================================================

PDF_EXTRACTOR = os.getenv("PDF_EXTRACTOR", "pymupdf")

# Ingest size caps (docs/security.md S4, step S-1). Safety limits, not corpus tuning: they exist so
# one hostile or broken file cannot exhaust memory, and they sit far above any real document —
# the largest of this library's 98 is 31 MiB (2026-09-16). Checked before a file is opened: in
# the add review sheet (`extractors.get_format_status`) and before extraction
# (`ingest.cache.load_or_extract`).
MAX_INGEST_FILE_BYTES = int(os.getenv("DOC_MAX_INGEST_BYTES", str(1 << 30)))
# What an EPUB/DOCX/ODT says it expands to. CPython's zipfile truncates every entry at its declared
# size, so the declared total bounds what ebooklib, python-docx and odfpy can decompress even when
# an archive lies — `tests/unit/ingest/test_ingest_size_caps.py` pins that assumption.
MAX_ARCHIVE_EXPANDED_BYTES = int(os.getenv("DOC_MAX_ARCHIVE_BYTES", str(1 << 30)))
# Deflate cannot compress real data past ~1032:1 — that ceiling is reached only by a constant byte
# stream — so an entry claiming 1000:1 or more is the shape of a zip bomb, not of a document.
# Structural, so not an env knob.
MAX_ARCHIVE_ENTRY_RATIO = 1000
# The most files one add may name or expand to (docs/security.md S3 / step S-2). `inspect` walks a
# dropped folder on a request thread, so a pick of `C:\` would stat and format-check every file on
# the drive. 50,000 is 5x the 10,000-document contract — real folders also hold files that are not
# documents — and checks in ~9 s here (~11,000 files/s). No byte cap: `inspect` barely reads file
# contents, and each file is already capped above.
MAX_ADD_FILES = int(os.getenv("DOC_MAX_ADD_FILES", "50000"))


# ============================================================
# HuggingFace token (read, faster downloads)
# ============================================================

HF_TOKEN = os.getenv("HF_TOKEN")
if HF_TOKEN:
    os.environ["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN


# ============================================================
# Embedding model (Phase 5, Feature 1)
# ============================================================
# Active model is resolved by `doc_assistant.providers.embeddings.get_active_model_name()`.
# This constant is the env-var read at import time, kept for ergonomic access
# in places where the model name is part of a log line or a UI surface.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-base")


# ============================================================
# Experimental flags (Default set to best results)
# ============================================================

# Use parent-child retrieval: small chunks for retrieval precision
USE_PARENT_CHILD = (
    os.getenv("USE_PARENT_CHILD", "true").lower() == "true"
)  # Enabled by default -> better perf in testing

# Multi-query expansion
USE_MULTI_QUERY = os.getenv("USE_MULTI_QUERY", "false").lower() == "true"

# Number of chunks/parents passed to the LLM at query time (final rerank cut).
TOP_K = int(os.getenv("TOP_K", "10"))

# Candidate pool size fetched from EACH retriever (vector + BM25) BEFORE
# reranking. The cross-encoder needs more candidates than it returns to have
# room to reorder; this was previously hardcoded to 10 == TOP_K in pipeline.py,
# leaving the reranker almost nothing to do. CANDIDATE_K >= TOP_K is required
# (guarded below). NOTE: widening this changes retrieval output. Public-corpus A/B
# (2026-06-13, tests/eval/baselines/candidate_k_public_2026-06-13.md): no regression vs
# CANDIDATE_K=10, so 20 is kept as a safe default; the cross-paper crowding benefit still
# wants the private neuroscience arm to be a measured win. Set CANDIDATE_K=10 to
# reproduce the pre-split behaviour exactly.
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "20"))
if CANDIDATE_K < TOP_K:
    raise ValueError(f"CANDIDATE_K ({CANDIDATE_K}) must be >= TOP_K ({TOP_K})")

# Upper bound on the number of candidates fed to the cross-encoder reranker in one turn.
# Single-query retrieval (the shipped default — USE_MULTI_QUERY defaults false) unions at most
# 2*CANDIDATE_K docs across the two ensemble arms, so this cap PROVABLY never bites the default
# path. Multi-query (opt-in / U1 per-turn override) unions candidates across up to 4 query
# phrasings, which grew the rerank input — and thus the CPU cross-encoder cost — roughly 4x
# unbounded. The cap bounds that. Expressed relative to CANDIDATE_K so it scales with the
# candidate budget rather than being a corpus-tuned magic number, and stays > 2*CANDIDATE_K so
# the single-query path is byte-identical (guarded by a test). Candidates accumulate
# original-query-first with first-seen dedup, so the truncation drops the lowest-priority
# cross-variation tail, never the primary query's hits. The multiplier is a cost/recall tradeoff
# on the multi-query path — eval-gated (RIGOR_TODO RG-022), not a validated optimum.
RERANK_CANDIDATE_CAP = int(os.getenv("RERANK_CANDIDATE_CAP", str(CANDIDATE_K * 3)))
if RERANK_CANDIDATE_CAP < 2 * CANDIDATE_K:
    raise ValueError(
        f"RERANK_CANDIDATE_CAP ({RERANK_CANDIDATE_CAP}) must be >= 2*CANDIDATE_K "
        f"({2 * CANDIDATE_K}) or it would truncate the single-query default path"
    )

# How many passages the cross-encoder scores in one group on the processor. Each group is padded
# to its longest passage, so one long passage slows its whole group, and smaller groups waste
# less. Measured 2026-12-20 (docs/performance.md, the reranker group size): 8 took 0.89 s per
# question against 1.13 s at the library's default of 32, median over 12 questions x 3 passes,
# same order in all 36, scores equal to 7e-7. A graphics card keeps the library's default.
# Not a retrieval setting: it changes how the scores are computed, not what is ranked.
RERANK_CPU_BATCH = 8

# Hybrid-retrieval ensemble weight on the BM25 (sparse) arm; the vector (dense)
# arm gets the complement (1 - BM25_WEIGHT), so the two always sum to 1.0. LOCKED
# at 0.4 (vector 0.6) but "vibes-locked" — the split was never measured
# (docs/decisions.md; CONTEXT open question). Change only via an eval-harness
# experiment that beats the control beyond variance (rigor-gate), same rule as the
# rows above. Sweep it with `scripts/sweep_bm25_weight.py` (or the `--bm25-weight`
# flag on `scripts/run_eval.py`); resolved into `[bm25, vector]` weights by
# `pipeline.resolve_ensemble_weights`.
#   Reranker-dominance caveat: LangChain's EnsembleRetriever returns the FULL UNION
#   of both arms' CANDIDATE_K docs (no truncation), and the cross-encoder then
#   re-scores that whole union — so on the current pipeline this weight only reorders
#   the pre-rerank candidate list and CANNOT move post-rerank top-K recall. Measured:
#   tests/eval/baselines/bm25_weight_sweep_2026-07-03.md.
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.4"))
if not 0.0 <= BM25_WEIGHT <= 1.0:
    raise ValueError(f"BM25_WEIGHT ({BM25_WEIGHT}) must be in [0.0, 1.0]")

# Synthesis mode (Phase 6 / Integrity Chunk 2a — dual interpretation).
#   ai    -> dual-layer: deterministic evidence + labelled AI interpretation,
#            segmented into adjudicable (accept/reject/edit) claims.
#   human -> evidence layer only; the interpretation is the user's. The
#            interpretation LLM call is skipped (BE WISE-influenced path).
VALID_SYNTHESIS_MODES = ("ai", "human")
SYNTHESIS_MODE = os.getenv("SYNTHESIS_MODE", "ai").lower()
if SYNTHESIS_MODE not in VALID_SYNTHESIS_MODES:
    raise ValueError(
        f"SYNTHESIS_MODE must be one of {VALID_SYNTHESIS_MODES}, got {SYNTHESIS_MODE!r}"
    )

# Marker table-ingest (Phase 6 / Feature 4a). Concurrent `marker_single`
# subprocesses in the post-ingest CLI; each loads multi-GB surya models, so the
# bound is memory, not cores. Raise on a big-VRAM/RAM box; drop to 1 on OOM.
MARKER_MAX_WORKERS = int(os.getenv("MARKER_MAX_WORKERS", "2"))

# Python version `uvx` resolves the isolated Marker env against. marker-pdf pins
# deps (e.g. pillow==10.4.0) that have no cp313/cp314 wheels, so a newer default
# interpreter forces a from-source build that fails. 3.12 has wheels for the whole
# stack. Only applies to the `uvx` path (an on-PATH `marker_single` is used as-is).
MARKER_PYTHON = os.getenv("MARKER_PYTHON", "3.12")

# Marker version `uvx` fetches. **Pinned deliberately — an unpinned `uvx --from
# marker-pdf` re-resolves to the latest release on every invocation, so the table
# path changes with upstream and without a commit** (KI-42). marker-pdf 2.0.0 moved
# surya's inference to spawned backends: `vllm`, auto-selected whenever an NVIDIA GPU
# is present, shells out to `docker run`; the `llamacpp` fallback needs a
# `llama-server` binary. Both fail at the *layout* stage, before any OCR, so the
# whole runner dies on a box that has neither. 1.10.2 is the last 1.x and is
# verified working here (2026-08-08). Bump only after re-running the runner end to
# end — the failure mode is a hard stop, not a quality regression.
MARKER_VERSION = os.getenv("MARKER_VERSION", "1.10.2")


# ============================================================
# Chunking configuration (Phase 6 — chunking experiment)
# ============================================================
# These sizes were the variable under test in Phase 2.4 but were never
# measured — they lived as hardcoded constants in ingest.py. Making them
# env-driven is the prerequisite for sweeping chunk strategies through the
# eval harness without editing source (see scripts/sweep_chunking.py).
#
# Defaults reproduce the historical hardcoded values exactly, so this change
# is behaviour-preserving until an experiment justifies new values.
#
# NOTE: changing any of these invalidates the embedding cache — a sweep
# re-embeds the corpus per config. Budget accordingly.

# Parent chunks: large passages sent to the LLM at query time.
PARENT_CHUNK_SIZE = int(os.getenv("PARENT_CHUNK_SIZE", "2000"))
PARENT_CHUNK_OVERLAP = int(os.getenv("PARENT_CHUNK_OVERLAP", "200"))

# Child chunks: small passages embedded for retrieval precision.
CHILD_CHUNK_SIZE = int(os.getenv("CHILD_CHUNK_SIZE", "400"))
CHILD_CHUNK_OVERLAP = int(os.getenv("CHILD_CHUNK_OVERLAP", "50"))

# Baseline (single-chunk) retrieval store, used when USE_PARENT_CHILD is off.
BASELINE_CHUNK_SIZE = int(os.getenv("BASELINE_CHUNK_SIZE", "1000"))
BASELINE_CHUNK_OVERLAP = int(os.getenv("BASELINE_CHUNK_OVERLAP", "200"))


# ============================================================
# Figures (Phase 6 / Feature 4b — figure region detection)
# ============================================================
# Figures are binary, so — unlike tables — they are NOT spliced into the
# markdown cache. Each detected figure region persists as a `Figure` sidecar
# row plus a cropped PNG under FIGURE_DIR (Enrichment-Layer "sidecar by
# default"). See docs/specs/feature-4b-figure-detection.md.

# Sidecar PNG root, alongside chroma/ and library.db. Gitignored (binary).
FIGURE_DIR = DATA_PATH / "figures"

# Crop resolution for the per-region PNG. Raise for VLM-quality crops (4c),
# lower to save disk.
FIGURE_RENDER_DPI = int(os.getenv("FIGURE_RENDER_DPI", "150"))

# Per-region page-area floor: skip decorative images/icons below this fraction
# of the page so a logo never becomes a Figure row. Distinct from
# `regions.IMAGE_AREA_MIN` (0.05), which is the page-dominance threshold for
# classifying a whole page as a photo; this is the smaller per-region floor.
FIGURE_MIN_AREA_FRACTION = float(os.getenv("FIGURE_MIN_AREA_FRACTION", "0.02"))

# Ceiling: an image region this large IS the page, not a figure on it. A scanned
# document is one full-page image per page, and with only a floor above, every page
# of a scan became a "figure" — `hebb_1949.pdf` produced **365 figures for 365 pages**
# (exactly 1.00/page, zero captions), and 46% of the whole corpus's figure rows were
# page scans (measured 2026-08-08, 1452 rows).
#
# **Structural, not corpus-tuned** — the area-fraction distribution is bimodal with an
# effectively empty band: 783 rows below 0.7, **1** row in [0.7, 0.9), 669 at/above 0.9.
# Any cut in that gap selects the same rows (0.80 / 0.85 / 0.90 all partition 669/783
# identically); 0.85 is its middle. The two sides are different populations, not a
# continuum: below the cut **51%** carry a caption, at/above it **16%** — and in the
# top bucket (>=1.0 of the page) only **7%**.
#
# Paired with a caption exemption in `figures.detect_figure_regions`: a page-sized
# region WITH a caption is a genuine full-page plate and is kept (109 of them here).
# A scan has no text layer, so it has no caption to find — which is what makes the
# caption the right discriminator rather than a second area heuristic.
FIGURE_MAX_AREA_FRACTION = float(os.getenv("FIGURE_MAX_AREA_FRACTION", "0.85"))

# A full-page image is a genuine *plate* only if the page carries no more than this many lines of
# text — its caption, a running head, a page number. Above it, the page is prose that happened to
# be scanned as one image, and `is_page_scan` rejects it.
#
# This exists because the caption alone does not discriminate: a scan **with an OCR text layer**
# has a "Fig. N" block on every page, which silently exempted every page of three scanned
# documents (measured 2026-08-09 — 109 of 962 figure rows were whole pages, 55 of them already
# VLM-described). Line count rather than character count, because a caption split across blocks
# corrupts a character measure but not a line one.
FIGURE_PLATE_MAX_TEXT_LINES = int(os.getenv("FIGURE_PLATE_MAX_TEXT_LINES", "20"))


# ============================================================
# Figure VLM description (Phase 6 / Feature 4c — gated, API-only)
# ============================================================
# 4c turns the 4b `Figure` rows into VLM-described, retrievable figure chunks.
# This is the project's only API-only, *paid* enrichment, so it is gated three
# ways: a caption-length skip (a well-captioned figure needs no VLM), a per-doc
# call budget, and the 4b precondition that only figures with a rendered PNG are
# eligible. Anthropic-only by decision (vision + tool-use); no local path.

# Vision model for figure description. Defaults to Haiku 5.5 — vision-capable and
# the cheapest tier, about a tenth of Haiku 4.5's price per figure (docs/performance.md
# §1, LLM tokens per document). It accepts the forced `tool_choice` the describer sends
# and skips thinking on that call. Haiku 4.5 (`claude-haiku-4-5`) stays reachable via
# env; `claude-sonnet-5-5` for higher-fidelity crops (it rejects a forced tool choice,
# so the describer would need `auto` first).
FIGURE_VLM_MODEL = os.getenv("FIGURE_VLM_MODEL", "claude-haiku-5-5")

# Hard ceiling on VLM calls per document — the cost ceiling for one paper. A
# figure page beyond this many figures records `vlm_call_skipped_reason=
# "budget_exhausted"` rather than calling. Raise for figure-dense papers.
MAX_VLM_CALLS_PER_DOC = int(os.getenv("MAX_VLM_CALLS_PER_DOC", "30"))

# A caption at/above this many characters is treated as already self-describing,
# so the figure is skipped (`vlm_call_skipped_reason="caption_sufficient"`) — the
# VLM is a quality lever for thinly-captioned figures, not every figure. Set to 0
# to describe every eligible figure regardless of caption length.
FIGURE_CAPTION_DESC_MIN_CHARS = int(os.getenv("FIGURE_CAPTION_DESC_MIN_CHARS", "300"))


# ============================================================
# Reviewer self-improvement loop (Phase 6 / Integrity Chunk 2c)
# ============================================================
# The per-answer reviewer (Chunk 2b) is a biased sampler (it runs only on
# already-flagged answers) AND an LLM with its own tilts, so a recurring
# `failure_tag` is ambiguous by construction. The minimum-N gate keeps a raw
# count from being read as a finding: a tag is "actionable" only once it clears
# BOTH thresholds, and counts are always shown against their denominator. Below
# the gate the report reads "insufficient evidence." Tune on the first real
# distribution (see docs/decisions.md → Integrity Chunk 2c).

# A `failure_tag` must occur at least this many times to be reported as actionable.
MIN_FAILURE_TAG_COUNT = int(os.getenv("MIN_FAILURE_TAG_COUNT", "10"))

# ...and across at least this many *distinct answer records* (so one heavily
# re-reviewed answer can't trip the gate on its own).
MIN_FAILURE_TAG_DOCS = int(os.getenv("MIN_FAILURE_TAG_DOCS", "5"))

# How many characters of each retrieved chunk the reviewer/judge sees as evidence.
# Distinct from the ~300-char display excerpt on the provenance card: a faithfulness
# judge needs to actually *find* a claim's support, and 300 chars of a ~2000-char
# parent starves it into false "unsupported_claim" verdicts (observed 2026-06-17,
# self-eval: a capable judge failed well-grounded answers it simply couldn't verify).
# Wider = fairer judgement but more judge tokens; 1500 is a balance. Not persisted.
REVIEWER_EVIDENCE_CHARS = int(os.getenv("REVIEWER_EVIDENCE_CHARS", "1500"))

# ============================================================
# Live 7d epistemics markers (contested / superseded-trend chips)
# ============================================================
# Whether the chat turn surfaces 7d marker chips on source cards (PR-M1). Default ON
# (2026-07-07, KI-7 retirement): marker data now rests on the concept-skeleton's Node
# A/B stance pass, not the retired open-vocabulary concept graph — see
# docs/decisions/ADR-005-epistemics-markers-default-off.md (status note: superseded)
# and docs/KNOWN_ISSUES.md KI-7 (resolved). `EPISTEMICS_MARKERS_ENABLED=false`
# still opts out for anyone who wants the byte-identical no-marker path.
#
# ⚠ FLIPPED BACK TO **false** 2026-08-03 (KI-33, ADR-040/ADR-041) — the same containment R7 used,
# for the same reason, one layer down. Node-B stance is judged with **no document text in the
# prompt**, has no neutral label, and its verdict changes with a concept pair's index in a
# generated list (measured: one document, same 17 pairs, temperature 0 → four verdicts crossing
# the supporting/opposing boundary). So the markers encode list position, not the corpus, and
# 53.3% of assessed chunks carried one. G1 turned this on when Node B arrived; Node B has since
# been shown invalid, so it goes off until ADR-041 lands a rebuild on evidence.
# `EPISTEMICS_MARKERS_ENABLED=true` still opts back in — nothing was removed.
EPISTEMICS_MARKERS_ENABLED = os.getenv("EPISTEMICS_MARKERS_ENABLED", "false").lower() == "true"


# ============================================================
# Self-organizing wiki / synthesis layer (Phase 7 / Feature 6)
# ============================================================
# A derived, human-readable markdown layer over the corpus: cluster the library,
# emit one topic note per cluster (summary + tags + [[links]] + citations), as a
# sidecar under WIKI_DIR. Enrichment-Layer Pattern — idempotent, regenerable,
# never mutates the chunk store. See docs/doc-assistant-roadmap.md → Feature 6.

# Sidecar markdown root (Obsidian-compatible). Gitignored (derived, regenerable).
WIKI_DIR = DATA_PATH / "wiki"

# Topic summarization is the *generator* role (not a pinned instrument) and a
# per-cluster batch op — the same silent-spend profile as concept extraction. So,
# like CONCEPT_SKELETON_LLM_PROVIDER (Feature 7), it defaults to LOCAL Ollama
# *explicitly*, NOT to LLM_PROVIDER. This keeps `build_wiki --apply` free by
# default; `--provider anthropic` is opt-in and routes through the cost guard
# (`llm.assert_provider_intent`). Changed 2026-06-15 (was: inherit LLM_PROVIDER/
# LLM_MODEL — the footgun that billed a "local" run). See decisions.md → the
# "Enrichment provider-intent guard" ADR.
WIKI_LLM_PROVIDER = os.getenv("WIKI_LLM_PROVIDER", "ollama")
WIKI_LLM_MODEL = os.getenv("WIKI_LLM_MODEL", "llama3")

# Clustering: two documents share a topic when a DocSimilarity edge between them
# is at/above this cosine score (connected components). **Corpus-dependent — tune
# via --min-similarity.** Mean-pooled doc vectors of a same-domain library sit very
# tight (the public 10-paper RAG corpus is all ~0.88-0.96 cosine), so a low absolute
# threshold collapses everything into one blob; meaningful sub-topics there need
# ~0.93+. Default 0.90 is a realistic starting point, NOT a universal constant.
# The proper fix (relative / community clustering, threshold-free) folds into
# Feature 7's NetworkX/Leiden work — see docs/decisions.md → Deferred Improvements.
WIKI_MIN_SIMILARITY = float(os.getenv("WIKI_MIN_SIMILARITY", "0.90"))

# Gap signal: a topic note backed by fewer than this many source documents is
# flagged "citation-thin" (a structural knowledge-gap marker, not an LLM opinion).
WIKI_MIN_CITATIONS = int(os.getenv("WIKI_MIN_CITATIONS", "3"))

# How many chunk excerpts to sample per document as grounding for the summary.
WIKI_CHUNK_SAMPLE = int(os.getenv("WIKI_CHUNK_SAMPLE", "3"))

# The context window one topic summary must fit, in tokens: prompt + answer (KI-65). A
# topic's material grows with its size (~175 tokens per paper), so a large topic is
# summarised from a fixed sample of its papers, as many as fit, and the note says so.
# With Ollama the wiki asks the server for this window (`num_ctx`), lowered to the
# model's trained length when that is shorter; without it Ollama uses a VRAM-based
# default (4,096 on a 12 GB card) and silently keeps only the end of a longer prompt.
# 8,192 is a resource choice, not a quality one: every local model in use is trained on
# at least this much, and it holds 36 papers of the working library (2026-10-18). Raising
# it buys more papers per note at the cost of VRAM and time.
WIKI_CONTEXT_TOKENS = int(os.getenv("WIKI_CONTEXT_TOKENS", "8192"))

# The context window every other Ollama call asks for (`num_ctx`), in tokens: the streamed answer
# (`pipeline.build_chat_model`) and the one-shot client (`llm.make_client` — reviewer, judge,
# taxonomy, gap suggestions). Without it Ollama falls back to a VRAM-based default (4,096 on a
# 12 GB card) and, on overflow, keeps only the last half of the window, so the start of the
# prompt — where the instructions to cite sit — never reaches the model, and the call still
# succeeds. Measured 2026-10-26 (RG-012 for 0.7.0): answer prompts of 4,032-5,176 tokens on 10
# sources were cut to 2,050, and 0 of 3 answers cited. 8,192 holds the largest of those plus the
# answer. A resource choice, not a tuned one: Ollama clamps it to the model's trained length.
OLLAMA_CONTEXT_TOKENS = int(os.getenv("OLLAMA_CONTEXT_TOKENS", "8192"))

# Clustering primitive: when true, the wiki groups documents by the concept-skeleton's
# *communities* (threshold-free Louvain — adapts to the corpus's own structure) instead
# of the absolute-cosine WIKI_MIN_SIMILARITY union-find above. This is the fix for the
# same-domain-saturation problem (decisions.md → Deferred Improvements). Landed INERT:
# default false keeps shipped 6a-6d byte-identical, and even when on, `wiki.
# load_communities` falls back to cosine clustering if the `data/skeleton/skeleton.json`
# sidecar is absent (so run `build_concept_skeleton --apply` first). The default flips
# once the re-cluster is validated on data.
WIKI_USE_CONCEPT_COMMUNITIES = os.getenv("WIKI_USE_CONCEPT_COMMUNITIES", "false").lower() == "true"


# ============================================================
# Concept skeleton (Phase 7 / Feature 7, curated-vocabulary skeleton)
# ============================================================
# The curated-vocabulary + deterministic-skeleton redesign of Feature 7
# (docs/archive/concept-graph-redesign.md; supersedes the retired open-vocabulary
# `concept_graph.py`, KNOWN_ISSUES KI-7 — retired once Node A/B landed). Node A
# (the deterministic skeleton) makes ZERO LLM calls; Node B is the confined LLM
# relation/stance pass. Sidecar artifact + sidecar tables, regenerable, never
# mutates the chunk store (Enrichment-Layer Pattern). These are ordinary config
# contracts, NOT eval-locked retrieval settings.

# Sidecar root: data/skeleton/skeleton.json + the per-doc extraction cache.
# Gitignored (derived, regenerable).
CONCEPT_SKELETON_DIR = DATA_PATH / "skeleton"

# Two concepts get a co-occurrence edge only when co-present in at least this many
# *chunks* (chunk-level, not document-level — Decision 4: doc-level co-occurrence on a
# same-domain corpus saturates into a meaningless dense graph). VALIDATED by the R5
# decision run (ADR-008; `tests/eval/baselines/rg001_concept_skeleton_r5_2026-07-02.md`):
# K=2 gives 21.5% density + clean topic communities on the 76-doc corpus. Headline density lever.
CONCEPT_SKELETON_MIN_COOCCURRENCE = int(os.getenv("CONCEPT_SKELETON_MIN_COOCCURRENCE", "2"))

# How a concept's presence in a document is counted. "every_form" (default since 2027-01-01, the
# owner's choice) counts what the Mentions view counts (ADR-059): the forms given, their plural and
# possessive, a form the extraction broke, and a short form the paper spells out as the concept. On
# 52 public papers and 29 concepts: 22 concept-document pairs gained, none lost
# (`tests/eval/baselines/every_form_presence_2027-01-01.md`). The two older rules stay selectable,
# and a graph keeps the rule it was built with until it is rebuilt.
#
# "boundary" (Decision 2 / R2; the default before) counts the forms given, as written: only
# whole-word (alnum-bounded) surface-form occurrences, so "bert" does NOT fire inside
# "sbert"/"colbert"/"roberta" — the substring inflation that fabricated co-occurrence edges
# and confounded the RG-008/009 runs. "substring" keeps the original raw str.count behaviour
# as the A/B lever for the RG-008 comparison. VALIDATED over "substring" (R5 / ADR-008:
# substring inflated density ~1.7x and halved the provenance-strength median — fabricated edges).
CONCEPT_SKELETON_PRESENCE_MODE = os.getenv("CONCEPT_SKELETON_PRESENCE_MODE", "every_form")

# Louvain is randomized; a fixed seed makes community assignment reproducible so the
# skeleton.json artifact is byte-identical to rebuild (ADR-1, carried over from PR-16).
CONCEPT_SKELETON_SEED = int(os.getenv("CONCEPT_SKELETON_SEED", "42"))

# Node B (deferred, LLM relation/stance enrichment) defaults to LOCAL Ollama
# *explicitly*, NOT to LLM_PROVIDER — the same credit-leak footgun guard as the wiki
# and the old concept graph (KI-4). An Anthropic run is opt-in via --provider and
# routes through `llm.assert_provider_intent`. Node A never reads these.
CONCEPT_SKELETON_LLM_PROVIDER = os.getenv("CONCEPT_SKELETON_LLM_PROVIDER", "ollama")
CONCEPT_SKELETON_LLM_MODEL = os.getenv("CONCEPT_SKELETON_LLM_MODEL", "llama3.1:8b")

# Gap detection's Tier-2a stochastic ceiling (SPRINT-005 / gap_suggest.py) is the same
# confined-LLM-suggestion profile as Node B — defaults to LOCAL Ollama *explicitly*, NOT
# LLM_PROVIDER (KI-4 credit-leak guard). An Anthropic run is opt-in via --provider and
# routes through `llm.assert_provider_intent`. gap_suggest.py never reads these itself —
# it takes an already-built LLMClient; only scripts/build_gaps.py resolves them.
GAP_SUGGEST_LLM_PROVIDER = os.getenv("GAP_SUGGEST_LLM_PROVIDER", "ollama")
GAP_SUGGEST_LLM_MODEL = os.getenv("GAP_SUGGEST_LLM_MODEL", "llama3.1:8b")

# Taxonomy auto-propose (ADR-028 D8 / taxonomy_propose.py) — same confined-suggestion profile
# again: LOCAL Ollama *explicitly*, NOT LLM_PROVIDER (KI-4 credit-leak guard). It is also the
# highest-volume of the three (one pass over every unplaced concept + unclassified document, two
# calls each), so an inherited paid default would be the most expensive footgun of the set.
# `taxonomy_propose.py` never reads these — only scripts/propose_taxonomy.py resolves them.
#
# The model is `qwen3.5:9b`, not the `llama3.1:8b` its two siblings above use, and that is a
# measured choice rather than a preference: RG-015 ran the whole 97-document corpus through three
# local instruments against hand-labelled ground truth (division level, defensible-set scoring,
# ground truth fixed before any placement was read). qwen3.5:9b 87% · llama3.1:8b 82% ·
# qwen2.5:7b 70%, over a 60% always-answer-majority baseline. It is also the only one of the three
# whose confidence correlates with correctness at all (+0.042 vs qwen2.5's **-0.026**) — still far
# too weak to threshold on, but not actively misleading. Full run: `docs/DEVLOG.md` (2026-07-26)
# and `.claude/RIGOR_TODO.md` RG-015. NOTE: this is a *thinking* model — it only works because
# `llm.OllamaClient` now sends `reasoning=False` (KI-28); with reasoning on, its answer never
# reaches `message.content` inside the 256-token budget and every item reads as unparseable.
TAXONOMY_PROPOSE_LLM_PROVIDER = os.getenv("TAXONOMY_PROPOSE_LLM_PROVIDER", "ollama")
TAXONOMY_PROPOSE_LLM_MODEL = os.getenv("TAXONOMY_PROPOSE_LLM_MODEL", "qwen3.5:9b")


# ============================================================
# Keyword extraction (concept-skeleton vocabulary seed) — KI-13
# ============================================================
# Deterministic, zero-LLM corpus TF-IDF over the cached markdown. Populates the
# `keywords` table (source="extracted"), which seeds concept-skeleton vocabulary
# candidates (scripts/seed_concepts.py → --promote). Additive + idempotent, never
# mutates the chunk store (Enrichment-Layer Pattern). Ordinary config contracts,
# NOT eval-locked retrieval settings — tune freely.
#   KEYWORDS_PER_DOC — top-scored candidate phrases kept per document.
#   KEYWORD_NGRAM_MAX — longest candidate phrase (1..N tokens; 3 = up to trigrams).
#   KEYWORD_MIN_CHARS — drop candidates shorter than this (letters+digits, no spaces).
KEYWORDS_PER_DOC = int(os.getenv("KEYWORDS_PER_DOC", "15"))
KEYWORD_NGRAM_MAX = int(os.getenv("KEYWORD_NGRAM_MAX", "3"))
KEYWORD_MIN_CHARS = int(os.getenv("KEYWORD_MIN_CHARS", "3"))
# corpus_band mode (cross-document concept-graph vocabulary): keep only terms whose
# document-frequency is in [KEYWORD_MIN_DF, floor(KEYWORD_MAX_DF_FRAC * N)] — shared
# mid-frequency concepts, excluding paper-specific singletons AND ubiquitous hubs (the two
# failure modes RG-001 measured). KEYWORD_CORPUS_TOP_K caps the global vocabulary size.
# General defaults — deliberately NOT tuned to any one corpus.
KEYWORD_MIN_DF = int(os.getenv("KEYWORD_MIN_DF", "2"))
KEYWORD_MAX_DF_FRAC = float(os.getenv("KEYWORD_MAX_DF_FRAC", "0.7"))
KEYWORD_CORPUS_TOP_K = int(os.getenv("KEYWORD_CORPUS_TOP_K", "60"))

# contrastive mode (R3 / ADR-006): termhood = C-value nested discount * reference-corpus
# "weirdness". Defaults frozen a priori (before looking at output), per the rigor rule.
#   KEYWORD_WEIRDNESS_REF_CEILING — the wordfreq zipf ceiling; per token, weirdness =
#     max(0, ceiling - zipf(token)); an OOV technical token (zipf 0) → the full ceiling
#     (maximally weird). 8.0 ≈ the top of the zipf scale ("the" ≈ 7.7).
#   KEYWORD_CONTRASTIVE_MIN_CVALUE — drop candidates whose C-value is at/below this (a
#     fully-nested fragment with no standalone occurrences). 0.0 = drop only pure nesting.
KEYWORD_WEIRDNESS_REF_CEILING = float(os.getenv("KEYWORD_WEIRDNESS_REF_CEILING", "8.0"))
KEYWORD_CONTRASTIVE_MIN_CVALUE = float(os.getenv("KEYWORD_CONTRASTIVE_MIN_CVALUE", "0.0"))

# Semantic concept layer (concept_semantics.py, #2) — grounds vocabulary in meaning, not
# frequency. ABSTRACT_CONCEPTS_TOP_K: candidate concepts pulled from a scientific paper's
# title+abstract (concept-dense; papers only). General defaults.
ABSTRACT_CONCEPTS_TOP_K = int(os.getenv("ABSTRACT_CONCEPTS_TOP_K", "12"))
# The one definition of "the same concept" (ROADMAP 53): the merge preview (`suggest_concepts
# --near`) and the merge (`curate_concepts --dedup`) both compare label (+ definition) embeddings
# with CONCEPT_MERGE_MODEL at >= CONCEPT_MERGE_COSINE. These are the merge's old effective values
# (bge-base, 0.9), kept because they were the only non-destructive pair measured: on 357 concept
# labels (2026-09-17) SPECTER2 scores a median pair 0.842, so the preview's old 0.85 would merge
# 354 of them into one; bge-base at 0.9 merges none, at 0.85 merges 34 — ~7 true duplicates, the
# rest narrower terms. No threshold separates duplicates on labels; the hand score is open.
# Record: tests/eval/baselines/concept_merge_cosine_2026-09-17.md.
CONCEPT_MERGE_COSINE = float(os.getenv("CONCEPT_MERGE_COSINE", "0.90"))
CONCEPT_MERGE_MODEL = os.getenv("CONCEPT_MERGE_MODEL", "bge-base")
# Embedder for title+abstract candidate work (`--from-abstracts` / `--anchor-ranked`). Defaults to
# the academic SPECTER2 rather than the retrieval bge, on the reading that bge compresses
# same-domain concepts into a narrow cosine band (~0.6-0.7) and SPECTER2 (trained on scientific
# title/abstracts) spreads them. **Not** the merge embedder: on bare concept labels the reverse
# held (2026-09-17 — SPECTER2 median 0.842 / p99 0.924, bge-base 0.493 / 0.661), see
# CONCEPT_MERGE_MODEL. Overridable; falls back to whatever the registry resolves.
CONCEPT_EMBED_MODEL = os.getenv("CONCEPT_EMBED_MODEL", "specter2")


# ============================================================
# Logging / observability (ADR-003)
# ============================================================
# structlog is the single logging substrate (rule #5). These two knobs are read
# by `logging_config.configure_logging`, which each app entrypoint calls once.
# They are a CONFIG CONTRACT, not a locked setting — change freely via env, no
# eval experiment needed (unlike the retrieval knobs above).
#   LOG_LEVEL — root level; "INFO" keeps CLI progress visible (the converted
#               print() statements log at info).
#   LOG_JSON  — False → human-readable ConsoleRenderer (dev/CLI default);
#               True  → JSONRenderer for machine consumption / a deployed,
#               observed FastAPI context. The env var IS the "deployed" signal.
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_JSON = os.getenv("LOG_JSON", "false").lower() == "true"
