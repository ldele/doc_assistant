<!-- status: archived · updated: 2026-12-22 · class: disposable -->

# KNOWN ISSUES — resolved (archive 002)

Closed entries moved **verbatim** out of `.claude/KNOWN_ISSUES.md` on 2026-09-10, and KI-48 on 2026-09-16 (the file's own shape rule: open issues in full, closed ones as one-line index rows). Same split as archive 001. Numbering is global and never reused. KI-60 (last entry) was filed and closed on 2026-10-01; its account here is the closed one, with the measurements taken after the fix. The last eight (KI-112, 106, 105, 93, 92, 91, 65, 57) came on 2026-12-20, word for word from the public file (ADR-074 point 5). KI-26, the last entry, came on 2026-12-21, when the live file took its open-only shape.

## KI-52 — deleting a document from the Library left its registry row behind, so the app reported a file as *missing* that the user deleted through the app — **FIXED 2026-08-28**

**Found while cleaning up after the KI-51 work**, by noticing `source_files` held 102 rows against
98 files on disk. All four extras were documents deleted minutes earlier through
`DELETE /api/library/documents/{id}`, and `/api/sources` reported every one of them as `missing`.

**Cause.** `library/documents.py::delete_document` never touches `SourceFile` — the module contains
no reference to it at all. It removes the `Document` row, the chunks, the figure dir and the cached
markdown, and sends the source file to the Recycle Bin, but the registry row that named that file
survives. `registry.scan_sources` then derives `missing` for it, correctly and forever.

**Why it matters, and why it is small.** `missing` is meant to say *something happened to this file
behind the app's back* — a moved folder, an unplugged drive. Using it for a file the user deleted
**through the app** is the app misreporting its own action, and the row cannot be cleared from the
UI. It is not data loss and nothing is orphaned in the index: the document and its chunks are
genuinely gone, so retrieval is unaffected. It is cruft plus a misleading label.

**It is the mirror of KI-51 part 1**, which was the same seam in the other direction: undo removed
the registry row and left the document. That half is now fixed, and `library/add.py::undo_add`
shows the shape a fix takes — resolve the row through its own root, then remove both sides.

**Fixed 2026-08-28, on purpose and with its own tests**, alongside the ADR-046 delete dialog —
which is the change that had to touch this path anyway, so the deferral held exactly as long as it
should have. `documents._forget_source_row` drops the row, matched through `registry.pathkey` and
resolved through **its own root**, so a same-named file under another root is untouched (the
mistake that once deleted an unrelated document out of the library; a test pins it).

**The row goes only when the file goes.** With `delete_file=False` the file is still on disk and no
longer indexed, which is precisely what `derive_status` reports as `new` — the row is still true,
and keeping it is what lets the next scan offer the file again. The bug was never "the row exists";
it was "the row survives the file".

**Verified live:** deleting a document with *Also delete the file* left 0 rows mentioning it and
`/api/sources` back to 98 — where before it lingered as `missing` with no way to clear it.

## KI-51 — "Undo all" did not undo an indexed add: the document, its chunks and the referenced root all survived — **FIXED 2026-08-28** (all three parts; kept for the shape)

**Measured 2026-08-28 against the live 97-document library**, which was restored to baseline
afterwards and verified row-for-row against `data/library.db.bak-20260828-prewalkthrough`
(documents 97 · source_files 97 · source_roots 1 · figures 881). Three separate holes, one theme:
**undo withdraws the registry row and stops there, while the add reached further than that.**

**1 · Undo after index-now leaves the document behind.** Added `walkthrough-note.md` in `copy`
mode with index-now ticked: library 97 -> 98 documents, 39,131 -> 39,135 chunks. `POST
/api/documents/undo-add` then returned `{"undone": 1}`, deleted the file from `data/sources/` and
dropped the `source_files` row — and **left the `documents` row and its 4 chunks in place**.
`/api/library/documents` still listed it; the corpus still read 98 / 39,135. Removing it properly
via `DELETE /api/library/documents/{id}` reported `chunks_removed: 4`, which is what undo should
have done. So after the advertised undo the library holds a document whose file *the app itself
just deleted*: still listed, still retrievable, still citable, and impossible to open.
`library/add.undo_add` only ever touches `source_files` (plus the copied file); it never consults
`documents`. `AddDocuments.svelte:242` offers "Undo all" whenever `applied.added.length > 0`, with
no regard for whether `indexPaths` ran.

**2 · Undo in reference mode never withdraws the reference.** The same file added in `reference`
mode behaved correctly on the way in — nothing copied (the library folder stayed at 97 files), a
new `source_roots` row of kind `referenced`, `origin='referenced'` — and correctly on the way out:
the user's own file was **byte-identical** after undo (sha256 checked before and after), which is
the ADR-014 amendment holding. But the `source_roots` row **survived**. The next `/api/sources`
scan re-discovered the file under that still-registered root as `status: "new"` — so the folder is
still referenced, and the next "index all" would re-ingest precisely what the user undid, without
asking. Un-adding the only file from a referenced root does not un-reference the root.

**3 · The undo was offered while the indexing it would undo was still running — FIXED 2026-08-28.**
`POST /api/ingest` is `status_code=202` and `indexPaths` only checks `r.ok`, so `apply()` returned
as soon as the run was *accepted*, and "Added N" with a live **Undo all** appeared while the worker
was still reading the file.

**Corrected 2026-08-28 — this was never a data-loss bug, and the original filing said it was.**
`routers/sources.py::_running` predates this branch and already 409s both `/api/documents/add` and
`/api/documents/undo-add` while an ingest is in flight, and `status.state` is set to `running`
synchronously *before* the 202 returns, so there is no gap. Clicking Undo mid-run therefore
produced an error, not a deleted file. The real defect was smaller and still worth fixing: the
sheet presented a control that could only fail, and surfaced the refusal as a raw `applyError`.

The fix: the sheet records that *it* started a run (`startedIngest`), derives `indexing` from the
shared `ingestRun` watcher, says "Still indexing — progress is in the status bar", and disables
**Undo all** with that reason until the run ends — so the UI now agrees with the guard the API
already enforced. Verified live: the button greys out on apply and re-enables on completion.
**Done stays enabled throughout** — the sheet is closable; only the control that would fail waits.

*Note the gate is deliberately narrow:* it keys on this sheet's own run, not on any run, and the
API permits only one ingest at a time (409). A run started elsewhere does not disable this undo.

**Why nothing caught it.** The feature had never been driven — this is the first time. `svelte-check`
(205/0) and `node:test` (150) cannot reach a `.svelte` component at all (`apps/desktop/CLAUDE.md`),
and the Python suite exercises `undo_add` against `source_files` only: there is no test that
indexes and *then* undoes.

**Not a regression from the 2026-08-27 review.** All three guards that review added to `undo_add`
(library root · `origin='copied'` · the time window) held exactly as written, and reference mode
did not touch the user's file. This is missing **scope**, not broken correctness in what is there.

**Parts 1 and 2 fixed 2026-08-28, in `undo_add`** — which already resolved each row through its
own root, so it could also be told to finish the job:

* `_purge_document_for` removes the `Document` the add produced, via the extracted
  `library.documents.purge_document_record` (row + chunks + figure dir + cached markdown), so one
  definition of "remove a document" serves both undo and delete. **The guard is the point:** the
  document must resolve to the same path *and* have been added inside
  `UNDO_DELETE_WINDOW_SECONDS`, because a path can carry a document the user has had for months —
  under ADR-047 a replacement even inherits its id — and undo must not destroy that on their
  behalf. A decline is logged, never silent. Without a `chroma_db` handle the row is left alone
  rather than orphaning its chunks: a caller that cannot reach the index cannot finish the job, and
  half-removing is worse than not starting.
* `_drop_root_if_emptied` withdraws a `referenced` root once its last file goes. The library root
  is exempt — an empty library is a normal state, not a stale reference.

**Verified live against the real library**, both directions: an indexed add went 98 → 99 documents
/ 39,705 → 39,706 chunks and came back to **98 / 39,705** on undo, with no `documents` or
`source_files` row left; and a reference-mode add went 1 → 2 roots and back to **1**, with the
user's own file byte-identical (sha256 before and after) and the scan no longer offering it as
`new`. Six unit tests cover the guards, including the two that must *decline*.

**The ADR-014 amendment is untouched:** reference mode still never touches the file.

## KI-49 — a guarantee added at one layer can be defeated by an earlier pass, and the run still exits 0 — **FIXED 2026-08-25, kept for the shape**

**What happened.** ADR-047 gave `_existing_document_id` a source-path fallback so a document keeps
its identity across a re-extraction. It was verified directly against the live library — **97/97
documents kept their id** — and reported as such. The very next full re-ingest **destroyed 767 of
881 figure rows, 1,170 keywords and 381 epistemics rows**, and reported `exit=0` with no error, no
warning, and a plausible-looking log.

**Why the verification was worthless.** `ingest.main()` runs `cleanup_orphans_sqlite` **before**
the document loop. That pass was hash-keyed too: it re-extracts every source, finds the hashes no
`Document` row still matches, and **deletes those rows**, FK-cascading the sidecars. By the time
`_existing_document_id` was called there was nothing left for it to find. The fallback was correct
and unreachable.

**The generalisable trap, which is why this stays filed after the fix:**

1. **A component proved is not a system proved.** The probe called the resolver directly. Nothing
   exercised the *order* the pipeline actually runs in, and the order was the whole bug.
2. **`exit=0` is not a verification.** The destructive path is a `session.delete` inside a sweep
   that is *supposed* to delete things. Nothing distinguishes "removed what it should" from
   "removed everything" without comparing counts to a baseline.
3. **Cheap invariants beat careful reasoning.** One before/after count comparison caught in seconds
   what a reading of the resolver could not. Take a baseline before any bulk operation.

**What now guards it:** `tests/unit/test_cleanup_keeps_reextracted.py` pins gone-vs-stale in both
directions and `tests/unit/test_document_identity.py` pins the resolver — but neither would have
caught this alone. The ordering is covered by `tests/integration/ingest/test_ingest_orphan_cleanup.py`,
which runs `ingest.main()` end to end.

**Two traps found while verifying the fix, both worth knowing independently:**

- **Copying `data/` breaks identity matching.** `documents.source_original` still points at the
  original location, which is exactly what the fallback matches on, so a trial against a copy
  silently creates duplicates instead of updating. Rewrite `source_original`, `source_cache` and
  `figures.image_path` before trusting such a trial.
- **`_chroma_base()` relocates the vector store to `%PROGRAMDATA%` when `DATA_PATH` is non-ASCII**
  (`config.py`, guarding a chromadb persistence bug). A scratch dir under a home containing an
  accented character resolves non-ASCII, so `DOC_DATA_DIR` there yields an **empty** Chroma rather
  than the copied one — the first trial classified nothing and exercised none of the fix while
  appearing to pass.

**Do not** conclude from this that the sweep should never delete. A source file that is genuinely
gone must still end its document; that half is asserted too.

## KI-48 — the EPUB/HTML extractor fix invalidated all 97 PDF caches, and re-extracting them now lands on KI-47 and KI-43 — **FIXED 2026-08-25** (option 3; closed in the live file 2026-09-16)

**Found:** 2026-08-25, checking that AD3b's `get_cache_path` change had not moved any existing
cache entry. It had not — every library document still resolves to the same mirror path — but all
**97 of 97 read stale**: recorded fingerprint `2ce7639c…`, current `686aa2df…`.

**Cause, and it is working as designed.** `extraction_fingerprint()` hashes the *bytecode* of every
function in `extractors`, which is KI-40's whole point: a logic change must invalidate the cache
without anyone remembering to bump a constant. Commit `f285212` (2026-08-24) refactored `extract_epub` and
`extract_html` onto a shared `_soup_to_markdown`, so the bytecode changed, so every cache entry
went stale — **including the 97 PDFs, whose extraction path that commit does not touch.** Bytecode
hashing cannot tell which format a change affected.

**Why this is not just wasted CPU.** The DEVLOG for that commit says *"blast radius zero (corpus is
97/97 PDF), so nothing was re-ingested"*. That was true of the *output* at the time and is **wrong
about the cache**: the next ingest re-extracts all 97. And re-extraction today is not a no-op —
measured on 3 of 97, fresh output differs from cached (124747→124938, 57239→57257, and one with an
identical length but different bytes). That difference is **KI-47** (Tesseract is now on PATH, so
scans OCR where they previously yielded nothing), not `f285212`. Which then walks into **KI-43**:
identity is the extracted content, so changed text means changed `doc_hash` means every id-keyed
sidecar (figures, epistemics, concept presence) is orphaned for the documents that move.

**The user-visible symptom, confirmed against the real library 2026-08-25:** every document now
derives **`changed`**, not `ingested` — `derive_status(file_exists=True, cache_fresh=False,
has_document=True)` is `changed` by definition, and `cache_fresh` is False for all 97. So the
Library pane shows the whole corpus as pending re-ingestion. **That is the honest reading** (the
caches genuinely no longer match the current extractor), and it is *not* caused by the AD3b
migration — it followed `f285212` the moment that commit existed in the tree. Anyone opening the
app and seeing 97 `changed` badges is looking at this issue, not at a broken migration.

**What is NOT the problem.** AD3b's cache change is not implicated: library files keep the exact
mirror layout (a source's path under `data/sources/`, mirrored under `data/cache/` with an `.md`
suffix), verified over all 97, and only files
*outside* the library folder take the new digest-keyed path.

**Options, none taken yet — this is a decision, not a bug to patch:**
1. **Accept it** — re-extract the corpus once, knowing sidecars orphan per KI-43, and re-run the
   enrichment passes after. Honest, costly, and the only option that leaves the library consistent
   with today's extractor.
2. **Pin Tesseract out of the run** for the re-extraction so KI-47 does not also fire, isolating
   the change to `f285212`'s (nil) effect on PDFs. Cheapest way to make the re-extraction a true
   no-op, at the cost of leaving the one scan unreadable again.
3. **Make the fingerprint per-format** so an EPUB/HTML change cannot invalidate PDF caches. The
   real fix, and the largest: it means splitting `extraction_fingerprint` by dispatch target.

**Do not** work around it by re-recording the old fingerprint onto the new caches — that is
KI-40 re-introduced, and it is the exact failure that let extraction fixes sit unused.

**Closed 2026-09-16 (added at the move; the body above is verbatim).** Option 3 was taken the same day: `extraction_fingerprint(suffix)` is scoped to one format's call graph (DEVLOG 2026-08-25 (3), `a289d3f`, `src/doc_assistant/ingest/cache.py`), and the corpus was re-extracted once (DEVLOG 2026-08-25 (5)). Guards: `tests/unit/test_extraction_cache_fingerprint.py` `test_a_change_to_a_formats_entry_point_moves_only_that_format`, `test_changing_one_formats_helper_leaves_the_others_alone`, `test_a_renamed_extractor_does_not_silently_re_extract_the_corpus`. The heading stayed OPEN for three weeks after the fix, and the 0.6.0 ROADMAP listed it as an open defect.

## KI-42 — Marker is unrunnable on this box, so the table-extraction runner is silently broken; `marker-pdf` was never pinned — **FIXED 2026-08-08**

**✅ FIXED same day, three changes.**
1. **Pinned** — `config.MARKER_VERSION = "1.10.2"` (the last 1.x), used as
   `uvx --from marker-pdf==<version>`. Verified end to end: the table runner found **7 tables** in
   `rag_lewis_2020.pdf` in 40 s. **Bump only after an end-to-end run** — the failure mode is a hard
   stop, not a quality regression, and 2.0.0 is the proof.
2. **A non-zero exit is now `MarkerUnavailableError`, and the runner refuses to swallow it.** The
   load-bearing distinction: *a document with no tables still exits 0*, so a non-zero exit is the
   tool failing, not the PDF being unusual — one fact about the machine, not 97 about the corpus.
   The run stops and names the cause instead of grinding out 96 more useless rows.
3. **The report stopped hiding it** — errors sort **first** (they used to sort below every success,
   since ranking was by table count) and error notes are **no longer clamped to 30 characters**,
   which had been cutting the cause off mid-word.

10 guard tests in `tests/unit/test_marker_availability.py`.

**The trap that must not be undone:** the old guard checked that `uvx` **exists**. It does exist —
the failure was two layers deeper, at model-spawn time. **A guard that tests the launcher instead of
the capability reports green on a broken path**, which is the same shape as the RG-012 gate that
restated a contract rather than calling it. If a cheap capability probe is ever wanted, it must
actually run Marker on a real page; `--help` would have passed on 2.0.0.

**The rule this earns:** *an out-of-process escape hatch is still a dependency. Unpinned, it is a
dependency that changes without a commit.*

---

**Original diagnosis, kept because the failure mode generalises:**

**Found:** 2026-08-08, attempting RG-025's Marker-vs-Tesseract comparison. `uvx --from marker-pdf
marker_single` now fails at the **layout** stage — before any OCR — because current `surya` routes
inference through a spawned backend:

- **`vllm`**, auto-selected whenever an NVIDIA GPU is present (so: this box), shells out to
  `docker run`. Docker Desktop is installed but not running, and it would also pull a container image.
- **`llamacpp`**, the fallback (`SURYA_INFERENCE_BACKEND=llamacpp`), needs a `llama-server` binary
  that is not installed; its documented install path covers only macOS and Linux.

**The blast radius is not the comparison — it is `scripts/extract_tables_marker.py`.** That runner
resolves Marker through the *same* command (`eval_marker_tables._marker_command`), so the
high-fidelity table-extraction enrichment path does not run here at all. Nothing surfaced this: the
runner's own guard only checks whether `uvx` **exists**, which it does — the failure is deeper, at
model-spawn time.

**Root cause: `uvx --from marker-pdf` is unpinned**, so every invocation fetches the latest upstream
release and the project's behaviour drifts with it. `scripts/eval_marker_tables.py:85` still
describes running "against the pinned marker-pdf version at build time" — **there is no pin anywhere
in the repo**, so that comment now documents a guarantee that does not exist.

**Fallback while it was broken:** `python -m scripts.extract_tables` (pdfplumber), which the runner
already names — lower fidelity, but it runs. No longer needed; see the fix above.

## KI-41 — the 2026-06-06 chunking sweep compared one configuration with itself six times — **RESOLVED 2026-08-08** (re-swept; lock now measured)

**✅ RESOLVED.** The cause was fixed (KI-38), the silent-failure mode was closed by the sweep's own
preflight (below), and **the experiment was re-run twice on 2026-08-08** — public 10 / paid Haiku
and 97 docs / 35 cases / local Ollama. Both self-audited: **6 distinct geometries recorded per run**
(was: 1 geometry with 6 notes), and `token_input` spans **2529 → 7044** where the void run read
4326.7 on every case of every config. **The defaults survived on evidence** — nothing beat
`2000/200 · 400/50` beyond variance — so the outcome matches the void run's claim by coincidence,
which is precisely why the audit trail rather than the verdict is the thing to keep.
Baselines: `tests/eval/baselines/chunking_sweep_{public,private}_2026-08-08.md`. RG-026 closed.
The account below is kept because the failure mode generalises.

---

**Found:** 2026-08-07, tracing KI-38's blast radius. `scripts/sweep_chunking.py` drives its grid by
passing `PARENT_CHUNK_SIZE` / `CHILD_CHUNK_SIZE` (+ overlaps) in the subprocess environment — and
`config.load_dotenv(override=True)` then replaced all four with `.env`'s values before the ingest
read them (KI-38). Every grid row therefore re-embedded and evaluated **the same corpus**.

**Proven from the stored runs, not inferred.** `case_results.token_input` scales with the size of
the evidence block, so a parent-size change from 1000 to 3000 must move it. Across all **18 runs**
(6 configs × 3 trials, `data/eval.duckdb`):

| | mean `token_input` | min | max |
|---|---:|---:|---:|
| every one of the 6 configs | **4326.7** | **3582** | **5106** |

Per case, the control (parent 2000) and parent 3000 are **identical on all 10 cases** — 3626 / 3984
/ 4816 / 4734 / 5106 / 3582 / 4625 / 4406 / 4540 / 3848, twice. The field is live, not a constant:
other experiments in the same DB read 4372.7 (`candk20`) and 4615.8 (the post-ADR-036 re-measure).

**Consequences.**
1. **`docs/decisions.md` / the locked-settings row overstate what is known.** "6-config sweep on
   public corpus — none beats it" is now "never measured"; the row is corrected to say so.
2. **The spread the baseline reports is the harness's noise floor, and that part is a free result
   worth keeping.** `contains_all` 0.906–0.933 and `llm_judge` 3.793–3.951 were produced by
   **identical inputs**, so at n=3 on the public 10 that band is noise, not signal. The baseline's
   own reading ("within the trial-to-trial noise bands") was right for a reason it did not know.
3. It cost ~6 full corpus re-embeds on the RTX box.

**Not evidence that the defaults are wrong** — only that nothing supports them. Re-running is now
meaningful (KI-38 is fixed); it is a GPU-day of re-embedding, so it is a deliberate call, not a
cleanup. **The "make the run record what it ran" precondition is done** (2026-08-07): every run now
records the 13 run-defining settings via `eval/run_settings.py`, readable with
`Store.run_config(run_id)`. Old rows are untouched and still record nothing — deliberately, since
substituting today's values would turn "unknown" into a false record.

**This can no longer happen silently (2026-08-08).** `sweep_chunking.preflight` resolves every arm's
settings in a subprocess under that arm's own environment — calling `run_defining_settings`, the
same function that writes the record, so the gate cannot disagree with the thing it guards — and
exits 1 before any ingest unless each arm gets the four values it asked for and no two arms resolve
identically. It runs in `--dry-run`, so the check costs ~4 s. **The trap that must not be undone:
the probe has to be a subprocess** (`config` resolves the environment once at import, and the
sweep's ingest and eval are subprocesses — an in-process read tests nothing), and there is
deliberately **no bypass flag**: a failure that reads as a normal result will be skipped on exactly
the run that needed the check.

**The general rule this earns:** *an experiment that does not record the setting it varies cannot be
audited — and a driver that passes its variable through a channel something else can overwrite will
fail silently, in the direction of "no effect".*

## KI-40 — the extraction cache was keyed on mtime alone, so an extractor fix never reached a library that already ingested — FIXED 2026-08-07

**✅ FIXED same day.** `is_cache_fresh` now compares an **extraction fingerprint** as well as the
mtime, and `write_cache` writes the pair (`<name>.md` + `<name>.md.fp`) so a half-written entry
cannot exist. A cache with no recorded fingerprint is **stale by definition** — which is the point:
those are exactly the entries holding output no current version would produce.

**Bump-free, following the `sparse_index` precedent** (which hashes the tokeniser's source so a
change invalidates "without anyone remembering to bump a constant"). The fingerprint covers:
- **every extractor function's `co_code`** — a logic change invalidates automatically. *Bytecode*,
  not source: PyInstaller ships `.pyc` so `inspect.getsource` would raise in the frozen build, and
  comments/docstrings — which cannot change output — must not re-extract an entire library;
- **the tunables bytecode cannot see** — a module-level constant is referenced by *name*, so its
  value never appears in `co_code`. `_TEXT_LAYER_KEPT_MIN` is exactly that, and it changes output;
- **`config.PDF_EXTRACTOR`**, and **the PyMuPDF / PyMuPDF4LLM versions** — a dependency upgrade
  changes extraction output with no code change of ours, which is a real cause, not a hypothetical;
- **`_EXTRACTION_VERSION`**, a manual escape hatch for the residue (a changed string literal alters
  output without altering bytecode).

**The cost is visible before it is paid.** The ingest plan is stat-only, so it reports the work
without extracting anything: measured here, `--dry-run` went to `would_reembed=97` **in 8 s**. Each
re-extraction also logs `reason="extractor_changed"`, so a one-off slow ingest is explained rather
than mysterious. Guarded by `tests/unit/test_extraction_cache_fingerprint.py` (9 cases, one per
component and per drift mode).

**One-time cost, by design.** The first ingest after an extractor change re-extracts the library —
that *is* the fix, and extraction remains the binding scale constraint (~41 h projected at 10k
documents), so it must never become a per-launch cost. It is per *change*, and only when the change
is real.

**Historical (kept — this is why the fingerprint exists):**

## KI-40 (original report) — the extraction cache is keyed on mtime alone — 2026-08-07

**Found:** 2026-08-07, shipping the text-layer fallback (EX1). The fix recovers three documents from
~0 to 46k / 89k / 778k characters — **on a fresh ingest**. On an existing library it changes
nothing, silently.

**Cause,** `ingest/cache.py`:

```python
def is_cache_fresh(original: Path, cached: Path) -> bool:
    if not cached.exists():
        return False
    return cached.stat().st_mtime >= original.stat().st_mtime
```

The cached `.md` is a derived artifact of **(source file, extractor, extractor config)**. Freshness
tracks only the first. So a user who upgrades keeps the *old* extraction of every document they
already have — for good — and the only cure is manually deleting `data/cache/*.md`, which is
undocumented and not exposed anywhere in the UI.

**This is what makes it more than a local inconvenience:** every extraction improvement this project
ships is invisible to exactly the people who have already used it. KI-29 (page markers reaching the
embeddings) and KI-14 (image placeholders) both changed extraction output, and both had the same
hole. The corpus that most needs a fix is the one that will never receive it.

**The pattern to copy already exists in this repo.** `sparse_index` fingerprints its inputs and
logs `sparse_index_stale: corpus or tokenizer changed; rebuilding`. The cache wants the same: a
fingerprint of the extractor identity + relevant config alongside each cached file, compared on
read. A version constant bumped by hand is enough — it does not need to be automatic, it needs to
*exist*.

**Do not fix this by dropping the cache.** Extraction is the binding scale constraint (~41 h
projected at 10,000 documents, `docs/performance.md`); re-extracting everything on every launch is
not an option. The point is to invalidate **when the extractor changed**, not always.

**Interim, for anyone with an affected library — and mind the second step:**

```bash
rm data/cache/<name>.md                              # force re-extraction
python -m doc_assistant.ingest                       # NOT --files
```

**Use a plain ingest, not `--files`.** Re-extraction changes the document's content hash, and
`_existing_document_id` matches on `doc_hash` — so the run mints a **new** `Document` row and leaves
the old one behind. `--files` *skips orphan cleanup* (documented, in its own `--help`), so the stale
row and its chunks survive: measured here as 97 → **100** documents, each affected file appearing
twice, once healthy and once broken. A plain ingest runs `cleanup_orphans_sqlite`, which is built
for exactly this — it removes "the pre-change hash of a document whose *content* changed" — and
reconciles it. Nothing is lost either way, but the intermediate state is a library that lists the
same paper twice with different health.

## KI-39 — the readiness gate gives up after 60 s, permanently, and then tells the user to run `just api` — **FIXED 2026-08-06** (entry corrected 2026-08-11)

**✅ FIXED same day it was filed** (DEVLOG `2026-08-06 (2)`), and this heading said OPEN until
**2026-08-11**, when a release-prep read of the app's failure text found the code already correct.
All three parts of the fix shape below landed: the readiness `$effect` in `App.svelte` polls
**without a deadline**, backs off between attempts (`backoffDelayMs` / `startupPhase` in the pure,
tested `lib/shell/startup.ts`), and never enters a terminal state — a backend that turns up at
minute three still takes the app to ready. `StatusBar.svelte` now renders *"starting the engine…"*
→ *"starting the engine — a first launch can take a minute…"* → *"still starting — retrying.
Restart the app if it never arrives."*, none of which names a developer command. The
`dev_commands` check in `release_preflight` guards the regression.

**What is genuinely still open is a different question, and it belongs to RG-010:** the cold-start
*distribution* on non-VM hardware has never been recorded (one measurement, one fast box, ~30 s
against a 60 s budget). That number decides whether the PyInstaller spec should move
onefile→onedir. Tracked as the RG-010 measurement, not as this defect.

**Found:** 2026-08-06, characterising the "first-launch dead-backend window" (baton item 2) with
the RG-012 numbers in hand. Three facts that are individually defensible and jointly a bad first
five minutes for a beta tester.

**1 · The budget is 60 s, against a first launch that unpacks 1.5 GB.** `App.svelte`'s readiness
`$effect` polls `/api/health` **60 times at 1 s** and then sets `shell.status = 'down'`. The frozen
sidecar is a PyInstaller **onefile** binary — it extracts ~1.5 GB to `%TEMP%\_MEI*` *before* uvicorn
binds, then loads the embedding + reranker models.

**2 · It never retries.** The `$effect` reads no reactive state before its `await`, so it runs
**once per mount**. After the loop falls through there is no timer, no retry, and no control to
trigger one. The only recovery is quitting and relaunching the app — which restarts the 1.5 GB
extraction, though the OS file cache usually makes the second attempt much faster.

**3 · The message is a developer instruction.** The status bar renders, verbatim:

> `backend unreachable. Run just api`

`just` is a task runner the tester does not have, `api` is a recipe in a repository they do not
have. **The app's only failure message asks for something that cannot exist on the machine it is
shown on** (`StatusBar.svelte:25`).

**How close is the margin?** Measured on the RG-012 Sandbox, 2026-08-06: **health at ~30 s — half
the budget** — on an idle VM with an NVMe disk and the file cache *warm from the install that had
just written those same bytes*. `docs/desktop-packaging.md` §5 already names 30 s as the threshold
at which the spec should move onefile→onedir. A tester on a spinning disk, or with an antivirus
scanning a 1.5 GB extraction to temp (Defender does scan `%TEMP%`), plausibly exceeds 60 s — and
that case is not slow, it is **terminal and misdirecting**.

**Not yet established:** the actual distribution of cold-start times on non-VM hardware — this is
one measurement on one fast box, and RG-010 (cold-start) has never been recorded properly. That
number is what decides whether the ceiling should be raised or the spec should go onedir.

**Fix shape (small, and none of it needs a measurement first).**
- **Never give up.** Keep polling with a backoff (1 s → 5 s) indefinitely; a backend that has not
  answered yet is not a backend that will never answer.
- **Say what is happening.** "Starting the engine — first launch unpacks a large model bundle and
  can take a minute" beats a silent dot, and after ~45 s it should say so explicitly.
- **Never print a dev command in a shipped build.** Replace with something a user can act on
  (retry, view the log, report), and keep `just api` behind a dev-only condition if it is kept.

**Do not "fix" this by raising 60 to 120.** That trades one arbitrary cliff for another; the defect
is the existence of a terminal state, not the size of the number.

## KI-38 — `load_dotenv(override=True)` made **every** env-var override silently ineffective — FIXED 2026-08-07

**✅ FIXED.** `config._load_env` replaces `load_dotenv(override=True)` with the narrow rule the
override was actually for: **a non-empty process environment variable wins; `.env` fills in the
absent and the empty.** The empty-`ANTHROPIC_API_KEY` shadowing that motivated the original override
still cannot happen — that half has its own test.

**It was wider than "the credit-leak hole" recorded below.** The override applied to every key
`.env` defines (19 on this box), including `PARENT_CHUNK_SIZE` / `CHILD_CHUNK_SIZE`, which
`.env.example` ships **uncommented** — so `scripts/sweep_chunking.py`, whose entire mechanism is
passing those in the subprocess environment, silently swept nothing. See **KI-41**: the sweep that
locked the chunk sizes compared one configuration with itself six times, proven from the stored runs.

**Reproduced before and after** (`CHILD_CHUNK_SIZE=999 PARENT_CHUNK_SIZE=111 LLM_PROVIDER=ollama`):

| | `LLM_PROVIDER` | `CHILD_CHUNK_SIZE` | `PARENT_CHUNK_SIZE` |
|---|---|---|---|
| before | `anthropic` | 400 | 2000 |
| after | `ollama` | 999 | 111 |

With no env override, `.env` still wins over the code defaults and the key still resolves — the
before/after of the *normal* path is unchanged. Guarded by
`tests/unit/test_config_env_precedence.py` (7 cases). **Non-vacuous:** restoring the old behaviour
fails exactly the two tests that encode this issue, and leaves the empty-key guards passing.

**⚠ Residual, by design, and worth knowing before a "local" run.** `.env` here sets
`REVIEWER_PROVIDER=anthropic`, so `REVIEWER_PROVIDER_PINNED` is true and `resolve_reviewer` refuses
to follow the generation provider (ADR-011 U1c, deliberate — it protects cross-run comparability).
Forcing only `LLM_PROVIDER=ollama` therefore still bills the **reviewer** on flagged answers: a
*silent partial* leak that a short smoke run never triggers. The fix makes the cure available where
it was not before — pass **`REVIEWER_PROVIDER=ollama` too**, and the environment now wins.

<details>
<summary>Original report (2026-08-05) — kept for the diagnosis</summary>


**Found:** 2026-08-05, setting up the KI-36 measurement. `config.py:14` calls
**`load_dotenv(override=True)`** — deliberately, and the reason at the line is sound (a host that
exports an *empty* `ANTHROPIC_API_KEY` must not shadow the real key). The consequence is not
recorded anywhere: **for every key `.env` defines, a real environment variable is ignored.**

`.env` on this box defines `LLM_PROVIDER=anthropic` and `REVIEWER_PROVIDER=anthropic`. So

```
LLM_PROVIDER=ollama python -m whatever      # silently runs on ANTHROPIC, and bills
```

The existing guard (`assert_provider_intent`, and the sidecars defaulting to Ollama *explicitly*
rather than inheriting `LLM_PROVIDER` — the KI-4 lesson) protects the **runners that take
`--provider`**. It does not protect anything that reaches for the answer path directly, which is
what an ad-hoc measurement, a notebook, or a new script naturally does.

**What actually works** — the same seam the desktop provider switch uses, which sits *above* config:

```python
from doc_assistant import app_settings, config
app_settings.get_llm_selection = lambda: ("ollama", "llama3.1:8b")   # generation
config.REVIEWER_PROVIDER, config.REVIEWER_PROVIDER_PINNED = "ollama", True   # and the reviewer
```

**The reviewer needs its own line.** `REVIEWER_PROVIDER` is set in `.env`, so
`REVIEWER_PROVIDER_PINNED` is true and `resolve_reviewer` refuses to follow the generation
provider — by design (ADR-011 U1c). Forcing generation local while the reviewer still bills is a
*silent partial* leak: it fires only on flagged answers, so a short smoke run never sees it.

**Do not "fix" this by dropping `override=True`** — that re-opens the empty-key shadowing the
comment describes. The fix, if one is wanted, is to make the answer path's provider resolution take
an explicit argument rather than read module state.

**Adjacent, same session:** a stale `OLLAMA_HOST=0.0.0.0` in the process environment (left from the
RG-012 Sandbox run) fails every local call with `WinError 10049 — The requested address is not
valid in its context`. `0.0.0.0` is a valid *bind* address and an invalid *connect* address; the
error names neither Ollama nor the variable. The app surfaces it correctly ("No Ollama server
answering at 0.0.0.0") and the readiness gate then blocks the composer, so the whole app looks
broken. `.env` cannot override it (`OLLAMA_HOST` is commented there, so the process env wins —
the same `override=True` asymmetry as above); `.claude/launch.json` has an `api-local-ollama` entry
that pins it via `uv run --env-file`.

**Same family, cost a false conclusion 2026-08-05:** the dev **sidecar does not hot-reload**. Vite
HMR updates the frontend instantly, so a backend-rendered string (the provenance card, any
markdown block built in `chat_controller`) keeps showing the OLD text after a Python edit and the
change reads as broken. `.claude/launch.json`'s api entries do not pass `--reload`. **Restart the
sidecar before believing a backend-rendered string** — a frontend hot-reload proves nothing about
the backend.

*(Note on the original's proposed fix: it ruled out "dropping `override=True`" — correctly, since
that re-opens the empty-key shadowing — and proposed threading an explicit provider argument through
the answer path instead. The fix taken is neither: the override was **narrowed to the empty case**,
which is what its own comment justified. That cures the whole class in one place, including the
chunk-size keys an answer-path argument would never have reached.)*

</details>

## KI-37 — "unsupported" named two different things in one card, and a correct refusal got the accusing one — FIXED 2026-08-05

**Found:** 2026-08-05, alongside KI-36. Two independent integrity signals render into the *same*
answer view using the same word for different things:

- `chat_controller/helpers.py:243` — the **LLM reviewer's** verdict: `unsupported claims: 0`,
  meaning *nothing in the answer contradicts or outruns the evidence*.
- `chat_controller/helpers.py:418` — the **deterministic marker layer's** badge: `unsupported`,
  meaning *this sentence carries no `[n]` that resolves to a retrieved source*.

The RG-012 turn showed both at once: **"faithfulness 5/5 · citation density 4/5 · unsupported
claims: 0"** directly above **"⚠ 13 claim(s) to review … *(unsupported)*"**. A user cannot
reconcile those, and there is no reading of the card that explains it.

**The second half is worse.** `claim_marker` returns `unsupported` for any sentence with no
resolving citation — including a *correct refusal*. Measured: 3 of 27 answers correctly declined
(*"the provided text does not mention …"*) and were rendered as **16 claims "to review
(unsupported)"**. The integrity layer accuses the model of ungrounded claims precisely when it did
the right thing, and the honest-hedging behaviour the prompt asks for is the one it punishes.

**✅ FIXED 2026-08-05 — renamed at the presentation boundary only.** `MARKER_UNSUPPORTED` and the
persisted `AnswerClaim.marker` are untouched (`test_adjudication_persistence` still pins the marker
triple), so no migration and no history rewrite. New `chat_controller.helpers._claim_badge` splits
the badge the same three ways the RG-012 gate now does, so the whole stack tells one story:

| what the marker layer found | badge |
|---|---|
| sentence carries no citation token at all | **`uncited`** |
| cites only numbers that map to no retrieved source | **`unresolved citation`** |
| cited a real source, weak reranker score | `weakly grounded` (unchanged) |

The split is `Claim.citations`, which is empty *only* when nothing was cited — no new state, no
inference. `ClaimReview.svelte` now tests for the one benign label (`weakly grounded` → `weak`) and
defaults everything else to `bad`, so a future severe badge cannot silently render as mild.
Guarded by `test_uncited_claim_is_flagged` and
`test_claim_citing_only_a_nonexistent_source_reads_unresolved_not_uncited`.

**Do not "improve" this with a refusal detector.** Classifying "is this sentence a refusal" is a
heuristic wrong in both directions on a real corpus; naming the badge accurately makes the refusal
case merely *true* instead of accusatory, with no detector to get wrong.

**Still open, deliberately:** the reviewer's own `unsupported claims: N` line keeps its wording —
it is the correct word for what *it* measures (a claim outrunning the evidence). The collision is
gone because the other side stopped using it, which is the honest direction: the structural layer
never had grounds to say "unsupported".

## KI-35 — the RG-012 gate re-implemented the citation contract more strictly than the app, and scored a PASSING turn as FAIL — FIXED 2026-08-05 (the filed diagnosis was wrong; corrected same day)

**Filed 2026-08-05** as *"`llama3.1:8b` cites as `[Source 1]`, not `[1]` — every claim then reads
UNSUPPORTED"*, with the impact *"the integrity layer inverts on the shipped default provider"*.
**Every causal claim in that filing was wrong.** The correction is the issue, so it is kept here in
full rather than archived as a resolved row.

**What was actually measured** (same day, against the run's own recorded `result.json`, using the
shipped code):

| Filed claim | Measured |
|---|---|
| "the per-claim marker layer and the citation links both parse `[n]`" | **False.** Both have tolerated `[Source n]` / `[Sources 2, 4]` / `[2, 4]` **since 2026-07-14** — `synthesis._CITATION_TOKEN_RE` (`synthesis.py:35`) and `Markdown.svelte`'s `CITE_BODY` (`:52`), added for exactly this. |
| "a `[Source 1]` citation matches nothing" | **False.** `cited_source_numbers(answer)` → `[1, 5, 2, 1]`; `audit_citations` → `valid=[1,2,5]`, `malformed=[]`, `out_of_range=[]`, `clean=True`. |
| "every claim is rendered `unsupported`" | **False.** All four *cited* sentences scored `ok`/`weak` — claim #4, which carries `[Source 5]`, is `weakly grounded`. The 13 flagged claims are the sentences that genuinely carry **no citation of any form**. |
| "the integrity layer inverts / reports the opposite of the truth" | **False.** It reported the truth: the model cited **4 of 16 sentences**. |
| "the prompt's anticipated confusion caused it" | Unsupported. 27 fresh turns on the same model produced **`[Source n]` 0/27 times** — the observed form was a one-off, not a behaviour. |

**The actual defect was in the gate, not the app.** `rg012-run.ps1` counted `'\[\d+\]'` only —
a *stricter* contract than the app deliberately implements — so it logged
`inline citation markers: 0` and `FAIL - answer produced but not cited`. That false verdict was
then filed as an app bug. **RG-012 Tier-2 had in fact passed.**

**Fix (2026-08-05).** The gate now mirrors the app's own token and reports the three outcomes
separately, because they need completely different fixes:
- `resolved > 0` → **PASS** (noting how many used the non-canonical `[Source n]` form);
- bracket-with-letters that no parser resolves → **FAIL (wrongly-formatted)** — a prompt/parser problem;
- no bracket of any form → **FAIL (uncited)** — a grounding problem.

Re-scored against the archived `result.json`: `resolved=4 canonical=0 labelled=4 unresolvable=0` →
**PASS**, exactly agreeing with the Python parser's `[1,5,2,1]`.

**The rule this cost a session to learn — a verification gate must call the contract, never restate
it.** A gate that re-implements the thing it checks will drift from it, and because a gate is
trusted, its false verdict is filed as a defect in the code it was supposed to protect. This is the
same class as KI-34 ("booting a frozen binary proves nothing about its data files") one level up:
there the gate tested too little, here it tested something the app never promised. **Do not
re-derive `[n]` anywhere.** The forms are pinned by `tests/unit/test_synthesis.py`
(`cited_source_numbers`) and the parser lives in exactly two places, deliberately kept identical.

**What the investigation found instead — see KI-36.** Format was never the problem; **citation
*coverage*** is. Pooled over 27 healthy-corpus cases on `llama3.1:8b`: **79/217 sentences cited
(36.4%)**, and starkly bimodal — 11 answers cite *nothing at all*, 9 cite ≥85%.

**Evidence:** ⚠ **the original artifacts were destroyed on 2026-08-06** — `out\` was cleared for the
re-run after an archive command was rejected as a whole by a path-protection guard (so its
`New-Item`/`Copy-Item` never ran) and the delete was issued without checking the copy existed.
`Remove-Item` does not use the Recycle Bin; no shadow copies. **A partial reconstruction, recovered
verbatim from the session that read them, is at
`C:\rg012-host\out-2026-08-05-RECONSTRUCTED\README.md`** — complete for `result.json`'s answer,
`flagged_claims` and `provenance_card_md`, complete for `settings.json` (it was echoed inline into
the log), lines 3-26 of `rg012.log`, fragments only of `chat-stream.txt`.
**The conclusion is not at risk:** every decisive number was transcribed into this file and the
DEVLOG *before* the loss, and the corrected gate was re-scored against the real `result.json` while
it still existed (`resolved=4 canonical=0 labelled=4 unresolvable=0` → PASS).
**The lesson is the same one this issue is about:** verify the thing you are relying on before
acting on it. Copy, *confirm the copy*, then delete.
Also: the corrected gate at `C:\rg012-host\script\rg012-run.ps1` · coverage run recorded in KI-36.

## KI-34 — the frozen build could not ingest ANY PDF: `collect_all("fitz")` misses `pymupdf`'s data files — FIXED 2026-08-05 (rebuild pending confirmation)

**Found:** 2026-08-05, running **RG-012 Tier-2** for the first time — Provenote 0.4.1 installed on a
clean, Python-free Windows Sandbox. Install fine, app launches, backend healthy, `/api/setup` fully
correct. Then ingest of 3 PDFs: **`added=0, errors=3`**, in **0.65 s** — far too fast to have
attempted extraction. Every file failed identically:

```
[Errno 2] No such file or directory:
  ...\Temp\_MEI82922\pymupdf\layout/resources/onnx/layout_rf2.4.1+imf1.yaml
```

**Cause.** `scripts/doc_assistant_api.spec` collected **`"fitz"`** only. `fitz` is the *legacy import
shim*; modern PyMuPDF's real distribution directory is **`pymupdf/`**, and it carries data files read
at extraction time — 7 of them under `layout/resources/onnx/` (~19 MB of `.onnx` plus the `.yaml`
the error names). `collect_all("fitz")` bundles the shim and none of that, so the frozen build
**imports cleanly and then fails every single PDF at runtime**.

**Fix.** Add `"pymupdf"` alongside `"fitz"` in the spec's `collect_all` list. Verified the data
exists to be collected: `pymupdf/layout/resources/onnx/` holds 7 files including
`layout_rf2.4.1+imf1.yaml` (7,406 bytes).

**Why nothing caught it — the part worth carrying.** It is **invisible from source**: site-packages
has the file, so the whole test suite, the eval harness, the desktop dev loop and even the v0.4.0
**WSL clean-room run** all pass. Only a *frozen* build on a box without the package can fail this
way. **The import-time smoke test is not enough either** — the standalone sidecar smoke this session
ran (`/api/health` → 33,105 chunks) passed happily, because the missing file is read on the
*extraction* path, not at import. **A packaging gate must exercise a real document end-to-end, not
just boot.**

**Class, not instance.** Any dependency with a runtime-read data directory can do this — the spec's
own header already says "add to `hiddenimports`/`datas`, repeat". The generalisation: when a package
has both a legacy alias and a real distribution name, **collect the real one**; and when it ships
non-`.py` resources, importing it proves nothing about whether they were bundled.

**Do not "simplify" the spec by dropping either name** — `fitz` is still what the code imports,
`pymupdf` is what carries the data.

## KI-28 — thinking models returned an EMPTY completion through `OllamaClient` — FIXED (2026-07-26)

**Found:** 2026-07-26, trying to run RG-015's precision pass on `qwen3.5:9b`. Every one of the
first 3 items logged `taxonomy_propose_unparseable`, 0 proposals — which reads as "this model
cannot do the task". It was not the model.

**The trap, and it will recur as local models move to hybrid-thinking by default.** A thinking
model emits its reasoning into Ollama's **separate `message.thinking` field**, and that reasoning
is drawn from the **same `num_predict` budget** as the answer. `OllamaClient.complete` sent
`num_predict=max_tokens` and read only `message.content`. With
`taxonomy_propose.DEFAULT_MAX_TOKENS = 256` the reasoning consumed the entire budget, so the call
came back `done_reason="length"` with `content=""`. Measured directly against `/api/chat`:

| `think` | `num_predict` | `done_reason` | `content` |
|---|---|---|---|
| default (unset) | 256 | `length` | `''` |
| `false` | 256 | `stop` | `{"choice": 3, "confidence": 1}` (14 tokens) |
| `true` | 2048 | `stop` | `{"choice": 3, "confidence": 1}` |

**Why it was expensive to diagnose:** `complete()` returns `str`, and *every* caller parses that
string. An empty string is therefore indistinguishable downstream from "the model answered
nonsense" — the failure surfaced at the caller as a model-quality problem, four layers from its
cause. It would have hit the reviewer, the eval judge, `gap_suggest` and `taxonomy_propose`
identically, and silently.

**Fix (`src/doc_assistant/llm.py`):** `OllamaClient(model, *, reasoning=False)` — `reasoning` maps
to Ollama's `think` and is **off by default**, because this adapter exists to return one short
JSON object. `reasoning=True`/`None` stay available for a caller that wants the trace (and must
raise `max_tokens` to match). Second half of the fix: an empty completion now logs
`ollama_empty_completion` with model + budget + reasoning flag, so this class of failure can never
again be misread as model incompetence. Guard tests in `tests/unit/test_llm.py` (default is
`False`; override reaches the client; warning fires when blank and stays silent when not).

**Verified live:** the full 97-document taxonomy pass through the *shipped* runner —
220 calls, 110 proposals, **0 unparseable, 0 empty completions** — reproducing a shim run
placement-for-placement.

**`think: false` is safe on non-thinking models** — verified against `llama3.1:8b` and
`qwen2.5:7b`, both answer normally with it set. (Ollama accepts the key regardless; older servers
rejected `think` on non-thinking models, so re-check if the Ollama version is ever pinned back.)

**STILL OPEN — the streaming answer path has the same exposure, differently.**
`pipeline.build_chat_model` constructs `OllamaLLM` against `/api/generate`, **not** this adapter:
no `num_predict` cap (so it cannot fail the silent-empty way) and no reasoning flag — meaning on a
thinking model the reasoning can **leak into the streamed answer text**. Not changed here because
it alters user-facing output and deserves its own call.

## KI-8 — PC→baseline marker mapping (PR-M1) is coarse at parent boundaries — RESOLVED (2026-07-21, E1.1)
- **Resolved (2026-07-21, E1.1 — re-projection, option 2):** `build_epistemics` now projects the
  marker sidecar onto **both** segmentations — baseline chunks and PC parents — via the same
  structural attribution, each row carrying an authoritative `chunk_key` (`{doc}:{idx}` or
  `{doc}:p{parent_index}`, a new additive column). `_chunk_key` returns the parent key for a PC
  parent, and `_attach_markers` joins **both** modes by a direct key lookup against
  `load_epistemics_index()` — the coarse `markers_for_parent` text-containment (and
  `load_marked_chunks`/`MarkedChunk`) is retired. The blanket-`except` also gained a WARNING log
  (silent failure + always-on strip = silently-lying UI). Guard: `test_reprojects_onto_pc_parents_
  keyed_by_parent_index` + the inverted `test_chunk_key_parent_child_chunk_uses_parent_key`. Live $0
  probe on a copy (one injected stance): 196 PC-parent keys join directly (was 0), and 28/196 marked
  parents (14% here) would have been missed by containment. **Do not** reintroduce containment
  mapping. (Ready to commit — not yet committed.)
- **Symptom:** In the default parent-child retrieval mode, the live 7d marker chip maps a marked baseline
  chunk onto a retrieved parent by **text containment** (`epistemics.markers_for_parent`): a parent gets a
  marker if it *contains* a marked chunk's text. The two collections are independent segmentations, so a
  parent spanning a marked chunk plus three clean ones is marked as a whole — over-attribution within the
  parent. A marked chunk straddling two parents marks both.
- **Why it's acceptable (for now):** markers are an **advisory chip, not a gate** (inform-don't-block), and
  over-attribution is fail-safe — it points the user at a real contested concept *in that passage*. The
  marker never changes synthesis, ranking, or the answer (byte-identical when absent).
- **Status:** chosen in PR-M1 ADR-1 over the heavier alternative (re-project `chunk_epistemics` onto PC
  parents — a second projection + migration + its own attribution-quality validation). That precise
  re-projection is the documented upgrade **if** containment proves too coarse on real data.
- **Compounding caveat:** marker *quality* upstream still comes from the superseded open-vocabulary graph
  (KI-7) — `contested` is local-model-noisy. M1 surfaces what the sidecar holds; it does not fix extraction.
- **Mostly moot in practice since 2026-07-02 (PR-R7):** the live chip is now default-OFF
  (`EPISTEMICS_MARKERS_ENABLED=false`, ADR-005, superseded by ADR-027), so this containment coarseness only bites when a user opts
  the markers back on. The precise re-projection upgrade rides with Node B, alongside KI-7 retirement.
- **Update (2026-07-16, docs review):** two bullets above are outdated. (a) The "compounding caveat" —
  the open-vocabulary graph is gone (KI-7 RESOLVED 2026-07-07, G1: `concept_graph.py` deleted); marker
  data now sources from the curated Node-A/B `concept_skeleton`, and attribution actually reaches chunks
  since the KI-15 label fix (G7). (b) The "mostly moot / default-OFF" bullet — G1 flipped
  `EPISTEMICS_MARKERS_ENABLED` back to **default-ON** (superseding ADR-005), so the containment
  coarseness is live again by default. The issue this entry tracks (PC-parent containment mapping is
  coarse) is unchanged and still OPEN; the re-projection upgrade remains the documented fix.
- **Update (2026-07-19, scale review — the direction claim above is arithmetically wrong):**
  "a marked chunk straddling two parents marks both" is unreachable — containment is a strict
  full-substring test (`knowledge/epistemics.py:234`) and a `BASELINE_CHUNK_SIZE=1000` chunk can
  never fit inside a `PARENT_CHUNK_OVERLAP=200` overlap, so a straddling chunk is contained in
  **neither** parent and its markers silently vanish. The real failure mode is systematic false
  *negatives* (order ~40% of marked chunks at these sizes), not fail-safe over-attribution — in
  the default-ON, default-PC configuration. The documented upgrade (re-projection, option 2)
  or overlap-based matching fixes it. See `docs/REVIEW_2026-07-19_scale-robustness.md` WE-7.
- **Pointer:** `docs/archive/pr-m1-epistemics-markers.md` ADR-1 (option 2 = the re-projection upgrade).

## KI-17 — stochastic gap rows outlive their concept → orphaned gaps served to the graph UI (2026-07-18, RESOLVED 2026-07-21, E0.2)
- **Resolved (2026-07-21, E0.2):** `gaps._reconcile_stochastic_gaps(live_ids)` deletes stochastic
  rows whose `concept_id` is not in the `graph_include`-filtered `load_concepts()`, **hoisted to run
  unconditionally on every `build_gaps --apply`** (the placement correction — it must reach a
  deterministic-only apply). A reconcile, not a blanket delete: a promotion on a *live* concept
  survives; only orphans are reaped. Guard test `test_orphaned_stochastic_gap_is_reconciled_away`
  (excluded-anchor gap gone, live-anchor promotion kept). Live $0 probe on a copy of the real DB:
  1 orphan reaped, 1 live promotion survived. **Do not** move the reconcile back inside the
  `suggest` branch. (Ready to commit — not yet committed.)
- **Symptom:** `load_graph_view()` serves **27** gaps against a **13**-node skeleton; **10** of them
  (all `kind="suggested_concept"`, all `determinism="stochastic"`) carry a `concept_id` that resolves
  to no node. The view's own report disagrees with the sidecar: `build_gaps --apply` printed
  "Total gaps: 15 · Rows written: 15", but the route returns 27. Surfaced by the ADR-018 rescope
  (357 → 13 graph concepts, 2026-07-18); the 10 orphans were generated on 2026-07-08 against the
  old 357-concept vocabulary.
- **Cause:** the two gap classes have different write disciplines (this is ADR-017's own finding,
  read from the other end). `gaps.py:257` **delete-and-replaces** deterministic rows, so those
  self-heal on every rebuild; `_write_stochastic_gap_rows` (`:273`) is a **status-preserving
  upsert**, which is correct for not losing a user's triage — but it has **no delete pass for rows
  whose concept left the vocabulary**. Nothing reconciles a stochastic row against the current
  vocabulary, so it is immortal. Deleting a `Concept` (or, now, excluding it) strands its gaps.
- **Impact:** PR-G2a's index badges gaps by looking the concept up, so an orphan renders no row —
  it inflates the gap *count* without being reachable. Worse for **PR-G2b**, which promotes gaps to
  a first-class destination with a per-row triage action: a row you cannot resolve to a concept is a
  row you cannot dismiss or promote.
- **Workaround:** none needed for correctness today (the orphans are invisible in the index, not
  wrong answers); read the `build_gaps` report — not `len(view.gaps)` — as the true gap count until
  fixed.
- **Candidate fix (PR-G2b territory, ADR-017 C1):** in `_write_stochastic_gap_rows`, delete
  stochastic rows whose `concept_id` is not in the current vocabulary before the upsert — a
  reconcile pass, not a blanket delete, so triage on a *live* concept still survives. Guard test:
  a stochastic gap on a concept that is then excluded (`set_graph_include(cid, False)`) →
  `build_gaps --apply` → the row is gone, while a stochastic gap on an included concept keeps its
  status. Decide alongside the C1 override sidecar, since both concern what a rebuild may destroy.
- **Placement correction (2026-07-19 review):** the reconcile as sketched sits inside
  `_write_stochastic_gap_rows`, which only executes under `suggest and apply` and early-returns on
  zero suggestions — a deterministic-only `build_gaps --apply` (this KI's own repro) would never
  reach it. Hoist it to run unconditionally on every `--apply`, keyed against the
  `graph_include`-filtered `load_concepts()` (excluded = removed; the unfiltered table would fail
  this KI's own guard test). See `docs/REVIEW_2026-07-19_scale-robustness.md` (GP/KI-17 check).

## KI-20 — concept curation hard-deletes vocabulary where ADR-018 mandates demote — RESOLVED (2026-07-21, E0.1)
- **Resolved (2026-07-21, E0.1):** artifact + `classify_noise` verdicts route through new
  `concept_curation.demote_concepts` (`graph_include=False` — keeps the row, its aliases, and its
  ADR-015 keyword family) via the new `apply_plan` seam the runner drives. `remove_concepts` stays
  as the reserved, separately-confirmed hard-delete primitive, no longer wired to the noise stages.
  Guard tests `test_noise_verdict_demotes_and_keeps_the_family` / `test_remove_concepts_is_the_
  reserved_hard_delete`. **Do not** re-point the noise stages at `remove_concepts`.
  (Ready to commit — not yet committed.)
- **Symptom:** `concept_curation.remove_concepts` (`knowledge/concept_curation.py:400`) deletes
  `Concept` + `ConceptAlias` rows outright; stages 1–3 (artifact filter, `classify_noise` LLM,
  near-dup merge) route into it. `classify_noise` is precisely the path that mislabels real
  specialist vocabulary (`cre`/`dbs`/`ntsr1`/`pddl` — the trap hit twice, 2026-07-17/18).
  Deleting a Concept also deletes its keyword family (ADR-015 shared table) and cascades into
  presence/edges/gaps.
- **Cause:** the module predates ADR-018's demote verb; stage-0 ranking was correctly migrated to
  read-only but the destructive stages were not revisited.
- **Impact:** contained today — dry-run default, `--apply`-gated, and stages 1–3 have never been
  applied on the real corpus; the contract violation is the risk, not a live loss.
- **Workaround:** never run `scripts/curate_concepts.py --apply` stages 1–3 until fixed; curate
  with `set_graph_include(cid, False)`.
- **Fix:** route noise/artifact verdicts through `set_graph_include(id, False)` (keep row +
  family); reserve deletion for an explicit, separately-confirmed path. Guard test: a
  `classify_noise`-flagged concept keeps its family after `--apply`.
- **Pointer:** REVIEW finding CS-5 (verified); ADR-018; `docs/specs/feature-concept-graph.md`
  Traps; KW-9 is the same verb error at the tokenizer (`KEYWORD_MIN_CHARS` deletes unmined).

## KI-21 — in-app graph rebuild refreshes the skeleton but not the gaps the view serves — RESOLVED (2026-07-21, E0.3)
- **Resolved (2026-07-21, E0.3):** `_default_rebuild_graph` (`apps/api/main.py`) now chains
  `build_gaps(apply=True, min_degree=derive_min_degree(result.skeleton))` after the skeleton build.
  `min_degree` is the runtime **Q1 of the rebuilt skeleton's connected-node degrees**
  (`gaps.derive_min_degree`) — no hardcoded literal (measured **3** on the real 26-node graph,
  matching the CLI baseline). With the E0.2 reconcile also chained in, the served gap set equals a
  fresh recompute (live probe: 11 == 11, a just-inserted stale gap dropped). The plain skeleton
  build preserves Node-B stance (E0.5b), so the rebuild does not darken epistemics. Guard test
  `test_rebuild_refreshes_gaps_and_drops_stale_ones`. (Ready to commit — not yet committed.)
- **Symptom:** the ADR-017 B1 rebuild route (`apps/api/main.py:232` `_default_rebuild_graph`)
  calls `build_concept_skeleton(apply=True)` only — `build_gaps` has no API caller — and
  `load_graph_view` serves all `GapRow`s with no `graph_version` cross-check
  (`knowledge/concept_graph_view.py:96`, `knowledge/gaps.py:355`). After an in-app rebuild the
  UI shows gaps computed from the previous skeleton (including the gap the user just closed)
  until the CLI runs. Distinct from KI-17 (rows outliving `build_gaps` itself): here `build_gaps`
  never runs at all on the app's only rebuild affordance.
- **Cause:** B1 shipped the skeleton half of the acquire loop ("gap → ingest → rebuild → gap
  closes"); the gaps half was left to the CLI.
- **Impact:** the loop the button exists to close does not close in-app; stale-gap confusion
  compounds KI-17's orphans.
- **Workaround:** run `python -m scripts.build_gaps --apply` after any in-app rebuild.
- **Fix:** chain `build_gaps(apply=True, min_degree=<runtime-derived>)` after the route's
  skeleton build (needs KI-19/GP-1's runtime Q1 so the route needs no hardcoded default), or
  stamp `graph_version` onto gap rows and filter mismatches in the view; land together with the
  KI-17 reconcile (both concern what a rebuild must refresh).
- **Pointer:** REVIEW finding GP-4 (verified); ADR-017 B1.

## KI-25 — the concept graph emptied itself the moment KI-23 was fixed (`graph_include` landed NULL) — RESOLVED (2026-07-20)
- **Symptom (user-reported):** the Graph view showed **nothing**. `GET /api/concepts/graph` returned
  **0 nodes / 0 edges / 0 communities**, and its own staleness block said `n_concepts_in_db: 0`
  while the `concepts` table held **26** rows.
- **Cause — the fix for one issue triggered another.** ADR-018 made the graph vocabulary
  **opt-in** via `concepts.graph_include`, and `load_concepts()` documents that "NULL (every row
  predating the migration) reads as excluded". That column had never reached this box (**KI-23**).
  Running `python -m doc_assistant.db.migrations` by hand on 2026-07-20 — while diagnosing KI-23 —
  finally added it, **NULL on all 26 rows**, so every concept became excluded at once and the
  vocabulary the graph builds from went to zero. The migration was correct; what was missing is
  that an additive column with an opt-in default needs its **backfill** run in the same breath.
- **Not detected by anything.** The graph route degrades honestly to an empty graph (it is the
  documented "empty vocabulary → empty graph" path), the suite stayed green, and no gate compares
  "concepts in the DB" against "concepts the graph can see".
- **Fix (2026-07-20):** `python -m scripts.backfill_graph_include --apply` — the runner that exists
  for exactly this, applying ADR-018's rule retroactively (`source == "manual"` opts in). All 26 are
  `source="manual"` (they were hand-inserted during the 2026-07-01 baseline run, KI-13's
  workaround), so all 26 opted back in. Then a skeleton rebuild:
  `build_concept_skeleton(apply=True)` — **Node A only, deterministic, zero-LLM, $0**.
  Result: **26 nodes / 70 edges / 3 communities / 14 gaps**, `stale: false`; the app's concept index
  and the ego view both render again (verified live, 9 circles + 11 edges for `Connectome`).
- **What is NOT restored:** `concept_edges` was already **empty** before the fix, so no Node-B
  stance annotations were lost *by this* — but none exist now either. Re-running Node B
  (`build_concept_skeleton --apply --enrich`) is an **LLM pass** and was deliberately not run;
  KI-4's rule applies (force `--provider ollama`, which lives on the other box).
- **The general trap, worth more than this instance:** *an additive column whose NULL default
  changes behaviour is not a safe additive migration.* `_ADDITIVE_COLUMNS` already carries the note
  for `graph_include` ("Lands NULL on every existing row, which reads as excluded;
  `scripts/backfill_graph_include.py` sets the policy") — the note was right and simply nobody was
  in a position to act on it, because the column had never landed. Any future opt-in column should
  pair its `_ADDITIVE_COLUMNS` entry with its backfill runner in the same change.
- **Pointer:** `src/doc_assistant/knowledge/concept_skeleton.py` (`load_concepts` — the filter and
  its NULL semantics) · `scripts/backfill_graph_include.py` · ADR-018 · KI-23 (the migration that
  triggered it) · KI-21 (the in-app rebuild's own gap).

## KI-27 — unpaged whole-collection Chroma reads fail hard past ~32.7k chunks — RESOLVED (2026-07-25)

- **Symptom:** every whole-store read raised
  `chromadb.errors.InternalError: … (code: 1) too many SQL variables`. It took down
  `compute_epistemics`, `build_concept_skeleton`, **and `RAGPipeline.__init__`** — the last one
  means the answer path could not construct, i.e. **chat was down**, not degraded.
- **Trigger:** the 2026-07-25 corpus transfer took the parent-child store from ~16k to **33,163**
  chunks (47 → 97 documents). SQLite's parameter ceiling is **32766**, and Chroma's SQLite backend
  binds **one parameter per returned row** — so the failure is a step function at that row count,
  not a slowdown. The baseline store (12,800 rows) was still under it, which is why ingest and
  `compute_doc_vectors` kept working and the failure looked module-specific at first.
- **Scale lesson, and the reason this is filed rather than just fixed:** 97 documents is **1% of
  the way** to the 10k-document robustness contract, and the C4 scale review (2026-07-19) had
  flagged "unpaginated whole-corpus loads" as a *performance* risk. It is not — it is a hard
  correctness cliff, and the cliff sits inside the corpus range this project targets.
- **Fix:** new `src/doc_assistant/chroma_read.py` → `get_all(collection, where=, include=)`, which
  pages with `limit`/`offset` (`PAGE_SIZE=5000`, a structural bound, not a tuned threshold) and
  concatenates per key so callers see exactly what an unpaged read would have returned. Applied to
  every whole-store read: `pipeline.py` (BM25 build + `chunk_count`), `epistemics.py` (both),
  `concept_skeleton.load_presence_inputs` (which also batches its `$in` document filter),
  `doc_vectors.py`, `ingest/store.py`, `ingest/cleanup.py` (×2).
- **Guard:** `tests/unit/test_chroma_read.py` (8 tests) drives a fake collection that **counts
  pages**, so "no single call exceeds the page size" is asserted, plus order-preservation, the
  empty-collection contract, and page-size-independence. **Do not** reintroduce a bare
  `coll.get(include=[...])` over a whole collection — that is the bug.
- **Verified live (2026-07-25):** API boot rebuilt the BM25 index over all 33,163 chunks and a real
  `$0` Ollama turn returned a cited answer (10 sources, reranker 0.98→0.86, `is_local: true`).

## KI-60 — the test suite reached the working library: a full run applied a schema migration to `data/library.db`, every run left cache files and session logs under `data/`, and one test opened the working vector store — **FIXED 2026-10-01** (found and fixed the same day)

**What happened.** On 2026-10-01 a full `pytest` run, on a working tree that added the column
`concept_aliases.breadth`, added that column to the working `data/library.db`. `db.session` binds
its engine to the configured database at import. `tests/integration/test_reingest_routes.py` and
`tests/integration/test_ingest_progress.py` enter the app's lifespan (`with TestClient(app)`)
without swapping the engine, and the lifespan's first act is `init_db()`. While the schema is
current that is a no-op, which is why it went unseen: the first run after a session adds a column
or a table applies it to the developer's library before the app has ever been started on that
code.

**Checked afterwards, read-only.** `PRAGMA integrity_check` ok · no alias carried a breadth mark ·
593 concept labels and 404 alias rows identical to the backup of 2026-09-01. The column was the
only change, and it is the one the app's own startup would have made.

**The rest of the data directory, measured.** With `DOC_DATA_DIR` pointed at an empty folder, one
full run (2,623 tests, all passing) wrote 76 files there:
- 38 extraction-cache files in 19 `cache/referenced/<hash>/` folders — the ingest tests' own
  documents. The hash follows the temporary path, so every run added new folders.
- 37 per-turn session logs under `exports/`, from chat turns driven by route tests.
- one vector store: `tests/unit/test_wiki.py` reaches `wiki.sample_chunks`, which opens the
  default store and creates it when it is absent.

On the developer's machine the same writes had been landing in the working library: 945 of the
946 folders under `data/cache/referenced/` were named after test fixtures (`a.md`, `b.md`,
`gone.md` …), the 4,740 timestamped session logs in `data/exports/` included every test run's, and
each run added a row to the working vector store's lock table (its content unchanged: 1
collection, 18,011 embeddings).

**Fixed 2026-10-01 — the suite runs on a data directory of its own.** `tests/conftest.py` sets
`DOC_DATA_DIR` to a fresh, empty directory (`.pytest-data/run-<pid>-<token>/`, gitignored) before
`doc_assistant.config` is first imported, so every default store resolves there, in the test
process and in any subprocess it starts. It fails closed: if `config` was imported first, the run
stops before any test and says what `config` resolved. At the end the default engine is disposed,
every Chroma system the run opened is stopped (chromadb keeps a store's file locked through its
own cache of systems; dropping the client does not release it), and the directory is removed. A
directory a killed run left behind is swept once it is a day old. `DOC_TESTS_KEEP_DATA_HOME=1`
keeps the directory and prints its path. A first fix the same day — a session fixture that
rebound only the default database engine — was replaced by this.

**Why the directory is in the repository and not in the system temp directory.**
`config._chroma_base` moves the vector stores to `%PROGRAMDATA%` when the data path is not ASCII
(KI-11), and the temp path of a Windows account with an accented name is not. A data home there
would have put the tests' vector stores in the machine-wide directory the installed app uses,
outside anything a run removes.

**Measured after the fix.** Every file under `data/` except `sources/` and the backups, compared
by size and modification time before and after a full run: 7,815 files, none added, removed or
changed, and the working database and both vector stores keep their timestamps. 2,636 tests pass. `.pytest-data/` is gone
when the run ends.

**Do not undo:**
- the assignment of `DOC_DATA_DIR` at the top of `tests/conftest.py`, ahead of every
  `doc_assistant` import, and the check under it. `os.environ.setdefault` is not equivalent: a
  developer who exports `DOC_DATA_DIR` to run the app against another library would hand that
  library to the tests;
- `tests/unit/test_suite_data_home.py` (14 tests): no path in `config` points into the
  repository's `data/`, a subprocess lands in the same directory, and a run whose `config` was
  imported first is refused.

**Left as found:** the debris earlier runs left in the working `data/` (the developer's to
remove), and `wiki.sample_chunks`, which creates an empty store when it reads a missing one.

## KI-100 — a *Check now* that cannot reach the engine leaves the last "up to date" on screen — **FIXED 2026-11-27** (filed 2026-11-26)

**What happens.** Settings › General shows "Provenote 0.8.0 is up to date · Checked 32 minutes
ago." in green. *Check now* is pressed and the window's request never reaches its own engine: the
green headline stays, and under it, in red, "Update check failed: Failed to fetch". The engine
records nothing, since no check ran. Reproduced in Windows Sandbox on the 12:31 build with the
engine stopped (`C:\rg012-host\out-2026-11-26-v0.8.0-offline-update`).

**Where it was seen.** The owner's walk, step 8, in airplane mode: the headline stayed green and
`data\settings.json` kept the 17:08 check. Why airplane mode cut the window from its engine on
127.0.0.1 is not known (not reproducible here without cutting this session's network, and the
installed engine keeps no log, KI-90).

**What does work.** Offline with the engine reachable (the sandbox with networking off), the
screen reads "Couldn't check for updates · could not reach the update server" and the engine
records the failed check: ADR-044's three-state rule holds where it is meant to.

**Why it matters.** A green verdict beside a failed press reads as "still up to date". The age
line keeps it dated, so it is not a lie; it is the same stale-answer shape as the 0.8.0 plan's feedback item 12 (Ollama's state).

**Fix direction.** `General.svelte`'s `runUpdateCheck`: on a transport failure, set the shown
state to *unknown* ("Couldn't check: the engine did not answer") instead of keeping the last one.
A pure test in `lib/settings/updates.ts`'s style.

## KI-101 — the markdown reader can turn a references page into a table, so the reference list is not found — **FIXED 2026-12-03** in `af1b339` (filed 2026-12-01)

**Symptom.** One public paper (`U08_bmc_29630.pdf`, a BMC journal, in the public corpus outside
the repo) parses **0 of its 47 references**, and *references section found* is false. Its last
page sets an abbreviations list in two narrow columns beside the reference list; the markdown
reader's own table pass reads the page as one table, so the markdown is
`|MI|Myocardial infarction|**References**|**References**|` followed by rows whose cells hold
`1.` and `Boutari C, Mantzoros CS. ...`. The references heading sits inside a table cell, and
`citations.detect_references_section` looks for it at a line start.

**Cause.** The markdown conversion (pymupdf4llm's table detection), not the reference parser:
ADR-071's table finder never runs on that page (no table caption), and the page's text layer is
clean.

**Workaround.** None in the app. Measured only on the public corpus: 1 of 43 papers with a hand
count (2026-11-30). How often it happens in a real library is not known.

**Seen by the app since 2026-12-02** (record version 4): the cross-check of the body's citations
against the list names it, *The text cites references up to [47], but none were found*, so it
is counted in the Library summary instead of reading as a paper with no list. Still not fixed.

**Fixed 2026-12-03 in `af1b339`, `citations.py`.** The table carrying the heading is read
back as a list, and a numbered list goes on past the other column's headings for as long as its
numbering is found. U08 now parses 47 of 47; nothing else on the public corpus changed. The
reader's table stays wrong in the stored text: the layout path has no table switch, so the fix
reads around it, the second direction below.

**Fix direction.** Belongs with the markdown conversion step (the ADR-067 backend move places
it): either keep the reader's table pass off a page that holds a references heading, or let
`detect_references_section` read a heading inside a table row and unroll the rows. The second
is local to `citations.py` but works around a wrong table rather than fixing it.

## KI-103 — an ODT document loses its headings and every formatted run of text — **FIXED 2026-12-07** in `55dd22c` (filed 2026-12-05)

**What happens.** `extractors.extract_odt` reads only `text:p` paragraphs, and of each only the
text nodes directly inside it. A heading (`text:h`) is never read, and text inside a `text:span`
(any styled run: bold, italic, a changed font), a link (`text:a`) or a footnote is dropped. A
two-line check on 2026-12-05: a heading *Results* and a paragraph *Body with* **bold words** came
out as `'Body with '`. LibreOffice wraps most real editing in spans, so a typical ODT loses words
mid-sentence, silently: the document indexes, and its passages read whole.

**How often.** The owner's library holds no ODT (112 PDFs, 2026-12-05). Any user who adds one
meets it. Found while reading the per-format readers for the 0.9.0 plan's cleaning item.

**Cause.** The paragraph loop (`node.data for node in p.childNodes`) keeps only direct text
nodes; `H` is not in the element types it asks for.

**Workaround.** Convert the ODT to DOCX or PDF before adding it.

**Fix direction.** Read headings and paragraphs in document order with their whole text
(`odf.teletype.extractText`), headings as `#` lines by outline level, tables as the DOCX reader
does. Prove it on public ODT files, in the per-format set the cleaning item builds first.

**Fix (2026-12-07, uncommitted).** `extract_odt` is now `_OdtReader`: it walks `office:text` in
document order, reads each paragraph's whole inline text (spans, links, `text:s` spaces, tabs,
line breaks), writes headings as `#` lines by outline level or heading style, lists as `- ` lines,
tables as framed grids like DOCX, notes as `[^n]` with their text after the paragraph, and text
boxes after their anchor. Tracked deletions, comments and the table of contents are left out.
Measured against hand-checked truth notes on the 6 public ODT files of the per-format set
(`evals/README.md`, *The non-PDF readers, checked against truth*): body sentences found
0.28 → 0.98, headings 0 → 0.89, notes 0.05 → 1.00, tables kept as grids 0 → 0.70 (most of the rest have
a cell over 500 characters and stay text, as in DOCX). Guard tests: the ODT cases in
`tests/unit/test_extractors_structure.py`. Committed in `55dd22c`.

## KI-82 — after documents are deleted, the concept panel reads the old keyword index and gives a confident wrong count — **FIXED 2026-12-09** in `80a9b87` (filed 2026-11-02)

**What happens.** `knowledge/definitions.py` `_read_index` checks only that the keyword-index file
exists (`:960`) and opens it with `sqlite3` itself, past the index's freshness check and past
KI-78's forgetting, which is held in memory (`sparse_index.py`). At 0 documents the pipeline does
not build an index and leaves the old file on disk (`pipeline.py`, the `_corpus_empty` branch).
So after every document is deleted, `documents_matched` counts deleted documents, their parents
are then dropped, and the signals line reads *"Read in the 0 documents that mention it most, of N
the keyword index found"* (`apps/desktop/src/lib/graph/signals.ts:113`). Deleted documents also
take `top_docs` slots, so usage can show nothing while the library has uses. The same holds after
deletes in a session, or a `text` re-run that changes a hash, until a relaunch. Found by reading
(the 2026-11-02 review, G5); not driven. **Fix (not built):** read through the open index, or
drop `doc_hash` values the library no longer holds before counting; a test with a leftover index
at 0 documents.

**Fixed 2026-12-09:** `_read_index` reads the library's documents first; a hash
the library does not hold neither counts nor takes a `top_docs` slot (DEVLOG 2026-12-09 (3), two
tests in `tests/unit/test_definitions.py`). Committed in `80a9b87`.

## KI-102 — a PDF whose text layer prints every line twice: its references heading is not found, and a re-run would drop its stored list — **FIXED 2026-12-10** in `f1340b9` (filed 2026-12-03)

*Archived without the details of the owner's library (the document, its counts, its text).*

**What happened.** One scanned book in the owner's library read every phrase twice in its cached
markdown (`## References **References**`, each reference's opening repeated). The reference
parser found no heading and read none; *Re-run… > References* replaces the stored rows wholesale,
so a re-run would have left the document with no list.

**Piece (2), built 2026-12-03 (`901fdf8`):** the re-run counts the rows it replaces and warns *N
references found, where M were stored before*, on the record, the re-run's row and the Library
summary.

**Cause, found 2026-12-10:** not two layers in the file. The PDF holds one drawn text layer over a
scanned page image; PyMuPDF4LLM judges the page a scan and runs Tesseract on a copy with the
legible text removed, but the words are still in the image, so OCR added a second copy.

**Fix (`f1340b9`, DEVLOG 2026-12-10, plan 0.8.1 session 3b):** our own OCR callback, the library's
steps plus one: on a scan, the drawn text layer is painted white on the copy before OCR reads it.
A page is a scan when at least 0.8 of its drawn text lies over images; measured on the library and
the public PDFs, a scan's pages sit at 1.0 and a digital paper's at 0.61 at most. Ungated, the mask
changed 57 digital pages and moved one public paper's paragraph into its figure, so every other
page takes the library's own path and the public PDFs read as before. The reference heading also
takes one stray OCR mark either side. The document reads once and its list is found again; it
reaches a library at its next re-read (the PDF fingerprint changed).

**What keeps it fixed:** the gate `_SCAN_TEXT_OVER_IMAGE_MIN` and the tests in
`tests/unit/test_extractor_ocr_beside_text_layer.py` (a made scan reads each line once; one with
no text layer is still OCR'd; a figure's label does not trigger the mask).

## KI-111 — a records answer counts *chunks* differently from the status bar — FIXED 2026-12-12, committed in `a733989` and `07db4aa`, in the 0.8.2 build (filed 2026-12-12 by the 0.8.1 walk, in Windows Sandbox by UI automation)

**What happens.** Asked *How many documents are in my library?*, the records answer read *10
documents, 221 chunks* while the status bar read *581 chunks* and the Library summary *221
passages*. Two different counts carry the word *chunks*.

**Why it matters.** A person comparing the two reads one of them as wrong. Not a data fault: 221
is the passages, 581 what the search index stores.

**Fixed (2026-12-12, committed in `a733989` and `07db4aa`; seen in the installed 0.8.2 (records answer and document page; the grid and delete sentence not driven)).** The records answers and `/library` say *passages*
(`query_router.py`, `commands.py`). The status bar still says *chunks* for what the search index
stores, which `GLOSSARY.md` U-010 now pins. The Library grid and list, the document page's count and the *Remove from
library* sentence, which printed the passage count as chunks, say *passages* since 2026-12-12
(committed in `07db4aa`).

## KI-110 — the stored title *PASSAGE RE RANKING WITH BERT* has lost its hyphen — FIXED 2026-12-12, committed in `d42df6a`, in the 0.8.2 build (filed 2026-12-12 by the 0.8.1 walk, in Windows Sandbox by UI automation)

**What happens.** `reranking_bert_nogueira_2019.pdf`, indexed fresh on 0.8.1, gets the title
*PASSAGE RE RANKING WITH BERT*; the page prints *PASSAGE RE-RANKING WITH BERT*.
It is older than 0.8.1.

**Why it matters.** The title shows in the grid, in chat's cited-documents line and in exports.
*Edit metadata* corrects one document; the extraction is unmeasured (one paper seen).

**Where to look.** The title read at indexing (the path of ADR-049 and KI-54), on a title in
capitals with a hyphen. How many titles lose one is not counted.

**Cause and count (2026-12-12).** The extractor reads the heading as `## - PASSAGE RE RANKING WITH
BERT`: the PDF draws the hyphen apart and it lands at the front, where `_clean_markdown` drops it
as a list glyph. 1 of the 52 public papers.

**Fixed (2026-12-12, committed in `d42df6a`; seen in the installed 0.8.2, Windows Sandbox, 2026-12-12).** `_restore_displaced_hyphen` (`metadata_extractor.py`): the
hyphen goes back between the one pair of title words the document's text hyphenates; with no
such pair, or two, the title stays as read. A stored title is kept (ADR-013): a title stored
before the fix needs *Edit metadata*.

## KI-109 — after a run that held only scans, *Re-index* estimates *0.0 s per document* — FIXED 2026-12-12, committed in `49df609`, in the 0.8.2 build (filed 2026-12-12 by the 0.8.1 walk, in Windows Sandbox by UI automation)

**What happens.** *Retry the 3 that failed* ran two scans with no text and one unreadable file.
The next *Re-index this folder?* said *Measured on this computer: 0.0 s per document on the last
run (2 documents)*, and *It should take under a minute*.

**Why it matters.** The estimate is taken from a run in which nothing was read, so it is not a
measurement of indexing. Follows from KI-107: the scans count as documents of the run.
KI-107's fix (2026-12-12) changed the chip and the message only.

**Fixed (2026-12-12, committed in `49df609`; seen in the installed 0.8.2, Windows Sandbox, 2026-12-12).** Only a document read into passages is timed and counted
(`measures_speed`, `ingest/estimate.py`); a run with none records nothing. A 0.0 s figure already
stored stays until the next run that reads a document.

**Where to look.** `measuredLine` (`apps/desktop/src/lib/settings/reindex.ts`) and the timing the
engine keeps for the last run.

## KI-108 — a failed file's reason shows its path with doubled backslashes — FIXED 2026-12-12, committed in `a733989`, in the 0.8.2 build (filed 2026-12-12 by the 0.8.1 walk, in Windows Sandbox by UI automation)

**What happens.** On the indexing screen, an unreadable PDF reads *Could not read it: Failed to
open file 'C:\\Users\\…\\sources\\broken_scan.pdf'.*, each backslash twice.

**Why it matters.** The sentence is for a person, and the path in it cannot be pasted as it
stands. The text is the reader's own error message, passed through.

**Where to look.** `src/doc_assistant/ingest/__init__.py:426` (`reason = f"Could not read it:
{reason}"`): the reason is an exception's text holding a quoted path.

**Fixed (2026-12-12, committed in `a733989`; seen in the installed 0.8.2, Windows Sandbox, 2026-12-12).** `short_reason` (`ingest/run.py`) halves the backslashes of
a quoted stretch when every run of them is doubled; a path already as typed is left alone.

## KI-107 — a scan with no text counts as *new* and as *failed* in the same run — FIXED 2026-12-12, committed in `a733989`, in the 0.8.2 build (filed 2026-12-12 by the 0.8.1 walk, in Windows Sandbox by UI automation)

**What happens.** A 9-file run whose list shows 6 *Added* and 3 *Failed* (one unreadable file, two
scans with *No text found*) ends with the status chip *Indexing done · 8 new · 3 failed*, and the
run's message *indexed 8 new, 0 unchanged, 1 errors*. A retry of the three says *indexed 2 new*.
The two scans become documents with 0 chunks, and are counted as added and as failed.

**Why it matters.** 8 and 3 do not add up to 9, and the chip disagrees with the list under it.
Nothing is lost or hidden: the list, the document page and the Library summary each say the scans
gave no text.

**Where to look.** `apps/api/services.py:285` (the message, from `tally`) against the per-file
states of `/api/ingest/status` `counts` (`added` 6, `failed` 3). Related: KI-46 (a zero-chunk
document).

**Fixed (2026-12-12, committed in `a733989`; seen in the installed 0.8.2, Windows Sandbox, 2026-12-12).** The chip (`addedCount`, `lib/core/ingest.ts`) and the
message (`apps/api/services.py`) read the per-file counts. The tally itself is unchanged, by
design (`outcome_of`), so `added` and `errors` in the status still count a scan as added.

## KI-112 — five formats get a new extraction fingerprint in every process, so their caches never read fresh — FIXED 2026-12-14, committed in `801fb18`, not in a release yet (filed 2026-12-14 by the rerun of ADR-067's fingerprint simulation)

**What happens.** `extraction_fingerprint` gave `.docx`, `.epub`, `.htm`, `.html` and `.odt` a
different digest in two unchanged runs; `.pdf`, `.md`, `.rtf`, `.txt` and the whole-module one
were stable. `is_cache_fresh` compares the stored digest with the running process's, so a cached
document of those five formats reads as *changed* at the next start and is read again
(`registry._cache_is_fresh`, `load_or_extract`). In 0.8.1 and 0.8.2.

**Cause.** `_DOCX_SKIP`, `_ODT_SKIP` and `_NOTE_ROLES` (`extractors.py`, added with 0.8.1's
format work) are frozensets of strings. The fingerprint hashed each one's `repr()`, and a set
of strings iterates in a different order in every process (hash randomisation). `_stable_repr`
guarded against memory addresses only.

**Measured (2026-12-14, dev venv).** Two fresh processes, hashed inputs diffed for `.docx` and
`.html`: one line differs in each, the frozenset. **Not verified:** the installed build (whether
its interpreter randomises hashes was not checked) and what the window shows for such a document.

**Fixed (2026-12-14, committed in `801fb18`).** `_stable_repr` writes a set with its elements sorted, also
inside a tuple or a list; a value holding no set keeps its text. Under hash seeds 0, 1 and 2 all
ten digests are equal, and `.pdf`, `.md`, `.rtf`, `.txt` and the whole-module one are the digests
they were. The five formats' digests change once, so each such document is read once more.
Tests: `test_a_set_constant_is_hashed_in_sorted_order`,
`test_two_equal_sets_in_different_orders_hash_alike` (both fail without the fix).

**Must not be undone.** A constant the fingerprint hashes must render the same in every process:
a new unordered type (a `dict` of sets, a custom container) needs its own branch in `_stable_repr`.
A two-process test would catch any such case, and was left out for its cost (17 s a process, the
`ingest` import).

## KI-106 — Settings › General, opened before the engine answers, shows the update switch off and the version unknown — FIXED 2026-12-11, committed in `74874df`, in the 0.8.2 build (filed 2026-12-11 by the owner, on 0.8.1)

**What happens.** General draws at once since KI-93, but its *Updates* part and *Export all
conversations* read everything from the engine (`/api/updates`, the conversations in
`library.db`). Until the engine answers, *Check for updates automatically* is drawn **unchecked**
whatever was saved (`update?.auto_check_enabled ?? false`), the status reads *version unknown
until the first check* although the window knows its own version, and *Check now* and *Export*
look ready but fail when pressed.

**Why it matters.** A switch drawn off when it is on is a small lie (ADR-044: never guess a
state), and buttons that fail on a cause the window already knows read as faults.

**Fixed (2026-12-11, committed in `74874df`; not driven in the installed 0.8.2).** The version comes from the shell (`appVersion`, allowed by
`core:app:default`); the switch is disabled with *This setting is shown once the engine has
started*; *Check now* and *Export* are disabled while the engine is **starting** (`shell.status`
`connecting`), with hover text saying they wait. An engine that went down after starting keeps
*Check now* pressable, so KI-100's *Couldn't check* still replaces the last verdict. Seen in the
dev preview before and after the engine came up (2026-12-11); the shell's version shows only in
the installed window.

## KI-105 — *Open the release page* does nothing in the installed app — FIXED 2026-12-11, committed in `74874df`, in the 0.8.2 build (filed 2026-12-11 by the owner, on 0.8.1)

**What happens.** After *Check now* finds a newer version, the button is a plain
`<a href={update.release_url} target="_blank">` (`screens/settings/General.svelte:166`). The
Tauri window opens no new window for it and holds no permission to open an address in the
browser (`src-tauri/capabilities/default.json`: no shell or opener permission, on purpose since
KI-73), so the press does nothing. The address itself is right.

**Why no check saw it.** The dev build runs in a browser, where the link opens; the walkthrough's
update rows check the three states, not the link; it is the only link in the app that leaves it.

**Fixed (2026-12-11, committed in `74874df`; seen in the installed 0.8.2, Windows Sandbox, 2026-12-12).** Not the opener plugin first planned: a command of the app's
own, `open_release_page` (`src-tauri/src/lib.rs`), opens the address the window sends only when it
is one of this repository's release pages, and the latest-release page otherwise (`release_page`,
two Rust tests), through the `open` crate already in the build. No crate and no window permission
were added. The button calls it (`lib/core/tauri.ts` `openReleasePage`) and, if the browser
cannot be started, says so with the address.

## KI-93 — Settings shows nothing until the engine is online, and does not fill when it comes up — FIXED 2026-11-12 in `7b133971`, shipped in 0.8.0 (filed 2026-11-12)

**Resolution (2026-11-12).** The drawer renders its rail and pane at once.
General and Getting started need no `/api/settings`; the three sections that do say *Waiting for
the engine*, and the read is made again when `shell.status` turns `ready`, so the open page fills
in place (DEVLOG 2026-11-12). Checked in the dev preview with the engine cut off in the page and
let back, and in an installed build on 2026-12-19: *Provider & model* worked before the library had
opened.

**What happens.** In the installed 0.7.3 the engine takes tens of seconds to start. Settings opened
in that time showed *Loading…* or *Couldn't load settings: TypeError: Failed to fetch* in place of
the whole drawer, the appearance switch included, and stayed that way after the engine answered:
it had to be closed and reopened. Reported from the 0.7.3 walkthrough.

**Cause.** `screens/settings/Settings.svelte` called `getSettings()` once at opening and put the
rail and every section behind its answer. The library, chat list and graph already show the last
session while the engine starts (`lib/core/lastSession.ts`); Settings was left out of that.

**Where it sits.** This is the window half of ADR-062 choice 8's third bullet (accepted
2026-11-12). The engine half, the engine answering first so Provider & model works within
seconds, is ROADMAP row 100.

**Must not be undone:** the retry tracks `shell.status` only. Tracking `settings` or `loading`
too makes a read that fails on a running engine loop.

## KI-92 — a worker pool that breaks while jobs are being submitted escapes into ingest, and the test that meets it fakes a frozen build whose children all die — FIXED 2026-11-11 in `2f25d9e7`, shipped in 0.8.0 (filed 2026-11-11)

**Resolution (2026-11-11).** `warm_extraction_cache` guards the whole pool
block: a failure of the pool itself (a break at `submit`, or a child that cannot start) logs
`extraction_warmup_pool_failed` and returns, counting every document it did not finish as failed,
for the serial pass to do. Tests use a stub pool, so nothing races a real child:
`test_a_pool_that_breaks_while_jobs_are_submitted_is_not_fatal` breaks at the first, second and
third `submit` (all three failed before the fix), and the frozen-guard test asserts that a pool is
started, no longer a pool whose children all die. 20 worker tests and 81 ingest integration tests
pass. Whether CI's Linux runner stays green on it is for the next runs to show.

**What happens.** `tests/unit/ingest/test_ingest_workers.py::test_the_frozen_guard_can_be_lifted_deliberately`
fails now and then on CI's Linux runner with `BrokenProcessPool` and passes on a re-run: twice so
far, run 40041172523 on `344b3d6` and run 43070327008 on `a8408c0` (the `v0.7.3` commit, which
changed only the CHANGELOG; 3,226 passed, 1 failed). Never seen on Windows.

**Cause, measured.** The test sets `sys.frozen = True` in an ordinary interpreter. With that flag,
`multiprocessing`'s spawn starts each child as `python --multiprocessing-fork …`, an option only a
frozen entry point's `freeze_support()` understands, so **every child exits at once** (a probe on
this machine: 10 pools of 2 workers, 30 of 30 jobs broken, 0 run). The test still passes when the
break reaches `fut.result()`, which `warm_extraction_cache` catches; it fails when the break lands
first and the next `pool.submit` raises, which nothing catches (CI log: `workers.py:174`, the
`futures = {pool.submit(...)}` line). Which one comes first is timing, so the test is intermittent.

**Two things wrong.** (1) The product: `warm_extraction_cache` promises that "if it fails
wholesale, ingest is merely as slow as it was yesterday", but a pool that breaks during submission
(a child killed for memory, say) raises out of the warm-up into the ingest run. (2) The test cannot
show what it is named for: no child ever runs, so it asserts only that a pool was asked for.

**Fix direction.** Guard the whole pool block, not only `fut.result()`: a `BrokenProcessPool` at
submit or later logs `extraction_warmup_worker_died` and returns what was done, leaving the rest
to the serial pass. A test that breaks the pool at submit deterministically (a stub executor whose
`submit` raises) and checks the warm-up returns. The frozen-guard test keeps its point (the
environment variable lifts the guard) without real children: assert the pool is constructed, with
the executor stubbed, as `test_the_pool_spawns_and_never_forks` already does.

## KI-91 — every release marks every PDF *changed*, because the app's own version is in the PDF extraction fingerprint — FIXED 2026-11-11 in `1966ece1`, shipped in 0.8.0 (filed 2026-11-11)

**Resolution (2026-11-11).** `_extraction_closure` now treats a class written
in `extractors` as code: `_class_parts` walks its methods (and those of any base written there)
like the module's functions, hashes its class-level values as constants, and adds only a foreign
base's package to the module list. `doc_assistant` is out of every fingerprint. Measured: the PDF
fingerprint moved once (`72f4aab8da6266fa` → `b4d61cccbf2cbc78`) and the eight other formats kept
theirs; the PDF closure now holds six methods of the three KI-64 classes. Two guard tests in
`tests/unit/ingest/test_extraction_cache_fingerprint.py`, both failing before the fix: no format moves
with `doc_assistant.__version__`, and an edit to `_CellTextOfBlocks.__call__` moves `.pdf` and no
other. The second failure was a hole of its own: an edit to the KI-64 wrappers between releases
went unseen, hidden only because each release moved the version. The 0.8.0 upgrade still marks
every PDF *changed*, once; the CHANGELOG says so.

**What happens.** After any upgrade, Settings → Documents lists every PDF as *changed*, and a
Re-index offers to read them all again, though no PDF extraction changed. Found 2026-11-11 by the
0.7.2 → 0.7.3 upgrade run in the sandbox: 4 of 5 documents *changed* (the 4 PDFs; the text file
stayed *ingested*), where the checklist and the 0.7.3 CHANGELOG say nothing is read again. Every
record came across intact; the documents stay searchable as they are.

**Cause.** `ingest/cache.py::_extraction_closure` maps any class a reached function names to its
package and hashes that package's version, which is right for an imported library
(`BeautifulSoup`). The KI-64 ligature fix (2026-10-14) added two classes *defined in*
`extractors.py`, `_CellTextOfTextPage` and `_CellTextOfBlocks`, referenced from
`_keep_ligature_letters_in_table_cells`. Their package is `doc_assistant`, so `doc_assistant=<app
version>` entered the PDF fingerprint: `8a0b69a5c6bf59a0` at v0.7.2 and `72f4aab8da6266fa` at HEAD,
same interpreter, and the only input that differs is that one module line. So every release since
0.7.0 has done this; the 0.7.1 → 0.7.2 upgrade expected a re-read anyway (ADR-056), which hid it.

**Fix direction.** A class defined in `extractors` is code, not a dependency: walk its methods
like the module's functions (their bytecode, the constants and modules they reach) and never add
`doc_assistant` to the module list; a guard test that the PDF fingerprint does not move with
`doc_assistant.__version__`, plus one that a change to such a class's method does move it (KI-40
must not come back). The fix itself moves the PDF fingerprint once more, so the upgrade it ships in
still marks every PDF *changed*; only later upgrades stop.

## KI-65 — a wiki topic's prompt grows with its size, and a local model silently cuts it: the note then describes the last few papers — RESOLVED 2026-10-18 (found 2026-10-17 measuring RG-018)

**Resolution (2026-10-18):** fixed in `828fddc`, merged by PR 12 (`2925fff`), CI green — DEVLOG
2026-10-18. The prompt is bounded by `WIKI_CONTEXT_TOKENS` (8,192): a large topic is summarised
from a fixed hash sample of its members and its note says so ("written from N of M papers");
Ollama gets `num_ctx` from the model's own context length. Checked live on three models: ~6,300
tokens sent for the largest topic, no truncation in the server log. **Left:** a topic past the
sample still leaves papers out; RG-018's coherence re-measure. The body below is the filed report.

**What happens.** `wiki.summarize_cluster` (`src/doc_assistant/knowledge/wiki.py:479`) sends every
member's title, keywords and two 300-character excerpts in one prompt, about 175 tokens per
document, with no budget. `llm.OllamaClient` sets no `num_ctx`, so Ollama uses its VRAM-based
default (4,096 tokens on the machine measured) and drops the front of a longer prompt. Nothing
reaches the app: the call succeeds and the note is written.

**Measured 2026-10-17** (`tests/eval/baselines/wiki_clustering_2026-10-17.md` §3): the largest topic
sent 15,245 tokens; Ollama logged `truncating input prompt limit=2050 prompt=15245`, which keeps
roughly the last dozen documents of the material. The note was titled after one of those and read as
if the topic were that one paper. A topic past about 20 documents loses material on that model and
machine.

**Workaround (before the fix):** read the Sources list, not the summary.

**Fix as first proposed:** bound the material per call (sample members, or summarise in stages) and
pass `num_ctx` from the model's own context length; the shared LLM-budget policy KI-19 asks for
covers the call count, this is the size of each call.

## KI-57 — a page marker can carry the *previous* page's text, so a page-level jump lands one page early — FIXED 2026-11-28 in `23de7a0a` (ADR-068 point 4), shipped in 0.8.1 (found 2026-09-01 by ROADMAP 18)

**Fixed:** a page byte-identical to the one before it is read again from its text layer. A library's
caches get it at their next re-read.

**Found by building the source viewer**, which is the first thing in the app to put the cache's
idea of a page next to the actual page of the PDF. Nothing before it had any reason to compare the
two.

**What happens.** `extract_pdf_pymupdf` writes `<!-- page:N -->` and then appends
`pymupdf4llm.to_markdown(pages=[N-1])` (`src/doc_assistant/ingest/extractors.py:97-101`). For a small
number of pages the appended text is **the previous page's**, byte-identical to the segment before
it — so the cache contains page N-1 twice and page N not at all, and every consumer that resolves a
character offset to a page (`ingest.chunking.extract_chunk_metadata`, and now
`library.source_view.page_for_offset`) reports N for text that is visibly on N-1.

**Measured 2026-09-01, read-only, $0** — cache page segments compared against the PDF's own text
layer by word overlap. It is rare, and it clusters: in one scanned book every misaligned page was an
**exact duplicate** of the page before it, which is a mechanism, not a coincidence.

**It is not the text-layer recovery, despite the obvious suspicion.** The scanned book is one of the
documents `_recover_lost_page` was built for (DEVLOG 2026-08-07), so the recovery path was the first
hypothesis — but the other documents it recovers are **clean**. Whatever produces the duplicate is in
`pymupdf4llm.to_markdown(pages=[...])` or in how a page that returns nothing is handled, and it has
not been isolated.

**What must not be concluded from this.** The marker layout itself is sound: the rule "the last
marker at or before the offset" is correct; what was occasionally wrong is the *text placed under a
marker*. Do not "fix" this by changing the offset-to-page rule — that would break nearly every page to
patch a few.

**Detector:** a page segment byte-identical to the one before it is the cheap, exact signal. It found
every case in that book with no false positives, and needs no PDF comparison at all.

## KI-26 — document metadata extraction: banner titles and wrong years — LARGELY FIXED (2026-07-25)

- **What it was.** Three title faults: an access banner or other page furniture above the title
  taken as the title (`OPEN ACCESS`, `Disclaimer`, `Graphical abstract`); the author line taken as
  the title; and no title found at all in old scans. And a worse fault, because it is silently
  *wrong* rather than missing: the year of a *cited* paper taken as the document's own
  (`dpr_karpukhin_2020.pdf` recorded as 2012).
- **Where it bites:** everywhere a title is the document's identity — the Library list, the
  Connections panel, citations, and taxonomy auto-propose, which classified documents on the string
  "OPEN ACCESS" and still returned a confident field. A wrong year can invert a direction verdict,
  because `superseded_trend` is derived from the median year per side (G3/G6).
- **Six fixes, each a different failure shape, each with a guard test**
  (`tests/unit/ingest/test_metadata_extractor.py`, +11):
  1. **Page furniture as title** — `OPEN ACCESS`, `Disclaimer`, `Graphical abstract`,
     `ORIGINAL ARTICLE` … are headings *above* the title in publisher front matter. Added to
     `_SKIP_HEADINGS` (exact-match only, so "Meta-analysis of X" is untouched).
  2. **Frontiers title recovery** — the real title is in the self-citation block, so it is *read
     back* rather than guessed: `(YYYY) <title> _Journal_`.
  3. **Author line as title** — the title is a **bold line**, the authors are the **heading**;
     preferring headings picked the authors. Now **position beats markup level**. *No capitalisation
     heuristic can do this — it flags "Attention Is All You Need"; order separates them cleanly.*
  4. **In-text citation years** — the loose scan ran over the whole head and read a *cited* paper's
     year (DPR → 2012). It is now bounded to the front matter (cut at abstract/introduction).
  5. **Tier order + reach** — `published`/`copyright`/`©` now outrank `received`/`accepted`
     (submission ≠ publication), the keyword window may cross a line break (PMC manuscripts wrap),
     a **journal running header** (`… VOL. 51, NO. 7, JULY 2004`) is a tier, and a **filename year**
     fills in below all of them — but never overrides a date the document states about itself.
  6. **Dead code found in passing** — `_JOURNAL_HEADER` was anchored `^[A-Z]` while
     `_is_skippable_heading` lowercases first, so the journal-citation skip **never fired**; the old
     H1-over-H2 preference had been masking it. Its own test (`test_title_prefers_h1_over_h2`) is
     what caught the regression when that preference was removed.
- **Still open (the honest floor).** Old scans (`mdl_tutorial_grunwald_2004.pdf`, for one) have **no
  title anywhere in their extracted markdown**; `None` is the right answer, and the year comes from
  the filename. A title stored before the fixes keeps its old value, because the runner will not
  overwrite a value with `None`: correct it in the Library metadata editor (ADR-013), which survives
  re-ingest. Books, lectures and primers that never state a year have none.
- **2026-12-02:** a stale title is now *seen*: the record's `title_is_boilerplate` warning names a
  stored machine title the extractor would skip, with *Re-run… > Metadata* as its fix. The extractor
  also skips PubMed Central's manuscript banners and a bare link.
- **Retained for the next reader:** *a wrong year is worse than a missing one* — it is shown in the
  source-evaluation strip as fact and can invert a direction verdict. The tier order encodes that:
  every tier above the loose scan is a statement the document makes about *itself*.

## KI-116 — two files in one folder with the same name and different extensions share one cached text — FIXED 2026-12-20 in `41a8765` (filed 2026-12-19 by Claude Code, from the sandbox walk of the `ec6ab1e` build)

**What happens.** For a file in the library folder, `get_cache_path` (`src/doc_assistant/ingest/cache.py:65`)
replaces the extension with `.md`, so `paper.html` and `paper.txt` both write `cache/paper.md`. The last
one read wins. In the walk, `fresh_1252.html` was given the authors line of `fresh_1252.txt`.

**What it touches.** Everything that reads the cached text: metadata at indexing (seen), and by the code
keywords, the document page and the Library summary (not driven). The losing file reads *changed* after
every scan, and re-reading it moves the problem to the other. **The search passages are right**: each format has its
own fingerprint, so one file is never indexed with the other's text (four pairs of formats checked).

**Not affected:** referenced files (their cache path is a digest of the whole path). The code line dates
from 2026-06-26, so 0.8.2 has it too (by the code; not driven there).

**A fix to weigh.** Changing every path would re-read every library once. Giving an extension-bearing path
only to a file whose stem is shared keeps the others, but the path then depends on its neighbours.

**The fix (2026-12-20), neither of those.** A PDF keeps `<stem>.md`; every other format keeps its
extension in the name, `paper.html` -> `paper.html.md` (`cache._library_cache_name`). A PDF whose stem
ends in another format's extension (`x.html.pdf`) takes its full name too, so the two shapes cannot
meet. No PDF is re-read: every stored cache path in the public set, the demo set and a copy of the
owner's library comes out the same. Each other file is read once more on updating. The readers that
rebuilt the path themselves (keywords, the citation, metadata and table runners) now share
`cache.locate_cache`, whose last step matches a whole cache name, never a bare stem; a re-read clears
the file's own entry, not a stored path a namesake may now own. Guards: `test_no_two_file_names_share_a_cache_entry`,
`test_a_pdf_keeps_the_cache_path_it_always_had`, `test_a_file_beside_its_namesake_stays_fresh_and_keeps_its_own_text`
(`tests/unit/ingest/test_extraction_cache_fingerprint.py`). **Left:** the old shared entry stays on disk
as an unused file.

## KI-115 — a sentence that names people is stored as the authors, and a re-read does not correct it — FIXED 2026-12-20 in `41a8765` (filed 2026-12-19 by Claude Code, same walk)

**What happens.** Two parts, both seen in the installed build on short test files:

- **A sentence passes as an author list.** `_reads_as_prose` (`src/doc_assistant/ingest/metadata_extractor.py`)
  rejects a line only when it holds three lowercase words in a row, so "Quorvane notes by Miller and Garcia:
  the cafe at Orleans measured 37 C, and estimates failed." is stored as the authors. What is left of KI-89.
- **A value taken from badly decoded text stays.** The encoding fix (DEVLOG 2026-12-19 (5)) re-reads the
  file and its passages come out right, but `fill_missing_metadata` fills only blank columns, so a title or
  authors stored by 0.8.2 as "Mller" keeps that form.

**A fix to weigh.** A colon or a closing full stop after a word, as signs of a sentence (measure on the
52 public papers first). For the second part, replacing a stored value that the old text produced and the
new text no longer does, never one the user edited or a catalogue filled.

**The fix (2026-12-20).** A line is prose when a colon is followed by a lowercase word (`Garcia: the`)
or a stop closes a lowercase word of four letters or more (`failed.`); `et al.`, initials and a label's
colon (`Authors: Ada`) are not marks (`metadata_extractor._has_sentence_mark`). It changed no field on
the 52 public papers, the 32 public format files, the demo set or a copy of the owner's library. For
the second part, a web page, Markdown, text or RTF document is read at indexing even with no blank
column, and a stored title or authors is replaced only when it is exactly what the old read (UTF-8,
undecodable bytes dropped) makes of the value the text gives now: "Mller" for "Müller", never a
catalogue's "Muller" (`metadata_enrich._damaged_by_the_old_read`). The user's edits are never on that
row (ADR-013). Guards: `test_a_line_with_a_sentence_mark_is_prose`, `test_the_walks_files_store_no_authors`
(`tests/unit/ingest/test_metadata_extractor.py`), `test_a_value_read_from_badly_decoded_text_is_repaired_on_the_re_read`
(`tests/integration/ingest/test_ingest_fills_metadata.py`). **Left:** a UTF-16 file's old values were
read from unreadable text and are not a damaged form of anything; *Re-run… › Metadata* replaces them.
