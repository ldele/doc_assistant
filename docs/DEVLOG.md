<!-- status: active · updated: 2026-12-22 · class: append-only -->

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
> **2026-12-04 (7) → 2026-12-19** in [`docs/archive/DEVLOG-archive-012.md`](archive/DEVLOG-archive-012.md)
> (rotated 2026-12-08: 11 entries, and 2026-12-21: 11 more) ·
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

## 2026-12-22 — Bold headings survive one styled heading; an EPUB is parsed as XML

**What changed:** in `ingest/extractors.py`, for DOCX and ODT, bold short lines are read as headings
when the document's styles give it at most one (`STYLED_HEADINGS_TOO_FEW`), where a single styled
heading used to turn that rule off. A caption or a whole paragraph set in a heading style no longer
counts as a styled heading, and *Table SPM.1* is known as a caption. An EPUB chapter is parsed as
XML (ROADMAP row 85).

**Why:** next step 4 of `evals/ingestion/text-formats.md`: three files of the 32 lost most of their
headings to one styled line.

**Measured:** DOCX headings 0.84 → 0.97, precision 0.91 → 0.98; ODT headings 0.89 → 1.00. The other
29 outputs, the six EPUBs included, are the same byte for byte. PDFs, web pages and plain text keep
their fingerprint, so none is read again for this.

**Rejected:** comparing the count of bold lines with the count of styled headings: it needs a second
number, and a document full of bold labels would flip. Silencing the EPUB warning: read as HTML, a
formula with prefixed tags (`m:math`) came out as a line per symbol.

**Opens:** the rule was written after reading the three files it helps; a new document is the real
test. A changed string inside a reader is invisible to the extraction fingerprint, which hashes
bytecode: the parser's name is a constant for that reason, and other literals are still exposed.
## 2026-12-22 — Only the reference list is cut; what follows it is read

**What changed:** `knowledge/reference_section.py` finds a document's reference list section by
section: the list and its back matter go, an appendix or a late conclusion stays, and a run of
entries left under a later heading goes too. The keyword extractor, the definition scan and the
written-form vote all read through it. `definitions.body_pieces` maps the kept parts onto the
chunks, so *Where it occurs* no longer files an appendix mention under *references*.

**Why:** KI-59, the first half of ROADMAP row 95. The old cut dropped everything after the heading,
and missed every list whose heading came before the halfway mark.

**Measured** (`tests/eval/baselines/reference_cut_2026-12-22.md`): 52 public papers, 756,253 → 566,753
characters removed, references left in the text 383 → 165, no body text lost against the publishers'
XML of 18. Definition candidates: none lost.

**Rejected:** ending the cut at the next heading, the fix KI-59 proposed: a page read out of order
leaves most of a list under *Conclusion*. Importing the reference parser: its package loads the
embedding stack, so the entry rule is a copy that a test holds to the parser.

**Opens:** the second half, presence on body text. An appendix of sample output now feeds the
keywords: one paper's are French words from its translations.

## 2026-12-21 (6) — arXiv's own stamp beats a year in the file's name

**What changed:** `metadata_extractor._has_authoritative_year` counts arXiv's stamp
(`arXiv:1706.03762v7 [cs.CL]`) printed above the abstract as the paper stating its date, so a year in
the file's name no longer replaces it. Three guard cases in two tests.

**Why:** the comment above that code said a file name never overrides an arXiv number, and it did
(found while writing `docs/extraction-passes.md`).

**Measured:** old code against new on the 314 distinct extracted texts of the public papers. Under
their own names: no change. Renamed `name_1999`: the 3 pages saved from arXiv go from 1999 to their
right year, nothing else moves. In all 33 public PDFs that carry the stamp, it is printed up the
margin and never reaches the text, so this helps HTML only; the page says so.

**Rejected:** counting any arXiv number near the top: a cited paper's would then beat a right file
name, the KI-26 fault again.

**Opens:** with no year in the file's name, a cited number in the head can still date a paper; not
seen in the public texts. Reading the stamp from a PDF's margin would fix the PDF case.

## 2026-12-21 (5) — The extraction passes are written down

**What changed:** a new page, `docs/extraction-passes.md`: the eleven passes a file goes through when
it is indexed, each with what goes in, what comes out, its constants and its known limits, and one
public paper followed through them. `tests/unit/repo/test_extraction_passes_doc.py` compares every
constant on the page with the code, and fails when a pass names a number the page does not list.
Linked from `AGENTS.md`, the backend's `CLAUDE.md` and `docs/architecture.md`. Corrected on the way:
the stored record and the health signals in `docs/architecture.md`, a note on
`docs/figures-and-tables.md` that it is design history, the plain-text limit in
`evals/ingestion/text-formats.md`, and two known issues still marked "not committed yet".

**Why:** the 0.9.0 plan asks for it. The rules were only in the code and spread over the log,
and two pages described passes that ADR-070 and ADR-071 replaced.

**Rejected:** generating the page from the code: a constant's purpose and a pass's limits are not in
it. Checking the words as well: nothing can. Repeating the measured scores: they are in
`evals/ingestion/`, and a second copy goes stale.

**Opens:** a year in the file's name replaces an arXiv number printed in the paper, against the rule
stated above that code (`metadata_extractor.extract_metadata`); on the page as a limit, not fixed.
The plan's other half, splitting the large `ingest/` modules by job, waits for the owner's decision.

## 2026-12-21 (4) — The security policy links the threat model by its full address

**What changed:** the threat model link in `.github/SECURITY.md` is absolute, on `main`.

**Why:** GitHub shows the file on the repository's policy page (`/security/policy`), where it turned
the relative link into an address with no branch name, a 404. Seen on the live page after the push.

**Rejected:** dropping the link and naming the file in words: a reporter needs the scope.

**Opens:** nothing.

## 2026-12-21 (3) — The security policy reports through an issue, not the private form

**What changed:** `.github/SECURITY.md` asks a reporter to open an issue titled *Security report*
with no details and no contact details; the reply there arranges a private way to send the report.
This replaces the link to GitHub's private reporting form that (2) used.

**Why:** private vulnerability reporting is off, and the owner keeps it off for now (2026-12-21), so
the form link led a reporter to a page that does not exist.

**Rejected:** an email address in the file, which would sit on a public page. Asking the reporter
how to reach them in the issue, which would put their contact in public.

**Opens:** turning private reporting on (repository Settings → Code security) lets the reporting
paragraph link the form again.

## 2026-12-21 (2) — A security policy for reporters, in `.github/SECURITY.md`

**What changed:** `.github/SECURITY.md` says how to report a vulnerability (GitHub's private
reporting form, not a public issue), what a report should give, that only the latest release is
fixed, and links the threat model in `docs/security.md` for scope. `docs/security.md` points at it.

**Why:** with no policy file, GitHub showed `docs/security.md` as the repository's policy: the whole
working record, open findings included, and no way to report. GitHub reads `.github/` first. Found by
the same claude-skills `security-guide` replay as S26.

**Rejected:** renaming or moving `docs/security.md`, which 67 tracked files outside the archives cite, code comments and the release runbook among them.
An email address in the file: the private form needs none and keeps the address off a public page.
A response time in days: one maintainer, so the file promises a reply, not a deadline.

**Opens:** the form works only once private vulnerability reporting is on (repository Settings →
Code security); it was off on 2026-12-21.

## 2026-12-21 — A chat's id names a file only if it is a plain token (S26)

**What changed:** `services/export.py` checks a session id against letters, digits, `-` and `_`
(1 to 128) before it goes into a file name (`check_session_id`), and writes only a plain file name
that resolves inside the exports folder (`_target`); both raise `UnsafeExportName`, a `ValueError`.
`ChatController.export_conversation` checks the id before reading the transcript, `POST /api/export`
answers the refusal with a 400, and the session log, already a sidecar that never breaks a turn, is
skipped. `docs/security.md` gains the control in §2 and S26 in §8.

**Why:** the id comes from the client (`/api/chat` and `/api/export` take it from the body), and
`<id>-<flavour>.md` and `session-<id>.jsonl` were joined onto the exports folder unchecked, so an id
like `../x` wrote outside it. Found by the claude-skills `security-guide` replay of 2026-12 (its T-049).

**Rejected:** replacing the unsafe characters, which gives two chats one file and hides the refusal.
A pattern on the API models: the library is where the name is built, and a script or the MCP path
calls it too. Checking only the resolved path: on Linux `a\b` and `C:x` are ordinary names, so the
allow-list is what makes the rule the same on every OS.

**Measured:** every id stored in the working library (about 230 chats in `answer_records` and
`conversation_meta`) fits the pattern, so no existing chat loses its export.

**Opens:** `sessions.get_or_create` still keeps an in-memory session for a refused id until the
engine restarts; nothing is written for it.

## 2026-12-20 (5) — Each file keeps its own cached text; a sentence is not an author list (KI-116, KI-115)

**What changed:** the extraction cache names every file but a PDF by its full name (`paper.html.md`),
so `paper.html` and `paper.txt` no longer share an entry. The four readers that rebuilt the path share
`cache.locate_cache`, and a re-read clears only the file's own entry. An author line with a sentence mark
(a colon before a lowercase word, a stop after a lowercase word of four letters or more) reads as
prose. A web page, Markdown, text or RTF document's title or authors stored as the reader before
2026-12-19 damaged them ("Mller") is replaced by what its text now gives.

**Why:** the installed-build walk of 2026-12-19 gave an HTML file the authors of the text file beside
it, stored a sentence as the authors, and kept "Mller" after the encoding fix re-read the file.

**Rejected:** the two fixes KI-116 named. A new path for every file re-reads every PDF; a longer path only
for a shared stem makes a path depend on its neighbours. A word list for sentence marks (`et al.`
aside): the length rule needs none. Replacing any stored value the new text does not give: a
catalogue's spelling differs from the text without being wrong.

**Measured:** no field changes on the 52 public papers, the 32 public format files, the demo set or a copy
of the owner's library, and every stored cache path there comes out the same, so no PDF is re-read.

**Opens:** each non-PDF file is read once more on updating, as KI-112 and the encoding fix already
ask; the old shared entry stays on disk unused. A UTF-16 file's old values are not repaired this way.

## 2026-12-20 (4) — ADR-059's acceptance reaches `main`

Written 2026-12-08 on a branch (`8600c63`, `5cffaef`) that was never merged, so `main` still
called ADR-059 proposed. The two ADR files come over as written, and the index rows by hand.
ADR-059 gains a dated note, and the index and ROADMAP row 106 say what is built: layers (a)
and (b), since 2026-12-09, behind a switch. The account of 2026-12-08, as written then:

**What.** ADR-059 (every mention of a concept found in all its forms) is accepted, with the
knowledge-layer grill's changes in a dated *Acceptance* section. Inflections and extraction damage
(layers a and b) are built first. A paper's own short forms (layer c) wait for the paper glossary.
The meaning verdict is one per document by default, uses no model, and can be undone. The view is
named *Mentions*. ADR-058 stays proposed and held, with a dated note on choice 6. The note gives a
trial in which five public papers got the same input, the same prompt (`kwscan-v1`) and the same
checks from six readers: TF-IDF, Opus 5.5, Sonnet 5.5 and Haiku (both as Claude Code subagents),
`qwen2.5:7b` and `llama3.1:8b`. The decisions index is updated.

**Why.** The owner's direction is that a keyword they choose finds its mentions, and every later
count rests on that finder. The trial showed that the chosen-keyword path needs no model, and that
a model only proposes. In the trial, TF-IDF missed a main topic and filled one list with
reference-list debris. The two local models gave vague terms or none, and llama hit its output cap
on one paper. Haiku and Sonnet 5.5 read close to Opus.

**Rejected.** Amending ADR-058's choice 6 to a paid model now: five papers is a development set, the
agreement was measured against Opus's list rather than the owner's labels, and no paid call has
run. A model for the meaning verdict: the grill chose the document's own keywords and concepts.

**Opens.** Session 1 of the knowledge-layer plan: layer (a) in `concept_skeleton.form_matcher`,
scored first on the synthetic measuring set (baseline recall 0.63, precision 0.75). Then the
three-arm measurement for ADR-058 (TF-IDF, Haiku 5.5 through the API, `qwen2.5:7b`) on the 15
seeded documents, once the owner's labels exist. *Mentions* goes into the GLOSSARY before session 4.

## 2026-12-20 (3) — The release preflight reads CI

**What changed:** `scripts/release_preflight.py` has a `ci` check, written 2026-12-11 on a branch (`0f11516`)
and applied now. It asks `gh` for the runs on the commit being released and takes the newest of each
workflow. A red run fails the preflight. A run still going, cancelled or skipped, an unpushed commit, a
`gh` that is missing, signed out or hung, or an answer it cannot read, warns. Added while applying it: a
green run that skipped jobs warns too, and names the command that runs them all.

**Why:** CI went red at `f1340b9` before 0.8.1 and stayed red for three pushes nobody read; the bug reached
the release build, where every PDF failed to index on a clean machine. The second half is because CI has run
only the jobs a push's paths need since 2026-12-18: a docs-only commit on top of a red one is green. `680626a`
is such a commit, green with no Python, Docker or frontend job run.

**Rejected:** a warning on a red run, since nobody acted on the red run either. Reading the workflow `CI` by
name only: a second workflow would not be seen. Walking back to the last commit that ran each job: more code
than one manual run on the release commit, which also audits the dependencies on the day.

**Opens:** a warning still lets the release go on; the runbook says to wait for green.

## 2026-12-20 (2) — Eight closed issues move to the archive (ADR-074 point 5)

**What changed:** KI-57, 65, 91, 92, 93, 105, 106 and 112 leave `docs/KNOWN_ISSUES.md` for
`docs/archive/KNOWN_ISSUES-resolved-002.md`, word for word. Each leaves a row in the index with the trap,
the fix that must stay and the test that guards it.

**Why:** the public file should show what is still open. All eight fixes are committed.

**Rejected:** moving KI-99 with them: its fix shipped, but an error at start still blanks the window.

**Opens:** KI-65 and KI-106 each keep one unfinished point, named in their rows.

## 2026-12-20 — The known issues are public (ADR-074)

**What changed:** `docs/KNOWN_ISSUES.md` is tracked again, at the same path, rewritten for a reader who
has only the repository. A private library's size, document names and subjects, local paths and one
network address are out; the original text of each changed section is kept locally. Entries that still
said "uncommitted" name their commit and release. `tests/unit/repo/test_known_issues.py` fails when a
tracked file names a `KI-nn` with no entry, or when the file holds a personal path.

**Why:** 372 tracked files name a known issue, and 61 of the 111 issues they name had no full account in
a clone. Closed issues were already public, and each one risked carrying a private detail when it moved
to the archive.

**Rejected:** keeping it local; moving the issues to GitHub (the code says `KI-nn`, and a session reads
the file offline); a generated short list beside a private full file.

**Opens:** eight closed entries still in full move to archive 002 in a separate change. The test cannot
recognise a document name in a sentence, so a new entry is read before its commit. Older specs and
baselines still name the file's old place in `.claude/`.

## 2026-12-19 (5) — A text file is read in the encoding it was saved in

**What changed:** the HTML, Markdown, plain-text and RTF readers decode through
`extractors._decode_text`: byte order mark, then valid UTF-8, then the declared encoding, then
UTF-8 without stray bytes when most of it is valid, then Windows-1252. No new dependency.

**Why:** all four read UTF-8 and dropped every byte that was not. A Windows-1252 page lost its
accents, dashes and curly quotes with no warning, even when it declared its encoding; a UTF-16
file came out as garbage. The cleaning plan named it on 2026-12-05 and it was never measured,
because the 32 public files are all UTF-8.

**Measured:** the 32 files and the fixtures read the same, byte for byte. Eleven made-up files (UTF-8 with and
without a byte order mark, UTF-16, Windows-1252, Shift JIS) read right, where ten did not. The PDF, EPUB, DOCX and ODT fingerprints are unchanged.
HTML, Markdown, text and RTF documents are read again at the next indexing, which repairs the ones
already stored.

**Rejected:** a detection library (statistical guesses on short files, and a dependency).

**Opens:** a guessed encoding is not shown to the user; a warning in the extraction record would.

## 2026-12-19 (4) — The backend's modules live in packages (ADR-067)

**What changed:** 44 modules left the top of `src/doc_assistant/` for a package: the new `answer/`,
`integrity/`, `providers/`, `services/` and `checks/`, and the existing `ingest/`, `library/` and
`read_surface/`. The top keeps `config`, `logging_config`, `app_settings` and `chroma_read`. No old
path is kept alive. The tests follow in `tests/<tier>/<package>/`, with `api/` for the HTTP layer
and `repo/` for checks on the repository. Two guards hold it: `test_package_layout.py` and
`test_patch_targets.py`.

**Why:** a new module had no obvious place, and the next ingestion work adds several. The owner
accepted the ADR's eight choices today.

**Proved as a move only:** with docstrings and import paths set aside, the syntax tree of 520 Python
files is the same before and after, except the planned fingerprint fix and folder depths in tests.
All ten extraction fingerprints are unchanged, so no library re-reads a document. The packaged engine,
frozen from this tree, starts and indexes a PDF; the installer was not built.

**What went wrong on the way:** the rewrite also rewrote the fingerprint's fixed name, which would
have re-read every PDF, and it wrapped a string in a JSON fixture. The digest comparison and the
suite caught them. The fingerprint test now pins the name in a form no rename can touch.

**Rejected:** shims at the old paths, and exports from the new packages (ADR-067, choices 3 and 4).

**Opens:** the document on the extraction passes, and splitting the large `ingest/` modules (the
0.9.0 plan).

## 2026-12-19 (3) — A document's own statements fill its metadata, and check it

**What changed:** `src/doc_assistant/self_statements.py` reads what a document prints about itself
outside its title block: the DOI at the foot of the first page or on half the pages, the
version-of-record date, and the year and names in its citation or running line.
`metadata_extractor` uses them when the title block gives nothing or is overruled. Extraction record
version 8 keeps them, and three warnings (`year_disagrees`, `authors_disagree`, `doi_disagrees`)
name a stored value that differs, on the document page and in the Library summary. A value the user
typed is not checked, and nothing is changed by a warning.

**Measured** (52 public papers, one fresh index each side, same truth and scorer): first author
50 → 51, year 44 → 48, DOI 13 → 20, none wrong; titles and the other warnings unchanged. The three
warnings: no false alarm; every planted wrong value named on the papers that state the field (18, 11
and 9 of 52). On a larger private library every changed field was right and nothing else moved.

**Why a warning as well as a better reader:** indexing fills blanks and never replaces a value, so a
wrong value stored by an older version stays until *Re-run… > Metadata*.

**Rejected:** the year inside the DOI and a copyright line alone as evidence against a year (false
alarms: a DOI registered a year before the paper, arXiv version years, a template's line); a file-name check (the
52 files are named from the truth, so it cannot be scored); correcting a value by itself (the plan:
no source here outranks another).

**Found on the way:** the first version crashed on a text with no page markers (HTML, DOCX), which
neither PDF set could show; the unit tests did. The scorer could match no hyphenated family name.

**Opens:** 32 of the 52 have no DOI; the lookup by title needs its own ADR (the plan, the owner's).

## 2026-12-19 (2) — The engine answers first, and opens the library behind it

**What changed:** the port opens on `apps/api/start.py`, a small app that serves health, provider
setup, updates and the library check. One thread then loads the search stack, migrates the database
and opens the index, after which every request goes to `apps.api.main`. Health is a 503 that says
`starting` with its stage, or `repair` with the reason. A library that cannot be opened no longer
ends the engine. `guards.py` holds the host guard, CORS and launch token for both apps, and
`compatible_chat.py` keeps LangChain out of the provider setup's imports. The window shows the
stage and fills each page in when the library is open.

**Why:** choosing a model needs a settings file; searching needs torch and the vector store. Served
together, the quick part waited for the slow one (ADR-062, choice 8; ROADMAP 100).

**Measured:** first answer 2.1–4.7 s instead of 21–35 s, provider setup 4.7–7.5 s; the library opens
no sooner (`docs/performance.md`). Development engine, not the installed build.

**Rejected:** a 200 while opening (the release harness, the container check and the latency script
read a 200 as *ready to answer*); a second process (two ports and two tokens for one window).

**Opens:** the rest of ADR-062 (the shell's own screen and log, fault kinds, safe start, Repair),
and a run of the installed build.
