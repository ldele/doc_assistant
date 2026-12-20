<!-- status: active · updated: 2026-12-20 · class: append-only -->

# ADR-074 — The known issues are public

- **Status:** accepted (owner, 2026-12-20, all five points as recommended)
- **Date:** 2026-12-20
- **Deciders:** owner + Claude Code
- **Amends:** [ADR-029](ADR-029-local-only-working-state.md), for one file: `docs/KNOWN_ISSUES.md`
  returns to the repository. Everything else it made local stays local.
- **Answers for this file:** point 4 of
  [ADR-073](ADR-073-ignored-files-live-in-ignored-folders.md), which proposed moving it under
  `.claude/`. The other files of that point are still open.
- **In one sentence:** the code, the tests and the documents point to known issues by number, and
  most of those numbers lead nowhere in a clone, so the file is published, written for a reader who
  has only the repository.

**Decided** (each as recommended):

1. **Publish the file.** *Recommended:* yes, at the same path, `docs/KNOWN_ISSUES.md`, so every
   existing reference and every local check keeps working.
2. **What stays out.** *Recommended:* the size, document names and subjects of a private library;
   personal paths, account and machine names. A measurement of the app may be quoted when a file in
   `tests/eval/baselines/` already publishes it. The stricter choice, no measurement from a private
   library at all, would remove the figures that KI-33, KI-36, KI-59, KI-65 and KI-104 rest on,
   though each stays public in its baseline.
3. **An unfixed security hole.** *Recommended:* its entry stays in the private file until the fix is
   released. Today there is none: none of the open entries describes one.
4. **The check.** *Recommended:* a test that fails when a tracked file names a `KI-nn` that has no
   entry in the public file or its archives, and when the public file holds a personal path. It
   cannot recognise a document name in a sentence, so a new entry is still read before its commit.
5. **The closed entries still in full.** *Recommended:* move the eight whose fix is committed
   (KI-57, 65, 91, 92, 93, 105, 106, 112) to archive 002, as a separate change.

## Worked example: one comment, one near miss

`src/doc_assistant/library/add.py:101` explains why an added scan may or may not be read: *"PyMuPDF4LLM
OCRs a page with no text layer when a `tesseract` binary is on `PATH` (KI-47)"*. KI-47 is open. In a
clone, nothing says what KI-47 is, why it is not fixed, or what to do meanwhile. That holds for 61 of
the 111 issues the repository names: 372 tracked files name at least one, and only 50 of the 111 have
a full account in the tracked archives.

Privacy today comes late. An entry is written for private eyes, then moves to a public archive when it
closes. On 2026-12-19 KI-110 was about to be archived with a detail of a private library in it; a
read before staging caught it. An entry written for the public from the start has no such step.

Cleaning the file showed the limit of a check. A search for paths, counts and file names passed while
two papers were still named in a sentence. Reading found them.

## Context

ADR-029 made the file local because its contents were "working state addressed to whoever is building
this", and accepted that links to it would dangle. Two things differ for this file. Readers are sent
to it: no other local file is named by so much of the code. And its closed half was never private:
both archives are tracked. ADR-029 also named the loss of an off-machine copy as its largest cost;
publishing ends that for this file.

## Options

1. **Keep it local.** Nothing to do; 61 numbers lead nowhere, and each closing issue risks a leak.
2. **Publish a cleaned file (recommended).** Every number resolves. Costs: the open faults are in
   plain view, and each new entry needs a reader's eye for private detail.
3. **Move the issues to GitHub.** Public reports belong there already. But the numbers in the code
   are `KI-nn`, a session reads the file offline, and 116 entries would need moving.
4. **Publish a short generated list, keep the full file local.** Two versions to keep in step, and a
   reader still cannot see the workaround.

## Decision

Option 2, with points 1 to 5 as recommended. Points 1 to 4 land in the change that adds this ADR;
point 5 is a separate change.

## What changes

- `docs/KNOWN_ISSUES.md` is replaced by the cleaned file and leaves `.gitignore`.
- The original text of every changed section goes to `.claude/KNOWN_ISSUES-private.md`, which holds
  private evidence from then on, under the same numbers.
- `AGENTS.md`, `docs/local-only.md` and the comment in `.gitignore` stop calling the file local-only;
  the row in `docs/local-only.md` names the private evidence file instead.
- `docs/setup.md` links to the file rather than to its old place in `.claude/`.
- This ADR moves to `docs/decisions/` and gets its row in `docs/decisions.md`.
- The check of point 4 joins `tests/unit/repo/`, and the 1,800-line cap starts to run in CI.

## Consequences

- A reader can follow any `KI-nn` to what is wrong, what to do meanwhile and what must not be undone.
- The project's open faults are public. Some concern trust in its own signals (KI-33: a stance judged
  without the document). Saying so is the product's own rule: degrade honestly.
- Git keeps what is published. A private detail that slips in cannot be fully taken back, which is
  why point 2 errs on the side of leaving out.
- **Not changed:** older tracked files (DEVLOG archives, `CHANGELOG.md`, some baselines) already give
  a private library's size and name some of its documents. This ADR adds no more and does not clean
  those.

**What would reverse this:** entries becoming vague because their authors hold back. Then the full
text goes back to the private file and option 4 applies.

## As built, 2026-12-20

Points 1 to 4 landed in `cb08629`. Point 5 followed the same day: the eight entries are in archive 002,
word for word, and each row names what is left where something is.
