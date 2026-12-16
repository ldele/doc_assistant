<!-- status: active · updated: 2026-12-16 · class: living · tags: features -->

# Features — index by roadmap area

One file per user-visible capability (template: `FEATURE-000-template.md`). Grouped by the
roadmap's feature areas (`docs/ROADMAP.md` § Features); a file's `tags:` carries its area.
`docs_check` rule 24b holds this list complete (`[features] linked_from`).

## F3 Chat

- [FEATURE-004 — Ask the library and get cited answers](FEATURE-004-ask-and-get-cited-answers.md) · shipped
- [FEATURE-006 — Choose how a chat answers and where it looks](FEATURE-006-set-a-chats-mode-and-folders.md) · shipped
- [FEATURE-007 — Find, reopen and export past chats](FEATURE-007-find-and-manage-past-chats.md) · shipped
- [FEATURE-008 — Compare an answer under other retrieval settings](FEATURE-008-compare-answers-under-other-settings.md) · shipped
- [FEATURE-009 — Ask about the library itself](FEATURE-009-ask-about-the-library-itself.md) · shipped

## F7 Trust

- [FEATURE-005 — See how an answer was made, and judge its claims](FEATURE-005-check-how-an-answer-was-made.md) · shipped
- [FEATURE-014 — Mark text in a document that is addressed to an AI](FEATURE-014-flag-text-aimed-at-an-ai.md) · shipped

## F1 Ingestion

- [FEATURE-003 — Import a Zotero library](FEATURE-003-import-a-zotero-library.md) · shipped
- [FEATURE-010 — Add documents to the library](FEATURE-010-add-documents.md) · shipped
- [FEATURE-011 — Follow an indexing run and read what it found](FEATURE-011-follow-and-stop-indexing.md) · shipped
- [FEATURE-012 — Re-run one part of a document's reading](FEATURE-012-re-run-one-part-of-a-document.md) · shipped
- [FEATURE-013 — Close letter-spaced words, and keep the ones meant to be spaced](FEATURE-013-fix-letter-spaced-words.md) · shipped

## F2 Library

- [FEATURE-002 — Open a cited passage in its document](FEATURE-002-open-a-cited-source.md) · shipped
- [FEATURE-015 — Browse, sort into folders, correct and delete documents](FEATURE-015-sort-correct-and-delete-documents.md) · shipped
- [FEATURE-016 — See what the library holds and what is missing](FEATURE-016-see-what-the-library-lacks.md) · shipped
- [FEATURE-017 — Read a document's page: connections, figures, references](FEATURE-017-read-a-documents-page.md) · shipped

## F5 Knowledge

- [FEATURE-018 — See the concepts the library covers, and its gaps](FEATURE-018-map-concepts-and-find-gaps.md) · shipped
- [FEATURE-019 — Choose a concept's definition from the library's own sentences](FEATURE-019-choose-a-concept-definition.md) · shipped
- [FEATURE-020 — Filter by keyword and group keywords into families](FEATURE-020-filter-and-group-keywords.md) · shipped
- [FEATURE-021 — Place concepts and documents in fields of research](FEATURE-021-place-concepts-in-fields.md) · shipped

## F9 Search

- [FEATURE-022 — Search chats and documents from anywhere](FEATURE-022-search-chats-and-documents.md) · shipped

## F10 Platform

- [FEATURE-001 — Choose the model that writes the answers](FEATURE-001-choose-the-answering-model.md) · shipped
- [FEATURE-023 — Let another AI program read the library](FEATURE-023-let-ai-programs-read-the-library.md) · shipped
- [FEATURE-024 — Hear that a new version exists](FEATURE-024-hear-of-new-versions.md) · shipped
- [FEATURE-025 — Open another library, and repair one that will not open](FEATURE-025-open-or-repair-a-library.md) · shipped
- [FEATURE-026 — Read the library's size and rebuild its keyword index](FEATURE-026-see-library-size-and-reindex.md) · shipped

## Naming

`FEATURE-NNN-<verb>-<object>[-<qualifier>]`, the title saying the same in a sentence: the verb is
what the user does (ask, add, open, choose, re-run, filter, place), the object a `GLOSSARY.md`
noun, about six words at most, no internal words (*engine*, *runs*, *records*). Numbers are IDs:
a rename keeps the number.

## Choosing what gets a file

1. List the doors: every row of the screens table in `docs/architecture.md`, and every API route group.
2. Group the doors by the user goal they serve; one goal is one feature, when *What it does* fits
   in two sentences around one verb.
3. Size: 3 to 8 Surface rows. More, split it; fewer, fold it into a neighbour.
4. Coverage: every module a user-facing concept of the concept map owns is reached by a feature;
   a module left over is internal (say so) or a missing feature.
5. Record what is left out, and why, below.

## Left out

- Reached only by a `scripts/` runner: the wiki, BibTeX export, the demo corpus, the gap and
  `is_a` proposers.
- No person uses it in the app: the eval harness, the CLI (a renderer), `query_router` (internal).
- Folded into a neighbour: OCR (ADR-039, proposed) into FEATURE-011.
