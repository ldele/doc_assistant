<!-- status: active · updated: 2026-12-31 (a document's kind); 2026-12-30 (folders unfold in the sidebar); 2026-12-29 (*Metadata to check*); 2026-12-24 (the missing-file mark); 2026-12-20 (module paths, ADR-067); 2026-12-16 · class: living · tags: f2-library · template: 2.0.0 -->

# FEATURE-015 — Browse, sort into folders, correct and delete documents

- **State:** shipped
- **Since:** 2026-07 (browser, metadata edits, delete), 2026-08 (folders)

## What it does

The Library tab shows every document as a grid or a list, filtered by folder or keyword. The user
puts documents into folders (one document can sit in several), corrects a title, authors or year
by hand, opens the file in File Explorer, and deletes a document from the library, its file too
if they choose.

## Surface

| Behaviour | State | Verified by |
|-----------|-------|-------------|
| Folders are created, renamed and deleted; deleting a folder never deletes its documents | shipped | `tests/integration/library/test_library_folders.py::test_routes_create_list_rename_delete`, `::test_deleting_a_folder_never_deletes_documents` |
| A document can live in two folders | shipped | `tests/integration/library/test_library_folders.py::test_a_document_can_live_in_two_folders` |
| A folder in the sidebar unfolds to its documents: by its arrow, or when a paper is first opened from it; it stays as it is until its arrow is pressed. A search unfolds none | building | `apps/desktop/src/lib/library/folderTree.test.ts` |
| An unfolded folder lists every document in the Library's order, and none moves when one is opened | building | by hand, and on a made-up 10,000 documents (DEVLOG 2026-12-30 (4)); `apps/desktop/src/lib/library/virtual.test.ts` for the rows drawn |
| A document can be set as a paper, a book, a thesis, a report or other; what the person set wins over Zotero's type, and a re-run keeps it | building | `tests/integration/library/test_document_kind.py`, `tests/integration/ingest/test_reingest_parts.py::test_no_re_run_replaces_what_the_user_wrote` |
| With no kind, an EPUB or a document of more than 100 pages has the book's sign; the page says why, and never calls it a book | building | `apps/desktop/src/lib/library/library.test.ts` |
| A row of the list layout is one height whatever is stored as the authors | building | `apps/desktop/src/ui-rules.test.ts` |
| A hand edit is stored only where it differs, and a blank field reverts | shipped | `tests/integration/library/test_document_meta.py::test_set_meta_stores_override_only_when_it_differs`, `::test_blank_string_reverts_a_field` |
| *Metadata to check* lists the papers whose title, authors or year is missing or does not read right; a value the person wrote is never on it | building | `tests/unit/library/test_needs_a_look.py::test_metadata_to_check_is_missing_or_does_not_read_right`, `::test_what_the_person_wrote_is_never_questioned` |
| *It's fine* on a field lasts until its value changes | building | `::test_fine_on_a_field_lasts_until_its_value_changes` |
| Stored authors that are no names are told from names | **uncertain** | `tests/unit/library/test_metadata_doubts.py`; it misses some, such as a company's name alone |
| Delete removes the library's copy only by default; deleting the file sends it to the Recycle Bin first | shipped | `tests/integration/library/test_document_delete.py::test_delete_defaults_to_library_only_and_leaves_the_file`, `::test_delete_aborts_when_trash_fails` |
| A deleted document leaves the keyword index at once | shipped | `tests/integration/library/test_document_delete.py::test_delete_tells_the_running_keyword_index` |
| *Show in File Explorer* runs Explorer by its full path, with no shell | shipped | `tests/unit/library/test_reveal_in_file_manager.py::test_reveal_runs_that_path_and_no_shell` |
| A document whose file is gone, or on a drive that is not connected, says so on its tile, in the list and on its page | shipped | `tests/unit/library/test_missing_files.py::test_each_reason_and_the_same_answer_as_the_document_page`, `apps/desktop/src/lib/library/missing.test.ts` |
| The grid, list and select bar | shipped | `apps/desktop/src/lib/library/library.test.ts`, `apps/desktop/src/lib/library/deletetarget.test.ts` |
| The title picker prefers the paper's title to a journal name | **uncertain** | — KI-54 open; two stored titles wait for *Edit metadata* |

## Links

- **Decided by:** [ADR-013](../decisions/ADR-013-document-metadata-editing.md) — a hand edit is a sidecar that survives re-reading; [ADR-079](../decisions/ADR-079-a-person-says-what-a-document-is.md) — a person says what a document is; [ADR-014](../decisions/ADR-014-document-safe-delete.md) — delete is trash first; [ADR-025](../decisions/ADR-025-corpus-folders-retrieval-scope.md) — folders; [ADR-046](../decisions/ADR-046-added-documents-copy-or-reference.md) — what delete does to a referenced file
- **Built to:** [feature-library-browser](../specs/feature-library-browser.md); [feature-library-redesign](../specs/feature-library-redesign.md); [feature-corpus-folders](../specs/feature-corpus-folders.md)
- **Roadmap:** row 105 (Library UX pass)
- **Known issues:** KI-54 — journal name as title; KI-89 — body text stored as authors; KI-46 — a zero-chunk duplicate row
