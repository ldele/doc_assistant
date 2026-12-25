// Wire types for the add-documents review (AD2). Mirrors apps/api/models/sources.py.

/** Why a candidate file is or is not going to be added. */
export type AddVerdict = 'add' | 'unsupported' | 'duplicate' | 'unreadable'

export interface FileVerdict {
  path: string
  name: string
  verdict: AddVerdict
  size: number | null
  sha256: string | null
  /** For `unsupported`, `get_format_status`'s own sentence — render it verbatim. */
  advisory: string | null
  /**
   * For `duplicate`, the `registry.source_key` of the registered file it matches —
   * `"<root_id>:<rel_path>"` since AD3b, so it carries a raw uuid for a referenced root. It is an
   * identifier, not a label: show the file's name, not the key.
   */
  duplicate_of: string | null
  selected_by_default: boolean
}

/**
 * What an add accepts — `GET /api/documents/accepts`, mirroring `AcceptsPayload`. The limits are
 * the values the backend enforces (env-configurable), so the uploader states them, never restates.
 */
export interface Accepts {
  /** Served in display order, dot-prefixed: `.pdf`, `.epub`, … */
  extensions: string[]
  /** Security S-1: a larger file is refused before it is opened. */
  max_file_bytes: number
  /** Security S-1: what an EPUB/DOCX/ODT may expand to. */
  max_archive_bytes: number
  /** Security S-2: the most files one add may name or expand to. */
  max_files_per_add: number
}

export interface InspectResponse {
  /** Already sorted server-side: every non-`add` verdict precedes every `add`. */
  files: FileVerdict[]
  /** Per-verdict counts plus `total`. */
  counts: Record<string, number>
}

/**
 * What reading an outside catalogue (Zotero today) found — ROADMAP 17, ADR-049.
 *
 * Deliberately stops at *paths*: the review sheet, the duplicate rule and the copy-or-reference
 * choice are the ones the app already has, and an import is just another way of reaching them.
 */
export interface CatalogueScan {
  /** Human name of the catalogue, for the sentence the dialog writes. */
  label: string
  /** The folder the files live under — shown so the user can confirm it is the right library. */
  root: string
  /** Absolute paths, ready to stage. */
  paths: string[]
  found: number
  /**
   * Reason -> count for everything the catalogue held that was not staged. Shown, not summed: a
   * bare "37 found" out of a 500-item library reads as a broken import.
   */
  skipped: Record<string, number>
  /** How many of `paths` the catalogue could describe — the reason to import rather than browse. */
  with_metadata: number
  /** The folders the files live under, handed back with the add. */
  roots: string[]
  /** Files the catalogue links from a folder it does not record, and how many of them are in the
   *  folder that was given for them. */
  linked: number
  linked_found: number
}
