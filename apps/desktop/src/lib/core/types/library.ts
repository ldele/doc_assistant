// TypeScript mirror of the desktop-API payloads (apps/api/models/library.py).
// Keep in sync with the pydantic models — this is the wire contract; a change to the
// model and a change here belong in the same commit (apps/desktop/CLAUDE.md).
//
// Library browser — documents and their chunk drill-in.
// Mirrors apps/api/models/library.py.

// Library browser (feature-library-browser.md, L1 — read-only). GET /api/library/documents lists
// ingested docs; GET /api/library/documents/{id} returns its chunks as parent blocks. Mirrors
// apps/api/models/library.py::Library*Payload. NULL metadata (title/authors/year, health) stays null.
/** What a document is (ADR-079, `library/kinds.py`), in the order the editor lists them. */
export type DocKind = 'paper' | 'book' | 'thesis' | 'report' | 'other'
export interface LibraryDocument {
  id: string
  filename: string
  title: string | null // effective: user override ?? auto-extracted (ADR-013)
  authors: string | null // effective
  year: number | null // effective
  doi: string | null // as read from the document
  kind: DocKind | null // effective: the user's, else Zotero's; null = nobody said
  customized: boolean // a user metadata override is in force
  /** Which of the four the user wrote; a re-run never replaces them. */
  edited_fields: ('title' | 'authors' | 'year' | 'kind')[]
  format: string
  health: string | null
  chunk_count: number | null
  page_count: number | null
  folders: string[] // display names
  folder_ids: string[] // the key — a root folder name is not unique (ADR-025 F1, spec D2)
  own_keywords: string[] // the words the user put on it (ADR-078); they open `keywords` too
  keywords: string[]
  added_at: string | null // ISO 8601
  // No file path: the delete dialog asks `/source` for the file a delete would bin (ADR-046 §2).
}
export interface LibraryChild {
  child_index: number
  text: string
  retrievable: boolean
}
export interface LibraryParent {
  parent_index: number
  parent_text: string
  children: LibraryChild[]
}
export interface LibraryDocumentChunks {
  id: string
  filename: string
  format: string
  title: string | null
  authors: string | null
  year: number | null
  chunk_count: number | null
  health: string | null
  parents: LibraryParent[]
  child_count: number
}

/** One figure in the per-document figure panel (Library L1b).
 *
 * `retrievable` is the field that matters: a figure enters retrieval only once it has a
 * description, so a panel that showed every row identically would display images the
 * assistant cannot actually see. `not_retrievable_reason` says why, already phrased for a
 * reader (the backend translates the audit enum). */
export interface LibraryFigure {
  id: string
  page: number
  kind: string | null
  caption: string | null
  description: string | null
  extraction_method: string | null
  has_image: boolean
  retrievable: boolean
  not_retrievable_reason: string | null
}

/** A document's figures, addressed separately from its text chunks. */
export interface LibraryDocumentFigures {
  id: string
  filename: string
  title: string | null
  figures: LibraryFigure[]
  total: number
  retrievable_count: number
  captioned_count: number
  missing_image_count: number
}

// --- per-part re-ingest (ADR-048, ROADMAP 20/21) --------------------------------------------- //
// Mirrors apps/api/models/library.py::Reingest*Payload.

/** One re-runnable part. `cost` is served, never hardcoded here: it is what makes the control
 *  honest, and a copy in the client would drift from `docs/performance.md` in silence. */
export interface ReingestPart {
  id: string
  label: string
  blurb: string
  cost: string
  // True only for `text`. Re-extraction changes `doc_hash` (ADR-042), which is why that one part
  // is confirmed and the cheap three are not.
  moves_identity: boolean
}

/** What the control offers — and, in `corpus_wide`, the passes it deliberately does not, so their
 *  absence reads as a decision rather than a missing button. */
export interface ReingestOptions {
  parts: ReingestPart[]
  corpus_wide: string[]
}

/** What one part of a re-run did. A `skipped` always carries its reason in `detail`. */
export interface ReingestOutcome {
  part: string
  /** The part's name, as the *Re-run…* dialog gives it. */
  label: string
  status: string
  detail: string
}

/** Where one document's re-run stands, and what its last one did.
 *  Mirrors apps/api/models/library.py::DocumentRerunPayload. */
export interface DocumentRerun {
  document_id: string
  /** Its place in the engine's one list; null when the list has nothing left to say about it. */
  live: {
    state: 'waiting' | 'running' | 'not_started' | 'failed'
    /** How many items run first, while it waits. */
    ahead: number
    /** Why the re-run itself stopped, for `failed`. */
    detail: string | null
  } | null
  /** Kept with the document. `finished_at` is null while it works, or when the app closed first. */
  report: {
    started_at: string
    finished_at: string | null
    parts: string[]
    outcomes: ReingestOutcome[]
  } | null
}

/** Where a cited chunk sits in its source (ROADMAP 19).
 *  Mirrors apps/api/models/library.py::ChunkContextPayload.
 *
 *  `page` is now populated for text parents too (ADR-050 D2): the parent-child path — which is
 *  what a chat citation comes from — still records no page, but the cache's page markers plus the
 *  recorded offset give one at read time. It stays nullable, because a cache without markers has
 *  no page to give, and the character position is the thing that is always there. */
export interface ChunkContext {
  document_id: string
  filename: string
  text: string
  before: string
  after: string
  char_start: number
  char_end: number
  doc_chars: number
  page: number | null
  at_document_start: boolean
  at_document_end: boolean
}

/** Whether a document can be shown in the source pane, and at what size (ROADMAP 18).
 *  Mirrors apps/api/models/library.py::SourceViewPayload.
 *
 *  `available: false` is NOT an error state — the app knows this document, it just cannot reach
 *  its bytes right now, and `reason` names the path so the pane can say which (ADR-050 D4).
 *  `pageable: false` is a property of the format: a document with no pages is shown as its
 *  extracted text (D3), not as a failure. */
export interface SourceDocumentView {
  document_id: string
  filename: string
  format: string
  page_count: number | null
  available: boolean
  pageable: boolean
  path: string | null
  reason: string | null
}

/** One line of the PDF's own contents. Mirrors apps/api/models/library.py::ContentsLinePayload. */
export interface ContentsLine {
  title: string
  level: number
  page: number
}

/** The documents whose file cannot be opened now, by id (ROADMAP 35).
 *  Mirrors apps/api/models/library.py::MissingFilesPayload. */
export interface MissingFiles {
  missing: Record<string, 'file' | 'drive' | 'outside'>
  /** How many documents were looked at. */
  checked: number
}

/** Where a cited chunk is (ADR-050 D2).
 *  Mirrors apps/api/models/library.py::ChunkLocationPayload.
 *
 *  `page` is nullable and `document_id` is not: a chunk always belongs to a document, and
 *  cannot always be placed on a page. */
export interface ChunkLocation {
  document_id: string
  page: number | null
}

/** One document ranked by meaning, and the opening of its closest passage.
 *  Mirrors apps/api/models/library.py::CloseDocumentPayload. */
export interface CloseDocument {
  document_id: string
  passage: string
}

/** A passage's place on one page (ROADMAP 24). Mirrors apps/api/models/library.py::PageMarkPayload.
 *  `areas` are `[x0, y0, x1, y1]` as shares of the page, 0 to 1, so they fit its picture at any
 *  size; `top` is how far down the page the passage starts. */
export interface PageMark {
  page: number
  state: 'marked' | 'part' | 'not_found'
  areas: [number, number, number, number][]
  column: 'left' | 'right' | null
  top: number | null
}

/** Every page a cited passage is printed on, in order. Mirrors
 *  apps/api/models/library.py::PassagePlacePayload. No pages: its place cannot be said. */
export interface PassagePlace {
  document_id: string
  pages: PageMark[]
}
