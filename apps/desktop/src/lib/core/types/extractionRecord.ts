// TypeScript mirror of the desktop-API payloads (apps/api/models/extraction_record.py).
// Keep in sync with the pydantic models — this is the wire contract; a change to the
// model and a change here belong in the same commit (apps/desktop/CLAUDE.md).
//
// What indexing found in a document (0.9.0, docs/specs/ingestion-record.md):
// GET /api/library/documents/{id}/extraction-record.

/** `not_run`: no recorded run looked for it (a document indexed before 0.9.0). */
export type PassState = 'found' | 'partial' | 'none_found' | 'skipped' | 'error' | 'not_run'

export interface RecordStates {
  references: PassState
  figures: PassState
  tables: PassState
}

/** One warning, read from the record by the backend; `id` is stable, `text` is shown. */
export interface RecordWarning {
  id: string
  text: string
}

/** What the reading changed in the passages (ADR-068). `recorded` is false for a record
 *  written before it (record version 1) and for a document that is not a PDF. */
export interface ReadingSection {
  recorded: boolean
  hyphens_kept: number
  /** Of those, hyphens kept because both halves are words in the document (ADR-068 amendment). */
  hyphens_from_words: number
  pages_read_again: number[]
  figure_texts: number
  /** Distinct running lines left out; `running_line_removals` counts them page by page. */
  running_lines: number
  running_line_removals: number
  examples: { hyphens_kept: string[]; running_lines: string[] }
  error: string | null
}

export interface TextSection {
  pages: number
  chars: number
  empty_pages: number[]
  reading: ReadingSection
}

export interface MetadataSection {
  title: boolean
  authors: boolean
  year: boolean
  doi: boolean
}

/** Counts are null for a section the record never filled; `reason` then says why. */
export interface ReferencesSection {
  heading: boolean | null
  entries: number | null
  without_year: number | null
  matched: number | null
  /** From the place a person marked, or that place no longer fits (version 9, ADR-077). */
  mark: 'read' | 'lost' | null
  /** Most entries open with their number (record version 4). */
  numbered: boolean | null
  /** The highest reference number the body cites in brackets, when they read as citations. */
  cited_up_to: number | null
  /** The newest years among the entries, at most two (record version 5). */
  newest_years: number[]
  /** The rows the run replaced; more than `entries` warns (record version 7, KI-102). */
  replaced: number | null
  notes: string[]
  seconds: number | null
  reason: string | null
  /** Set when this run did not run the pass: the date of the record it came from. */
  carried_from: string | null
}

export interface FiguresSection {
  found: number | null
  cropped: number | null
  with_caption: number | null
  caption_only: number | null
  seconds: number | null
  reason: string | null
  carried_from: string | null
}

export interface TablesSection {
  extracted: number
  pages_naming_a_table: number[]
  pages_without_one: number[]
  /** Pages whose table was found but left out as uncertain (record version 3, ADR-071). */
  uncertain_pages: number[]
  seconds: number | null
  reason: string | null
}

export interface ExtractionRecord {
  created_at: string
  run_kind: 'index' | 'rerun'
  states: RecordStates
  /** It describes an earlier reading of the file. */
  stale: boolean
  text: TextSection
  metadata: MetadataSection
  references: ReferencesSection
  figures: FiguresSection
  tables: TablesSection
  warnings: RecordWarning[]
  /** One line for the queue's finished row: "38 references · 6 figures · 2 tables". */
  summary: string
}

/** `record` is null for a document no run has recorded. */
export interface DocumentExtractionRecord {
  document_id: string
  record: ExtractionRecord | null
}
