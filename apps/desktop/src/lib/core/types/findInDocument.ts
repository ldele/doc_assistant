// Where some words are in one document (ROADMAP 127). Mirrors apps/api/models/needs_a_look.py.

export interface FoundLine {
  /** Null for a document without pages. */
  page: number | null
  /** The matches this line stands for: a page's, or one place's. */
  count: number
  before: string
  match: string
  after: string
  /** The longer text around it, given only when no page can be shown. */
  wide_before: string | null
  wide_after: string | null
}

export interface DocumentFind {
  document_id: string
  state: 'found' | 'none' | 'too_short' | 'no_text'
  /** The lines are pages that can be shown; else one line a place. */
  pages: boolean
  total: number
  lines: FoundLine[]
  pages_without_text: number
}
