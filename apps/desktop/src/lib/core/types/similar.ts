// Similar papers (ADR-080). GET /api/library/documents/{id}/similar.
// Mirrors apps/api/models/similar.py; a change to one is a change to both.

export interface SimilarPaper {
  document_id: string
  /** It cites the paper the list belongs to. */
  cites_it: boolean
  /** That paper cites it. */
  cited_by_it: boolean
}
export interface SimilarPapers {
  state: 'ready' | 'working' | 'no_text' | 'alone'
  /** Closest first, at most 50; `n_close` counts them all. */
  close: SimilarPaper[]
  n_close: number
  nearest: SimilarPaper[]
}
