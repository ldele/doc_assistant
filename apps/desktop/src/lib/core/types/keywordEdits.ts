// The keywords a person puts on papers (ADR-078). Mirrors apps/api/models/keyword_edits.py.

/** One paper's words: the person's, the app's others, and the app's the person removed. */
export interface PaperKeywords {
  own: string[]
  found: string[]
  removed: string[]
}

/** `word` as it is shown from now on; `already`: papers that had it as the person's. */
export interface KeywordAdded {
  word: string
  added: number
  already: number
}
