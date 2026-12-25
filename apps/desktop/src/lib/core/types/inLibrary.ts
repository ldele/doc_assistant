// The search window's *In your library?*. Mirrors apps/api/models/in_library.py.

export interface NearPassage {
  /** What opens the passage in its document; null when it cannot be placed. */
  chunk_key: string | null
  page: number | null
  excerpt: string
}
export interface NearestDocument {
  document_id: string | null
  title: string
  passages: NearPassage[]
}
export interface InLibrary {
  /** `little`: no telling from the passages found. `empty`: the library holds no documents yet. */
  outcome: 'found' | 'little' | 'not_found' | 'empty'
  /** The words typed that no document holds, when they counted. */
  missing_words: string[]
  documents: NearestDocument[]
}
