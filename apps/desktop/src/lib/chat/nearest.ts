// The line above an answer the library does not seem to cover, and the papers that came nearest.

import type { FoundDocument, LibraryDocument } from '../core/types'

/** How many papers the line names; the answer's own list of sources has them all. */
export const NEAREST_SHOWN = 3

/** `scoped`: only the chat's folders were searched, so nothing is said of the rest. */
export function nearestLine(scoped: boolean): string {
  return scoped ? 'The documents searched have little on this.' : 'Your library has little on this.'
}

export interface NearestRow {
  key: string
  /** The Library's document, or null when it is no longer there: a name, and no door. */
  id: string | null
  label: string
}

/** The nearest papers, best first, by the title the Library shows, else the file name. */
export function nearestRows(documents: FoundDocument[], library: LibraryDocument[]): NearestRow[] {
  const held = new Map(library.map((d) => [d.id, d]))
  return documents.slice(0, NEAREST_SHOWN).map((d) => {
    const doc = d.document_id === null ? undefined : held.get(d.document_id)
    return { key: d.document_id ?? d.filename, id: doc?.id ?? null, label: doc?.title || d.filename }
  })
}
