// Similar papers (ADR-080): whose list the sidebar shows, and its words. The state is
// `similar.svelte.ts`, the block `shell/SimilarPapers.svelte`. The list stays where it is while a
// person goes through it: a paper pressed in it opens and is marked, and the list is still the one
// of the paper it was made for. Opening a paper any other way lists that paper's own.

import type { LibraryDocument, SimilarPaper, SimilarPapers } from '../core/types'

export interface Whose {
  /** The paper the list is for. */
  readonly of: string | null
  /** The papers opened from this list. */
  readonly pressed: readonly string[]
}

export const NOBODY: Whose = { of: null, pressed: [] }

/** A paper of the list was pressed: the list stays. */
export function pressedInList(w: Whose, id: string): Whose {
  return w.pressed.includes(id) ? w : { ...w, pressed: [...w.pressed, id] }
}

/** A paper was opened from somewhere else, or asked for by name: its own list. */
export function openedElsewhere(w: Whose, id: string): Whose {
  return { of: id, pressed: w.of === id ? w.pressed : [] }
}

/** This paper is open now, and nothing said how (Back, Forward): a paper opened from the list
 *  keeps it, any other gets its own. */
export function nowOpen(w: Whose, id: string): Whose {
  return w.of === id || (w.of !== null && w.pressed.includes(id)) ? w : openedElsewhere(w, id)
}

export interface SimilarRow {
  doc: LibraryDocument
  paper: SimilarPaper
}

/** The rows to draw. A paper the library no longer lists is left out. */
export function rowsOf(papers: readonly SimilarPaper[], documents: readonly LibraryDocument[]): SimilarRow[] {
  const wanted = new Set(papers.map((p) => p.document_id))
  const byId = new Map(documents.filter((d) => wanted.has(d.id)).map((d) => [d.id, d]))
  return papers.flatMap((paper) => {
    const doc = byId.get(paper.document_id)
    return doc ? [{ doc, paper }] : []
  })
}

/** Who cites whom, for the hover text; `of` is the title of the paper the list is for. */
export function citedWords(p: SimilarPaper, of: string): string {
  if (p.cites_it && p.cited_by_it) return `It and “${of}” cite each other.`
  if (p.cites_it) return `It cites “${of}”.`
  return p.cited_by_it ? `“${of}” cites it.` : ''
}

/** Why there is no list, or null when there is one. */
export function noListWords(list: SimilarPapers): string | null {
  switch (list.state) {
    case 'working':
      return 'Comparing your documents. This is done once for the whole library.'
    case 'no_text':
      return 'This document has no text to compare.'
    case 'alone':
      return 'Nothing to compare it with yet.'
    case 'ready':
      return null
  }
}
