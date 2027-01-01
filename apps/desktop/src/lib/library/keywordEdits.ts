// A person's keywords beside the app's (ADR-078): what is offered while typing one, and which of
// the filter's units are theirs. Pure, so it is tested under node:test. The rules on what is kept are the server's
// (`doc_assistant.library.keyword_edits`).

import type { LibraryDocument } from '../core/types/library.ts'

/** What makes two spellings the same word: capitals and extra spaces do not count. */
export function wordKey(word: string): string {
  return word.trim().replace(/\s+/g, ' ').toLowerCase()
}

export interface KnownWord {
  word: string
  key: string
  /** The papers that have it. */
  papers: number
  /** A person wrote it, on at least one of them. */
  own: boolean
}

/** Every keyword of these papers, once. Read when an editor opens, not at each letter. */
export function knownWords(documents: LibraryDocument[]): KnownWord[] {
  const known = new Map<string, KnownWord>()
  for (const d of documents) {
    const own = d.own_keywords.length
    d.keywords.forEach((word, i) => {
      const key = wordKey(word)
      const at = known.get(key)
      if (at === undefined) known.set(key, { word, key, papers: 1, own: i < own })
      else {
        at.papers++
        if (i < own) at.own = true
      }
    })
  }
  return [...known.values()]
}

/** How many words are offered at once. Structural: they fit under the box without scrolling. */
const OFFERED = 6

/** The words to offer for what is typed: the person's own first, then those that start with it, then
 *  the ones on most papers. `except`: words not to offer, by their key. */
export function suggestWords(
  known: KnownWord[],
  typed: string,
  except: ReadonlySet<string> = new Set(),
  limit: number = OFFERED,
): KnownWord[] {
  const q = wordKey(typed)
  if (q === '') return []
  const rank = (w: KnownWord) => (w.key === q ? 0 : 4) + (w.own ? 0 : 2) + (w.key.startsWith(q) ? 0 : 1)
  // The best few are kept while reading: one letter can match every word of a large library, and
  // sorting them all took 0.4 s at 10,000 papers.
  const best: { w: KnownWord; r: number }[] = []
  const before = (x: { w: KnownWord; r: number }, y: { w: KnownWord; r: number }) =>
    x.r - y.r || y.w.papers - x.w.papers || (x.w.key < y.w.key ? -1 : 1)
  for (const w of known) {
    if (!w.key.includes(q) || except.has(w.key)) continue
    const one = { w, r: rank(w) }
    if (best.length === limit && before(one, best[limit - 1]) > 0) continue
    best.push(one)
    best.sort(before)
    if (best.length > limit) best.pop()
  }
  return best.map((x) => x.w)
}

/** The filter's units that a person's words are in: the word, or the concept it is a form of. */
export function ownUnits(documents: LibraryDocument[], canonicalOf: Map<string, string>): Set<string> {
  const units = new Set<string>()
  for (const d of documents) for (const k of d.own_keywords) units.add(canonicalOf.get(k.toLowerCase()) ?? k)
  return units
}
