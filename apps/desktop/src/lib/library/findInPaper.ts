// The sidebar's search with a paper open (ROADMAP 127, docs/wireframes/library-search.md): which
// lines show, the order the arrow keys take, and what is said when there is nothing. Pure, tested
// under node:test.

import type { DocumentFind, FoundLine } from '../core/types/findInDocument.ts'
import type { LibraryDocument } from '../core/types/library.ts'

/** Lines of this paper shown before *more*, so the other papers stay in view under them. */
export const LINES_SHOWN = 5
/** Other papers named; the rest are opened as the Library's own list. */
export const PAPERS_SHOWN = 8
/** The server's own bound on what is typed. */
export const MAX_WORDS = 200

export type FindRow =
  | { kind: 'line'; key: string; index: number; line: FoundLine }
  | { kind: 'paper'; key: string; doc: LibraryDocument }

/** The papers with the words in their title before the ones that have them elsewhere. */
export function titlesFirst(papers: LibraryDocument[], words: string): LibraryDocument[] {
  const has = (d: LibraryDocument): boolean => cutAt(d.title ?? d.filename, words) !== null
  return [...papers.filter(has), ...papers.filter((d) => !has(d))]
}

/** The lines and papers on show, in the order the arrow keys take them. */
export function findRows(find: DocumentFind | null, all: boolean, papers: LibraryDocument[]): FindRow[] {
  const lines = find?.lines ?? []
  return [
    ...(all ? lines : lines.slice(0, LINES_SHOWN)).map(
      (line, index): FindRow => ({ kind: 'line', key: `line ${index}`, index, line }),
    ),
    ...papers.slice(0, PAPERS_SHOWN).map((doc): FindRow => ({ kind: 'paper', key: `paper ${doc.id}`, doc })),
  ]
}

/** The row an arrow key goes to, stopping at both ends; the first one when none is chosen. */
export function stepRow(rows: FindRow[], chosen: string | null, by: 1 | -1): FindRow | null {
  if (rows.length === 0) return null
  const at = rows.findIndex((r) => r.key === chosen)
  if (at < 0) return rows[0]
  return rows[Math.min(rows.length - 1, Math.max(0, at + by))]
}

/** What stands beside *In this paper*: "14 pages", or "9 places" where no page can be shown. */
export function foundCount(find: DocumentFind | null): string {
  if (find === null || find.state !== 'found') return ''
  const n = find.pages ? find.lines.length : find.total
  const word = find.pages ? (n === 1 ? 'page' : 'pages') : n === 1 ? 'place' : 'places'
  return `${n.toLocaleString('en-US')} ${word}`
}

/** Characters kept before the match, so that it stands on the line's first row or two in a narrow
 *  sidebar and is never what the cut takes. */
const LEAD = 32

/** The end of the text before a match, from the start of a word. */
export function leadOf(before: string): string {
  if (before.length <= LEAD) return before
  const end = before.slice(-LEAD)
  return `…${end.slice(end.indexOf(' ') + 1)}`
}

/** What is said in place of the lines, or null when there are some. */
export function nothingFound(find: DocumentFind | null): string | null {
  if (find === null || find.state === 'found') return null
  if (find.state === 'too_short') return 'Type one more letter.'
  if (find.state === 'no_text') return 'The text of this paper is not on this computer. Re-run… reads it again.'
  return 'Not in this paper.'
}

/** Pages that gave no text could hold the words: "not found" alone would say more than is known. */
export function unreadPages(find: DocumentFind | null): string | null {
  const n = find?.pages_without_text ?? 0
  if (find === null || n === 0 || find.state === 'too_short' || find.state === 'no_text') return null
  const pages = n === 1 ? '1 page' : `${n.toLocaleString('en-US')} pages`
  const could = find.total > 0 ? 'there may be more' : `it could still be on ${n === 1 ? 'it' : 'them'}`
  return `${pages} gave no text, so ${could}.`
}

/** "9 more pages", or null when all are on show. A document's lines past the server's own bound
 *  are counted in, and `rest` is false when showing all still leaves some out. */
export function moreLines(find: DocumentFind | null, all: boolean): string | null {
  if (find === null || find.lines.length <= LINES_SHOWN) return null
  if (all) return 'Show fewer'
  const n = (find.pages ? find.lines.length : find.total) - LINES_SHOWN
  const word = find.pages ? (n === 1 ? 'page' : 'pages') : n === 1 ? 'place' : 'places'
  return `${n.toLocaleString('en-US')} more ${word}`
}

/** Said under the page the words were looked for on; null while its marks are on their way. */
export function onPageSentence(words: string, state: 'marked' | 'part' | 'not_found', listed: boolean): string {
  if (state !== 'not_found') return `“${words}” is marked on this page.`
  return listed
    ? `“${words}” is on this page, but its place on it could not be found.`
    : `“${words}” is not on this page.`
}

/** A name cut at the first place the words are in it, for the highlight; null when they are not. */
export function cutAt(text: string, words: string): [string, string, string] | null {
  const at = words === '' ? -1 : text.toLowerCase().indexOf(words.toLowerCase())
  return at < 0 ? null : [text.slice(0, at), text.slice(at, at + words.length), text.slice(at + words.length)]
}
