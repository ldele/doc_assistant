// Global-search match layer (docs/specs/feature-app-shell-search-collapse.md, A1/A8). Pure by
// design so it is exercised by `npm test` (node:test) rather than eyeballed in the overlay — the
// GlobalSearch component is a dumb renderer, App owns the data + navigation.
//
// It is a *navigation* search (A1): conversation TITLES and document title/filename/authors/keywords
// are matched here, and what the chats say is asked of the engine (`services/chat_search.py`, put
// beside these by `insideOnly` and `searchRows` below). It does NOT answer questions and does not
// search the documents' text: that is the composer's job, and a box that looked like it and wasn't
// would mislead.
import type { ChatHit, ChatSearch, CloseDocument, ConversationSummary, LibraryDocument } from '../core/types'
import type { Asked } from './asked'

// 'recent' = the empty-query state (A4: recent chats, no docs). 'query' = an actual search, with
// per-group caps + overflow totals so the overlay can render an honest "+N more" (A3).
export interface SearchResults {
  mode: 'recent' | 'query'
  chats: ConversationSummary[]
  docs: LibraryDocument[]
  chatsTotal: number // matches before the per-group cap
  docsTotal: number
}

export interface SearchOpts {
  perGroup?: number // cap per group in the query state (A3)
  recentCount?: number // how many recent chats in the empty state (A4)
}

const DEFAULT_PER_GROUP = 8
const DEFAULT_RECENT = 6

// NaN-safe ISO → epoch, mirroring the sidebar's own `ts()` so recency ordering is identical.
function ts(iso: string): number {
  const t = new Date(iso).getTime()
  return Number.isNaN(t) ? 0 : t
}

// The document's display title, or the filename when it has none. Kept self-contained (not
// `library.docLabel`) so this module has no runtime cross-module import — node:test strips the
// type-only `./types` import but would fail to resolve an extensionless value import (the same
// reason library.ts imports only types). Title-only is also the right sort key: papers sort by
// title, not by "Title · Author".
function docTitle(d: LibraryDocument): string {
  return d.title ?? d.filename
}

function docMatches(d: LibraryDocument, q: string): boolean {
  return (
    docTitle(d).toLowerCase().includes(q) ||
    d.filename.toLowerCase().includes(q) ||
    (d.authors ?? '').toLowerCase().includes(q) ||
    d.keywords.some((k) => k.toLowerCase().includes(q))
  )
}

// The one entry point. `chats`/`docs` are the full client-side lists; ordering of the result is
// owned here (chats by recency desc, docs by label asc) so the overlay stays presentation-only.
export function searchEverything(
  query: string,
  chats: ConversationSummary[],
  docs: LibraryDocument[],
  opts: SearchOpts = {},
): SearchResults {
  const perGroup = opts.perGroup ?? DEFAULT_PER_GROUP
  const recentCount = opts.recentCount ?? DEFAULT_RECENT
  const q = query.trim().toLowerCase()

  // Empty query → recent, non-archived chats only (A4). Never dump the whole document list.
  if (q === '') {
    const recent = chats
      .filter((c) => !c.archived)
      .sort((a, b) => ts(b.last_at) - ts(a.last_at))
      .slice(0, recentCount)
    return { mode: 'recent', chats: recent, docs: [], chatsTotal: recent.length, docsTotal: 0 }
  }

  const chatHits = chats
    .filter((c) => c.title.toLowerCase().includes(q))
    .sort((a, b) => ts(b.last_at) - ts(a.last_at))
  const docHits = docs
    .filter((d) => docMatches(d, q))
    .sort((a, b) => docTitle(a).toLowerCase().localeCompare(docTitle(b).toLowerCase()))

  return {
    mode: 'query',
    chats: chatHits.slice(0, perGroup),
    docs: docHits.slice(0, perGroup),
    chatsTotal: chatHits.length,
    docsTotal: docHits.length,
  }
}

/** The chats the engine found by what they say, less those the title search lists already for the
 *  same words: a chat is named by its first question, so that one turn would only say it twice. */
export function insideOnly(hits: readonly ChatHit[], byTitle: readonly ConversationSummary[]): ChatHit[] {
  const listed = new Set(byTitle.map((c) => c.session_id))
  return hits.filter((h) => {
    const [first] = h.excerpts
    if (!listed.has(h.session_id) || h.matches !== 1 || !first) return true
    const inTitle = h.title.toLowerCase().includes(first.match.toLowerCase())
    return !(first.where === 'question' && inTitle)
  })
}

/** A document ranked by meaning, as the window lists it. */
export interface CloseRow {
  doc: LibraryDocument
  passage: string
}

/** The engine's ranking put on the documents the window holds, in its order. One the window has not
 *  heard of yet (just indexed) is left out: there is nothing to name it by. */
export function closeRows(found: readonly CloseDocument[], docs: readonly LibraryDocument[]): CloseRow[] {
  const byId = new Map(docs.map((d) => [d.id, d]))
  return found.flatMap(({ document_id, passage }) => {
    const doc = byId.get(document_id)
    return doc ? [{ doc, passage }] : []
  })
}

/** One line the arrow keys stop at. `key` names it whatever its place in the list. */
export type SearchRow =
  | { kind: 'again'; key: string; text: string }
  | { kind: 'chat'; key: string; id: string }
  | { kind: 'doc'; key: string; id: string }
  | { kind: 'said'; key: string; id: string; at: FoundAt }

/** Where in a chat the words are: its turn, and the words to show there. */
export interface FoundAt {
  recordId: string
  where: 'question' | 'answer'
  match: string
}

/** Every line on show, in the order it is drawn, so an arrow crosses from one group to the next. */
export function searchRows(
  again: readonly string[],
  results: Pick<SearchResults, 'chats' | 'docs'>,
  inside: readonly ChatHit[],
): SearchRow[] {
  return [
    ...again.map((text): SearchRow => ({ kind: 'again', key: `again:${text}`, text })),
    ...results.chats.map((c): SearchRow => ({ kind: 'chat', key: `chat:${c.session_id}`, id: c.session_id })),
    ...results.docs.map((d): SearchRow => ({ kind: 'doc', key: `doc:${d.id}`, id: d.id })),
    ...inside.flatMap((h) =>
      h.excerpts.map((x): SearchRow => ({
        kind: 'said',
        key: `said:${x.record_id}`,
        id: h.session_id,
        at: { recordId: x.record_id, where: x.where, match: x.match },
      })),
    ),
  ]
}

/** The marked line: the one the reader left it on while it is still there, else the first. The
 *  lists are read again while the window is open, and a line that moves must keep its mark. */
export function markedRow(rows: readonly SearchRow[], key: string | null): number {
  return Math.max(0, rows.findIndex((r) => r.key === key))
}

/** The line an arrow moves to, round the ends. Null when there is none. */
export function nextRow(rows: readonly SearchRow[], key: string | null, step: 1 | -1): string | null {
  if (rows.length === 0) return null
  return rows[(markedRow(rows, key) + step + rows.length) % rows.length].key
}

const count = (n: number, one: string): string => `${n.toLocaleString('en-US')} ${one}${n === 1 ? '' : 's'}`

/** What the line says of documents looked for by meaning. "Closest" and no more: there is always a
 *  closest document, about it or not. */
function byMeaning(asked: Asked<unknown>, shown: number): string {
  if (asked.state === 'failed') return 'documents could not be searched by meaning'
  if (asked.state !== 'found') return 'looking for documents by meaning…'
  return shown === 0 ? 'no indexed documents to compare' : `${count(shown, 'document')} closest in meaning`
}

/** The line under the box: what was found, and whether the chats' text has been looked at.
 *  `close` is the search by meaning when it is on, with how many documents it put on show. */
export function searchLine(
  results: SearchResults,
  inside: Asked<ChatSearch>,
  shown: number,
  canAsk: boolean,
  close: { asked: Asked<unknown>; shown: number } | null,
): string {
  if (results.mode === 'recent') return ''
  const literal = count(results.docsTotal, 'document')
  const found = [
    count(results.chatsTotal, 'chat') + ' by title',
    close && canAsk ? byMeaning(close.asked, close.shown) : literal,
  ]
  if (!canAsk) {
    const waits = close ? 'Search by meaning and what was said in chats wait' : 'What was said in chats waits'
    return `${found.join(' · ')}. ${waits} for the library to open.`
  }
  if (inside.state === 'found') {
    const more = inside.found.more ? 'more than ' : ''
    found.push(`${more}${count(shown, 'chat')} by what was said`)
  }
  if (inside.state === 'looking') return `${found.join(' · ')} · looking inside your chats…`
  if (inside.state === 'failed') return `${found.join(' · ')}. What was said in chats could not be searched.`
  return found.join(' · ')
}
