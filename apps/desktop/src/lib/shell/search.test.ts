// Tests for the global-search match layer (docs/specs/feature-app-shell-search-collapse.md, A8).
// Runner: node's built-in `node:test` with native TypeScript stripping — no new dependency.
// `npm test` from apps/desktop.
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { closeRows, insideOnly, markedRow, nextRow, searchEverything, searchLine, searchRows } from './search.ts'
import type { ChatHit, ConversationSummary, LibraryDocument } from '../core/types/index.ts'

const chat = (
  session_id: string,
  title: string,
  last_at: string,
  extra: Partial<ConversationSummary> = {},
): ConversationSummary =>
  ({
    session_id,
    title,
    turn_count: 1,
    started_at: last_at,
    last_at,
    pinned: false,
    archived: false,
    ...extra,
  }) as ConversationSummary

const doc = (
  id: string,
  fields: Partial<LibraryDocument> = {},
): LibraryDocument =>
  ({
    id,
    filename: `${id}.pdf`,
    title: null,
    authors: null,
    year: null,
    keywords: [],
    ...fields,
  }) as unknown as LibraryDocument

const CHATS = [
  chat('s1', 'Transformers and attention', '2026-07-20T10:00:00Z'),
  chat('s2', 'Retrieval augmented generation', '2026-07-21T10:00:00Z'),
  chat('s3', 'Old archived chat', '2026-07-01T10:00:00Z', { archived: true }),
]
const DOCS = [
  doc('a', { title: 'Attention Is All You Need', authors: 'Vaswani', keywords: ['transformer'] }),
  doc('b', { title: 'Dense Passage Retrieval', authors: 'Karpukhin', keywords: ['retrieval', 'dpr'] }),
  doc('c', { filename: 'sbert.pdf', keywords: ['sentence embeddings'] }),
]

// --- empty query (A4) ------------------------------------------------------------------------- //

test('empty query returns recent non-archived chats and NO documents', () => {
  const r = searchEverything('', CHATS, DOCS)
  assert.equal(r.mode, 'recent')
  assert.deepEqual(
    r.chats.map((c) => c.session_id),
    ['s2', 's1'], // recency desc, archived s3 excluded
  )
  assert.deepEqual(r.docs, [])
  assert.equal(r.docsTotal, 0)
})

test('empty query never dumps the whole document list', () => {
  const many = Array.from({ length: 76 }, (_, i) => doc(`d${i}`, { title: `Paper ${i}` }))
  const r = searchEverything('   ', CHATS, many)
  assert.equal(r.docs.length, 0)
})

test('recentCount caps the empty-query chat list', () => {
  const lots = Array.from({ length: 20 }, (_, i) =>
    chat(`c${i}`, `Chat ${i}`, `2026-07-${String(i + 1).padStart(2, '0')}T10:00:00Z`),
  )
  const r = searchEverything('', lots, [], { recentCount: 6 })
  assert.equal(r.chats.length, 6)
})

// --- query match semantics (A1) --------------------------------------------------------------- //

test('a chat matches on title, case-insensitively', () => {
  const r = searchEverything('RETRIEVAL', CHATS, DOCS)
  assert.deepEqual(
    r.chats.map((c) => c.session_id),
    ['s2'],
  )
})

test('an archived chat can still be found by an explicit query', () => {
  const r = searchEverything('archived', CHATS, DOCS)
  assert.deepEqual(
    r.chats.map((c) => c.session_id),
    ['s3'],
  )
})

test('a document matches on title, filename, authors, OR any keyword', () => {
  assert.deepEqual(searchEverything('attention', CHATS, DOCS).docs.map((d) => d.id), ['a']) // title
  assert.deepEqual(searchEverything('sbert', CHATS, DOCS).docs.map((d) => d.id), ['c']) // filename
  assert.deepEqual(searchEverything('karpukhin', CHATS, DOCS).docs.map((d) => d.id), ['b']) // authors
  assert.deepEqual(searchEverything('dpr', CHATS, DOCS).docs.map((d) => d.id), ['b']) // keyword
})

test('a query hitting both groups returns chats and docs together', () => {
  const r = searchEverything('transformer', CHATS, DOCS)
  assert.equal(r.mode, 'query')
  assert.deepEqual(r.chats.map((c) => c.session_id), ['s1']) // "Transformers and attention"
  assert.deepEqual(r.docs.map((d) => d.id), ['a']) // keyword "transformer"
})

test('docs sort by label ascending; chats by recency descending', () => {
  const chats = [
    chat('older', 'ml topic', '2026-07-10T00:00:00Z'),
    chat('newer', 'ml topic two', '2026-07-20T00:00:00Z'),
  ]
  const docs = [doc('z', { title: 'Zeta ml' }), doc('a', { title: 'Alpha ml' })]
  const r = searchEverything('ml', chats, docs)
  assert.deepEqual(r.chats.map((c) => c.session_id), ['newer', 'older'])
  assert.deepEqual(r.docs.map((d) => d.id), ['a', 'z'])
})

// --- caps + totals (A3) ----------------------------------------------------------------------- //

test('per-group cap truncates but the total reports the real count', () => {
  const docs = Array.from({ length: 12 }, (_, i) => doc(`p${i}`, { title: `Neuro paper ${i}` }))
  const r = searchEverything('neuro', CHATS, docs, { perGroup: 8 })
  assert.equal(r.docs.length, 8)
  assert.equal(r.docsTotal, 12) // "+4 more" is derivable and honest
})

// --- honest-empty + robustness (DoD 4) -------------------------------------------------------- //

test('a query matching nothing returns empty groups, not a throw', () => {
  const r = searchEverything('zzzznomatch', CHATS, DOCS)
  assert.equal(r.chats.length, 0)
  assert.equal(r.docs.length, 0)
  assert.equal(r.chatsTotal, 0)
  assert.equal(r.docsTotal, 0)
})

test('zero chats and zero docs never throw (0-document robustness)', () => {
  assert.doesNotThrow(() => searchEverything('anything', [], []))
  assert.doesNotThrow(() => searchEverything('', [], []))
})

// --- inside the chats, and the marked line (ROADMAP 59, 74) ------------------------------------- //

const hit = (id: string, title: string, where: 'question' | 'answer', matches = 1): ChatHit =>
  ({
    session_id: id,
    title,
    last_at: '2026-07-20T10:00:00Z',
    turn_count: 3,
    matches,
    excerpts: [{ record_id: `${id}-t1`, where, before: '…', match: 'Attention', after: ' …' }],
  }) as ChatHit

test('a chat listed by its title is not listed again for that same question', () => {
  const byTitle = [CHATS[0]]
  const again = hit('s1', 'Transformers and attention', 'question')
  assert.deepEqual(insideOnly([again, hit('s9', 'Other', 'question')], byTitle).map((h) => h.session_id), ['s9'])
  // Its answer says it, or more turns do: that is news.
  assert.equal(insideOnly([hit('s1', 'Transformers and attention', 'answer')], byTitle).length, 1)
  assert.equal(insideOnly([hit('s1', 'Transformers and attention', 'question', 2)], byTitle).length, 1)
  // Renamed by the reader: the title found it, the question is elsewhere.
  assert.equal(insideOnly([hit('s1', 'My notes', 'question')], byTitle).length, 1)
})

test('the arrow keys walk every group in the order drawn, and round the ends', () => {
  const rows = searchRows(['bm25'], { chats: [CHATS[0]], docs: [DOCS[0]] }, [hit('s9', 'Other', 'answer')])
  const keys = rows.map((r) => r.key)
  assert.deepEqual(keys, ['again:bm25', 'chat:s1', 'doc:a', 'said:s9-t1'])
  let at: string | null = null
  const walked = keys.map(() => (at = nextRow(rows, at, 1)))
  assert.deepEqual(walked, ['chat:s1', 'doc:a', 'said:s9-t1', 'again:bm25'])
  assert.equal(nextRow(rows, 'again:bm25', -1), 'said:s9-t1')
  assert.equal(nextRow([], null, 1), null)
})

test('the mark stays on its line when lines arrive above it, and goes to the first when it is gone', () => {
  const before = searchRows([], { chats: [CHATS[0]], docs: [DOCS[0]] }, [])
  assert.equal(markedRow(before, 'doc:a'), 1)
  const after = searchRows([], { chats: [CHATS[1], CHATS[0]], docs: [DOCS[0]] }, [])
  assert.equal(after[markedRow(after, 'doc:a')].key, 'doc:a')
  assert.equal(markedRow(after, 'doc:gone'), 0)
})

test('the line says what was found and whether the chats were looked into', () => {
  const r = searchEverything('retrieval', CHATS, DOCS)
  const found = { state: 'found', found: { chats: [], more: true } } as const
  assert.equal(searchLine(r, { state: 'looking' }, 0, true, null), '1 chat by title · 1 document · looking inside your chats…')
  assert.equal(searchLine(r, found, 8, true, null), '1 chat by title · 1 document · more than 8 chats by what was said')
  assert.match(searchLine(r, { state: 'failed' }, 0, true, null), /could not be searched/)
  assert.match(searchLine(r, { state: 'idle' }, 0, false, null), /wait/)
  assert.equal(searchLine(searchEverything('', CHATS, DOCS), { state: 'idle' }, 0, true, null), '')
})

test('documents by meaning keep the engine\'s order and are named from the list the window holds', () => {
  const found = [
    { document_id: 'c', passage: 'nearest' },
    { document_id: 'new', passage: 'not listed yet' },
    { document_id: 'a', passage: 'next' },
  ]
  assert.deepEqual(closeRows(found, DOCS).map((r) => [r.doc.id, r.passage]), [['c', 'nearest'], ['a', 'next']])
})

test('the line says a search by meaning is closest, never found, and says when it cannot run', () => {
  const r = searchEverything('retrieval', CHATS, DOCS)
  const inside = { state: 'found', found: { chats: [], more: false } } as const
  const line = (state: 'looking' | 'failed' | 'found', shown: number, ready = true): string =>
    searchLine(r, inside, 0, ready, { asked: state === 'found' ? { state, found: [] } : { state }, shown })
  assert.equal(line('found', 8), '1 chat by title · 8 documents closest in meaning · 0 chats by what was said')
  assert.match(line('found', 0), /no indexed documents to compare/)
  assert.match(line('looking', 0), /looking for documents by meaning/)
  assert.match(line('failed', 0), /could not be searched by meaning/)
  // The engine is not ready: the literal documents stay, and the line says what waits.
  assert.match(line('looking', 0, false), /1 document\. Search by meaning .* wait for the library to open/)
})
