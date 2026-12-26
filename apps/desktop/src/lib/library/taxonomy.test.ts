// Tests for the taxonomy tree-shaper (docs/specs/feature-taxonomy-view.md, T2 / DoD 1).
// Runner: node's built-in `node:test` with native TypeScript stripping — no new dependency.
// `npm test` from apps/desktop.
import { test } from 'node:test'
import assert from 'node:assert/strict'

import {
  buildForest,
  proposalKinds,
  proposalTotal,
  withPage,
  withReviewedMember,
  withoutProposal,
} from './taxonomy.ts'
import type { TaxonomyField, TaxonomyView } from '../core/types/index.ts'

const field = (id: string, child_ids: string[], parent_ids: string[] = []): TaxonomyField => ({
  id,
  label: id.toUpperCase(),
  parent_ids,
  child_ids,
  n_concepts_direct: 0,
  n_documents_direct: 0,
  n_concepts_rollup: 0,
  n_documents_rollup: 0,
  n_concepts_proposed: 0,
  n_documents_proposed: 0,
})

const view = (roots: string[], fields: TaxonomyField[]): TaxonomyView => ({
  fields,
  roots,
  n_concepts_total: 0,
  n_documents_total: 0,
  n_unassigned_concepts: 0,
})

test('buildForest: root-then-child order, with depth + hasChildren', () => {
  const rows = buildForest(
    view(['r'], [
      field('r', ['a', 'b']),
      field('a', ['c'], ['r']),
      field('b', [], ['r']),
      field('c', [], ['a']),
    ]),
  )
  assert.deepEqual(
    rows.map((x) => [x.field.id, x.depth, x.hasChildren]),
    [
      ['r', 0, true],
      ['a', 1, true],
      ['c', 2, false],
      ['b', 1, false],
    ],
  )
})

test('buildForest: a poly-parented field renders under both parents, subtree expanded both times', () => {
  // r → {a, b}; both a and b → d; d → e. `d` (and its child `e`) must appear under BOTH a and b.
  const rows = buildForest(
    view(['r'], [
      field('r', ['a', 'b']),
      field('a', ['d'], ['r']),
      field('b', ['d'], ['r']),
      field('d', ['e'], ['a', 'b']),
      field('e', [], ['d']),
    ]),
  )
  const ids = rows.map((x) => x.field.id)
  assert.deepEqual(ids, ['r', 'a', 'd', 'e', 'b', 'd', 'e'])
  // A global-visited implementation would render d (and e) once — assert both appear twice.
  assert.equal(ids.filter((i) => i === 'd').length, 2)
  assert.equal(ids.filter((i) => i === 'e').length, 2)
})

test('buildForest: the ancestor-path guard truncates a cycle instead of hanging', () => {
  // r → a → b → a: the back-edge b→a closes a loop. The walk must terminate (a corrupt DB only —
  // the backend 409s on any cycle-forming write), skipping the back-edge.
  const rows = buildForest(
    view(['r'], [
      field('r', ['a']),
      field('a', ['b'], ['r']),
      field('b', ['a'], ['a']),
    ]),
  )
  assert.deepEqual(
    rows.map((x) => x.field.id),
    ['r', 'a', 'b'],
  )
})

test('buildForest: empty forest → []', () => {
  assert.deepEqual(buildForest(view([], [])), [])
})

// ---------- the review list (KI-81) ----------

const proposal = (
  source_id: string,
  target_id: string,
  source_kind = 'document',
  type: 'is_a' | 'in_field' = 'in_field',
) => ({ source_id, source_label: source_id, source_kind, target_id, target_label: target_id, type })

const page = (proposals: ReturnType<typeof proposal>[], next_cursor: string | null = null) => ({
  proposals,
  next_cursor,
  n_is_a: 1,
  n_in_field: 2,
  n_documents: 9000,
})

test('a page joins the rows before it, once each, and its counts replace theirs', () => {
  const first = withPage(null, page([proposal('d1', 'f'), proposal('d2', 'f')], 'next'))
  assert.equal(first.cursor, 'next')
  const both = withPage(first, {
    ...page([proposal('d2', 'f'), proposal('d3', 'f')]),
    n_documents: 8999,
  })
  assert.deepEqual(
    both.rows.map((r) => r.source_id),
    ['d1', 'd2', 'd3'],
  )
  assert.equal(both.counts.n_documents, 8999)
  assert.equal(both.cursor, null)
})

test('an answered proposal leaves the list and the count of its own kind', () => {
  const list = withPage(null, page([proposal('d1', 'f'), proposal('d1', 'g')], 'next'))
  const left = withoutProposal(list, proposal('d1', 'f'))
  assert.deepEqual(
    left.rows.map((r) => r.target_id),
    ['g'], // the same document's other proposal stays
  )
  assert.deepEqual(left.counts, { n_is_a: 1, n_in_field: 2, n_documents: 8999 })
  assert.equal(proposalTotal(left.counts), 9002)
  assert.equal(left.cursor, 'next')
  const isA = withoutProposal(left, proposal('c1', 'c2', 'concept', 'is_a'))
  assert.deepEqual(isA.counts, { n_is_a: 0, n_in_field: 2, n_documents: 8999 })
  const inField = withoutProposal(isA, proposal('c1', 'f', 'concept'))
  assert.equal(inField.counts.n_in_field, 1) // not read yet, counted all the same
  assert.equal(inField.rows.length, 1)
})

test('an open field shows the answer: the member is yours, or gone', () => {
  const detail = {
    id: 'f',
    label: 'F',
    concepts: [{ id: 'c1', label: 'c1', origin: 'proposed' as const }],
    documents: [
      { id: 'd1', label: 'd1', origin: 'proposed' as const },
      { id: 'd2', label: 'd2', origin: 'proposed' as const },
    ],
    n_concepts_rollup: 1,
    n_documents_rollup: 2,
  }
  const kept = withReviewedMember(detail, proposal('d1', 'f'), true)
  assert.deepEqual(
    kept.documents.map((d) => d.origin),
    ['curated', 'proposed'],
  )
  const gone = withReviewedMember(detail, proposal('c1', 'f', 'concept'), false)
  assert.equal(gone.concepts.length, 0)
  assert.equal(gone.documents.length, 2)
  // Another field's proposal, and a link between two concepts, leave it as it is.
  assert.equal(withReviewedMember(detail, proposal('d1', 'g'), false), detail)
  assert.equal(withReviewedMember(detail, proposal('c1', 'f', 'concept', 'is_a'), false), detail)
})

test('every kind is counted, the ones with none too (KI-69)', () => {
  assert.equal(
    proposalKinds({ n_is_a: 0, n_in_field: 12, n_documents: 9877 }),
    'Concepts as a kind of another: 0 · Concepts in a field: 12 · Documents in a field: 9,877',
  )
})
