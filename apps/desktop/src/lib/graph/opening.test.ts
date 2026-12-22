import { test } from 'node:test'
import assert from 'node:assert/strict'

import { fillsGraphStop, openingConcept } from './opening.ts'

const node = (id: string, degree: number, docs = 1, label = id) => ({
  id,
  label,
  degree,
  doc_ids: Array.from({ length: docs }, (_, i) => `d${i}`),
})

test('a return visit opens on the last concept picked', () => {
  assert.deepEqual(openingConcept([node('a', 9), node('b', 1)], 'b'), { id: 'b', chosen: false })
})

test('a first visit opens on the best connected concept, and says the app chose it', () => {
  assert.deepEqual(openingConcept([node('a', 1), node('b', 9), node('c', 4)], null), { id: 'b', chosen: true })
})

test('a last concept no longer on the graph (a rebuild, another library) falls back', () => {
  assert.deepEqual(openingConcept([node('a', 1), node('b', 9)], 'gone'), { id: 'b', chosen: true })
})

test('ties: more documents, then the name, whatever the order of the list', () => {
  assert.equal(openingConcept([node('a', 5, 2), node('b', 5, 7)], null)?.id, 'b')
  const tied = [node('1', 5, 2, 'dropout'), node('2', 5, 2, 'attention')]
  assert.equal(openingConcept(tied, null)?.id, '2')
  assert.equal(openingConcept(tied.toReversed(), null)?.id, '2')
})

test('no links at all still opens on a concept; no concepts opens on none', () => {
  assert.equal(openingConcept([node('a', 0), node('b', 0, 3)], null)?.id, 'b')
  assert.equal(openingConcept([], 'a'), null)
})

test('the history: filling an empty Graph stop replaces it, a real step does not', () => {
  const graph = (graphId: string | null) => ({ mode: 'graph', graphId, term: null })
  assert.equal(fillsGraphStop(graph(null), graph('a')), true)
  assert.equal(fillsGraphStop(graph('a'), graph('b')), false)
  assert.equal(fillsGraphStop({ mode: 'library', graphId: null, term: null }, graph('a')), false)
  assert.equal(fillsGraphStop(graph(null), { mode: 'chat', graphId: null, term: null }), false)
  // From a term read off the graph to a concept is a step the person took.
  assert.equal(fillsGraphStop({ mode: 'graph', graphId: null, term: { id: 't' } }, graph('a')), false)
})
