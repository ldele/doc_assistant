import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { ConceptSuggestion } from '../core/types'
import { suggestionGroups, suggestionReason, unseenBySuggestions } from './suggestions.ts'

const offer = (over: Partial<ConceptSuggestion>): ConceptSuggestion => ({
  key: 'dense retrieval',
  label: 'dense retrieval',
  sources: ['shared'],
  document_ids: ['a', 'b'],
  titles: 7,
  short_forms: [],
  evidence: [],
  term_id: null,
  ...over,
})

test('phrases come before single words, and one paper’s own last', () => {
  const groups = suggestionGroups([
    offer({ key: 'neuron', label: 'neuron' }),
    offer({ key: 'colbert', label: 'ColBERT', document_ids: ['a'] }),
    offer({}),
  ])
  assert.deepEqual(groups.map((g) => [g.id, g.items.map((i) => i.label)]), [
    ['several', ['dense retrieval']],
    ['words', ['neuron']],
    ['one', ['ColBERT']],
  ])
})

test('nothing to answer gives no groups', () => {
  assert.deepEqual(suggestionGroups([]), [])
})

test('the reason counts documents and titles, and names the short form', () => {
  assert.equal(suggestionReason(offer({})), 'In 2 documents and 7 titles')
  assert.equal(
    suggestionReason(offer({ document_ids: ['a'], titles: 0, short_forms: ['MIPS'] })),
    'In 1 document · short form MIPS',
  )
  assert.equal(
    suggestionReason(offer({ sources: ['named_by_paper'], term_id: 't' })),
    'The name a paper gives its own work · already one of your terms',
  )
})

test('a list older than the library says so', () => {
  assert.equal(unseenBySuggestions(0), '')
  assert.equal(unseenBySuggestions(undefined), '')
  assert.equal(unseenBySuggestions(1), '1 document added since this list was made. Look again to include it.')
  assert.equal(unseenBySuggestions(18), '18 documents added since this list was made. Look again to include them.')
})
