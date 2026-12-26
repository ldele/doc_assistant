import { strict as assert } from 'node:assert'
import { test } from 'node:test'

import { listingCollection, listingHeading } from './listing.ts'

const docs = (n: number) =>
  Array.from({ length: n }, (_, i) => ({ id: String(i), title: `Paper ${i}`, authors: null, year: null }))

test('a cut list says how many it leaves out, a whole one does not', () => {
  assert.equal(listingHeading({ matching: 1284, documents: docs(10) }), 'The 10 added last, of 1,284')
  assert.equal(listingHeading({ matching: 3, documents: docs(3) }), 'Newest first')
  assert.equal(listingHeading({ matching: 1, documents: docs(1) }), 'The document')
})

test('Open the Library keeps the type of file asked for', () => {
  assert.deepEqual(listingCollection({ format: 'epub', matching: 3 }), { kind: 'type', value: 'epub' })
  assert.deepEqual(listingCollection({ format: null, matching: 3 }), { kind: 'all' })
})

test('no document of that type: the whole Library, not an empty list', () => {
  assert.deepEqual(listingCollection({ format: 'epub', matching: 0 }), { kind: 'all' })
})
